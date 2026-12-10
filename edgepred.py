import argparse, random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


DEFAULT_GT_DIR = r"C:\biotrack\biohub-cell-tracking-pt-graphs"
DEFAULT_PRED_DIR = r"C:\biotrack\biohub-cell-tracking-predictions"
DEFAULT_CKPT_DIR = r"C:\biotrack\biohub-edge-model-checkpoints"

MAX_CANDIDATES = 50
NUM_SLOTS = MAX_CANDIDATES + 1  # +1 for "no incoming edge"
BATCH_SIZE = 1

# Node-matching cap between predicted and GT nodes, per the competition's own
# scoring rule (metrics.md): optimal bipartite assignment on centroid
# distance, capped at 7um. Reusing the exact same value keeps "what counts as
# a match" consistent with how the detector's match_radius_um is defined too.
MATCH_RADIUS_UM = 7.0

VOXEL_SIZE_X = 0.40625
VOXEL_SIZE_Y = 0.40625
VOXEL_SIZE_Z = 1.625


class TransformerStack(nn.Module):
    def __init__(self, d_model, nhead, num_layers, dim_feedforward=None, dropout=0.1):
        super().__init__()
        dim_feedforward = dim_feedforward or d_model * 4
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, src_key_padding_mask=None):
        return self.norm(self.encoder(x, src_key_padding_mask=src_key_padding_mask))


def masked_softmax(logits, dim=-1):
    """Softmax that never produces NaN.

    masked_fill(..., -inf) followed by softmax gives NaN (0/0) whenever every
    entry along `dim` is masked -- which happens here for rows belonging to
    batch padding (destination "nodes" that don't exist for a given sample,
    added only so every sample in the batch has the same tensor shape). Those
    rows are always sliced out before any loss touches them, so the NaN is
    inert today, but it's fragile: it'll surface the moment autocast,
    anomaly-detection, or a stray metric over the full (unsliced) tensor gets
    added later. We defuse it at the source instead of relying on downstream
    slicing to keep saving us: fully-masked rows get a harmless all-zero
    logit row (-> uniform softmax) rather than an all -inf one.
    """
    fully_masked = torch.isinf(logits).all(dim=dim, keepdim=True)
    safe_logits = torch.where(fully_masked, torch.zeros_like(logits), logits)
    return F.softmax(safe_logits, dim=dim)


class BioHubEdgeTransformer(nn.Module):
    def __init__(self, initial_layers=4, local_layers=2, global_layers=2, dropout=0.1):
        super().__init__()
        self.d_model = 128
        self.global_d_model = 256

        # 4 inputs now: physical x, y, z, and the detector's confidence score.
        self.node_encoder = nn.Sequential(
            nn.Linear(4, 10), nn.GELU(), nn.Linear(10, 100), nn.GELU(), nn.Linear(100, 128)
        )
        self.frame_embedding = nn.Embedding(2, 128)

        self.initial_transformer = TransformerStack(
            128, 4, initial_layers, 512, dropout
        )

        self.edge_encoder = nn.Sequential(
            nn.Linear(260, 128), nn.GELU(), nn.Linear(128, 128)
        )
        self.slot_embedding = nn.Embedding(NUM_SLOTS, 128)
        self.none_token = nn.Parameter(torch.randn(128) * 0.02)

        self.local_transformer = TransformerStack(
            128, 4, local_layers, 512, dropout
        )
        self.local_head = nn.Linear(128, 1)

        # h_t1 (128) + local_probs (NUM_SLOTS=51) = 179 -> 256
        self.global_input = nn.Linear(128 + NUM_SLOTS, self.global_d_model)
        self.global_transformer = TransformerStack(
            self.global_d_model, 4, global_layers, 512, dropout
        )
        self.final_head = nn.Linear(self.global_d_model, NUM_SLOTS)

    @staticmethod
    def to_physical_xyz(xyz):
        return xyz * xyz.new_tensor([VOXEL_SIZE_X, VOXEL_SIZE_Y, VOXEL_SIZE_Z])

    def encode_nodes(self, xyz, confidence, frame_id):
        phys = self.to_physical_xyz(xyz)
        h = self.node_encoder(torch.cat([phys, confidence.unsqueeze(-1)], dim=-1))
        frame_ids = torch.full(
            xyz.shape[:-1], frame_id, dtype=torch.long, device=xyz.device
        )
        return h + self.frame_embedding(frame_ids)

    def forward(
        self, xyz_t, xyz_t1, conf_t, conf_t1, node_t_padding_mask, node_t1_padding_mask,
        candidate_indices, candidate_distances, candidate_pad_mask,
    ):
        B, Nt, _ = xyz_t.shape
        Nt1 = xyz_t1.shape[1]

        h_t = self.encode_nodes(xyz_t, conf_t, 0)
        h_t1 = self.encode_nodes(xyz_t1, conf_t1, 1)

        all_tokens = self.initial_transformer(
            torch.cat([h_t, h_t1], dim=1),
            src_key_padding_mask=torch.cat(
                [node_t_padding_mask, node_t1_padding_mask], dim=1
            ),
        )
        h_t, h_t1 = all_tokens[:, :Nt], all_tokens[:, Nt:]

        safe_indices = candidate_indices.clamp(min=0)
        batch_index = torch.arange(B, device=xyz_t.device).view(B, 1, 1)

        candidate_h = h_t[batch_index, safe_indices]
        destination_h = h_t1.unsqueeze(2).expand(-1, -1, MAX_CANDIDATES, -1)

        xyz_t_phys = self.to_physical_xyz(xyz_t)
        xyz_t1_phys = self.to_physical_xyz(xyz_t1)

        candidate_xyz = xyz_t_phys[batch_index, safe_indices]
        destination_xyz = xyz_t1_phys.unsqueeze(2)
        delta = candidate_xyz - destination_xyz

        edge_features = torch.cat(
            [candidate_h, destination_h,
             delta[..., 0:1], delta[..., 1:2], delta[..., 2:3],
             candidate_distances.unsqueeze(-1)],
            dim=-1,
        )

        edge_tokens = self.edge_encoder(edge_features)

        candidate_slots = torch.arange(
            MAX_CANDIDATES, device=xyz_t.device
        ).view(1, 1, MAX_CANDIDATES)
        edge_tokens = edge_tokens + self.slot_embedding(candidate_slots)

        none_slot = torch.tensor(MAX_CANDIDATES, device=xyz_t.device)
        none_tokens = (
            h_t1 + self.none_token + self.slot_embedding(none_slot)
        ).unsqueeze(2)

        local_tokens = torch.cat([edge_tokens, none_tokens], dim=2)

        local_padding_mask = torch.cat(
            [
                candidate_pad_mask,
                torch.zeros(
                    B, Nt1, 1, dtype=torch.bool, device=xyz_t.device
                ),
            ],
            dim=2,
        )

        local_tokens_flat = local_tokens.reshape(B * Nt1, NUM_SLOTS, 128)
        local_padding_mask_flat = local_padding_mask.reshape(B * Nt1, NUM_SLOTS)

        local_tokens_flat = self.local_transformer(
            local_tokens_flat,
            src_key_padding_mask=local_padding_mask_flat,
        )

        local_logits = self.local_head(local_tokens_flat).squeeze(-1)
        local_logits = local_logits.masked_fill(
            local_padding_mask_flat, float("-inf")
        )
        local_logits = local_logits.reshape(B, Nt1, NUM_SLOTS)
        local_probs = masked_softmax(local_logits, dim=-1)

        global_tokens = self.global_input(
            torch.cat([h_t1, local_probs], dim=-1)
        )
        global_tokens = self.global_transformer(
            global_tokens,
            src_key_padding_mask=node_t1_padding_mask,
        )

        final_logits = self.final_head(global_tokens)
        # node_t1_padding_mask marks entire batch-padding destination rows
        # (rows beyond this sample's real node count) -- this masks ALL
        # NUM_SLOTS columns of those rows, unlike local_padding_mask_flat
        # above (which always leaves the "none" column open). That's the
        # actual source of the all-(-inf) rows; masked_softmax handles it.
        final_logits = final_logits.masked_fill(
            node_t1_padding_mask.unsqueeze(-1), float("-inf")
        )
        final_logits = final_logits.masked_fill(
            local_padding_mask_flat.reshape(B, Nt1, NUM_SLOTS), float("-inf")
        )

        final_probs = masked_softmax(final_logits, dim=-1)

        return {
            "local_logits": local_logits,
            "local_probs": local_probs,
            "final_logits": final_logits,
            "final_probs": final_probs,
        }


@torch.no_grad()
def build_candidates(xyz_t, xyz_t1, k=MAX_CANDIDATES):
    scale = xyz_t.new_tensor([VOXEL_SIZE_X, VOXEL_SIZE_Y, VOXEL_SIZE_Z])
    xyz_t_phys, xyz_t1_phys = xyz_t * scale, xyz_t1 * scale

    Nt, Nt1 = xyz_t.shape[0], xyz_t1.shape[0]
    actual_k = min(k, Nt)

    if actual_k == 0:
        return (
            torch.full((Nt1, k), -1, dtype=torch.long, device=xyz_t.device),
            torch.zeros(Nt1, k, dtype=torch.float32, device=xyz_t.device),
            torch.ones(Nt1, k, dtype=torch.bool, device=xyz_t.device),
        )

    distances = torch.cdist(xyz_t1_phys, xyz_t_phys)
    nearest_distances, nearest_indices = torch.topk(
        distances, k=actual_k, dim=1, largest=False
    )

    if actual_k < k:
        pad_count = k - actual_k
        candidate_indices = torch.cat([
            nearest_indices,
            torch.full(
                (Nt1, pad_count), -1, dtype=torch.long, device=xyz_t.device
            ),
        ], dim=1)
        candidate_distances = torch.cat([
            nearest_distances,
            torch.zeros(
                Nt1, pad_count, dtype=nearest_distances.dtype,
                device=xyz_t.device
            ),
        ], dim=1)
    else:
        candidate_indices, candidate_distances = nearest_indices, nearest_distances

    return candidate_indices, candidate_distances, candidate_indices < 0


@torch.no_grad()
def match_predictions_to_gt(pred_xyz_phys, gt_xyz_phys, max_distance_um=MATCH_RADIUS_UM):
    """One-to-one optimal bipartite matching between predicted node positions
    and GT node positions (both already in physical microns), capped at
    max_distance_um -- mirrors the competition's own node-matching rule
    (metrics.md): optimal assignment on centroid distance, each predicted
    node pairs with at most one GT node.

    Returns (pred_to_gt, gt_to_pred): 1D long tensors, -1 where unmatched.
    """
    n_pred, n_gt = pred_xyz_phys.shape[0], gt_xyz_phys.shape[0]
    pred_to_gt = torch.full((n_pred,), -1, dtype=torch.long)
    gt_to_pred = torch.full((n_gt,), -1, dtype=torch.long)
    if n_pred == 0 or n_gt == 0:
        return pred_to_gt, gt_to_pred

    dist = torch.cdist(pred_xyz_phys, gt_xyz_phys).cpu().numpy()
    # linear_sum_assignment always returns a full min(n_pred, n_gt) matching --
    # there's no built-in "leave unmatched" option -- so pairs beyond the cap
    # are given an inflated cost (never preferable to a real match) and any
    # pair still assigned despite exceeding the cap is dropped afterward.
    cost = np.where(dist <= max_distance_um, dist, max_distance_um * 10.0 + dist)
    pred_idx, gt_idx = linear_sum_assignment(cost)

    for p, g in zip(pred_idx, gt_idx):
        if dist[p, g] <= max_distance_um:
            pred_to_gt[p] = g
            gt_to_pred[g] = p

    return pred_to_gt, gt_to_pred


def _frame_indices(t_tensor, frame_value):
    return torch.where(t_tensor.long() == frame_value)[0]


@torch.no_grad()
def compute_frame_match(pred_graph, gt_graph, frame_value, match_radius_um=MATCH_RADIUS_UM):
    """Matches this frame's predicted nodes to this frame's GT nodes. Cached
    per (file, frame) by the caller since each frame is used twice -- once as
    the source frame of one pair, once as the destination frame of the next.
    """
    pred_idx = _frame_indices(pred_graph["t"], frame_value)
    gt_idx = _frame_indices(gt_graph["node_t"], frame_value)

    scale = torch.tensor([VOXEL_SIZE_X, VOXEL_SIZE_Y, VOXEL_SIZE_Z])

    if pred_idx.numel() and gt_idx.numel():
        pred_xyz = torch.stack(
            [pred_graph["x"][pred_idx], pred_graph["y"][pred_idx], pred_graph["z"][pred_idx]],
            dim=-1,
        ).float()
        gt_xyz = torch.stack(
            [gt_graph["node_x"][gt_idx], gt_graph["node_y"][gt_idx], gt_graph["node_z"][gt_idx]],
            dim=-1,
        ).float()
        pred_to_gt_local, gt_to_pred_local = match_predictions_to_gt(
            pred_xyz * scale, gt_xyz * scale, match_radius_um
        )
    else:
        pred_to_gt_local = torch.full((pred_idx.numel(),), -1, dtype=torch.long)
        gt_to_pred_local = torch.full((gt_idx.numel(),), -1, dtype=torch.long)

    return {
        "pred_idx": pred_idx,                    # global indices into pred_graph tensors
        "gt_idx": gt_idx,                        # global indices into gt_graph tensors
        "pred_to_gt_local": pred_to_gt_local,    # len(pred_idx); local index into gt_idx, or -1
        "gt_to_pred_local": gt_to_pred_local,    # len(gt_idx); local index into pred_idx, or -1
    }


def build_pair(pred_graph, gt_graph, frame_value, frame_cache, device, match_radius_um=MATCH_RADIUS_UM):
    target_frame = frame_value + 1
    if frame_value not in frame_cache:
        frame_cache[frame_value] = compute_frame_match(pred_graph, gt_graph, frame_value, match_radius_um)
    if target_frame not in frame_cache:
        frame_cache[target_frame] = compute_frame_match(pred_graph, gt_graph, target_frame, match_radius_um)

    match_t, match_t1 = frame_cache[frame_value], frame_cache[target_frame]
    pred_idx_t, pred_idx_t1 = match_t["pred_idx"], match_t1["pred_idx"]
    if pred_idx_t.numel() == 0 or pred_idx_t1.numel() == 0:
        return None

    xyz_t = torch.stack([
        pred_graph["x"][pred_idx_t], pred_graph["y"][pred_idx_t], pred_graph["z"][pred_idx_t]
    ], dim=-1).float()
    xyz_t1 = torch.stack([
        pred_graph["x"][pred_idx_t1], pred_graph["y"][pred_idx_t1], pred_graph["z"][pred_idx_t1]
    ], dim=-1).float()
    conf_t = pred_graph["confidence"][pred_idx_t].float()
    conf_t1 = pred_graph["confidence"][pred_idx_t1].float()

    candidate_indices, candidate_distances, candidate_pad_mask = build_candidates(xyz_t, xyz_t1)

    node_t, edges = gt_graph["node_t"], gt_graph["edges"]
    gt_idx_t = match_t["gt_idx"]
    gt_idx_t1 = match_t1["gt_idx"]
    gt_global_to_local_t = {int(g): i for i, g in enumerate(gt_idx_t.tolist())}
    gt_global_to_local_t1 = {int(g): i for i, g in enumerate(gt_idx_t1.tolist())}
    pred_to_gt_t_local = match_t["pred_to_gt_local"]
    pred_to_gt_t1_local = match_t1["pred_to_gt_local"]
    gt_to_pred_t_local = match_t["gt_to_pred_local"]
    gt_to_pred_t1_local = match_t1["gt_to_pred_local"]

    gt_incoming = {}
    gt_outgoing = {}
    gt_edge_count = 0

    for src_idx, dst_idx in edges.tolist():
        src_idx, dst_idx = int(src_idx), int(dst_idx)
        if int(node_t[src_idx]) != frame_value or int(node_t[dst_idx]) != target_frame:
            continue
        gt_edge_count += 1
        gt_incoming[dst_idx] = src_idx
        gt_outgoing.setdefault(src_idx, set()).add(dst_idx)

    n_dst = pred_idx_t1.shape[0]
    positive_slot = torch.full((n_dst,), -1, dtype=torch.long)
    none_mask = torch.zeros(n_dst, dtype=torch.bool)
    fp_mask = torch.zeros(n_dst, MAX_CANDIDATES, dtype=torch.bool)

    candidate_misses = 0
    known_edges = 0
    known_none = 0
    parent_not_detected = 0
    unmatched_dst = 0

    for local_dst in range(n_dst):
        gt_dst_local = int(pred_to_gt_t1_local[local_dst])
        gt_dst_global = int(gt_idx_t1[gt_dst_local]) if gt_dst_local != -1 else None

        # ----------------------------------------------------
        # Positive / NONE supervision for a matched target.
        # ----------------------------------------------------
        if gt_dst_local == -1:
            unmatched_dst += 1
        else:
            gt_src_global = gt_incoming.get(gt_dst_global)

            if gt_src_global is not None:
                known_edges += 1
                gt_src_local_t = gt_global_to_local_t.get(gt_src_global)
                pred_src_local = (
                    int(gt_to_pred_t_local[gt_src_local_t])
                    if gt_src_local_t is not None else -1
                )

                if pred_src_local == -1:
                    # The true parent was not detected/matched, so there is
                    # no candidate that can receive a positive gradient.
                    parent_not_detected += 1
                else:
                    matches = candidate_indices[local_dst] == pred_src_local
                    if matches.any():
                        positive_slot[local_dst] = int(torch.where(matches)[0][0])
                    else:
                        candidate_misses += 1
            else:
                # Matched GT node with no annotated incoming edge = NONE.
                none_mask[local_dst] = True
                known_none += 1

        # ----------------------------------------------------
        # Competition-faithful visible FP mask.
        #
        # A candidate edge is an FP when it is not a TP and at least
        # one endpoint provides GT evidence:
        #   - target matches a GT node with an incoming GT edge, OR
        #   - source matches a GT node with an outgoing GT edge.
        #
        # The other endpoint does NOT need to match a GT node. Edges
        # between completely unmatched endpoints remain ignored.
        # ----------------------------------------------------
        for k in range(MAX_CANDIDATES):
            pred_src_local = int(candidate_indices[local_dst, k])
            if pred_src_local < 0:
                continue

            gt_src_local = int(pred_to_gt_t_local[pred_src_local])
            gt_src_global_candidate = (
                int(gt_idx_t[gt_src_local])
                if gt_src_local != -1 else None
            )

            is_tp = False
            if gt_src_global_candidate is not None and gt_dst_global is not None:
                is_tp = (
                    gt_incoming.get(gt_dst_global) == gt_src_global_candidate
                )

            if is_tp:
                continue

            target_has_gt_parent = (
                gt_dst_global is not None
                and gt_dst_global in gt_incoming
            )
            source_has_gt_child = (
                gt_src_global_candidate is not None
                and gt_src_global_candidate in gt_outgoing
            )

            if target_has_gt_parent or source_has_gt_child:
                fp_mask[local_dst, k] = True

    gt_dst_matched = int((gt_to_pred_t1_local >= 0).sum())
    gt_dst_missed = int((gt_to_pred_t1_local < 0).sum())

    return {
        "xyz_t": xyz_t.to(device),
        "xyz_t1": xyz_t1.to(device),
        "conf_t": conf_t.to(device),
        "conf_t1": conf_t1.to(device),
        "candidate_indices": candidate_indices.to(device),
        "candidate_distances": candidate_distances.to(device),
        "candidate_pad_mask": candidate_pad_mask.to(device),
        "positive_slot": positive_slot.to(device),
        "none_mask": none_mask.to(device),
        "fp_mask": fp_mask.to(device),
        "gt_edge_count": gt_edge_count,
        "candidate_misses": candidate_misses,
        "known_edges": known_edges,
        "known_none": known_none,
        "parent_not_detected": parent_not_detected,
        "unmatched_dst": unmatched_dst,
        "gt_dst_matched": gt_dst_matched,
        "gt_dst_missed": gt_dst_missed,
    }


def make_batch(pairs, device):
    batch_size = len(pairs)
    max_nt = max(p["xyz_t"].shape[0] for p in pairs)
    max_nt1 = max(p["xyz_t1"].shape[0] for p in pairs)

    xyz_t = torch.zeros(batch_size, max_nt, 3, device=device)
    xyz_t1 = torch.zeros(batch_size, max_nt1, 3, device=device)
    conf_t = torch.zeros(batch_size, max_nt, device=device)
    conf_t1 = torch.zeros(batch_size, max_nt1, device=device)
    node_t_padding_mask = torch.ones(batch_size, max_nt, dtype=torch.bool, device=device)
    node_t1_padding_mask = torch.ones(batch_size, max_nt1, dtype=torch.bool, device=device)
    candidate_indices = torch.zeros(batch_size, max_nt1, MAX_CANDIDATES, dtype=torch.long, device=device)
    candidate_distances = torch.zeros(batch_size, max_nt1, MAX_CANDIDATES, device=device)
    candidate_pad_mask = torch.ones(batch_size, max_nt1, MAX_CANDIDATES, dtype=torch.bool, device=device)
    positive_slot = torch.full((batch_size, max_nt1), -1, dtype=torch.long, device=device)
    none_mask = torch.zeros(batch_size, max_nt1, dtype=torch.bool, device=device)
    fp_mask = torch.zeros(batch_size, max_nt1, MAX_CANDIDATES, dtype=torch.bool, device=device)
    target_node_mask = torch.ones(batch_size, max_nt1, dtype=torch.bool, device=device)
    gt_edge_count = []

    for b, p in enumerate(pairs):
        nt, nt1 = p["xyz_t"].shape[0], p["xyz_t1"].shape[0]
        xyz_t[b, :nt], xyz_t1[b, :nt1] = p["xyz_t"], p["xyz_t1"]
        conf_t[b, :nt], conf_t1[b, :nt1] = p["conf_t"], p["conf_t1"]
        node_t_padding_mask[b, :nt] = False
        node_t1_padding_mask[b, :nt1] = False
        target_node_mask[b, :nt1] = False
        candidate_indices[b, :nt1] = p["candidate_indices"]
        candidate_distances[b, :nt1] = p["candidate_distances"]
        candidate_pad_mask[b, :nt1] = p["candidate_pad_mask"]
        positive_slot[b, :nt1] = p["positive_slot"]
        none_mask[b, :nt1] = p["none_mask"]
        fp_mask[b, :nt1] = p["fp_mask"]
        gt_edge_count.append(p["gt_edge_count"])

    return {
        "xyz_t": xyz_t,
        "xyz_t1": xyz_t1,
        "conf_t": conf_t,
        "conf_t1": conf_t1,
        "node_t_padding_mask": node_t_padding_mask,
        "node_t1_padding_mask": node_t1_padding_mask,
        "candidate_indices": candidate_indices,
        "candidate_distances": candidate_distances,
        "candidate_pad_mask": candidate_pad_mask,
        "positive_slot": positive_slot,
        "none_mask": none_mask,
        "fp_mask": fp_mask,
        "target_node_mask": target_node_mask,
        "gt_edge_count": gt_edge_count,
    }


def soft_edge_jaccard_loss(probs, positive_slot, fp_mask, gt_edge_count):
    pos_mask = positive_slot >= 0
    if pos_mask.any():
        pos_probs = probs[pos_mask]
        pos_slots = positive_slot[pos_mask]
        tp = pos_probs.gather(1, pos_slots.unsqueeze(1)).sum()
    else:
        tp = probs.sum() * 0.0

    fp = (probs[..., :MAX_CANDIDATES] * fp_mask.float()).sum()
    gt_edges = probs.new_tensor(float(gt_edge_count))
    fn = gt_edges - tp

    if gt_edge_count > 0:
        jaccard = tp / (tp + fp + fn + 1e-8)
        loss = 1.0 - jaccard
    else:
        jaccard = probs.new_tensor(0.0)
        visible_count = fp_mask.float().sum().clamp_min(1.0)
        loss = fp / visible_count

    return loss, tp.detach(), fp.detach(), fn.detach(), jaccard.detach()


def none_loss(probs, none_mask):
    if not none_mask.any():
        return probs.sum() * 0.0
    p_none = probs[none_mask, MAX_CANDIDATES].clamp_min(1e-8)
    return -torch.log(p_none).mean()



def process_batch(model, pairs, device, none_weight=0.1):
    batch = make_batch(pairs, device)
    outputs = model(
        xyz_t=batch["xyz_t"], xyz_t1=batch["xyz_t1"],
        conf_t=batch["conf_t"], conf_t1=batch["conf_t1"],
        node_t_padding_mask=batch["node_t_padding_mask"],
        node_t1_padding_mask=batch["node_t1_padding_mask"],
        candidate_indices=batch["candidate_indices"],
        candidate_distances=batch["candidate_distances"],
        candidate_pad_mask=batch["candidate_pad_mask"],
    )

    local_losses, final_losses = [], []
    local_none_losses, final_none_losses = [], []
    stats = {
        "tp": 0.0, "fp": 0.0, "fn": 0.0, "jaccard": 0.0, "none_count": 0,
    }

    for b, p in enumerate(pairs):
        nt1 = p["xyz_t1"].shape[0]
        probs_local = outputs["local_probs"][b, :nt1]
        probs_final = outputs["final_probs"][b, :nt1]
        positive_slot = batch["positive_slot"][b, :nt1]
        none_mask = batch["none_mask"][b, :nt1]
        fp_mask = batch["fp_mask"][b, :nt1]
        gt_edge_count = batch["gt_edge_count"][b]

        local_loss, local_tp, local_fp, local_fn, local_j = soft_edge_jaccard_loss(
            probs_local, positive_slot, fp_mask, gt_edge_count
        )
        final_loss, final_tp, final_fp, final_fn, final_j = soft_edge_jaccard_loss(
            probs_final, positive_slot, fp_mask, gt_edge_count
        )

        local_none = none_loss(probs_local, none_mask)
        final_none = none_loss(probs_final, none_mask)


        local_losses.append(local_loss)
        final_losses.append(final_loss)
        local_none_losses.append(local_none)
        final_none_losses.append(final_none)

        stats["tp"] += float(final_tp)
        stats["fp"] += float(final_fp)
        stats["fn"] += float(final_fn)
        stats["jaccard"] += float(final_j)
        stats["none_count"] += int(none_mask.sum())

    local_loss = torch.stack(local_losses).mean()
    final_loss = torch.stack(final_losses).mean()
    local_none = torch.stack(local_none_losses).mean()
    final_none = torch.stack(final_none_losses).mean()

    total_loss = (
        final_loss
        + 0.25 * local_loss
        + none_weight * (final_none + 0.25 * local_none)
    )

    stats["jaccard"] /= max(len(pairs), 1)
    return {
        "loss": total_loss,
        "local_loss": local_loss.detach(),
        "final_loss": final_loss.detach(),
        "local_none_loss": local_none.detach(),
        "final_none_loss": final_none.detach(),
        **stats,
    }


def save_checkpoint(path, model, optimizer, epoch, global_step, args):
    torch.save({
        "epoch": epoch,
        "global_step": global_step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "args": vars(args),
    }, path)


def load_checkpoint(path, model, optimizer, device):
    checkpoint = torch.load(
        path, map_location=device, weights_only=False
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint.get("epoch", 0), checkpoint.get("global_step", 0)


def train(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )

    pred_dir, gt_dir, ckpt_dir = Path(args.pred_dir), Path(args.data_dir), Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    pred_files = sorted(pred_dir.glob("*.pt"))
    if not pred_files:
        raise RuntimeError(f"No .pt files found in {pred_dir}")

    print(f"Found {len(pred_files)} prediction files")
    print(f"Device: {device}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Max candidates: {MAX_CANDIDATES}")
    print(f"Node match radius: {MATCH_RADIUS_UM}um")

    model = BioHubEdgeTransformer(
        initial_layers=args.initial_layers,
        local_layers=args.local_layers,
        global_layers=args.global_layers,
        dropout=args.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    start_epoch = global_step = 0

    if args.resume:
        print(f"Loading checkpoint: {args.resume}")
        start_epoch, global_step = load_checkpoint(
            args.resume, model, optimizer, device
        )
        print(
            f"Resuming from epoch {start_epoch}, "
            f"global step {global_step}"
        )

    print(
        f"Model parameters: "
        f"{sum(p.numel() for p in model.parameters()):,}"
    )
    print("Node MLP: 4 -> 10 -> 100 -> 128")
    print("Initial transformer: 128 / 4 heads")
    print("Edge encoder: 260 -> 128")
    print("Local transformer: 128 / 4 heads")
    print(f"Global input: {128 + NUM_SLOTS} -> 256")
    print("Global transformer: 256 / 4 heads")
    print(
        "Loss: (final Jaccard + 0.25 * local Jaccard)"
        " + none_weight * (final NONE + 0.25 * local NONE)"
    )
    print(f"NONE loss weight: {args.none_weight}")
    print()

    for epoch in range(start_epoch, args.epochs):
        model.train()
        shuffled_files = pred_files.copy()
        random.shuffle(shuffled_files)

        epoch_loss = epoch_local = epoch_final = 0.0
        optimizer_steps = pair_count = 0
        known_edge_count = none_count = 0
        candidate_misses = parent_not_detected_count = unmatched_dst_count = 0
        gt_matched_count = gt_missed_count = 0
        total_dst_count = 0
        epoch_tp = epoch_fp = epoch_fn = 0.0
        epoch_jaccard = 0.0
        epoch_local_none = epoch_final_none = 0.0
        skipped_files = 0
        pending_pairs = []

        for file_idx, pred_path in enumerate(shuffled_files, 1):
            gt_path = gt_dir / pred_path.name
            if not gt_path.exists():
                skipped_files += 1
                continue

            pred_graph = torch.load(pred_path, map_location="cpu", weights_only=False)
            gt_graph = torch.load(gt_path, map_location="cpu", weights_only=False)

            frames = sorted(
                int(x) for x in torch.unique(gt_graph["node_t"]).tolist()
            )

            if (
                args.max_pairs_per_file is not None
                and len(frames) > args.max_pairs_per_file + 1
            ):
                start = random.randint(
                    0, len(frames) - args.max_pairs_per_file - 1
                )
                frames = frames[
                    start:start + args.max_pairs_per_file + 1
                ]

            frame_cache = {}

            for frame_idx in range(len(frames) - 1):
                frame_value = frames[frame_idx]

                if frames[frame_idx + 1] != frame_value + 1:
                    continue

                pair = build_pair(pred_graph, gt_graph, frame_value, frame_cache, device)
                if pair is None:
                    continue

                pending_pairs.append(pair)
                pair_count += 1
                known_edge_count += pair["known_edges"]
                none_count += pair["known_none"]
                candidate_misses += pair["candidate_misses"]
                parent_not_detected_count += pair["parent_not_detected"]
                unmatched_dst_count += pair["unmatched_dst"]
                total_dst_count += pair["xyz_t1"].shape[0]
                gt_matched_count += pair["gt_dst_matched"]
                gt_missed_count += pair["gt_dst_missed"]

                if len(pending_pairs) < BATCH_SIZE:
                    continue

                result = process_batch(model, pending_pairs, device, args.none_weight)
                pending_pairs = []
                if result is None:
                    continue

                optimizer.zero_grad(set_to_none=True)
                result["loss"].backward()

                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), args.grad_clip
                    )

                optimizer.step()
                global_step += 1
                optimizer_steps += 1

                epoch_loss += float(result["loss"])
                epoch_local += float(result["local_loss"])
                epoch_final += float(result["final_loss"])
                epoch_local_none += float(result["local_none_loss"])
                epoch_final_none += float(result["final_none_loss"])
                epoch_tp += result["tp"]
                epoch_fp += result["fp"]
                epoch_fn += result["fn"]
                epoch_jaccard += result["jaccard"]

            del pred_graph, gt_graph, frame_cache

            if (
                args.print_every_files > 0
                and file_idx % args.print_every_files == 0
            ):
                print(
                    f"Epoch {epoch + 1}/{args.epochs} | "
                    f"file {file_idx}/{len(shuffled_files)} | "
                    f"pairs {pair_count:,} | "
                    f"steps {optimizer_steps:,} | "
                    f"cand misses {candidate_misses:,} | "
                    f"parent undetected {parent_not_detected_count:,} | "
                    f"GT matched {gt_matched_count:,} | "
                    f"GT missed {gt_missed_count:,} | "
                    f"dst unmatched {unmatched_dst_count:,}"
                )

        if pending_pairs:
            result = process_batch(model, pending_pairs, device, args.none_weight)
            if result is not None:
                optimizer.zero_grad(set_to_none=True)
                result["loss"].backward()

                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), args.grad_clip
                    )

                optimizer.step()
                global_step += 1
                optimizer_steps += 1

                epoch_loss += float(result["loss"])
                epoch_local += float(result["local_loss"])
                epoch_final += float(result["final_loss"])
                epoch_local_none += float(result["local_none_loss"])
                epoch_final_none += float(result["final_none_loss"])
                epoch_tp += result["tp"]
                epoch_fp += result["fp"]
                epoch_fn += result["fn"]
                epoch_jaccard += result["jaccard"]

        avg_loss = epoch_loss / optimizer_steps if optimizer_steps else 0.0
        avg_local = epoch_local / optimizer_steps if optimizer_steps else 0.0
        avg_final = epoch_final / optimizer_steps if optimizer_steps else 0.0
        avg_local_none = epoch_local_none / optimizer_steps if optimizer_steps else 0.0
        avg_final_none = epoch_final_none / optimizer_steps if optimizer_steps else 0.0

        evaluated_edges = known_edge_count - candidate_misses
        candidate_recall = (
            evaluated_edges / known_edge_count
            if known_edge_count > 0 else 0.0
        )
        dst_match_rate = (
            (total_dst_count - unmatched_dst_count) / total_dst_count
            if total_dst_count > 0 else 0.0
        )

        print()
        print("=" * 80)
        print(f"EPOCH {epoch + 1}/{args.epochs}")
        print("=" * 80)
        if skipped_files:
            print(f"files skipped (no matching GT graph): {skipped_files:,}")
        print(f"frame pairs:            {pair_count:,}")
        print(f"optimizer steps:        {optimizer_steps:,}")
        print(f"predicted dst nodes:    {total_dst_count:,}")
        print(f"dst matched to GT:      {total_dst_count - unmatched_dst_count:,} ({dst_match_rate:.4f})")
        print(f"GT nodes matched:       {gt_matched_count:,}")
        print(f"GT nodes missed:        {gt_missed_count:,}")
        print(f"known GT edges:         {known_edge_count:,}")
        print(f"GT NONE targets:        {none_count:,}")
        print(f"GT parent not top-{MAX_CANDIDATES}: {candidate_misses:,}")
        print(f"GT parent undetected:   {parent_not_detected_count:,}")
        print(f"top-{MAX_CANDIDATES} candidate recall: {candidate_recall:.6f}")
        print(f"soft TP:                 {epoch_tp:.4f}")
        print(f"soft FP:                 {epoch_fp:.4f}")
        print(f"soft FN:                 {epoch_fn:.4f}")
        print(f"avg frame-pair Jaccard:  {epoch_jaccard / optimizer_steps if optimizer_steps else 0.0:.6f}")
        print(f"avg loss:               {avg_loss:.6f}")
        print(f"avg local loss:         {avg_local:.6f}")
        print(f"avg final loss:         {avg_final:.6f}")
        print(f"avg local NONE loss:    {avg_local_none:.6f}")
        print(f"avg final NONE loss:    {avg_final_none:.6f}")
        print(f"global step:            {global_step:,}")
        print()

        latest_path = ckpt_dir / "checkpoint_latest.pt"
        epoch_path = ckpt_dir / f"checkpoint_epoch_{epoch + 1}.pt"

        save_checkpoint(
            latest_path, model, optimizer, epoch + 1, global_step, args
        )
        save_checkpoint(
            epoch_path, model, optimizer, epoch + 1, global_step, args
        )

        print(f"Saved: {latest_path}")
        print(f"Saved: {epoch_path}")
        print()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data-dir", type=str, default=DEFAULT_GT_DIR,
                         help="Directory of GT graph .pt files (edges/positions)")
    parser.add_argument("--pred-dir", type=str, default=DEFAULT_PRED_DIR,
                         help="Directory of detector prediction .pt files (x,y,z,t,confidence)")
    parser.add_argument("--ckpt-dir", type=str, default=DEFAULT_CKPT_DIR)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--initial-layers", type=int, default=4)
    parser.add_argument("--local-layers", type=int, default=4)
    parser.add_argument("--global-layers", type=int, default=2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--print-every-files", type=int, default=10)
    parser.add_argument("--max-pairs-per-file", type=int, default=None)
    parser.add_argument("--none-weight", type=float, default=0.1)

    train(parser.parse_args())


if __name__ == "__main__":
    main()