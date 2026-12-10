import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# PATHS: CHANGE CHECKPOINT_PATH TO THE CHECKPOINT YOU WANT TO USE
# ============================================================
PRED_DIR = Path(r"C:\biotrack\biohub-cell-tracking-predictions")
OUTPUT_DIR = Path(r"C:\biotrack\biohub-cell-tracking-pt-graphs-predictions")
CHECKPOINT_PATH = Path(r"C:\biotrack\biohub-edge-model-checkpoints\checkpoint_epoch_4.pt")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_CANDIDATES = 50
NUM_SLOTS = MAX_CANDIDATES + 1

VOXEL_SIZE_X = 0.40625
VOXEL_SIZE_Y = 0.40625
VOXEL_SIZE_Z = 1.625

# Each destination already selects at most one parent through the 51-way
# softmax. This also enforces the known biological limit of at most 2 children
# per source. Set to None to disable this source out-degree constraint.
MAX_OUTGOING_PER_NODE = 2

# Reprocess and overwrite output files when True.
OVERWRITE_EXISTING = True


class TransformerStack(nn.Module):
    def __init__(self, d_model, nhead, num_layers, dim_feedforward=None, dropout=0.1):
        super().__init__()
        dim_feedforward = dim_feedforward or d_model * 4
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, src_key_padding_mask=None):
        return self.norm(self.encoder(x, src_key_padding_mask=src_key_padding_mask))


def masked_softmax(logits, dim=-1):
    fully_masked = torch.isinf(logits).all(dim=dim, keepdim=True)
    safe_logits = torch.where(fully_masked, torch.zeros_like(logits), logits)
    return F.softmax(safe_logits, dim=dim)


class BioHubEdgeTransformer(nn.Module):
    def __init__(self, initial_layers=4, local_layers=4, global_layers=2, dropout=0.1):
        super().__init__()
        self.d_model = 128
        self.global_d_model = 256

        self.node_encoder = nn.Sequential(
            nn.Linear(4, 10),
            nn.GELU(),
            nn.Linear(10, 100),
            nn.GELU(),
            nn.Linear(100, 128),
        )
        self.frame_embedding = nn.Embedding(2, 128)
        self.initial_transformer = TransformerStack(128, 4, initial_layers, 512, dropout)

        self.edge_encoder = nn.Sequential(
            nn.Linear(260, 128),
            nn.GELU(),
            nn.Linear(128, 128),
        )
        self.slot_embedding = nn.Embedding(NUM_SLOTS, 128)
        self.none_token = nn.Parameter(torch.randn(128) * 0.02)

        self.local_transformer = TransformerStack(128, 4, local_layers, 512, dropout)
        self.local_head = nn.Linear(128, 1)

        self.global_input = nn.Linear(128 + NUM_SLOTS, self.global_d_model)
        self.global_transformer = TransformerStack(
            self.global_d_model, 4, global_layers, 512, dropout
        )
        self.final_head = nn.Linear(self.global_d_model, NUM_SLOTS)

    @staticmethod
    def to_physical_xyz(xyz):
        return xyz * xyz.new_tensor([VOXEL_SIZE_X, VOXEL_SIZE_Y, VOXEL_SIZE_Z])

    def encode_nodes(self, xyz, confidence, frame_id):
        physical_xyz = self.to_physical_xyz(xyz)
        features = torch.cat([physical_xyz, confidence.unsqueeze(-1)], dim=-1)
        h = self.node_encoder(features)
        frame_ids = torch.full(xyz.shape[:-1], frame_id, dtype=torch.long, device=xyz.device)
        return h + self.frame_embedding(frame_ids)

    def forward(
        self,
        xyz_t,
        xyz_t1,
        conf_t,
        conf_t1,
        node_t_padding_mask,
        node_t1_padding_mask,
        candidate_indices,
        candidate_distances,
        candidate_pad_mask,
    ):
        batch_size, num_t, _ = xyz_t.shape
        num_t1 = xyz_t1.shape[1]

        h_t = self.encode_nodes(xyz_t, conf_t, 0)
        h_t1 = self.encode_nodes(xyz_t1, conf_t1, 1)

        all_tokens = self.initial_transformer(
            torch.cat([h_t, h_t1], dim=1),
            src_key_padding_mask=torch.cat(
                [node_t_padding_mask, node_t1_padding_mask], dim=1
            ),
        )
        h_t, h_t1 = all_tokens[:, :num_t], all_tokens[:, num_t:]

        safe_indices = candidate_indices.clamp(min=0)
        batch_index = torch.arange(batch_size, device=xyz_t.device).view(batch_size, 1, 1)

        candidate_h = h_t[batch_index, safe_indices]
        destination_h = h_t1.unsqueeze(2).expand(-1, -1, MAX_CANDIDATES, -1)

        xyz_t_phys = self.to_physical_xyz(xyz_t)
        xyz_t1_phys = self.to_physical_xyz(xyz_t1)
        candidate_xyz = xyz_t_phys[batch_index, safe_indices]
        destination_xyz = xyz_t1_phys.unsqueeze(2)
        delta = candidate_xyz - destination_xyz

        edge_features = torch.cat(
            [
                candidate_h,
                destination_h,
                delta[..., 0:1],
                delta[..., 1:2],
                delta[..., 2:3],
                candidate_distances.unsqueeze(-1),
            ],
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
                torch.zeros(batch_size, num_t1, 1, dtype=torch.bool, device=xyz_t.device),
            ],
            dim=2,
        )
        local_tokens_flat = local_tokens.reshape(batch_size * num_t1, NUM_SLOTS, 128)
        local_padding_mask_flat = local_padding_mask.reshape(batch_size * num_t1, NUM_SLOTS)

        local_tokens_flat = self.local_transformer(
            local_tokens_flat,
            src_key_padding_mask=local_padding_mask_flat,
        )
        local_logits = self.local_head(local_tokens_flat).squeeze(-1)
        local_logits = local_logits.masked_fill(local_padding_mask_flat, float("-inf"))
        local_logits = local_logits.reshape(batch_size, num_t1, NUM_SLOTS)
        local_probs = masked_softmax(local_logits, dim=-1)

        global_tokens = self.global_input(torch.cat([h_t1, local_probs], dim=-1))
        global_tokens = self.global_transformer(
            global_tokens,
            src_key_padding_mask=node_t1_padding_mask,
        )
        final_logits = self.final_head(global_tokens)
        final_logits = final_logits.masked_fill(
            node_t1_padding_mask.unsqueeze(-1), float("-inf")
        )
        final_logits = final_logits.masked_fill(
            local_padding_mask_flat.reshape(batch_size, num_t1, NUM_SLOTS),
            float("-inf"),
        )
        final_probs = masked_softmax(final_logits, dim=-1)
        return {"local_probs": local_probs, "final_probs": final_probs}


@torch.no_grad()
def build_candidates(xyz_t, xyz_t1):
    scale = xyz_t.new_tensor([VOXEL_SIZE_X, VOXEL_SIZE_Y, VOXEL_SIZE_Z])
    xyz_t_phys = xyz_t * scale
    xyz_t1_phys = xyz_t1 * scale

    num_t, num_t1 = xyz_t.shape[0], xyz_t1.shape[0]
    actual_k = min(MAX_CANDIDATES, num_t)

    distances = torch.cdist(xyz_t1_phys, xyz_t_phys)
    nearest_distances, nearest_indices = torch.topk(
        distances, k=actual_k, dim=1, largest=False
    )

    if actual_k < MAX_CANDIDATES:
        pad_count = MAX_CANDIDATES - actual_k
        candidate_indices = torch.cat(
            [
                nearest_indices,
                torch.full((num_t1, pad_count), -1, dtype=torch.long, device=xyz_t.device),
            ],
            dim=1,
        )
        candidate_distances = torch.cat(
            [
                nearest_distances,
                torch.zeros((num_t1, pad_count), dtype=nearest_distances.dtype, device=xyz_t.device),
            ],
            dim=1,
        )
    else:
        candidate_indices = nearest_indices
        candidate_distances = nearest_distances

    candidate_pad_mask = candidate_indices < 0
    return candidate_indices, candidate_distances, candidate_pad_mask


def get_layer_count(state_dict, stack_name):
    pattern = re.compile(rf"^{re.escape(stack_name)}\.encoder\.layers\.(\d+)\.")
    layer_ids = set()
    for key in state_dict:
        match = pattern.match(key)
        if match:
            layer_ids.add(int(match.group(1)))
    if not layer_ids:
        raise RuntimeError(f"Could not infer transformer depth for {stack_name} from checkpoint keys")
    return max(layer_ids) + 1


def extract_state_dict(checkpoint):
    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint root must be a dictionary")

    state_dict = None
    for key in ("model_state_dict", "state_dict", "model"):
        value = checkpoint.get(key)
        if isinstance(value, dict) and value and all(torch.is_tensor(v) for v in value.values()):
            state_dict = value
            break

    if state_dict is None and checkpoint and all(torch.is_tensor(v) for v in checkpoint.values()):
        state_dict = checkpoint

    if state_dict is None:
        raise KeyError(
            "Could not find a model state dictionary. Expected 'model_state_dict', 'state_dict', or 'model'."
        )

    if any(key.startswith("module.") for key in state_dict):
        state_dict = {
            (key[7:] if key.startswith("module.") else key): value
            for key, value in state_dict.items()
        }
    return state_dict


def load_model(checkpoint_path, device):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = extract_state_dict(checkpoint)
    checkpoint_args = checkpoint.get("args", {}) if isinstance(checkpoint, dict) else {}
    if not isinstance(checkpoint_args, dict):
        checkpoint_args = vars(checkpoint_args) if hasattr(checkpoint_args, "__dict__") else {}

    initial_layers = get_layer_count(state_dict, "initial_transformer")
    local_layers = get_layer_count(state_dict, "local_transformer")
    global_layers = get_layer_count(state_dict, "global_transformer")
    dropout = float(checkpoint_args.get("dropout", 0.1))

    model = BioHubEdgeTransformer(
        initial_layers=initial_layers,
        local_layers=local_layers,
        global_layers=global_layers,
        dropout=dropout,
    )
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()

    epoch = checkpoint.get("epoch", "unknown")
    step = checkpoint.get("global_step", checkpoint.get("step", "unknown"))
    print(f"Loaded checkpoint: {checkpoint_path}")
    print(f"Checkpoint epoch / step: {epoch} / {step}")
    print(
        f"Transformer blocks: initial={initial_layers}, local={local_layers}, global={global_layers}"
    )
    return model


def load_prediction_file(path):
    data = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(data, dict):
        raise TypeError(f"{path.name}: expected a dictionary, got {type(data).__name__}")

    required = ("x", "y", "z", "t", "confidence")
    missing = [key for key in required if key not in data]
    if missing:
        raise KeyError(f"{path.name}: missing prediction fields {missing}")

    values = {}
    for key in required:
        values[key] = torch.as_tensor(data[key]).reshape(-1).cpu()

    lengths = {value.numel() for value in values.values()}
    if len(lengths) != 1:
        raise ValueError(f"{path.name}: x/y/z/t/confidence have different lengths")

    for key in ("x", "y", "z", "confidence"):
        values[key] = values[key].float()
        if not torch.isfinite(values[key]).all():
            raise ValueError(f"{path.name}: non-finite values in {key}")

    t_float = values["t"].float()
    if not torch.isfinite(t_float).all():
        raise ValueError(f"{path.name}: non-finite values in t")
    rounded_t = t_float.round()
    if not torch.allclose(t_float, rounded_t, atol=1e-4, rtol=0):
        raise ValueError(f"{path.name}: frame values in t must be integer-valued")
    values["t"] = rounded_t.long()
    return data, values


@torch.inference_mode()
def infer_one_pair(model, xyz_t, xyz_t1, conf_t, conf_t1, device):
    candidate_indices, candidate_distances, candidate_pad_mask = build_candidates(xyz_t, xyz_t1)
    num_t, num_t1 = xyz_t.shape[0], xyz_t1.shape[0]

    outputs = model(
        xyz_t=xyz_t.unsqueeze(0).to(device),
        xyz_t1=xyz_t1.unsqueeze(0).to(device),
        conf_t=conf_t.unsqueeze(0).to(device),
        conf_t1=conf_t1.unsqueeze(0).to(device),
        node_t_padding_mask=torch.zeros(1, num_t, dtype=torch.bool, device=device),
        node_t1_padding_mask=torch.zeros(1, num_t1, dtype=torch.bool, device=device),
        candidate_indices=candidate_indices.unsqueeze(0).to(device),
        candidate_distances=candidate_distances.unsqueeze(0).to(device),
        candidate_pad_mask=candidate_pad_mask.unsqueeze(0).to(device),
    )
    return (
        outputs["final_probs"][0].float().cpu(),
        candidate_indices,
    )


def decode_destinations(final_probs, candidate_indices, max_outgoing=MAX_OUTGOING_PER_NODE):
    """Choose one parent/NONE per destination and optionally cap each source at two children.

    When the source cap is active, destinations with the strongest preference
    for an edge over NONE are processed first. If their best source is full,
    they try their next-highest candidate, stopping at NONE.
    """
    num_dst = final_probs.shape[0]
    selected_sources = [-1] * num_dst
    selected_scores = [0.0] * num_dst
    source_out_degree = {}

    if max_outgoing is None:
        choices = torch.argmax(final_probs, dim=1)
        for dst_local, slot in enumerate(choices.tolist()):
            if slot == MAX_CANDIDATES:
                continue
            src_local = int(candidate_indices[dst_local, slot])
            if src_local >= 0:
                selected_sources[dst_local] = src_local
                selected_scores[dst_local] = float(final_probs[dst_local, slot])
        return selected_sources, selected_scores

    priorities = []
    for dst_local in range(num_dst):
        valid_slots = torch.where(candidate_indices[dst_local] >= 0)[0]
        if valid_slots.numel() == 0:
            best_edge_probability = 0.0
        else:
            best_edge_probability = float(final_probs[dst_local, valid_slots].max())
        none_probability = float(final_probs[dst_local, MAX_CANDIDATES])
        priorities.append((best_edge_probability - none_probability, dst_local))

    priorities.sort(reverse=True)

    for _, dst_local in priorities:
        valid_slots = torch.where(candidate_indices[dst_local] >= 0)[0]
        slot_probs = final_probs[dst_local]
        ranked_slots = torch.argsort(slot_probs, descending=True).tolist()

        for slot in ranked_slots:
            if slot == MAX_CANDIDATES:
                break
            if slot >= MAX_CANDIDATES:
                continue
            src_local = int(candidate_indices[dst_local, slot])
            if src_local < 0:
                continue
            degree = source_out_degree.get(src_local, 0)
            if degree < max_outgoing:
                selected_sources[dst_local] = src_local
                selected_scores[dst_local] = float(slot_probs[slot])
                source_out_degree[src_local] = degree + 1
                break

    return selected_sources, selected_scores


@torch.inference_mode()
def process_prediction_file(model, path, output_dir, device, checkpoint_path):
    raw_data, pred = load_prediction_file(path)
    x, y, z, t, confidence = (
        pred["x"], pred["y"], pred["z"], pred["t"], pred["confidence"]
    )
    num_nodes = x.numel()

    frame_to_indices = {
        int(frame): torch.where(t == int(frame))[0]
        for frame in torch.unique(t, sorted=True).tolist()
    }

    all_edges = []
    all_edge_scores = []
    pair_count = 0
    skipped_pairs = 0

    for frame in sorted(frame_to_indices):
        next_frame = frame + 1
        if next_frame not in frame_to_indices:
            continue

        source_global = frame_to_indices[frame]
        destination_global = frame_to_indices[next_frame]
        if source_global.numel() == 0 or destination_global.numel() == 0:
            skipped_pairs += 1
            continue

        xyz_t = torch.stack([x[source_global], y[source_global], z[source_global]], dim=-1).float()
        xyz_t1 = torch.stack([x[destination_global], y[destination_global], z[destination_global]], dim=-1).float()
        conf_t = confidence[source_global].float()
        conf_t1 = confidence[destination_global].float()

        final_probs, candidate_indices = infer_one_pair(
            model, xyz_t, xyz_t1, conf_t, conf_t1, device
        )
        selected_sources, selected_scores = decode_destinations(
            final_probs, candidate_indices, MAX_OUTGOING_PER_NODE
        )

        for dst_local, src_local in enumerate(selected_sources):
            if src_local < 0:
                continue
            src_global = int(source_global[src_local])
            dst_global = int(destination_global[dst_local])
            all_edges.append((src_global, dst_global))
            all_edge_scores.append(selected_scores[dst_local])

        pair_count += 1
        if pair_count % 10 == 0:
            print(
                f"    processed pairs={pair_count:,} | frame {frame}->{next_frame} | "
                f"edges so far={len(all_edges):,}"
            )

    if all_edges:
        edges = torch.tensor(all_edges, dtype=torch.long)
        edge_scores = torch.tensor(all_edge_scores, dtype=torch.float32)
    else:
        edges = torch.empty((0, 2), dtype=torch.long)
        edge_scores = torch.empty((0,), dtype=torch.float32)

    out_degree = torch.bincount(edges[:, 0], minlength=num_nodes) if edges.numel() else torch.zeros(num_nodes, dtype=torch.long)
    division_nodes = torch.where(out_degree >= 2)[0].long()
    node_ids = torch.arange(num_nodes, dtype=torch.long)

    graph_output = {
        "dataset": raw_data.get("dataset", path.stem),
        "node_ids": node_ids,
        "node_t": t.long(),
        "node_z": z.float(),
        "node_y": y.float(),
        "node_x": x.float(),
        "edges": edges,
        # The output node IDs are the sequential node_ids above, so this is
        # the same set of endpoints expressed in the node-ID namespace.
        "edges_orig_id": node_ids[edges] if edges.numel() else torch.empty((0, 2), dtype=torch.long),
        "out_degree": out_degree,
        "division_nodes": division_nodes,
        "voxel_size_um": {
            "z": VOXEL_SIZE_Z,
            "y": VOXEL_SIZE_Y,
            "x": VOXEL_SIZE_X,
        },
        "node_confidence": confidence.float(),
        "edge_scores": edge_scores,
        "num_nodes": int(num_nodes),
        "num_edges": int(edges.shape[0]),
        "num_frame_pairs_processed": int(pair_count),
        "num_frame_pairs_skipped": int(skipped_pairs),
        "source_prediction_file": path.name,
        "checkpoint_path": str(checkpoint_path),
        "max_outgoing_per_node": MAX_OUTGOING_PER_NODE,
    }

    if "estimated_number_of_nodes" in raw_data:
        graph_output["estimated_number_of_nodes"] = raw_data["estimated_number_of_nodes"]

    output_path = output_dir / path.name
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    torch.save(graph_output, temporary_path)
    temporary_path.replace(output_path)

    return {
        "nodes": num_nodes,
        "edges": int(edges.shape[0]),
        "pairs": pair_count,
        "skipped_pairs": skipped_pairs,
        "divisions": int(division_nodes.numel()),
        "path": output_path,
    }


def main():
    if not PRED_DIR.is_dir():
        raise FileNotFoundError(f"Prediction directory does not exist: {PRED_DIR}")
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}\n"
            "Edit CHECKPOINT_PATH near the top of this script."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device(DEVICE)
    model = load_model(CHECKPOINT_PATH, device)

    prediction_files = sorted(PRED_DIR.glob("*.pt"))
    if not prediction_files:
        raise RuntimeError(f"No .pt prediction files found in {PRED_DIR}")

    print("=" * 88)
    print("BIOHUB EDGE MODEL INFERENCE")
    print("=" * 88)
    print(f"Prediction directory: {PRED_DIR}")
    print(f"Output directory:     {OUTPUT_DIR}")
    print(f"Device:               {device}")
    print(f"Prediction files:     {len(prediction_files):,}")
    print(f"Maximum candidates:   {MAX_CANDIDATES}")
    print(f"Maximum source degree: {MAX_OUTGOING_PER_NODE}")
    print()

    totals = {"nodes": 0, "edges": 0, "pairs": 0, "skipped_pairs": 0, "divisions": 0}
    errors = []

    for file_index, path in enumerate(prediction_files, 1):
        output_path = OUTPUT_DIR / path.name
        if output_path.exists() and not OVERWRITE_EXISTING:
            print(f"[{file_index}/{len(prediction_files)}] SKIP existing: {path.name}")
            continue

        try:
            stats = process_prediction_file(model, path, OUTPUT_DIR, device, CHECKPOINT_PATH)
            for key in totals:
                totals[key] += stats[key]
            print(
                f"[{file_index:4d}/{len(prediction_files):4d}] {path.stem} | "
                f"nodes {stats['nodes']:,} | edges {stats['edges']:,} | "
                f"pairs {stats['pairs']:,} | divisions {stats['divisions']:,}"
            )
        except Exception as exc:
            errors.append(f"{path.name}: {type(exc).__name__}: {exc}")
            print(f"ERROR [{file_index}/{len(prediction_files)}] {path.name}: {type(exc).__name__}: {exc}")

    print()
    print("=" * 88)
    print("INFERENCE SUMMARY")
    print("=" * 88)
    print(f"Files attempted:       {len(prediction_files):,}")
    print(f"Files successful:      {len(prediction_files) - len(errors):,}")
    print(f"Files with errors:      {len(errors):,}")
    print(f"Total nodes:           {totals['nodes']:,}")
    print(f"Total predicted edges: {totals['edges']:,}")
    print(f"Frame pairs processed: {totals['pairs']:,}")
    print(f"Frame pairs skipped:   {totals['skipped_pairs']:,}")
    print(f"Division nodes:        {totals['divisions']:,}")
    print(f"Saved to:              {OUTPUT_DIR}")

    if errors:
        print("\nErrors:")
        for message in errors:
            print(" -", message)


if __name__ == "__main__":
    main()
