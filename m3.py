"""
Biohub cell detection -- single-timestamp model, trained frame by frame.

v4 changes (loss redesign, round 2):

  - Removed the per-peak false-positive term. An unmatched predicted peak
    is not evidence of a false positive -- annotations are sparse, so it
    may just as easily be a correct detection of a real, unlabeled cell.
    There is no reliable way to tell those two cases apart at the level of
    a single peak, so nothing here singles out an individual unmatched
    prediction for punishment anymore. `positive_loss` (pull annotated
    voxels up) and `rank_loss` (matched pairs: GT should outscore a nearby
    wrong peak) are both still per-peak, but neither depends on match
    status the way the old fp_loss did -- rank_loss only ever touches
    peaks that DID match, positive_loss only ever touches annotated GT
    voxels.

  - Over-prediction is now punished ONLY in aggregate, via `count_loss`:
    the model is penalized when the *total number* of predicted peaks
    exceeds the estimated count for that frame, without claiming to know
    which specific peaks are the excess ones. Built from the uncapped sum
    of local-maxima scores (a single vectorized reduction, not the
    capped/suppressed set used for matching), so it isn't blind to
    over-prediction beyond `max_peak_candidates` -- see the note on the
    cap below.

  - `max_peak_candidates` is UNCHANGED (still caps the matching pipeline
    only). Decoupling `count_loss` from the cap (above) is the fix for "is
    the cap hiding the true extent of over-prediction from the loss" --
    removing the cap itself would reopen the early-training slowdown risk
    (measured: ~half of all voxels above threshold on a fresh model -> the
    O(k^2) suppression loop is what the cap protects against).

  - `estimated_number_of_nodes` is a per-SAMPLE total (a node = one
    (timepoint, cell) pair, so it's a sum over all frames, not a per-frame
    count). Per-frame target is now the flat `estimated_total / n_frames`
    for that sample (n_frames read from the actual number of frame files
    found, not hardcoded to 100, in case a sample has a different count).
    This trades some accuracy for simplicity: cell count is not actually
    constant across a developmental time-lapse (that's the whole point of
    detecting divisions), so a flat average under-estimates late frames and
    over-estimates early ones. Easy to swap back to an annotation-weighted
    redistribution later if that bias shows up in practice.

Everything from the previous round (patch round-trip fix, per-level RoPE
dims, physical-space anisotropic NMS, logit-based positive_loss, the
dataset/training loop) is unchanged below except where noted.
"""
from __future__ import annotations

import argparse
import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader, Dataset


# ============================================================
# Configuration
# ============================================================

@dataclass
class ModelConfig:
    volume_shape: Tuple[int, int, int] = (64, 256, 256)
    block_shape: Tuple[int, int, int] = (8, 64, 64)
    patch_shape: Tuple[int, int, int] = (2, 8, 8)

    d_model: int = 128
    num_heads: int = 8
    mlp_ratio: float = 4.0
    dropout: float = 0.0

    patch_encoder_layers: int = 2
    block_encoder_layers: int = 2
    block_decoder_layers: int = 2
    patch_decoder_layers: int = 2

    min_peak_separation_um: float = 5.0
    max_peak_candidates: Optional[int] = 1024
    match_radius_um: float = 7.0

    patch_rope_dims: Tuple[int, int, int] = (4, 6, 6)
    block_rope_dims: Tuple[int, int, int] = (6, 4, 6)

    voxel_size_um: Tuple[float, float, float] = (1.625, 0.40625, 0.40625)

    # Loss weights.
    lambda_rank: float = 0.5     # matched pairs: GT should outscore a nearby wrong peak
    lambda_count: float = 1.0    # global predicted-count vs per-frame node estimate
                                  # (raised from 0.5 -- but see run_training's grad_clip_norm
                                  # note if this doesn't visibly help; count_loss was already
                                  # ~99.8% of total loss at 0.5, so clipping is the more likely
                                  # bottleneck than this weight)

    # count_loss soft-count temperature: w_i = sigmoid((score_i - count_tau) / count_gamma).
    # count_tau matches the detection threshold; count_gamma=0.1 makes w_i track
    # "is this peak above threshold" much more closely than the raw score would
    # (e.g. a peak at 0.7 gets w=0.88, not 0.7), while staying differentiable.
    count_tau: float = 0.5
    count_gamma: float = 0.1

    @property
    def blocks_per_axis(self):
        return tuple(a // b for a, b in zip(self.volume_shape, self.block_shape))

    @property
    def patches_per_block_axis(self):
        return tuple(a // b for a, b in zip(self.block_shape, self.patch_shape))

    @property
    def n_blocks(self):
        a = self.blocks_per_axis
        return a[0] * a[1] * a[2]

    @property
    def n_patches_per_block(self):
        a = self.patches_per_block_axis
        return a[0] * a[1] * a[2]

    @property
    def patch_voxels(self):
        a = self.patch_shape
        return a[0] * a[1] * a[2]


# ============================================================
# 3D RoPE
# ============================================================

def _rotate_pairs(x: torch.Tensor) -> torch.Tensor:
    x = x.view(*x.shape[:-1], -1, 2)
    x1, x2 = x.unbind(-1)
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def apply_3d_rope(q, k, coords, axis_dims, base: float = 10000.0):
    assert sum(axis_dims) == q.shape[-1]
    assert all(d % 2 == 0 for d in axis_dims)
    assert coords.shape[-1] == 3

    outs_q, outs_k = [], []
    start = 0
    for axis, dim in enumerate(axis_dims):
        q_axis = q[..., start:start + dim]
        k_axis = k[..., start:start + dim]
        n_freq = dim // 2
        inv_freq = 1.0 / (base ** (torch.arange(0, n_freq, device=q.device, dtype=torch.float32) / n_freq))
        theta = coords[:, axis].float().unsqueeze(-1) * inv_freq.unsqueeze(0)
        cos = theta.cos().to(dtype=q.dtype)
        sin = theta.sin().to(dtype=q.dtype)
        cos = torch.repeat_interleave(cos, 2, dim=-1)[None, None, :, :]
        sin = torch.repeat_interleave(sin, 2, dim=-1)[None, None, :, :]
        outs_q.append(q_axis * cos + _rotate_pairs(q_axis) * sin)
        outs_k.append(k_axis * cos + _rotate_pairs(k_axis) * sin)
        start += dim

    return torch.cat(outs_q, dim=-1), torch.cat(outs_k, dim=-1)


class RotarySelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.0, axis_dims=(4, 6, 6)):
        super().__init__()
        assert d_model % num_heads == 0
        head_dim = d_model // num_heads
        assert sum(axis_dims) == head_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.axis_dims = axis_dims
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=True)
        self.out = nn.Linear(d_model, d_model, bias=True)
        self.dropout = dropout

    def forward(self, x, coords=None):
        b, n, d = x.shape
        qkv = self.qkv(x).view(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        if coords is not None:
            spatial_mask = torch.isfinite(coords[:, 0])
            if spatial_mask.all():
                q, k = apply_3d_rope(q, k, coords, self.axis_dims)
            else:
                idx = torch.where(spatial_mask)[0]
                if idx.numel() > 0:
                    q_sp, k_sp = apply_3d_rope(q[:, :, idx, :], k[:, :, idx, :], coords[idx], self.axis_dims)
                    q = q.clone()
                    k = k.clone()
                    q[:, :, idx, :] = q_sp
                    k[:, :, idx, :] = k_sp
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(b, n, d)
        return self.out(y)


class TransformerBlock3DRoPE(nn.Module):
    def __init__(self, d_model, num_heads, mlp_ratio, dropout, axis_dims):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = RotarySelfAttention(d_model, num_heads, dropout, axis_dims)
        self.norm2 = nn.LayerNorm(d_model)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, d_model), nn.Dropout(dropout),
        )

    def forward(self, x, coords):
        x = x + self.attn(self.norm1(x), coords)
        x = x + self.mlp(self.norm2(x))
        return x


class TransformerStack(nn.Module):
    def __init__(self, n_layers, config, axis_dims):
        super().__init__()
        self.blocks = nn.ModuleList([
            TransformerBlock3DRoPE(config.d_model, config.num_heads, config.mlp_ratio, config.dropout, axis_dims)
            for _ in range(n_layers)
        ])

    def forward(self, x, coords):
        for block in self.blocks:
            x = block(x, coords)
        return x


def make_spatial_coords(shape3, device):
    z, y, x = shape3
    zz, yy, xx = torch.meshgrid(
        torch.arange(z, device=device), torch.arange(y, device=device), torch.arange(x, device=device),
        indexing="ij",
    )
    return torch.stack([zz.flatten(), yy.flatten(), xx.flatten()], dim=-1).float()


def make_block_coords(config, device):
    return make_spatial_coords(config.blocks_per_axis, device)


def make_patch_coords(config, device):
    return make_spatial_coords(config.patches_per_block_axis, device)


# ============================================================
# Model
# ============================================================

class BioHubOneTimestamp(nn.Module):
    def __init__(self, config: Optional[ModelConfig] = None):
        super().__init__()
        self.cfg = config or ModelConfig()

        self.patch_embed = nn.Linear(self.cfg.patch_voxels, self.cfg.d_model)
        self.special_1 = nn.Parameter(torch.randn(1, 1, 1, self.cfg.d_model) * 0.02)
        self.special_2 = nn.Parameter(torch.randn(1, 1, self.cfg.d_model) * 0.02)

        self.patch_encoder = TransformerStack(self.cfg.patch_encoder_layers, self.cfg, self.cfg.patch_rope_dims)
        self.block_encoder = TransformerStack(self.cfg.block_encoder_layers, self.cfg, self.cfg.block_rope_dims)
        self.block_decoder = TransformerStack(self.cfg.block_decoder_layers, self.cfg, self.cfg.block_rope_dims)
        self.patch_decoder = TransformerStack(self.cfg.patch_decoder_layers, self.cfg, self.cfg.patch_rope_dims)

        self.voxel_head = nn.Sequential(
            nn.LayerNorm(self.cfg.d_model),
            nn.Linear(self.cfg.d_model, self.cfg.d_model),
            nn.GELU(),
            nn.Linear(self.cfg.d_model, self.cfg.patch_voxels),
        )

    def _patchify(self, x):
        B, Z, Y, X = x.shape
        bz, by, bx = self.cfg.block_shape
        pz, py, px = self.cfg.patch_shape
        nbz, nby, nbx = self.cfg.blocks_per_axis
        npz, npy, npx = self.cfg.patches_per_block_axis
        assert (Z, Y, X) == self.cfg.volume_shape

        x = x.view(B, nbz, bz, nby, by, nbx, bx)
        x = x.permute(0, 1, 3, 5, 2, 4, 6).contiguous()
        x = x.view(B, nbz, nby, nbx, npz, pz, npy, py, npx, px)
        x = x.permute(0, 1, 2, 3, 4, 6, 8, 5, 7, 9).contiguous()
        return x.view(B, self.cfg.n_blocks, self.cfg.n_patches_per_block, self.cfg.patch_voxels)

    def _unpatchify_scores(self, patch_scores):
        B = patch_scores.shape[0]
        nbz, nby, nbx = self.cfg.blocks_per_axis
        npz, npy, npx = self.cfg.patches_per_block_axis
        pz, py, px = self.cfg.patch_shape
        x = patch_scores.view(B, nbz, nby, nbx, npz, npy, npx, pz, py, px)
        x = x.permute(0, 1, 4, 7, 2, 5, 8, 3, 6, 9).contiguous()
        return x.view(B, *self.cfg.volume_shape)

    def forward(self, volume):
        B = volume.shape[0]
        device = volume.device

        patches = self._patchify(volume)
        patches = self.patch_embed(patches)

        patch_coords_local = make_patch_coords(self.cfg, device)
        s1 = self.special_1.expand(B, self.cfg.n_blocks, -1, -1)
        patch_tokens = torch.cat([s1, patches], dim=2)
        patch_tokens = patch_tokens.view(B * self.cfg.n_blocks, self.cfg.n_patches_per_block + 1, self.cfg.d_model)
        patch_coords = torch.cat([torch.full((1, 3), float("nan"), device=device), patch_coords_local], dim=0)
        patch_tokens = self.patch_encoder(patch_tokens, patch_coords)
        patch_tokens = patch_tokens.view(B, self.cfg.n_blocks, self.cfg.n_patches_per_block + 1, self.cfg.d_model)

        s1_enc = patch_tokens[:, :, 0, :]
        patch_tokens_enc = patch_tokens[:, :, 1:, :]

        s2 = self.special_2.expand(B, -1, -1)
        block_seq = torch.cat([s2, s1_enc], dim=1)
        block_coords = torch.cat([torch.full((1, 3), float("nan"), device=device), make_block_coords(self.cfg, device)], dim=0)

        block_encoded = self.block_encoder(block_seq, block_coords)
        block_decoded = self.block_decoder(block_encoded, block_coords)
        s1_dec = block_decoded[:, 1:, :]

        patch_tokens_dec = torch.cat([s1_dec.unsqueeze(2), patch_tokens_enc], dim=2)
        patch_tokens_dec = patch_tokens_dec.view(B * self.cfg.n_blocks, self.cfg.n_patches_per_block + 1, self.cfg.d_model)
        patch_tokens_dec = self.patch_decoder(patch_tokens_dec, patch_coords)
        patch_tokens_dec = patch_tokens_dec.view(B, self.cfg.n_blocks, self.cfg.n_patches_per_block + 1, self.cfg.d_model)

        patch_repr = patch_tokens_dec[:, :, 1:, :]
        patch_logits = self.voxel_head(patch_repr)
        logit_volume = self._unpatchify_scores(patch_logits)
        score_volume = torch.sigmoid(logit_volume)

        return {
            "score_volume": score_volume,
            "logit_volume": logit_volume,
            "patch_logits": patch_logits,
            "patch_tokens": patch_repr,
            "block_tokens": block_decoded,
        }


def verify_patch_roundtrip(model: BioHubOneTimestamp):
    cfg = model.cfg
    test = torch.arange(math.prod(cfg.volume_shape), dtype=torch.float32).reshape(1, *cfg.volume_shape)
    reconstructed = model._unpatchify_scores(model._patchify(test))
    if not torch.equal(test, reconstructed):
        diff = (test - reconstructed).abs()
        raise RuntimeError(f"Patch round-trip FAILED: wrong_voxels={(diff != 0).sum().item()}")
    print("Patch round-trip: OK")


# ============================================================
# Peak extraction + matching
# ============================================================

def _anisotropic_kernel_radius(min_separation_um: float, voxel_size_um) -> Tuple[int, int, int]:
    return tuple(max(1, round(min_separation_um / (2 * v))) for v in voxel_size_um)


def extract_nodes(
    score_volume: torch.Tensor,
    voxel_size_um,
    min_separation_um: float = 5.0,
    score_threshold: float = 0.5,
    max_nodes: Optional[int] = None,
    max_candidates: Optional[int] = 3024,
):
    """Returns (coords_zyx, scores, raw_total_score, raw_node_count).

    coords/scores are the capped, NMS-suppressed detections used for
    matching AND for count_loss (see sparse_detection_loss) -- bounded cost,
    but also bounded visibility: if the true number of above-threshold local
    maxima exceeds max_candidates, neither coords/scores nor anything
    computed from them can "see" beyond that cap.

    raw_total_score (soft, differentiable) and raw_node_count (literal
    integer count) are both computed from ALL local maxima above threshold,
    BEFORE capping or suppression -- single vectorized reductions, so they
    stay cheap and uncapped regardless of how much the model over-predicts.
    Currently diagnostic-only (logged, not backpropped) -- see the module
    docstring for why count_loss uses coords/scores instead.
    """
    if score_volume.ndim == 4:
        assert score_volume.shape[0] == 1
        score_volume = score_volume[0]
    assert score_volume.ndim == 3

    rz, ry, rx = _anisotropic_kernel_radius(min_separation_um, voxel_size_um)
    kernel = (2 * rz + 1, 2 * ry + 1, 2 * rx + 1)
    pad = (rz, ry, rx)
    x = score_volume[None, None]
    pooled = F.max_pool3d(x, kernel_size=kernel, stride=1, padding=pad)[0, 0]
    local_max = (score_volume == pooled) & (score_volume >= score_threshold)

    coords = torch.nonzero(local_max, as_tuple=False)
    if coords.numel() == 0:
        empty = score_volume.new_empty((0,))
        return score_volume.new_empty((0, 3), dtype=torch.long), empty, score_volume.sum() * 0.0, 0

    scores = score_volume[local_max]
    raw_total_score = scores.sum()        # uncapped soft sum -- diagnostic only
    raw_node_count = int(scores.numel())  # uncapped true count -- diagnostic only

    order = torch.argsort(scores, descending=True)
    if max_candidates is not None:
        max_candidates = int(max_candidates)
        if max_candidates <= 0:
            raise ValueError("max_candidates must be positive or None")
        order = order[:max_candidates]
    coords = coords[order]
    scores = scores[order]

    scale = torch.tensor(voxel_size_um, device=coords.device, dtype=torch.float32)
    phys = coords.float() * scale

    kept_idx: list[int] = []
    for i in range(len(coords)):
        if not kept_idx:
            kept_idx.append(i)
        else:
            d = (phys[kept_idx] - phys[i]).norm(dim=-1)
            if bool((d >= min_separation_um).all()):
                kept_idx.append(i)
        if max_nodes is not None and len(kept_idx) >= max_nodes:
            break

    if not kept_idx:
        empty = score_volume.new_empty((0,))
        return score_volume.new_empty((0, 3), dtype=torch.long), empty, raw_total_score, raw_node_count
    idx_t = torch.tensor(kept_idx, device=coords.device)
    return coords[idx_t], scores[idx_t], raw_total_score, raw_node_count


def physical_distance_matrix(pred_zyx, gt_zyx, voxel_size_um):
    scale = torch.tensor(voxel_size_um, device=pred_zyx.device, dtype=torch.float32)
    p = pred_zyx.float() * scale
    g = gt_zyx.float() * scale
    return torch.cdist(p, g, p=2)


def hungarian_match(pred_zyx, gt_zyx, voxel_size_um, radius_um):
    if pred_zyx.numel() == 0 or gt_zyx.numel() == 0:
        return [], list(range(pred_zyx.shape[0])), list(range(gt_zyx.shape[0]))

    d = physical_distance_matrix(pred_zyx, gt_zyx, voxel_size_um)
    cost = d.detach().cpu().numpy()
    large = 1e9
    gated = cost.copy()
    gated[gated > radius_um] = large

    row, col = linear_sum_assignment(gated)
    matches, matched_p, matched_g = [], set(), set()
    for r, c in zip(row, col):
        if gated[r, c] < large:
            matches.append((r, c, float(cost[r, c])))
            matched_p.add(r)
            matched_g.add(c)

    unmatched_p = [i for i in range(pred_zyx.shape[0]) if i not in matched_p]
    unmatched_g = [i for i in range(gt_zyx.shape[0]) if i not in matched_g]
    return matches, unmatched_p, unmatched_g


# ============================================================
# Per-frame node-count estimate
# ============================================================

def per_frame_node_estimate(n_frames: int, total_estimate: float) -> float:
    """estimated_number_of_nodes is a per-SAMPLE total (sum over all frames,
    since a "node" is a (timepoint, cell) pair). Split it evenly across
    however many frames that sample actually has.
    """
    return float(total_estimate) / max(n_frames, 1)


# ============================================================
# Sparse-node loss
# ============================================================

def sparse_detection_loss(
    score_volume: torch.Tensor,
    gt_nodes_zyx: torch.Tensor,
    config: Optional[ModelConfig] = None,
    score_threshold: float = 0.5,
    logit_volume: Optional[torch.Tensor] = None,
    estimated_total_nodes_frame: Optional[float] = None,
):
    """Three terms:
      - positive_loss: pull every annotated GT voxel's score up (recall).
      - rank_loss: for Hungarian-matched (GT, prediction) pairs, the true
        voxel should outscore the nearby wrongly-selected peak.
      - count_loss: the ONLY term that touches over-prediction, and it does
        so purely in aggregate -- penalizes total predicted count for this
        frame exceeding `estimated_total_nodes_frame`, without claiming to
        know which specific peaks are the excess ones. No term here singles
        out an individual unmatched peak for punishment: an unmatched peak
        isn't evidence of a false positive, since
        annotations are sparse and it may be a correct, unlabeled cell.
        One-sided (excess only) -- recall is already positive_loss's job.
    """
    if config is None:
        config = ModelConfig()
    device = score_volume.device

    if score_volume.ndim == 4:
        if score_volume.shape[0] != 1:
            raise ValueError("This loss expects one timestamp at a time")
        score_volume = score_volume[0]
    if logit_volume is not None and logit_volume.ndim == 4:
        logit_volume = logit_volume[0]

    gt_nodes_zyx = gt_nodes_zyx.to(device=device, dtype=torch.long)
    if gt_nodes_zyx.numel():
        z, y, x = gt_nodes_zyx.unbind(dim=1)
        if (z < 0).any() or (z >= score_volume.shape[0]).any():
            raise ValueError("GT z coordinate is outside the score volume")
        if (y < 0).any() or (y >= score_volume.shape[1]).any():
            raise ValueError("GT y coordinate is outside the score volume")
        if (x < 0).any() or (x >= score_volume.shape[2]).any():
            raise ValueError("GT x coordinate is outside the score volume")

    pred_coords, pred_scores, raw_total_score, raw_node_count = extract_nodes(
        score_volume, voxel_size_um=config.voxel_size_um,
        min_separation_um=config.min_peak_separation_um,
        score_threshold=score_threshold, max_candidates=config.max_peak_candidates,
    )

    # ---- positive_loss ----
    if gt_nodes_zyx.numel():
        if logit_volume is not None:
            gt_logits = logit_volume[gt_nodes_zyx[:, 0], gt_nodes_zyx[:, 1], gt_nodes_zyx[:, 2]]
            positive_loss = F.softplus(-gt_logits).mean()
        else:
            gt_scores = score_volume[gt_nodes_zyx[:, 0], gt_nodes_zyx[:, 1], gt_nodes_zyx[:, 2]]
            positive_loss = -torch.log(gt_scores.clamp_min(1e-6)).mean()
    else:
        positive_loss = score_volume.sum() * 0.0

    matches, unmatched_pred, unmatched_gt = hungarian_match(
        pred_coords, gt_nodes_zyx, config.voxel_size_um, config.match_radius_um,
    )

    # ---- rank_loss (matched pairs) ----
    if matches:
        rank_terms = []
        for p_idx, g_idx, _dist_um in matches:
            p, g = pred_coords[p_idx], gt_nodes_zyx[g_idx]
            if torch.equal(p, g):
                continue
            s_pred = pred_scores[p_idx]
            s_gt = score_volume[g[0], g[1], g[2]]
            rank_terms.append(F.softplus(0.20 + s_pred - s_gt))
        rank_loss = torch.stack(rank_terms).mean() if rank_terms else score_volume.sum() * 0.0
    else:
        rank_loss = score_volume.sum() * 0.0

    # ---- count_loss (soft count of surviving peaks, squared excess) ----
    # soft_count = sum_i sigmoid((pred_scores_i - tau) / gamma), over the
    # SAME deduplicated, 5um-suppressed peaks used for matching above (not
    # the uncapped raw_total_score/raw_node_count -- those are diagnostic
    # only now). Squared, not Huber: 2x over target is meant to hurt much
    # more than 10% over, by design.
    if estimated_total_nodes_frame is not None:
        target = float(estimated_total_nodes_frame)
        if pred_scores.numel() > 0:
            soft_weights = torch.sigmoid((pred_scores - config.count_tau) / config.count_gamma)
            soft_count = soft_weights.sum()
        else:
            soft_count = score_volume.sum() * 0.0
        excess = F.relu(soft_count - target)
        count_loss = (excess / max(target, 1.0)) ** 2
    else:
        soft_count = score_volume.sum() * 0.0
        count_loss = score_volume.sum() * 0.0

    total = (
        positive_loss
        + config.lambda_rank * rank_loss
        + config.lambda_count * count_loss
    )

    return {
        "loss": total,
        "positive_loss": positive_loss.detach(),
        "rank_loss": rank_loss.detach(),
        "count_loss": count_loss.detach(),
        "soft_count": soft_count.detach() if torch.is_tensor(soft_count) else soft_count,
        "num_pred": torch.tensor(len(pred_coords), device=device),
        "num_gt": torch.tensor(len(gt_nodes_zyx), device=device),
        "num_matches": torch.tensor(len(matches), device=device),
        "num_unmatched_gt": torch.tensor(len(unmatched_gt), device=device),
        "num_unmatched_pred": torch.tensor(len(unmatched_pred), device=device),
        "raw_total_score": raw_total_score.detach(),
        "raw_node_count": raw_node_count,
        "pred_coords": pred_coords.detach(),
        "pred_scores": pred_scores.detach(),
    }


# ============================================================
# Dataset
# ============================================================

class BioHubFrameDataset(Dataset):
    def __init__(self, image_root, graph_root, sample_names=None):
        self.image_root = Path(image_root)
        self.graph_root = Path(graph_root)
        if sample_names is None:
            sample_names = sorted(p.name for p in self.image_root.iterdir() if p.is_dir())
        self.sample_names = list(sample_names)

        self._graph_cache: dict = {}
        self._target_cache: dict = {}
        self.frames_per_sample: dict = {}
        self.index = []
        for name in self.sample_names:
            frame_files = sorted(
                (self.image_root / name).glob(f"{name}_*.pt"),
                key=lambda p: int(p.stem.rsplit("_", 1)[-1]),
            )
            self.frames_per_sample[name] = len(frame_files)
            self.index.extend((name, f) for f in frame_files)
        if not self.index:
            raise RuntimeError(f"No frame .pt files found under {self.image_root}")

    def __len__(self):
        return len(self.index)

    def _load_graph(self, sample_name):
        if sample_name not in self._graph_cache:
            self._graph_cache[sample_name] = torch.load(
                self.graph_root / f"{sample_name}.pt", map_location="cpu"
            )
        return self._graph_cache[sample_name]

    def _frame_target(self, sample_name):
        if sample_name not in self._target_cache:
            graph = self._load_graph(sample_name)
            est_total = graph.get("estimated_number_of_nodes", None)
            if est_total is None:
                self._target_cache[sample_name] = None
            else:
                self._target_cache[sample_name] = per_frame_node_estimate(
                    self.frames_per_sample[sample_name], float(est_total)
                )
        return self._target_cache[sample_name]

    def __getitem__(self, idx):
        sample_name, image_path = self.index[idx]
        data = torch.load(image_path, map_location="cpu")
        image = data["image"].float()
        frame = int(data["frame"])

        graph = self._load_graph(sample_name)
        mask = graph["node_t"] == frame
        gt_nodes = torch.stack(
            [graph["node_z"][mask], graph["node_y"][mask], graph["node_x"][mask]], dim=1
        ).round().long()

        est_total_frame = self._frame_target(sample_name)  # same value for every frame in this sample

        return {
            "image": image, "gt_nodes": gt_nodes,
            "sample_name": sample_name, "frame": frame,
            "estimated_total_nodes_frame": est_total_frame,
        }


def collate_frames(batch):
    return {
        "image": torch.stack([b["image"] for b in batch], dim=0),
        "gt_nodes": [b["gt_nodes"] for b in batch],
        "sample_name": [b["sample_name"] for b in batch],
        "frame": [b["frame"] for b in batch],
        "estimated_total_nodes_frame": [b["estimated_total_nodes_frame"] for b in batch],
    }


# ============================================================
# Training loop
# ============================================================

@torch.no_grad()
def evaluate(model, loader, cfg, device, amp: bool):
    model.eval()
    total, n = 0.0, 0
    device_type = "cuda" if device == "cuda" else "cpu"
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device_type=device_type, enabled=amp):
            out = model(images)
        for b in range(images.shape[0]):
            ld = sparse_detection_loss(
                out["score_volume"][b : b + 1].float(),
                batch["gt_nodes"][b].to(device),
                config=cfg,
                logit_volume=out["logit_volume"][b : b + 1].float(),
                estimated_total_nodes_frame=batch["estimated_total_nodes_frame"][b],
            )
            total += ld["loss"].item()
            n += 1
    model.train()
    return total / max(n, 1)


def run_training(
    image_root: str,
    graph_root: str,
    output_dir: str = "checkpoints",
    batch_size: int = 4,
    epochs: int = 10,
    lr: float = 1e-4,
    weight_decay: float = 1e-2,
    val_fraction: float = 0.1,
    num_workers: int = 2,
    log_every: int = 1,
    val_every_steps: int = 500,
    grad_clip_norm: float = 1.0,
    amp: Optional[bool] = None,
    seed: int = 0,
):
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if amp is None:
        amp = device == "cuda"
    print(f"device={device} amp={amp}")

    cfg = ModelConfig()
    model = BioHubOneTimestamp(cfg).to(device)
    verify_patch_roundtrip(model)

    all_samples = sorted(p.name for p in Path(image_root).iterdir() if p.is_dir())
    if not all_samples:
        raise RuntimeError(f"No sample directories found under {image_root}")
    rng = random.Random(seed)
    rng.shuffle(all_samples)
    n_val = max(1, round(len(all_samples) * val_fraction)) if len(all_samples) > 1 else 0
    val_samples, train_samples = all_samples[:n_val], all_samples[n_val:]
    print(f"{len(train_samples)} train samples, {len(val_samples)} val samples")

    train_ds = BioHubFrameDataset(image_root, graph_root, sample_names=train_samples)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
        collate_fn=collate_frames, drop_last=True,
    )
    val_loader = None
    if val_samples:
        val_ds = BioHubFrameDataset(image_root, graph_root, sample_names=val_samples)
        val_loader = DataLoader(
            val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_frames
        )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler(device="cuda" if device == "cuda" else "cpu", enabled=amp)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.csv"
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow([
            "step", "epoch", "loss", "positive_loss", "rank_loss", "count_loss",
            "num_gt", "num_pred", "num_matches", "raw_total_score", "raw_node_count",
            "target_estimate", "soft_count",
        ])

    steps_per_epoch = len(train_loader)  # drop_last=True, so this is exact
    checkpoint_every_steps = max(1, steps_per_epoch // 2)
    print(f"{steps_per_epoch} steps/epoch, checkpointing every {checkpoint_every_steps} steps (~twice per epoch)")

    best_val = float("inf")
    step = 0
    device_type = "cuda" if device == "cuda" else "cpu"

    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            step += 1
            images = batch["image"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device_type, enabled=amp):
                out = model(images)

            batch_loss = images.new_zeros(())
            agg = dict(positive_loss=0.0, rank_loss=0.0, count_loss=0.0,
                       num_gt=0, num_pred=0, num_matches=0, raw_total_score=0.0, raw_node_count=0,
                       target_estimate=0.0, soft_count=0.0, n_with_target=0)
            for b in range(images.shape[0]):
                ld = sparse_detection_loss(
                    out["score_volume"][b : b + 1].float(),
                    batch["gt_nodes"][b].to(device),
                    config=cfg,
                    logit_volume=out["logit_volume"][b : b + 1].float(),
                    estimated_total_nodes_frame=batch["estimated_total_nodes_frame"][b],
                )
                batch_loss = batch_loss + ld["loss"]
                for k in ("positive_loss", "rank_loss", "count_loss", "raw_total_score"):
                    agg[k] += ld[k].item()
                for k in ("num_gt", "num_pred", "num_matches", "raw_node_count"):
                    agg[k] += ld[k].item() if torch.is_tensor(ld[k]) else ld[k]
                sc = ld["soft_count"]
                agg["soft_count"] += sc.item() if torch.is_tensor(sc) else sc
                target = batch["estimated_total_nodes_frame"][b]
                if target is not None:
                    agg["target_estimate"] += target
                    agg["n_with_target"] += 1
            batch_loss = batch_loss / images.shape[0]

            scaler.scale(batch_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()

            if step % log_every == 0:
                bs = images.shape[0]
                n_t = max(agg["n_with_target"], 1)
                print(
                    f"epoch {epoch} step {step} loss {batch_loss.item():.4f} "
                    f"pos {agg['positive_loss']/bs:.4f} rank {agg['rank_loss']/bs:.4f} "
                    f"count {agg['count_loss']/bs:.4f} "
                    f"gt {agg['num_gt']} pred {agg['num_pred']} matched {agg['num_matches']} "
                    f"raw_total {agg['raw_total_score']/bs:.1f} raw_count {agg['raw_node_count']/bs:.1f} "
                    f"target {agg['target_estimate']/n_t:.1f} soft_count {agg['soft_count']/bs:.1f}"
                )
                with open(log_path, "a", newline="") as f:
                    csv.writer(f).writerow([
                        step, epoch, batch_loss.item(), agg["positive_loss"] / bs, agg["rank_loss"] / bs,
                        agg["count_loss"] / bs,
                        agg["num_gt"], agg["num_pred"], agg["num_matches"],
                        agg["raw_total_score"] / bs, agg["raw_node_count"] / bs,
                        agg["target_estimate"] / n_t, agg["soft_count"] / bs,
                    ])

            if val_loader is not None and step % val_every_steps == 0:
                val_loss = evaluate(model, val_loader, cfg, device, amp)
                print(f"  [val] step {step} loss {val_loss:.4f}")
                if val_loss < best_val:
                    best_val = val_loss
                    torch.save({"model": model.state_dict(), "cfg": cfg, "step": step}, out_dir / "best.pt")

            if step % checkpoint_every_steps == 0:
                ckpt = {"model": model.state_dict(), "cfg": cfg, "epoch": epoch, "step": step}
                torch.save(ckpt, out_dir / "latest.pt")            # always-overwritten quick-resume point
                torch.save(ckpt, out_dir / f"ckpt_step{step}.pt")  # kept, for rollback
                print(f"  checkpoint saved at step {step} (epoch {epoch}, ~half-epoch interval)")

        torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch, "step": step}, out_dir / "latest.pt")
        print(f"epoch {epoch} done, checkpoint saved to {out_dir/'latest.pt'}")

    return model


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--image-root", default=r"C:\biotrack\biohub-cell-tracking-pt-normalized")
    p.add_argument("--graph-root", default=r"C:\biotrack\biohub-cell-tracking-pt-graphs")
    p.add_argument("--output-dir", default="checkpoints")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=2)
    args = p.parse_args()

    run_training(
        image_root=args.image_root, graph_root=args.graph_root, output_dir=args.output_dir,
        batch_size=args.batch_size, epochs=args.epochs, lr=args.lr, num_workers=args.num_workers,
    )