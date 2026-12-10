"""
Biohub cell detection -- single-timestamp model, trained frame by frame.

v4 changes (loss redesign, round 2):

  - Removed the per-peak false-positive term. An unmatched predicted peak
    is not evidence of a false positive -- annotations are sparse, so it
    may just as easily be a correct detection of a real, unlabeled cell.
    There is no reliable way to tell those two cases apart at the level of
    a single peak, so nothing here singles out an individual unmatched
    prediction for punishment anymore. `positive_loss` (pull annotated
    voxels up) and `miss_loss` (every GT should have a sufficiently confident
    wrong peak) are both still per-peak, but neither depends on match
    status the way the old fp_loss did -- miss_loss touches every GT, and
    positive_loss only ever touches annotated GT voxels.

  - Over-prediction is now punished ONLY in aggregate, via `count_loss`:
    the model is penalized when the *total number* of predicted peaks
    exceeds the estimated count for that frame, without claiming to know
    which specific peaks are the excess ones.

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

v6: the estimated per-frame node count is now ALSO fed into the model
itself (previously it only appeared in count_loss), via FiLM conditioning
at the bottleneck -- a per-channel scale+shift computed from
log1p(estimated_count), applied to the bottleneck feature map before
decoding. The FiLM layer's final Linear is zero-initialized, so at the
moment weights are loaded the model is an exact identity match to a
checkpoint that never had this module -- this is what makes the warm start
below safe rather than a shock to the pretrained weights.

Everything else below implements the 3D U-Net detector, peak extraction,
sparse losses, dataset, and training loop.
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
from torch.utils.data import DataLoader, Dataset, Subset


# ============================================================
# Configuration
# ============================================================

@dataclass
class ModelConfig:
    base_channels: int = 8

    min_peak_separation_um: float = 5.0
    score_threshold: float = 0.75
    match_radius_um: float = 7.0

    voxel_size_um: tuple[float, float, float] = (1.625, 0.40625, 0.40625)

    # Loss weights.
    lambda_miss: float = 1.0       # summed per-GT confidence coverage loss
    lambda_distance: float = 0.10    # distance component inside miss_loss
    lambda_count: float = 1.5        # global predicted-count vs per-frame node estimate
    lambda_dominance: float = 0.5   # each GT's own voxel must out-score nearby competitors

    # Count-loss soft-count threshold matches the detection threshold.
    count_tau: float = 0.75
    count_gamma: float = 0.1

    # Required logit margin by which a GT's own voxel must beat every other
    # voxel in its peak-extraction window. 0.0 = must merely win outright.
    dominance_margin: float = 0.0



# ============================================================
# Model -- 3D U-Net
# ============================================================


class ConvBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, num_groups: int = 8):
        super().__init__()
        groups = min(num_groups, out_channels)
        while out_channels % groups != 0:
            groups -= 1
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DownBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride):
        super().__init__()
        self.down = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        groups = min(8, out_channels)
        while out_channels % groups != 0:
            groups -= 1
        self.norm = nn.GroupNorm(groups, out_channels)
        self.act = nn.ReLU(inplace=True)
        self.conv = ConvBlock3D(out_channels, out_channels)

    def forward(self, x):
        x = self.act(self.norm(self.down(x)))
        return self.conv(x)


class UpBlock3D(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int, stride=(2, 2, 2)):
        super().__init__()
        kernel_size = stride
        self.up = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size=kernel_size, stride=stride, bias=False
        )
        self.conv = ConvBlock3D(out_channels + skip_channels, out_channels)

    def forward(self, x, skip):
        x = self.up(x)

        # Shapes should match exactly with the chosen downsampling schedule.
        if x.shape[-3:] != skip.shape[-3:]:
            raise RuntimeError(
                f"U-Net skip shape mismatch: decoder={tuple(x.shape[-3:])}, "
                f"skip={tuple(skip.shape[-3:])}"
            )
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class BioHubUNet3D(nn.Module):
    """Depth-4 3D U-Net.

    Input:  [B, 1, 64, 256, 256] (+ optional per-item estimated node count)
    Output: [B, 1, 64, 256, 256] logits

    Base channels: 8
    Two 3x3x3 convolutions per U-Net level
    GroupNorm + ReLU
    First downsampling is anisotropic (1,2,2); later downsamples are (2,2,2).

    `estimate_film`: FiLM conditioning on the estimated per-frame node
    count, applied at the bottleneck (the smallest, most global feature
    map -- the natural place for a single global scalar like "how many
    cells to expect" to act, rather than diluting it across every
    resolution). Estimated count is log1p-transformed before the
    embedding MLP since raw values can range from single digits to the
    thousands. The final Linear is zero-initialized so this module starts
    as an exact identity transform: b*(1+0)+0 == b. That's what makes a
    warm start from a checkpoint that never had this module safe -- the
    model's output is unchanged at the moment the old weights are loaded,
    and the FiLM pathway only gradually learns to matter as training
    continues.
    """

    def __init__(self, base_channels: int = 8):
        super().__init__()

        c1 = base_channels
        c2 = c1 * 2
        c3 = c2 * 2
        c4 = c3 * 2
        cb = c4 * 2

        # Encoder. The first level keeps z resolution during downsampling.
        self.enc1 = ConvBlock3D(1, c1)
        self.enc2 = DownBlock3D(c1, c2, stride=(1, 2, 2))
        self.enc3 = DownBlock3D(c2, c3, stride=(2, 2, 2))
        self.enc4 = DownBlock3D(c3, c4, stride=(2, 2, 2))

        self.bottleneck = DownBlock3D(c4, cb, stride=(2, 2, 2))

        self.estimate_film = nn.Sequential(
            nn.Linear(1, cb), nn.ReLU(inplace=True), nn.Linear(cb, 2 * cb),
        )
        nn.init.zeros_(self.estimate_film[-1].weight)
        nn.init.zeros_(self.estimate_film[-1].bias)
        self._bottleneck_channels = cb

        self.dec4 = UpBlock3D(cb, c4, c4)
        self.dec3 = UpBlock3D(c4, c3, c3)
        self.dec2 = UpBlock3D(c3, c2, c2)
        self.dec1 = UpBlock3D(c2, c1, c1, stride=(1, 2, 2))

        self.head = nn.Conv3d(c1, 1, kernel_size=1)

    def forward(self, volume, estimated_count=None):
        if volume.ndim != 4:
            raise ValueError(f"Expected [B,Z,Y,X], got shape {tuple(volume.shape)}")

        B = volume.shape[0]
        x = volume.unsqueeze(1)

        s1 = self.enc1(x)                    # 64 x 256 x 256
        s2 = self.enc2(s1)                   # 64 x 128 x 128
        s3 = self.enc3(s2)                   # 32 x 64 x 64
        s4 = self.enc4(s3)                   # 16 x 32 x 32

        b = self.bottleneck(s4)               # 8 x 16 x 16

        if estimated_count is not None:
            est = estimated_count.to(dtype=b.dtype, device=b.device).clamp_min(0).log1p().view(B, 1)
            film = self.estimate_film(est)                            # (B, 2*cb)
            scale, shift = film.chunk(2, dim=1)                       # each (B, cb)
            scale = scale.view(B, self._bottleneck_channels, 1, 1, 1)
            shift = shift.view(B, self._bottleneck_channels, 1, 1, 1)
            b = b * (1.0 + scale) + shift

        x = self.dec4(b, s4)                 # 16 x 32 x 32
        x = self.dec3(x, s3)                 # 32 x 64 x 64
        x = self.dec2(x, s2)                 # 64 x 128 x 128
        x = self.dec1(x, s1)                 # 64 x 256 x 256

        logits = self.head(x).squeeze(1)     # [B,64,256,256]
        scores = torch.sigmoid(logits)

        return {
            "score_volume": scores,
            "logit_volume": logits,
        }


def verify_unet_shape(model: BioHubUNet3D, device: str):
    with torch.no_grad():
        x = torch.zeros(1, 64, 256, 256, device=device)
        out = model(x)
    expected = (1, 64, 256, 256)
    if tuple(out["logit_volume"].shape) != expected:
        raise RuntimeError(
            f"U-Net output shape mismatch: got {tuple(out['logit_volume'].shape)}, expected {expected}"
        )
    print("U-Net shape check: OK")


# ============================================================
# Peak extraction + matching
# ============================================================

def _anisotropic_kernel_radius(min_separation_um: float, voxel_size_um) -> Tuple[int, int, int]:
    return tuple(max(1, round(min_separation_um / (2 * v))) for v in voxel_size_um)


def extract_nodes(
    score_volume: torch.Tensor,
    voxel_size_um,
    min_separation_um: float = 5.0,
    score_threshold: float = 0.75,
    max_nodes: Optional[int] = None,
):
    """Returns (coords_zyx, scores, raw_total_score, raw_node_count).

    coords/scores are the local-maxima detections after thresholding and
    physical NMS. There is no candidate cap.

    raw_total_score and raw_node_count are computed before NMS as diagnostics.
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
    local_max = (score_volume == pooled)
    local_max = local_max & (score_volume >= score_threshold)

    coords = torch.nonzero(local_max, as_tuple=False)
    if coords.numel() == 0:
        empty = score_volume.new_empty((0,))
        return score_volume.new_empty((0, 3), dtype=torch.long), empty, score_volume.sum() * 0.0, 0

    scores = score_volume[local_max]
    raw_total_score = scores.sum()        # uncapped soft sum -- diagnostic only
    raw_node_count = int(scores.numel())  # uncapped true count -- diagnostic only

    order = torch.argsort(scores, descending=True)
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


def physical_distance_matrix(pred_zyx: torch.Tensor, gt_zyx: torch.Tensor, voxel_size_um):
    scale = torch.tensor(voxel_size_um, device=pred_zyx.device, dtype=torch.float32)
    pred_phys = pred_zyx.float() * scale
    gt_phys = gt_zyx.float() * scale
    return torch.cdist(pred_phys, gt_phys, p=2)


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
    logit_volume: Optional[torch.Tensor] = None,
    estimated_total_nodes_frame: Optional[float] = None,
):
    """positive: GT voxels up; miss: summed best-nearby confidence + distance;
    dominance: GT voxel beats nearby competitors; count: aggregate over-count."""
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
        score_threshold=config.score_threshold,
    )

    # Positive loss.
    if gt_nodes_zyx.numel():
        if logit_volume is not None:
            gt_logits = logit_volume[gt_nodes_zyx[:, 0], gt_nodes_zyx[:, 1], gt_nodes_zyx[:, 2]]
            positive_loss = F.softplus(-gt_logits).mean()
        else:
            gt_scores = score_volume[gt_nodes_zyx[:, 0], gt_nodes_zyx[:, 1], gt_nodes_zyx[:, 2]]
            positive_loss = -torch.log(gt_scores.clamp_min(1e-6)).mean()
    else:
        positive_loss = score_volume.sum() * 0.0

    # Miss loss: for every GT, take the highest-scoring voxel within the match radius.
    # Confidence and distance are separate; both are summed over GTs.
    if gt_nodes_zyx.numel():
        vz, vy, vx = config.voxel_size_um
        rz = int(math.ceil(config.match_radius_um / vz))
        ry = int(math.ceil(config.match_radius_um / vy))
        rx = int(math.ceil(config.match_radius_um / vx))
        dz = torch.arange(-rz, rz + 1, device=device)
        dy = torch.arange(-ry, ry + 1, device=device)
        dx = torch.arange(-rx, rx + 1, device=device)
        zz, yy, xx = torch.meshgrid(dz, dy, dx, indexing="ij")
        physical_sq = (zz.float() * vz) ** 2 + (yy.float() * vy) ** 2 + (xx.float() * vx) ** 2
        inside = physical_sq <= config.match_radius_um ** 2
        offsets = torch.stack([zz[inside], yy[inside], xx[inside]], dim=1)
        offset_dist_um = physical_sq[inside].sqrt()
        source = logit_volume if logit_volume is not None else torch.logit(score_volume.clamp(1e-6, 1 - 1e-6))
        source_scores = torch.sigmoid(source)
        Z, Y, X = source_scores.shape
        confidence_losses, distance_losses, best_scores, best_distances = [], [], [], []
        for g in gt_nodes_zyx:
            coords = g.unsqueeze(0) + offsets
            valid = ((coords[:, 0] >= 0) & (coords[:, 0] < Z) &
                     (coords[:, 1] >= 0) & (coords[:, 1] < Y) &
                     (coords[:, 2] >= 0) & (coords[:, 2] < X))
            coords = coords[valid]
            dists = offset_dist_um[valid]
            vals = source_scores[coords[:, 0], coords[:, 1], coords[:, 2]]
            best_idx = torch.argmax(vals)
            best_score = vals[best_idx]
            best_distance = dists[best_idx]
            confidence_losses.append(-torch.log(best_score.clamp_min(1e-6)))
            distance_losses.append(best_distance / config.match_radius_um)
            best_scores.append(best_score)
            best_distances.append(best_distance)
        confidence_loss = torch.stack(confidence_losses).sum()
        distance_loss = torch.stack(distance_losses).sum()
        best_scores = torch.stack(best_scores)
        best_distances = torch.stack(best_distances)
    else:
        confidence_loss = score_volume.sum() * 0.0
        distance_loss = score_volume.sum() * 0.0
        best_scores = score_volume.new_empty((0,))
        best_distances = score_volume.new_empty((0,))

    miss_loss = confidence_loss + config.lambda_distance * distance_loss

    # Dominance loss: GT's own voxel should win the same local competition used for NMS.
    if gt_nodes_zyx.numel():
        drz, dry, drx = _anisotropic_kernel_radius(config.min_peak_separation_um, config.voxel_size_um)
        ddz = torch.arange(-drz, drz + 1, device=device)
        ddy = torch.arange(-dry, dry + 1, device=device)
        ddx = torch.arange(-drx, drx + 1, device=device)
        gzz, gyy, gxx = torch.meshgrid(ddz, ddy, ddx, indexing="ij")
        dom_offsets = torch.stack([gzz.reshape(-1), gyy.reshape(-1), gxx.reshape(-1)], dim=1)
        dom_offsets = dom_offsets[(dom_offsets != 0).any(dim=1)]
        source = logit_volume if logit_volume is not None else torch.logit(score_volume.clamp(1e-6, 1 - 1e-6))
        Z, Y, X = source.shape
        other_max_logits = []
        for g in gt_nodes_zyx:
            coords = g.unsqueeze(0) + dom_offsets
            valid = ((coords[:, 0] >= 0) & (coords[:, 0] < Z) &
                     (coords[:, 1] >= 0) & (coords[:, 1] < Y) &
                     (coords[:, 2] >= 0) & (coords[:, 2] < X))
            coords = coords[valid]
            if coords.numel() == 0:
                other_max_logits.append(source.new_tensor(float("-inf")))
                continue
            vals = source[coords[:, 0], coords[:, 1], coords[:, 2]]
            other_max_logits.append(vals.max())
        other_max_logits = torch.stack(other_max_logits)
        own_logits = source[gt_nodes_zyx[:, 0], gt_nodes_zyx[:, 1], gt_nodes_zyx[:, 2]]
        dominance_loss = F.relu(other_max_logits - own_logits + config.dominance_margin).mean()
    else:
        dominance_loss = score_volume.sum() * 0.0

    # Count loss: over-prediction only.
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
        + config.lambda_miss * miss_loss
        + config.lambda_count * count_loss
        + config.lambda_dominance * dominance_loss
    )

    if gt_nodes_zyx.numel() and pred_coords.numel():
        d = physical_distance_matrix(pred_coords, gt_nodes_zyx, config.voxel_size_um)
        matched_count = int(((d <= config.match_radius_um) & (pred_scores[:, None] >= config.score_threshold)).any(dim=0).sum().item())
    else:
        matched_count = 0

    return {
        "loss": total,
        "positive_loss": positive_loss.detach(),
        "miss_loss": miss_loss.detach(),
        "confidence_loss": confidence_loss.detach(),
        "distance_loss": distance_loss.detach(),
        "dominance_loss": dominance_loss.detach(),
        "count_loss": count_loss.detach(),
        "soft_count": soft_count.detach() if torch.is_tensor(soft_count) else soft_count,
        "num_pred": torch.tensor(len(pred_coords), device=device),
        "num_gt": torch.tensor(len(gt_nodes_zyx), device=device),
        "num_matches": torch.tensor(matched_count, device=device),
        "raw_total_score": raw_total_score.detach(),
        "raw_node_count": raw_node_count,
        "pred_coords": pred_coords.detach(),
        "pred_scores": pred_scores.detach(),
        "best_gt_scores": best_scores.detach(),
        "best_gt_distances_um": best_distances.detach(),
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


def _estimated_batch_tensor(est_list, device):
    """Builds the per-item tensor fed into the model's estimated_count
    input. None entries (no estimate available for that sample) fall back
    to 0.0 -- log1p(0)=0, a neutral input, rather than crashing the model
    forward pass. In every sample seen so far this hasn't come up, but it's
    a real possibility per BioHubFrameDataset._frame_target."""
    return torch.tensor([(e if e is not None else 0.0) for e in est_list], dtype=torch.float32, device=device)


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
        estimated_batch = _estimated_batch_tensor(batch["estimated_total_nodes_frame"], device)
        with torch.autocast(device_type=device_type, enabled=amp):
            out = model(images, estimated_batch)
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


def _frame_number_from_path(path: Path) -> int:
    return int(path.stem.rsplit("_", 1)[-1])


def _read_frame_log(path: Path):
    """Parses the processed-frames log into (done_by_epoch, completed_epochs).

    Each line is either:
      "<epoch>\t<sample_name>\t<frame>"   -- one frame that was trained on
      "<epoch>\tEPOCH_COMPLETE"           -- written once that epoch finished
    """
    done_by_epoch: dict = {}
    completed_epochs: set = set()
    if not path.exists():
        return done_by_epoch, completed_epochs
    with open(path, "r", newline="") as f:
        for line in f:
            parts = line.strip().split("\t")
            if not parts or parts == [""]:
                continue
            epoch = int(parts[0])
            if len(parts) == 2 and parts[1] == "EPOCH_COMPLETE":
                completed_epochs.add(epoch)
            elif len(parts) == 3:
                done_by_epoch.setdefault(epoch, set()).add((parts[1], int(parts[2])))
    return done_by_epoch, completed_epochs


def _flush_pending_frames(path: Path, epoch: int, pending: list) -> None:
    """Appends buffered (sample_name, frame) pairs to the log and clears the
    buffer. This must only be called right after a checkpoint save: that's
    what guarantees the log never claims a frame is done unless the just-
    saved checkpoint's weights actually reflect having trained on it. If the
    process dies before a flush, those frames are simply absent from the
    log and get retrained after resume -- redundant, but never lossy.
    """
    if not pending:
        return
    with open(path, "a", newline="") as pf:
        for sample_name, frame in pending:
            pf.write(f"{epoch}\t{sample_name}\t{frame}\n")
    pending.clear()


def run_training(
    image_root: str,
    graph_root: str,
    output_dir: str = "checkpoints_warm",
    batch_size: int = 4,
    epochs: int = 10,
    lr: float = 1e-4,
    weight_decay: float = 1e-2,
    val_fraction: float = 0.1,
    num_workers: int = 2,
    log_every: int = 1,
    val_every_steps: int = 4010,
    save_every_steps: int = 200,
    grad_clip_norm: float = 1.0,
    amp: Optional[bool] = None,
    seed: int = 0,
    warm_start_checkpoint: Optional[str] = None,
):
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if amp is None:
        amp = device == "cuda"
    print(f"device={device} amp={amp}")

    cfg = ModelConfig()
    model = BioHubUNet3D(base_channels=cfg.base_channels).to(device)
    verify_unet_shape(model, device)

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
            "step", "epoch", "loss", "positive_loss", "miss_loss", "confidence_loss", "distance_loss", "dominance_loss", "count_loss",
            "num_gt", "num_pred", "num_matches", "estimated_total_nodes_frame", "raw_total_score", "raw_node_count",
        ])

    steps_per_epoch = len(train_loader)  # drop_last=True, so this is exact
    checkpoint_every_steps = save_every_steps
    print(f"{steps_per_epoch} steps/epoch, checkpointing every {checkpoint_every_steps} steps")

    # Resume support. The processed-frames log is only ever appended to
    # right after a checkpoint save (see _flush_pending_frames calls below),
    # so it can never claim a frame is "done" that isn't already baked into
    # that checkpoint's weights -- that's what keeps the two consistent. If
    # the process dies between a checkpoint save and the flush that follows
    # it, the log just under-reports progress, which only costs a few
    # redone frames rather than silently skipping untrained ones.
    checkpoint_path = out_dir / "ckpt_step3000.pt"
    processed_frames_path = out_dir / "processed_frames.txt"
    start_epoch = 0
    step = 0
    done_this_epoch: set = set()
    if warm_start_checkpoint is not None:
        # Loading weights into a DIFFERENT architecture than whatever
        # produced this checkpoint (it predates estimate_film), so this is
        # a fresh run that borrows compatible weights -- not a continuation
        # of the old run. Optimizer/epoch/step/seen-frames are deliberately
        # NOT restored: Adam's moment estimates belong to the old parameter
        # tensors, not these new ones, and the old run's bookkeeping
        # describes progress under an architecture that no longer exists.
        ckpt = torch.load(warm_start_checkpoint, map_location=device, weights_only=False)
        ckpt_state = ckpt["model"] if "model" in ckpt else ckpt
        model_state = model.state_dict()
        compatible = {k: v for k, v in ckpt_state.items() if k in model_state and model_state[k].shape == v.shape}
        missing = [k for k in model_state if k not in compatible]
        model_state.update(compatible)
        model.load_state_dict(model_state)
        print(
            f"warm start from {warm_start_checkpoint}: loaded {len(compatible)}/{len(model_state)} "
            f"parameter tensors; kept at fresh init (new/mismatched): {missing}"
        )
    elif checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        step = ckpt.get("step", 0)
        ckpt_epoch = ckpt.get("epoch", 0)
        done_by_epoch, completed_epochs = _read_frame_log(processed_frames_path)
        if ckpt_epoch in completed_epochs:
            start_epoch = ckpt_epoch + 1
            print(
                f"resumed from {checkpoint_path}: epoch {ckpt_epoch} was fully "
                f"completed, starting epoch {start_epoch} at step {step}"
            )
        else:
            start_epoch = ckpt_epoch
            done_this_epoch = done_by_epoch.get(ckpt_epoch, set())
            print(
                f"resumed from {checkpoint_path}: epoch {ckpt_epoch} step {step}, "
                f"{len(done_this_epoch)} frame(s) already trained on this epoch"
            )
    elif processed_frames_path.exists():
        # No checkpoint to reconcile it against -- a stray log left over
        # from an earlier, now-gone run. Drop it rather than risk skipping
        # frames the fresh model hasn't actually trained on.
        processed_frames_path.unlink()

    resume_loader = None
    if done_this_epoch:
        remaining_indices = [
            i for i, (sample_name, fpath) in enumerate(train_ds.index)
            if (sample_name, _frame_number_from_path(fpath)) not in done_this_epoch
        ]
        print(f"{len(remaining_indices)} frame(s) remaining in epoch {start_epoch}")
        resume_loader = DataLoader(
            Subset(train_ds, remaining_indices), batch_size=batch_size, shuffle=True,
            num_workers=num_workers, collate_fn=collate_frames, drop_last=True,
        )

    best_val = float("inf")
    pending_frames: list = []
    device_type = "cuda" if device == "cuda" else "cpu"

    for epoch in range(start_epoch, epochs):
        model.train()
        epoch_loader = resume_loader if (epoch == start_epoch and resume_loader is not None) else train_loader
        for batch in epoch_loader:
            step += 1
            images = batch["image"].to(device, non_blocking=True)
            estimated_batch = _estimated_batch_tensor(batch["estimated_total_nodes_frame"], device)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device_type, enabled=amp):
                out = model(images, estimated_batch)

            batch_loss = images.new_zeros(())
            agg = dict(positive_loss=0.0, miss_loss=0.0, confidence_loss=0.0, distance_loss=0.0, count_loss=0.0, dominance_loss=0.0,
                       num_gt=0, num_pred=0, num_matches=0, raw_total_score=0.0, raw_node_count=0, estimated=0.0)
            for b in range(images.shape[0]):
                ld = sparse_detection_loss(
                    out["score_volume"][b : b + 1].float(),
                    batch["gt_nodes"][b].to(device),
                    config=cfg,
                    logit_volume=out["logit_volume"][b : b + 1].float(),
                    estimated_total_nodes_frame=batch["estimated_total_nodes_frame"][b],
                )
                batch_loss = batch_loss + ld["loss"]
                for k in ("positive_loss", "miss_loss", "confidence_loss", "distance_loss", "count_loss", "dominance_loss", "raw_total_score"):
                    agg[k] += ld[k].item()
                for k in ("num_gt", "num_pred", "num_matches", "raw_node_count"):
                    agg[k] += ld[k].item() if torch.is_tensor(ld[k]) else ld[k]
                est = batch["estimated_total_nodes_frame"][b]
                if est is not None:
                    agg["estimated"] += float(est)
            batch_loss = batch_loss / images.shape[0]

            scaler.scale(batch_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()

            pending_frames.extend(zip(batch["sample_name"], batch["frame"]))

            if step % log_every == 0:
                bs = images.shape[0]
                print(
                    f"epoch {epoch} step {step} loss {batch_loss.item():.4f} "
                    f"pos {agg['positive_loss']/bs:.4f} miss {agg['miss_loss']/bs:.4f} "
                    f"conf {agg['confidence_loss']/bs:.4f} dist {agg['distance_loss']/bs:.4f} "
                    f"count {agg['count_loss']/bs:.4f} dom {agg['dominance_loss']/bs:.4f} "
                    f"gt {agg['num_gt']} pred {agg['num_pred']} matched {agg['num_matches']} "
                    f"estimated {agg['estimated']:.1f} "
                    f"raw_total {agg['raw_total_score']/bs:.1f} raw_count {agg['raw_node_count']/bs:.1f}"
                )
                with open(log_path, "a", newline="") as f:
                    csv.writer(f).writerow([
                        step, epoch, batch_loss.item(), agg["positive_loss"] / bs, agg["miss_loss"] / bs,
                        agg["confidence_loss"] / bs, agg["distance_loss"] / bs,
                        agg["count_loss"] / bs, agg["dominance_loss"] / bs,
                        agg["num_gt"], agg["num_pred"], agg["num_matches"], agg["estimated"],
                        agg["raw_total_score"] / bs, agg["raw_node_count"] / bs,
                    ])

            if val_loader is not None and step % val_every_steps == 0:
                val_loss = evaluate(model, val_loader, cfg, device, amp)
                print(f"  [val] step {step} loss {val_loss:.4f}")
                if val_loss < best_val:
                    best_val = val_loss
                    torch.save({"model": model.state_dict(), "cfg": cfg, "step": step}, out_dir / "best.pt")

            if step % checkpoint_every_steps == 0:
                ckpt = {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(),
                    "cfg": cfg, "epoch": epoch, "step": step,
                }
                torch.save(ckpt, out_dir / "latest.pt")            # always-overwritten quick-resume point
                torch.save(ckpt, out_dir / f"ckpt_step{step}.pt")  # kept, for rollback
                _flush_pending_frames(processed_frames_path, epoch, pending_frames)
                print(f"  checkpoint saved at step {step} (epoch {epoch}, every {checkpoint_every_steps} steps)")

        ckpt = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "cfg": cfg, "epoch": epoch, "step": step,
        }
        torch.save(ckpt, out_dir / "latest.pt")
        _flush_pending_frames(processed_frames_path, epoch, pending_frames)
        with open(processed_frames_path, "a", newline="") as pf:
            pf.write(f"{epoch}\tEPOCH_COMPLETE\n")
        print(f"epoch {epoch} done, checkpoint saved to {out_dir/'latest.pt'}")

    return model


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--image-root", default=r"C:\biotrack\biohub-cell-tracking-pt-normalized")
    p.add_argument("--graph-root", default=r"C:\biotrack\biohub-cell-tracking-pt-graphs")
    p.add_argument("--output-dir", default="checkpoints_warm")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--save-every-steps", type=int, default=200)
    p.add_argument("--warm-start-checkpoint", type=str, default=None)
    args = p.parse_args()

    run_training(
        image_root=args.image_root, graph_root=args.graph_root, output_dir=args.output_dir,
        batch_size=args.batch_size, epochs=args.epochs, lr=args.lr, num_workers=args.num_workers,
        save_every_steps=args.save_every_steps, warm_start_checkpoint=args.warm_start_checkpoint,
    )