import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import napari
import torch
import torch.nn as nn
import torch.nn.functional as F
import zarr


# ============================================================
# Configuration
# ============================================================

ZARR_IMAGE_PATH = (
    r"C:\Users\naren\Desktop\6bba_fc5f39dc.zarr"
)

GEFF_PATH = (
    r"C:\Users\naren\Desktop\6bba_fc5f39dc.geff"
)

PT_FRAME_DIR = (
    r"C:\biotrack\biohub-cell-tracking-pt-normalized"
    r"\6bba_fc5f39dc"
)

GRAPH_ROOT = (
    r"C:\biotrack\biohub-cell-tracking-pt-graphs"
)

CHECKPOINT_PATH = (
    r"checkpoints_warm\ckpt_step400.pt"
)

CACHE_ROOT = (
    r"prediction_cache_warm"
)

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# Model configuration
# ============================================================

@dataclass
class ModelConfig:
    base_channels: int = 8

    min_peak_separation_um: float = 10.0
    score_threshold: float = 0.75
    match_radius_um: float = 7.0

    voxel_size_um: tuple[float, float, float] = (
        1.625,
        0.40625,
        0.40625,
    )

    lambda_miss: float = 1.0
    lambda_distance: float = 0.10
    lambda_count: float = 1.5
    lambda_dominance: float = 0.5

    count_tau: float = 0.75
    count_gamma: float = 0.1
    dominance_margin: float = 0.0


# ============================================================
# Model
# ============================================================

class ConvBlock3D(nn.Module):

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_groups: int = 8,
    ):
        super().__init__()

        groups = min(
            num_groups,
            out_channels,
        )

        while out_channels % groups != 0:
            groups -= 1

        self.block = nn.Sequential(
            nn.Conv3d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),

            nn.GroupNorm(
                groups,
                out_channels,
            ),

            nn.ReLU(
                inplace=True,
            ),

            nn.Conv3d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),

            nn.GroupNorm(
                groups,
                out_channels,
            ),

            nn.ReLU(
                inplace=True,
            ),
        )

    def forward(self, x):
        return self.block(x)


class DownBlock3D(nn.Module):

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride,
    ):
        super().__init__()

        self.down = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )

        groups = min(
            8,
            out_channels,
        )

        while out_channels % groups != 0:
            groups -= 1

        self.norm = nn.GroupNorm(
            groups,
            out_channels,
        )

        self.act = nn.ReLU(
            inplace=True,
        )

        self.conv = ConvBlock3D(
            out_channels,
            out_channels,
        )

    def forward(self, x):

        x = self.down(x)
        x = self.norm(x)
        x = self.act(x)
        x = self.conv(x)

        return x


class UpBlock3D(nn.Module):

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        stride=(2, 2, 2),
    ):
        super().__init__()

        self.up = nn.ConvTranspose3d(
            in_channels,
            out_channels,
            kernel_size=stride,
            stride=stride,
            bias=False,
        )

        self.conv = ConvBlock3D(
            out_channels + skip_channels,
            out_channels,
        )

    def forward(
        self,
        x,
        skip,
    ):

        x = self.up(x)

        if x.shape[-3:] != skip.shape[-3:]:
            raise RuntimeError(
                "U-Net skip shape mismatch: "
                f"decoder={tuple(x.shape[-3:])}, "
                f"skip={tuple(skip.shape[-3:])}"
            )

        x = torch.cat(
            [x, skip],
            dim=1,
        )

        return self.conv(x)


class BioHubUNet3D(nn.Module):
    """Depth-4 3D U-Net with per-frame node-count FiLM conditioning."""

    def __init__(self, base_channels: int = 8):
        super().__init__()

        c1 = base_channels
        c2 = c1 * 2
        c3 = c2 * 2
        c4 = c3 * 2
        cb = c4 * 2

        self.enc1 = ConvBlock3D(1, c1)
        self.enc2 = DownBlock3D(c1, c2, stride=(1, 2, 2))
        self.enc3 = DownBlock3D(c2, c3, stride=(2, 2, 2))
        self.enc4 = DownBlock3D(c3, c4, stride=(2, 2, 2))

        self.bottleneck = DownBlock3D(c4, cb, stride=(2, 2, 2))

        # New architecture: estimated per-frame node count conditions
        # the bottleneck through FiLM.
        self.estimate_film = nn.Sequential(
            nn.Linear(1, cb),
            nn.ReLU(inplace=True),
            nn.Linear(cb, 2 * cb),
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
            raise ValueError(
                f"Expected [B,Z,Y,X], got {tuple(volume.shape)}"
            )

        B = volume.shape[0]
        x = volume.unsqueeze(1)

        s1 = self.enc1(x)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)

        b = self.bottleneck(s4)

        if estimated_count is not None:
            est = (
                estimated_count
                .to(dtype=b.dtype, device=b.device)
                .clamp_min(0)
                .log1p()
                .view(B, 1)
            )
            film = self.estimate_film(est)
            scale, shift = film.chunk(2, dim=1)
            scale = scale.view(B, self._bottleneck_channels, 1, 1, 1)
            shift = shift.view(B, self._bottleneck_channels, 1, 1, 1)
            b = b * (1.0 + scale) + shift

        x = self.dec4(b, s4)
        x = self.dec3(x, s3)
        x = self.dec2(x, s2)
        x = self.dec1(x, s1)

        logits = self.head(x).squeeze(1)
        scores = torch.sigmoid(logits)

        return {
            "score_volume": scores,
            "logit_volume": logits,
        }


# ============================================================
# Peak extraction
# ============================================================

def anisotropic_kernel_radius(
    min_separation_um,
    voxel_size_um,
):
    return tuple(
        max(
            1,
            round(
                min_separation_um
                / (2 * v)
            ),
        )
        for v in voxel_size_um
    )


def extract_nodes(
    score_volume,
    voxel_size_um,
    min_separation_um=5.0,
    score_threshold=0.75,
):
    """
    Same local-max + physical NMS procedure used during training.
    """

    if score_volume.ndim == 4:

        if score_volume.shape[0] != 1:
            raise ValueError(
                "Expected exactly one volume."
            )

        score_volume = score_volume[0]

    if score_volume.ndim != 3:
        raise ValueError(
            f"Expected [Z,Y,X], "
            f"got {tuple(score_volume.shape)}"
        )

    rz, ry, rx = anisotropic_kernel_radius(
        min_separation_um,
        voxel_size_um,
    )

    kernel = (
        2 * rz + 1,
        2 * ry + 1,
        2 * rx + 1,
    )

    pooled = F.max_pool3d(
        score_volume[None, None],
        kernel_size=kernel,
        stride=1,
        padding=(
            rz,
            ry,
            rx,
        ),
    )[0, 0]

    local_max = (
        score_volume == pooled
    )

    local_max &= (
        score_volume >= score_threshold
    )

    coords = torch.nonzero(
        local_max,
        as_tuple=False,
    )

    if coords.numel() == 0:

        return (
            torch.empty(
                (0, 3),
                dtype=torch.long,
                device=score_volume.device,
            ),
            torch.empty(
                (0,),
                dtype=score_volume.dtype,
                device=score_volume.device,
            ),
        )

    scores = score_volume[
        local_max
    ]

    order = torch.argsort(
        scores,
        descending=True,
    )

    coords = coords[order]
    scores = scores[order]

    scale = torch.tensor(
        voxel_size_um,
        dtype=torch.float32,
        device=coords.device,
    )

    physical_coords = (
        coords.float()
        * scale
    )

    kept_idx = []

    for i in range(
        len(coords)
    ):

        if not kept_idx:

            kept_idx.append(i)

        else:

            d = (
                physical_coords[kept_idx]
                - physical_coords[i]
            ).norm(
                dim=-1
            )

            if bool(
                (
                    d
                    >= min_separation_um
                ).all()
            ):
                kept_idx.append(i)

    kept_idx = torch.tensor(
        kept_idx,
        dtype=torch.long,
        device=coords.device,
    )

    return (
        coords[kept_idx],
        scores[kept_idx],
    )


# ============================================================
# Distance / matching
# ============================================================

def physical_distances(
    pred_zyx,
    gt_zyx,
    voxel_size_um,
):
    """
    Returns [N_pred, N_gt] distances in micrometers.
    """

    if (
        len(pred_zyx) == 0
        or len(gt_zyx) == 0
    ):
        return np.empty(
            (
                len(pred_zyx),
                len(gt_zyx),
            ),
            dtype=np.float32,
        )

    scale = np.asarray(
        voxel_size_um,
        dtype=np.float32,
    )

    pred_phys = (
        pred_zyx.astype(
            np.float32
        )
        * scale
    )

    gt_phys = (
        gt_zyx.astype(
            np.float32
        )
        * scale
    )

    diff = (
        pred_phys[:, None, :]
        - gt_phys[None, :, :]
    )

    return np.sqrt(
        np.sum(
            diff * diff,
            axis=2,
        )
    )


def match_predictions_to_gt(
    pred_zyx,
    gt_zyx,
    voxel_size_um,
    radius_um,
):
    """
    Greedy one-to-one matching by increasing physical distance.

    Returns:
        matched_count
        matched_distances
        matched_pred_indices
        matched_gt_indices
    """

    if (
        len(pred_zyx) == 0
        or len(gt_zyx) == 0
    ):
        return (
            0,
            [],
            [],
            [],
        )

    distances = physical_distances(
        pred_zyx,
        gt_zyx,
        voxel_size_um,
    )

    candidate_pairs = []

    for p in range(
        distances.shape[0]
    ):
        for g in range(
            distances.shape[1]
        ):
            d = distances[p, g]

            if d <= radius_um:
                candidate_pairs.append(
                    (
                        float(d),
                        p,
                        g,
                    )
                )

    candidate_pairs.sort(
        key=lambda x: x[0]
    )

    used_pred = set()
    used_gt = set()

    matched_distances = []
    matched_pred_indices = []
    matched_gt_indices = []

    for d, p, g in candidate_pairs:

        if p in used_pred:
            continue

        if g in used_gt:
            continue

        used_pred.add(p)
        used_gt.add(g)

        matched_distances.append(d)
        matched_pred_indices.append(p)
        matched_gt_indices.append(g)

    return (
        len(matched_distances),
        matched_distances,
        matched_pred_indices,
        matched_gt_indices,
    )


# ============================================================
# Sparse loss
# ============================================================

def sparse_detection_loss(
    score_volume,
    gt_nodes_zyx,
    config,
    logit_volume,
    estimated_total_nodes_frame=None,
):
    """
    Same loss structure as training.
    """

    device = score_volume.device

    if score_volume.ndim == 4:
        score_volume = score_volume[0]

    if logit_volume.ndim == 4:
        logit_volume = logit_volume[0]

    gt_nodes_zyx = (
        torch.as_tensor(
            gt_nodes_zyx,
            device=device,
            dtype=torch.long,
        )
    )

    # --------------------------------------------------------
    # Positive loss
    # --------------------------------------------------------

    if gt_nodes_zyx.numel():

        gt_logits = logit_volume[
            gt_nodes_zyx[:, 0],
            gt_nodes_zyx[:, 1],
            gt_nodes_zyx[:, 2],
        ]

        positive_loss = (
            F.softplus(
                -gt_logits
            )
            .mean()
        )

    else:

        positive_loss = (
            score_volume.sum()
            * 0.0
        )

    # --------------------------------------------------------
    # Miss loss
    # --------------------------------------------------------

    if gt_nodes_zyx.numel():

        vz, vy, vx = (
            config.voxel_size_um
        )

        rz = int(
            math.ceil(
                config.match_radius_um
                / vz
            )
        )

        ry = int(
            math.ceil(
                config.match_radius_um
                / vy
            )
        )

        rx = int(
            math.ceil(
                config.match_radius_um
                / vx
            )
        )

        dz = torch.arange(
            -rz,
            rz + 1,
            device=device,
        )

        dy = torch.arange(
            -ry,
            ry + 1,
            device=device,
        )

        dx = torch.arange(
            -rx,
            rx + 1,
            device=device,
        )

        zz, yy, xx = torch.meshgrid(
            dz,
            dy,
            dx,
            indexing="ij",
        )

        physical_sq = (
            (zz.float() * vz) ** 2
            + (yy.float() * vy) ** 2
            + (xx.float() * vx) ** 2
        )

        inside = (
            physical_sq
            <= config.match_radius_um ** 2
        )

        offsets = torch.stack(
            [
                zz[inside],
                yy[inside],
                xx[inside],
            ],
            dim=1,
        )

        neighborhood_max_logits = []

        Z, Y, X = logit_volume.shape

        for g in gt_nodes_zyx:

            coords = (
                g.unsqueeze(0)
                + offsets
            )

            valid = (
                (coords[:, 0] >= 0)
                & (coords[:, 0] < Z)
                & (coords[:, 1] >= 0)
                & (coords[:, 1] < Y)
                & (coords[:, 2] >= 0)
                & (coords[:, 2] < X)
            )

            coords = coords[valid]

            vals = logit_volume[
                coords[:, 0],
                coords[:, 1],
                coords[:, 2],
            ]

            neighborhood_max_logits.append(
                vals.max()
            )

        max_logits = torch.stack(
            neighborhood_max_logits
        )

        threshold_logit = math.log(
            config.score_threshold
            / (
                1.0
                - config.score_threshold
            )
        )

        deficiency = F.relu(
            threshold_logit
            - max_logits
        )

        miss_fraction = (
            max_logits
            < threshold_logit
        ).float().mean()

        miss_loss = (
            (1.0 + miss_fraction)
            * deficiency.mean()
        )

    else:

        miss_loss = (
            score_volume.sum()
            * 0.0
        )

    # --------------------------------------------------------
    # Count loss
    # --------------------------------------------------------

    if estimated_total_nodes_frame is not None:

        target = float(
            estimated_total_nodes_frame
        )

        pred_coords, pred_scores = (
            extract_nodes(
                score_volume,
                config.voxel_size_um,
                config.min_peak_separation_um,
                config.score_threshold,
            )
        )

        if pred_scores.numel() > 0:

            soft_weights = torch.sigmoid(
                (
                    pred_scores
                    - config.count_tau
                )
                / config.count_gamma
            )

            soft_count = soft_weights.sum()

        else:

            soft_count = (
                score_volume.sum()
                * 0.0
            )

        excess = F.relu(
            soft_count - target
        )

        count_loss = (
            excess
            / max(target, 1.0)
        ) ** 2

    else:

        count_loss = (
            score_volume.sum()
            * 0.0
        )

        soft_count = (
            score_volume.sum()
            * 0.0
        )

    total = (
        positive_loss
        + config.lambda_miss * miss_loss
        + config.lambda_count * count_loss
    )

    return {
        "loss": total.detach().item(),
        "positive_loss": positive_loss.detach().item(),
        "miss_loss": miss_loss.detach().item(),
        "count_loss": count_loss.detach().item(),
        "soft_count": soft_count.detach().item(),
    }


# ============================================================
# Checkpoint/cache helpers
# ============================================================

def safe_name(text):
    return (
        str(text)
        .replace("\\", "_")
        .replace("/", "_")
        .replace(":", "_")
        .replace(" ", "_")
    )


def load_checkpoint():
    print(
        f"device: {DEVICE}"
    )

    print(
        f"checkpoint: {CHECKPOINT_PATH}"
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    cfg_obj = checkpoint.get(
        "cfg",
        None,
    )

    if cfg_obj is None:
        cfg = ModelConfig()

    elif isinstance(cfg_obj, ModelConfig):
        cfg = cfg_obj

    else:
        # Checkpoints may contain a ModelConfig instance created by the
        # training script, which is a different Python class object here.
        # Convert it through dataclasses/attributes and keep only fields
        # understood by the visualization config.
        if hasattr(cfg_obj, "__dataclass_fields__"):
            cfg_dict = asdict(cfg_obj)
        elif isinstance(cfg_obj, dict):
            cfg_dict = dict(cfg_obj)
        else:
            cfg_dict = vars(cfg_obj)

        valid_fields = set(ModelConfig.__dataclass_fields__.keys())
        cfg = ModelConfig(
            **{
                k: v
                for k, v in cfg_dict.items()
                if k in valid_fields
            }
        )

    model = BioHubUNet3D(
        base_channels=
            cfg.base_channels
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model"]
    )

    model.eval()

    epoch = int(
        checkpoint.get(
            "epoch",
            -1,
        )
    )

    step = int(
        checkpoint.get(
            "step",
            -1,
        )
    )

    print(
        f"checkpoint epoch: {epoch}"
    )

    print(
        f"checkpoint step: {step}"
    )

    return (
        checkpoint,
        model,
        cfg,
        epoch,
        step,
    )


def checkpoint_cache_prefix(
    epoch,
    step,
):
    checkpoint_path = Path(
        CHECKPOINT_PATH
    )

    stat = checkpoint_path.stat()

    return safe_name(
        f"{checkpoint_path.stem}"
        f"_epoch{epoch}"
        f"_step{step}"
        f"_size{stat.st_size}"
        f"_mtime{stat.st_mtime_ns}"
    )


# ============================================================
# Load graph / image
# ============================================================

print()
print(
    "Loading Zarr image..."
)

z = zarr.open(
    ZARR_IMAGE_PATH,
    mode="r",
)

img = z["0"][:]

print(
    "img:",
    img.shape,
    img.dtype,
)

print()
print(
    "Loading GEFF graph..."
)

g = zarr.open(
    GEFF_PATH,
    mode="r",
)

node_ids = (
    g["nodes"]["ids"][:]
)

t_vals = (
    g["nodes"]["props"]["t"]["values"][:]
)

x_vals = (
    g["nodes"]["props"]["x"]["values"][:]
)

y_vals = (
    g["nodes"]["props"]["y"]["values"][:]
)

z_vals = (
    g["nodes"]["props"]["z"]["values"][:]
)

edges = (
    g["edges"]["ids"][:]
)

print(
    "nodes:",
    node_ids.shape
)

print(
    "edges:",
    edges.shape
)

print(
    "first nodes:",
    list(
        zip(
            node_ids[:5],
            t_vals[:5],
            z_vals[:5],
            y_vals[:5],
            x_vals[:5],
        )
    )
)

print(
    "first edges:",
    edges[:5]
)


# ============================================================
# Ground truth
# ============================================================

gt_points = np.stack(
    [
        t_vals,
        z_vals,
        y_vals,
        x_vals,
    ],
    axis=1,
).astype(
    np.float32
)

frame_to_gt = {}

for row in gt_points:

    frame = int(
        round(row[0])
    )

    frame_to_gt.setdefault(
        frame,
        [],
    ).append(
        row[1:]
    )

for frame in list(
    frame_to_gt.keys()
):

    frame_to_gt[frame] = np.asarray(
        frame_to_gt[frame],
        dtype=np.float32,
    )


# ============================================================
# Load checkpoint/model
# ============================================================

(
    checkpoint,
    model,
    cfg,
    checkpoint_epoch,
    checkpoint_step,
) = load_checkpoint()


# ============================================================
# Frame files
# ============================================================

frame_dir = Path(
    PT_FRAME_DIR
)

if not frame_dir.exists():

    raise RuntimeError(
        f"Frame directory does not exist:\n"
        f"{frame_dir}"
    )

frame_files = sorted(
    frame_dir.glob("*.pt"),
    key=lambda p: int(
        p.stem.rsplit(
            "_",
            1,
        )[-1]
    ),
)

if not frame_files:

    raise RuntimeError(
        f"No .pt files found in:\n"
        f"{frame_dir}"
    )

print()
print(
    f"Found {len(frame_files)} frame files"
)


# ============================================================
# Count target information
# ============================================================

graph_pt_path = (
    Path(GRAPH_ROOT)
    / f"{frame_dir.name}.pt"
)

estimated_total_nodes = None

if graph_pt_path.exists():

    try:

        graph_pt = torch.load(
            graph_pt_path,
            map_location="cpu",
            weights_only=False,
        )

        estimated_total_nodes = (
            graph_pt.get(
                "estimated_number_of_nodes",
                None,
            )
        )

        if estimated_total_nodes is not None:

            estimated_total_nodes = float(
                estimated_total_nodes
            )

            print(
                f"Estimated total nodes: "
                f"{estimated_total_nodes}"
            )

            estimated_per_frame = (
                estimated_total_nodes
                / max(
                    len(frame_files),
                    1,
                )
            )

            print(
                f"Estimated nodes/frame: "
                f"{estimated_per_frame:.3f}"
            )

        else:

            print(
                "No estimated_number_of_nodes "
                "found in graph PT."
            )

    except Exception as e:

        print(
            "Could not load graph PT "
            f"for count target: {e}"
        )

else:

    print(
        f"Graph PT not found:\n"
        f"{graph_pt_path}"
    )

    print(
        "Count loss will be reported as unavailable."
    )


# ============================================================
# Cache paths
# ============================================================

cache_dir = (
    Path(CACHE_ROOT)
    / frame_dir.name
)

cache_dir.mkdir(
    parents=True,
    exist_ok=True,
)

cache_prefix = checkpoint_cache_prefix(
    checkpoint_epoch,
    checkpoint_step,
)

prediction_cache_path = (
    cache_dir
    / f"{cache_prefix}_predictions.npz"
)

metrics_cache_path = (
    cache_dir
    / f"{cache_prefix}_metrics.json"
)

print()
print(
    f"Prediction cache:\n"
    f"{prediction_cache_path}"
)


# ============================================================
# Load cached predictions
# ============================================================

use_cache = (
    prediction_cache_path.exists()
    and metrics_cache_path.exists()
)

if use_cache:

    print()
    print(
        "Cached predictions found."
    )

    print(
        "Skipping model inference."
    )

    cached = np.load(
        prediction_cache_path
    )

    predicted_points = cached[
        "points"
    ]

    predicted_scores = cached[
        "scores"
    ]

    with open(
        metrics_cache_path,
        "r",
    ) as f:

        cached_metrics = json.load(
            f
        )

    frame_loss_records = (
        cached_metrics.get(
            "frame_loss_records",
            [],
        )
    )

else:

    print()
    print(
        "No cache found."
    )

    print(
        "Running model on all frames..."
    )

    all_predicted_points = []
    all_predicted_scores = []

    frame_loss_records = []

    for frame_index, frame_path in enumerate(
        frame_files
    ):

        data = torch.load(
            frame_path,
            map_location="cpu",
            weights_only=False,
        )

        image = data[
            "image"
        ].float()

        frame = int(
            data["frame"]
        )

        if image.ndim != 3:

            raise RuntimeError(
                f"Unexpected image shape in "
                f"{frame_path}: "
                f"{tuple(image.shape)}"
            )

        if tuple(image.shape) != tuple(
            img.shape[1:]
        ):

            raise RuntimeError(
                f"Shape mismatch in frame "
                f"{frame}:\n"
                f"PT image: "
                f"{tuple(image.shape)}\n"
                f"Zarr: "
                f"{tuple(img.shape[1:])}"
            )

        gt_zyx = frame_to_gt.get(
            frame,
            np.empty(
                (0, 3),
                dtype=np.float32,
            ),
        )

        image_gpu = (
            image.unsqueeze(0)
            .to(
                DEVICE,
                non_blocking=True,
            )
        )

        # Per-frame node-count estimate used by the FiLM conditioning path.
        estimated_frame = None
        if estimated_total_nodes is not None:
            estimated_frame = (
                estimated_total_nodes
                / max(
                    len(frame_files),
                    1,
                )
            )

        estimated_count_gpu = None
        if estimated_frame is not None:
            estimated_count_gpu = torch.tensor(
                [estimated_frame],
                dtype=torch.float32,
                device=DEVICE,
            )

        with torch.inference_mode():

            if DEVICE == "cuda":

                with torch.autocast(
                    device_type="cuda",
                    enabled=True,
                ):

                    output = model(
                        image_gpu,
                        estimated_count_gpu,
                    )

            else:

                output = model(
                    image_gpu,
                    estimated_count_gpu,
                )

            score_volume = (
                output[
                    "score_volume"
                ][0]
                .float()
            )

            logit_volume = (
                output[
                    "logit_volume"
                ][0]
                .float()
            )

            pred_coords, pred_scores = (
                extract_nodes(
                    score_volume,
                    cfg.voxel_size_um,
                    cfg.min_peak_separation_um,
                    cfg.score_threshold,
                )
            )

        pred_coords_np = (
            pred_coords
            .cpu()
            .numpy()
        )

        pred_scores_np = (
            pred_scores
            .cpu()
            .numpy()
        )

        # ----------------------------------------------------
        # Store predictions
        # ----------------------------------------------------

        if len(pred_coords_np) > 0:

            frame_column = np.full(
                (
                    len(pred_coords_np),
                    1,
                ),
                frame,
                dtype=np.float32,
            )

            frame_points = np.concatenate(
                [
                    frame_column,
                    pred_coords_np.astype(
                        np.float32
                    ),
                ],
                axis=1,
            )

            all_predicted_points.append(
                frame_points
            )

            all_predicted_scores.append(
                pred_scores_np.astype(
                    np.float32
                )
            )

        # ----------------------------------------------------
        # Loss
        # ----------------------------------------------------

        loss_metrics = (
            sparse_detection_loss(
                score_volume,
                gt_zyx,
                cfg,
                logit_volume,
                estimated_frame,
            )
        )

        # ----------------------------------------------------
        # Matching
        # ----------------------------------------------------

        (
            matched_count,
            matched_distances,
            matched_pred_indices,
            matched_gt_indices,
        ) = match_predictions_to_gt(
            pred_coords_np,
            gt_zyx,
            cfg.voxel_size_um,
            cfg.match_radius_um,
        )

        avg_match_distance = (
            float(
                np.mean(
                    matched_distances
                )
            )
            if matched_distances
            else None
        )

        matched_scores = []

        for idx in matched_pred_indices:

            matched_scores.append(
                float(
                    pred_scores_np[idx]
                )
            )

        avg_matched_score = (
            float(
                np.mean(
                    matched_scores
                )
            )
            if matched_scores
            else None
        )

        frame_loss_records.append(
            {
                "frame": frame,
                "num_gt": int(
                    len(gt_zyx)
                ),
                "num_pred": int(
                    len(pred_coords_np)
                ),
                "matched_gt": int(
                    matched_count
                ),
                "matched_pred": int(
                    matched_count
                ),
                "match_distance_mean_um":
                    avg_match_distance,
                "matched_score_mean":
                    avg_matched_score,
                "loss":
                    loss_metrics["loss"],
                "positive_loss":
                    loss_metrics[
                        "positive_loss"
                    ],
                "miss_loss":
                    loss_metrics[
                        "miss_loss"
                    ],
                "count_loss":
                    loss_metrics[
                        "count_loss"
                    ],
                "soft_count":
                    loss_metrics[
                        "soft_count"
                    ],
            }
        )

        print(
            f"frame "
            f"{frame:3d} "
            f"[{frame_index + 1:3d}/"
            f"{len(frame_files):3d}] "
            f"GT={len(gt_zyx):3d} "
            f"pred={len(pred_coords_np):3d} "
            f"matched={matched_count:3d} "
            f"loss={loss_metrics['loss']:.4f}"
        )

        del image_gpu
        del output
        del score_volume
        del logit_volume

        if DEVICE == "cuda":

            torch.cuda.empty_cache()

    # --------------------------------------------------------
    # Combine all predictions
    # --------------------------------------------------------

    if all_predicted_points:

        predicted_points = np.concatenate(
            all_predicted_points,
            axis=0,
        )

        predicted_scores = np.concatenate(
            all_predicted_scores,
            axis=0,
        )

    else:

        predicted_points = np.empty(
            (0, 4),
            dtype=np.float32,
        )

        predicted_scores = np.empty(
            (0,),
            dtype=np.float32,
        )

    # --------------------------------------------------------
    # Save prediction cache
    # --------------------------------------------------------

    np.savez_compressed(
        prediction_cache_path,
        points=predicted_points,
        scores=predicted_scores,
    )

    print()
    print(
        f"Saved predictions to:\n"
        f"{prediction_cache_path}"
    )


# ============================================================
# Compute final statistics
# ============================================================

total_gt = len(
    gt_points
)

total_pred = len(
    predicted_points
)

all_matched_distances = []
all_matched_scores = []

matched_gt_total = 0

matched_pred_total = 0

frame_stats_for_summary = []


# ------------------------------------------------------------
# Per-frame matching from cached predictions
# ------------------------------------------------------------

for frame in range(
    img.shape[0]
):

    gt_zyx = frame_to_gt.get(
        frame,
        np.empty(
            (0, 3),
            dtype=np.float32,
        ),
    )

    pred_mask = (
        predicted_points[:, 0]
        == frame
    )

    pred_zyx = (
        predicted_points[
            pred_mask,
            1:4,
        ]
    )

    frame_scores = (
        predicted_scores[
            pred_mask
        ]
    )

    (
        matched_count,
        matched_distances,
        matched_pred_indices,
        matched_gt_indices,
    ) = match_predictions_to_gt(
        pred_zyx,
        gt_zyx,
        cfg.voxel_size_um,
        cfg.match_radius_um,
    )

    matched_gt_total += (
        matched_count
    )

    matched_pred_total += (
        matched_count
    )

    all_matched_distances.extend(
        matched_distances
    )

    for idx in matched_pred_indices:

        all_matched_scores.append(
            float(
                frame_scores[idx]
            )
        )

    frame_stats_for_summary.append(
        (
            frame,
            len(gt_zyx),
            len(pred_zyx),
            matched_count,
        )
    )


# ============================================================
# Aggregate losses
# ============================================================

if frame_loss_records:

    valid_loss_records = (
        frame_loss_records
    )

    mean_loss = float(
        np.mean(
            [
                r["loss"]
                for r in valid_loss_records
            ]
        )
    )

    mean_positive_loss = float(
        np.mean(
            [
                r["positive_loss"]
                for r in valid_loss_records
            ]
        )
    )

    mean_miss_loss = float(
        np.mean(
            [
                r["miss_loss"]
                for r in valid_loss_records
            ]
        )
    )

    count_values = [
        r["count_loss"]
        for r in valid_loss_records
        if r["count_loss"] is not None
    ]

    mean_count_loss = (
        float(
            np.mean(count_values)
        )
        if count_values
        else None
    )

else:

    mean_loss = None
    mean_positive_loss = None
    mean_miss_loss = None
    mean_count_loss = None


# ============================================================
# Aggregate metrics
# ============================================================

match_rate = (
    matched_gt_total / total_gt
    if total_gt > 0
    else 0.0
)

precision = (
    matched_pred_total / total_pred
    if total_pred > 0
    else 0.0
)

mean_match_distance = (
    float(
        np.mean(
            all_matched_distances
        )
    )
    if all_matched_distances
    else None
)

median_match_distance = (
    float(
        np.median(
            all_matched_distances
        )
    )
    if all_matched_distances
    else None
)

mean_matched_score = (
    float(
        np.mean(
            all_matched_scores
        )
    )
    if all_matched_scores
    else None
)

mean_pred_score = (
    float(
        np.mean(
            predicted_scores
        )
    )
    if len(predicted_scores) > 0
    else None
)


# ============================================================
# Final report
# ============================================================

metrics = {
    "checkpoint": str(
        Path(
            CHECKPOINT_PATH
        ).resolve()
    ),

    "checkpoint_epoch":
        checkpoint_epoch,

    "checkpoint_step":
        checkpoint_step,

    "frame_directory":
        str(
            Path(
                PT_FRAME_DIR
            ).resolve()
        ),

    "num_frames":
        len(frame_files),

    "total_gt":
        total_gt,

    "total_pred":
        total_pred,

    "matched_gt":
        matched_gt_total,

    "matched_pred":
        matched_pred_total,

    "unmatched_gt":
        total_gt
        - matched_gt_total,

    "unmatched_pred":
        total_pred
        - matched_pred_total,

    "match_rate":
        match_rate,

    "recall":
        match_rate,

    "precision":
        precision,

    "match_radius_um":
        cfg.match_radius_um,

    "min_peak_separation_um":
        cfg.min_peak_separation_um,

    "score_threshold":
        cfg.score_threshold,

    "mean_match_distance_um":
        mean_match_distance,

    "median_match_distance_um":
        median_match_distance,

    "mean_matched_score":
        mean_matched_score,

    "mean_predicted_score":
        mean_pred_score,

    "mean_loss":
        mean_loss,

    "mean_positive_loss":
        mean_positive_loss,

    "mean_miss_loss":
        mean_miss_loss,

    "mean_count_loss":
        mean_count_loss,

    "estimated_total_nodes":
        estimated_total_nodes,

    "config":
        asdict(cfg),

    "frame_loss_records":
        frame_loss_records,
}


# ============================================================
# Save metrics
# ============================================================

with open(
    metrics_cache_path,
    "w",
) as f:

    json.dump(
        metrics,
        f,
        indent=2,
    )

print()
print(
    "=" * 60
)

print(
    "CHECKPOINT PERFORMANCE"
)

print(
    "=" * 60
)

print(
    f"checkpoint epoch:       "
    f"{checkpoint_epoch}"
)

print(
    f"checkpoint step:        "
    f"{checkpoint_step}"
)

print(
    f"frames:                 "
    f"{len(frame_files)}"
)

print(
    f"GT nodes:               "
    f"{total_gt}"
)

print(
    f"predicted nodes:        "
    f"{total_pred}"
)

print(
    f"GT matched:             "
    f"{matched_gt_total}"
    f" / {total_gt}"
)

print(
    f"match rate / recall:    "
    f"{match_rate * 100:.2f}%"
)

print(
    f"prediction precision:   "
    f"{precision * 100:.2f}%"
)

print(
    f"unmatched GT:           "
    f"{total_gt - matched_gt_total}"
)

print(
    f"unmatched predictions:  "
    f"{total_pred - matched_pred_total}"
)

if mean_match_distance is not None:

    print(
        f"mean match distance:    "
        f"{mean_match_distance:.3f} um"
    )

if median_match_distance is not None:

    print(
        f"median match distance:  "
        f"{median_match_distance:.3f} um"
    )

if mean_matched_score is not None:

    print(
        f"mean matched score:     "
        f"{mean_matched_score:.4f}"
    )

if mean_pred_score is not None:

    print(
        f"mean predicted score:   "
        f"{mean_pred_score:.4f}"
    )

if mean_loss is not None:

    print(
        f"mean total loss:        "
        f"{mean_loss:.6f}"
    )

    print(
        f"mean positive loss:     "
        f"{mean_positive_loss:.6f}"
    )

    print(
        f"mean miss loss:         "
        f"{mean_miss_loss:.6f}"
    )

    if mean_count_loss is not None:

        print(
            f"mean count loss:        "
            f"{mean_count_loss:.6f}"
        )

print()
print(
    f"metrics saved to:\n"
    f"{metrics_cache_path}"
)

print(
    f"predictions saved to:\n"
    f"{prediction_cache_path}"
)

print(
    "=" * 60
)


# ============================================================
# Napari
# ============================================================

viewer = napari.Viewer(
    ndisplay=3
)

# Image
viewer.add_image(
    img,
    name="image",
    contrast_limits=(
        0,
        np.percentile(
            img,
            99.5,
        ),
    ),
)

# GEFF ground truth
viewer.add_points(
    gt_points,
    name="geff_nodes",
    size=2,
    face_color="red",
)

# Model predictions
if len(predicted_points) > 0:

    viewer.add_points(
        predicted_points,
        name="predicted_nodes",
        size=3,
        face_color="yellow",
    )

napari.run()