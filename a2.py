import math
from pathlib import Path

import zarr
import numpy as np
import napari

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


@dataclass
class ModelConfig:
    base_channels: int = 8

    min_peak_separation_um: float = 5.0
    score_threshold: float = 0.75
    match_radius_um: float = 7.0

    voxel_size_um: tuple[float, float, float] = (
        1.625,
        0.40625,
        0.40625,
    )

    lambda_miss: float = 5.0
    lambda_count: float = 0.5

    count_tau: float = 0.75
    count_gamma: float = 0.1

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

CHECKPOINT_PATH = (
    r"checkpoints\ckpt_step3600.pt"
)

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

VOXEL_SIZE_UM = (
    1.625,
    0.40625,
    0.40625,
)

MIN_PEAK_SEPARATION_UM = 5.0
SCORE_THRESHOLD = 0.75


# ============================================================
# 3D U-Net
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

        if (
            x.shape[-3:]
            != skip.shape[-3:]
        ):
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

    def __init__(
        self,
        base_channels: int = 8,
    ):
        super().__init__()

        c1 = base_channels
        c2 = c1 * 2
        c3 = c2 * 2
        c4 = c3 * 2
        cb = c4 * 2

        # Encoder
        self.enc1 = ConvBlock3D(
            1,
            c1,
        )

        self.enc2 = DownBlock3D(
            c1,
            c2,
            stride=(1, 2, 2),
        )

        self.enc3 = DownBlock3D(
            c2,
            c3,
            stride=(2, 2, 2),
        )

        self.enc4 = DownBlock3D(
            c3,
            c4,
            stride=(2, 2, 2),
        )

        # Bottleneck
        self.bottleneck = DownBlock3D(
            c4,
            cb,
            stride=(2, 2, 2),
        )

        # Decoder
        self.dec4 = UpBlock3D(
            cb,
            c4,
            c4,
        )

        self.dec3 = UpBlock3D(
            c4,
            c3,
            c3,
        )

        self.dec2 = UpBlock3D(
            c3,
            c2,
            c2,
        )

        self.dec1 = UpBlock3D(
            c2,
            c1,
            c1,
            stride=(1, 2, 2),
        )

        self.head = nn.Conv3d(
            c1,
            1,
            kernel_size=1,
        )

    def forward(
        self,
        volume,
    ):

        if volume.ndim != 4:

            raise ValueError(
                f"Expected [B,Z,Y,X], "
                f"got {tuple(volume.shape)}"
            )

        x = volume.unsqueeze(1)

        # Encoder
        s1 = self.enc1(x)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)

        # Bottleneck
        b = self.bottleneck(s4)

        # Decoder
        x = self.dec4(
            b,
            s4,
        )

        x = self.dec3(
            x,
            s3,
        )

        x = self.dec2(
            x,
            s2,
        )

        x = self.dec1(
            x,
            s1,
        )

        logits = (
            self.head(x)
            .squeeze(1)
        )

        scores = torch.sigmoid(
            logits
        )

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
    Same peak extraction/NMS logic used
    in the training code.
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

    rz, ry, rx = (
        anisotropic_kernel_radius(
            min_separation_um,
            voxel_size_um,
        )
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
        score_volume
        == pooled
    )

    local_max &= (
        score_volume
        >= score_threshold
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

    # Highest scores first
    order = torch.argsort(
        scores,
        descending=True,
    )

    coords = coords[
        order
    ]

    scores = scores[
        order
    ]

    scale = torch.tensor(
        voxel_size_um,
        dtype=torch.float32,
        device=coords.device,
    )

    phys = (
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
                phys[kept_idx]
                - phys[i]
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
# Load checkpoint
# ============================================================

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

# We intentionally DO NOT access checkpoint["cfg"].
#
# Your existing checkpoint contains a pickled ModelConfig
# object. The ModelConfig class must exist to deserialize it.
# Since we only need the model for inference, use the known
# training architecture directly.

BASE_CHANNELS = 8

model = BioHubUNet3D(
    base_channels=BASE_CHANNELS
).to(
    DEVICE
)

model.load_state_dict(
    checkpoint["model"]
)

model.eval()

print(
    "model loaded successfully"
)

print(
    "checkpoint epoch:",
    checkpoint.get(
        "epoch",
        "unknown",
    ),
)

print(
    "checkpoint step:",
    checkpoint.get(
        "step",
        "unknown",
    ),
)


# ============================================================
# Load Zarr image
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


# ============================================================
# Load GEFF graph
# ============================================================

print()
print(
    "Loading GEFF graph..."
)

g = zarr.open(
    GEFF_PATH,
    mode="r",
)

print(
    g.tree()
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
# Ground truth points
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


# ============================================================
# Find PT files
# ============================================================

print()
print(
    "Finding processed frame files..."
)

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

print(
    f"Found {len(frame_files)} frame files"
)

print(
    f"First frame: {frame_files[0].name}"
)

print(
    f"Last frame:  {frame_files[-1].name}"
)


# ============================================================
# Run every frame through model
# ============================================================

print()
print(
    "Running model on frames..."
)

all_predicted_points = []

total_predicted = 0

for frame_index, frame_path in enumerate(
    frame_files
):

    data = torch.load(
        frame_path,
        map_location="cpu",
        weights_only=False,
    )

    if "image" not in data:

        raise RuntimeError(
            f"{frame_path} does not contain "
            f"'image'."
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
            f"{tuple(image.shape)}. "
            f"Expected [Z,Y,X]."
        )

    # --------------------------------------------------------
    # Check against Zarr frame dimensions
    # --------------------------------------------------------

    if tuple(image.shape) != tuple(
        img.shape[1:]
    ):

        raise RuntimeError(
            f"Shape mismatch for frame "
            f"{frame}:\n"
            f"PT:    {tuple(image.shape)}\n"
            f"Zarr:  {tuple(img.shape[1:])}"
        )

    # --------------------------------------------------------
    # GPU
    # --------------------------------------------------------

    image_gpu = (
        image.unsqueeze(0)
        .to(
            DEVICE,
            non_blocking=True,
        )
    )

    # --------------------------------------------------------
    # Inference
    # --------------------------------------------------------

    with torch.inference_mode():

        if DEVICE == "cuda":

            with torch.autocast(
                device_type="cuda",
                enabled=True,
            ):

                output = model(
                    image_gpu
                )

        else:

            output = model(
                image_gpu
            )

        score_volume = (
            output[
                "score_volume"
            ][0]
            .float()
        )

        # ----------------------------------------------------
        # Peak extraction
        # ----------------------------------------------------

        coords_zyx, scores = (
            extract_nodes(
                score_volume,
                voxel_size_um=
                    VOXEL_SIZE_UM,
                min_separation_um=
                    MIN_PEAK_SEPARATION_UM,
                score_threshold=
                    SCORE_THRESHOLD,
            )
        )

    coords_zyx = (
        coords_zyx
        .cpu()
        .numpy()
    )

    scores = (
        scores
        .cpu()
        .numpy()
    )

    # --------------------------------------------------------
    # Convert [z,y,x] -> [t,z,y,x]
    # --------------------------------------------------------

    if len(coords_zyx) > 0:

        t_column = np.full(
            (
                len(coords_zyx),
                1,
            ),
            frame,
            dtype=np.float32,
        )

        frame_points = np.concatenate(
            [
                t_column,

                coords_zyx.astype(
                    np.float32
                ),
            ],
            axis=1,
        )

        all_predicted_points.append(
            frame_points
        )

    num_pred = len(
        coords_zyx
    )

    total_predicted += num_pred

    print(
        f"frame "
        f"{frame:3d} "
        f"[{frame_index + 1:3d}/"
        f"{len(frame_files):3d}] "
        f"predicted={num_pred}"
    )

    del image_gpu
    del output
    del score_volume

    if DEVICE == "cuda":

        torch.cuda.empty_cache()


# ============================================================
# Combine predictions
# ============================================================

if all_predicted_points:

    predicted_points = np.concatenate(
        all_predicted_points,
        axis=0,
    )

else:

    predicted_points = np.empty(
        (0, 4),
        dtype=np.float32,
    )


print()
print(
    "Inference complete."
)

print(
    f"Total predicted nodes: "
    f"{total_predicted}"
)

print(
    f"GEFF ground-truth nodes: "
    f"{len(gt_points)}"
)


# ============================================================
# Napari
# ============================================================

print()
print(
    "Opening Napari..."
)

viewer = napari.Viewer(
    ndisplay=3
)

# ------------------------------------------------------------
# Image
# ------------------------------------------------------------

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

# ------------------------------------------------------------
# GEFF ground truth -- RED
# ------------------------------------------------------------

viewer.add_points(
    gt_points,
    name="geff_nodes",
    size=2,
    face_color="red",
)

# ------------------------------------------------------------
# Model predictions -- YELLOW
# ------------------------------------------------------------

if len(predicted_points) > 0:

    viewer.add_points(
        predicted_points,
        name="predicted_nodes",
        size=3,
        face_color="yellow",
    )

else:

    print(
        "WARNING: model produced "
        "zero predicted nodes."
    )


# ============================================================
# Start Napari
# ============================================================

napari.run()