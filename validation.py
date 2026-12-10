import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Paths
# ============================================================

IMAGE_ROOT = Path(
    r"C:\biotrack\temp"
)

CHECKPOINT_PATH = Path(
    r"C:\biotrack\checkpoints\ckpt_Step3000.pt"
)

OUTPUT_ROOT = Path(
    r"C:\biotrack\biohub-cell-tracking-predictions"
)

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

EXPECTED_FRAMES = 100


# ============================================================
# Configuration
# ============================================================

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
    lambda_miss: float = 1.0
    lambda_distance: float = 0.50
    lambda_count: float = 1.0
    lambda_dominance: float = 0.5
    count_tau: float = 0.75
    count_gamma: float = 0.1
    dominance_margin: float = 0.0


# ============================================================
# Model
# ============================================================

class ConvBlock3D(nn.Module):
    def __init__(self, in_channels, out_channels, num_groups=8):
        super().__init__()

        groups = min(num_groups, out_channels)

        while out_channels % groups != 0:
            groups -= 1

        self.block = nn.Sequential(
            nn.Conv3d(
                in_channels,
                out_channels,
                3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(
                groups,
                out_channels,
            ),
            nn.ReLU(inplace=True),

            nn.Conv3d(
                out_channels,
                out_channels,
                3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(
                groups,
                out_channels,
            ),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DownBlock3D(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        stride,
    ):
        super().__init__()

        self.down = nn.Conv3d(
            in_channels,
            out_channels,
            3,
            stride=stride,
            padding=1,
            bias=False,
        )

        groups = min(8, out_channels)

        while out_channels % groups != 0:
            groups -= 1

        self.norm = nn.GroupNorm(
            groups,
            out_channels,
        )

        self.act = nn.ReLU(
            inplace=True
        )

        self.conv = ConvBlock3D(
            out_channels,
            out_channels,
        )

    def forward(self, x):
        x = self.act(
            self.norm(
                self.down(x)
            )
        )

        return self.conv(x)


class UpBlock3D(nn.Module):
    def __init__(
        self,
        in_channels,
        skip_channels,
        out_channels,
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

    def forward(self, x, skip):
        x = self.up(x)

        if x.shape[-3:] != skip.shape[-3:]:
            raise RuntimeError(
                f"U-Net shape mismatch: "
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
        base_channels=8,
    ):
        super().__init__()

        c1 = base_channels
        c2 = c1 * 2
        c3 = c2 * 2
        c4 = c3 * 2
        cb = c4 * 2

        self.enc1 = ConvBlock3D(
            1,
            c1,
        )

        self.enc2 = DownBlock3D(
            c1,
            c2,
            (1, 2, 2),
        )

        self.enc3 = DownBlock3D(
            c2,
            c3,
            (2, 2, 2),
        )

        self.enc4 = DownBlock3D(
            c3,
            c4,
            (2, 2, 2),
        )

        self.bottleneck = DownBlock3D(
            c4,
            cb,
            (2, 2, 2),
        )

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
            (1, 2, 2),
        )

        self.head = nn.Conv3d(
            c1,
            1,
            1,
        )

    def forward(self, volume):
        if volume.ndim != 4:
            raise ValueError(
                f"Expected [B,Z,Y,X], "
                f"got {tuple(volume.shape)}"
            )

        x = volume.unsqueeze(1)

        s1 = self.enc1(x)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)

        b = self.bottleneck(s4)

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

        logits = self.head(x).squeeze(1)

        return {
            "score_volume": torch.sigmoid(
                logits
            ),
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
    min_separation_um,
    score_threshold,
):
    if score_volume.ndim == 4:
        score_volume = score_volume[0]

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
        (score_volume == pooled)
        & (score_volume >= score_threshold)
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

    scores = score_volume[local_max]

    order = torch.argsort(
        scores,
        descending=True,
    )

    coords = coords[order]
    scores = scores[order]

    scale = torch.tensor(
        voxel_size_um,
        device=coords.device,
        dtype=torch.float32,
    )

    physical = coords.float() * scale

    kept = []

    for i in range(len(coords)):

        if not kept:
            kept.append(i)

        else:
            d = (
                physical[kept]
                - physical[i]
            ).norm(dim=-1)

            if bool(
                (d >= min_separation_um).all()
            ):
                kept.append(i)

    kept = torch.tensor(
        kept,
        device=coords.device,
        dtype=torch.long,
    )

    return (
        coords[kept],
        scores[kept],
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

saved_cfg = checkpoint.get(
    "cfg",
    None,
)

if saved_cfg is None:

    cfg = ModelConfig()

elif isinstance(
    saved_cfg,
    ModelConfig,
):

    cfg = saved_cfg

else:

    cfg = ModelConfig(
        **saved_cfg
    )


model = BioHubUNet3D(
    base_channels=cfg.base_channels
).to(DEVICE)

model.load_state_dict(
    checkpoint["model"]
)

model.eval()

print(
    f"checkpoint epoch: "
    f"{checkpoint.get('epoch', 'unknown')}"
)

print(
    f"checkpoint step: "
    f"{checkpoint.get('step', 'unknown')}"
)


# ============================================================
# Samples
# ============================================================

sample_dirs = sorted(
    p
    for p in IMAGE_ROOT.iterdir()
    if p.is_dir()
)

if not sample_dirs:
    raise RuntimeError(
        f"No samples found under "
        f"{IMAGE_ROOT}"
    )

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)

print(
    f"Found {len(sample_dirs)} samples"
)


# ============================================================
# Counters
# ============================================================

processed_count = 0
skipped_count = 0


# ============================================================
# Validation / Inference
# ============================================================

with torch.inference_mode():

    for sample_dir in sample_dirs:

        sample_name = sample_dir.name

        # ----------------------------------------------------
        # Output path
        # ----------------------------------------------------

        output_path = (
            OUTPUT_ROOT
            / f"{sample_name}.pt"
        )

        # ----------------------------------------------------
        # Skip if prediction already exists
        # ----------------------------------------------------

        if output_path.exists():

            print(
                f"SKIPPING {sample_name}: "
                f"prediction already exists"
            )

            skipped_count += 1

            continue

        # ----------------------------------------------------
        # Find frame files
        # ----------------------------------------------------

        frame_files = sorted(
            sample_dir.glob(
                f"{sample_name}_*.pt"
            ),
            key=lambda p: int(
                p.stem.rsplit(
                    "_",
                    1,
                )[-1]
            ),
        )

        if len(frame_files) != EXPECTED_FRAMES:

            print(
                f"WARNING: {sample_name} has "
                f"{len(frame_files)} frames, "
                f"expected {EXPECTED_FRAMES}"
            )

        print()
        print(
            f"Processing {sample_name} "
            f"({len(frame_files)} frames)"
        )

        # ----------------------------------------------------
        # Prediction storage
        # ----------------------------------------------------

        all_x = []
        all_y = []
        all_z = []
        all_t = []
        all_confidence = []

        # ----------------------------------------------------
        # Process frames
        # ----------------------------------------------------

        for frame_idx, frame_path in enumerate(
            frame_files
        ):

            data = torch.load(
                frame_path,
                map_location="cpu",
                weights_only=False,
            )

            image = data["image"].float()

            frame = int(
                data["frame"]
            )

            image = image.unsqueeze(
                0
            ).to(
                DEVICE,
                non_blocking=True,
            )

            # ------------------------------------------------
            # Model inference
            # ------------------------------------------------

            output = model(image)

            score_volume = (
                output["score_volume"][0]
                .float()
            )

            # ------------------------------------------------
            # Extract cell nodes
            # ------------------------------------------------

            coords, scores = extract_nodes(
                score_volume,
                cfg.voxel_size_um,
                cfg.min_peak_separation_um,
                cfg.score_threshold,
            )

            coords = coords.cpu()
            scores = scores.cpu()

            # ------------------------------------------------
            # Store predictions
            # ------------------------------------------------

            if len(coords) > 0:

                # coords = [z, y, x]

                z = coords[:, 0].to(
                    torch.float32
                )

                y = coords[:, 1].to(
                    torch.float32
                )

                x = coords[:, 2].to(
                    torch.float32
                )

                t = torch.full(
                    (len(coords),),
                    frame,
                    dtype=torch.float32,
                )

                all_z.append(z)
                all_y.append(y)
                all_x.append(x)
                all_t.append(t)

                all_confidence.append(
                    scores.to(
                        torch.float32
                    )
                )

            print(
                f"  frame "
                f"{frame:3d} "
                f"({frame_idx + 1:3d}/"
                f"{len(frame_files):3d}) "
                f"predicted={len(coords)}"
            )

            # ------------------------------------------------
            # Free memory
            # ------------------------------------------------

            del image
            del output
            del score_volume

            if DEVICE == "cuda":
                torch.cuda.empty_cache()

        # ----------------------------------------------------
        # Combine sample predictions
        # ----------------------------------------------------

        if all_x:

            x = torch.cat(
                all_x,
                dim=0,
            )

            y = torch.cat(
                all_y,
                dim=0,
            )

            z = torch.cat(
                all_z,
                dim=0,
            )

            t = torch.cat(
                all_t,
                dim=0,
            )

            confidence = torch.cat(
                all_confidence,
                dim=0,
            )

        else:

            x = torch.empty(
                0,
                dtype=torch.float32,
            )

            y = torch.empty_like(x)
            z = torch.empty_like(x)
            t = torch.empty_like(x)
            confidence = torch.empty_like(x)

        # ----------------------------------------------------
        # Save predictions
        # ----------------------------------------------------

        torch.save(
            {
                "x": x,
                "y": y,
                "z": z,
                "t": t,
                "confidence": confidence,
            },
            output_path,
        )

        processed_count += 1

        print(
            f"saved {len(x)} predictions -> "
            f"{output_path}"
        )


# ============================================================
# Summary
# ============================================================

print()
print(
    "Validation complete."
)

print(
    f"Processed: {processed_count}"
)

print(
    f"Skipped:   {skipped_count}"
)

print(
    f"Total:     {len(sample_dirs)}"
)