import os
os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "1")

import argparse
import gc
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_IMAGE_DIR = r"C:\biotrack\biohub-cell-tracking-pt-normalized"
DEFAULT_GRAPH_DIR = r"C:\biotrack\biohub-cell-tracking-pt-graphs"
DEFAULT_CKPT_DIR = r"C:\biotrack\biohub-node-count-checkpoints"

NUM_FRAMES = 100

# Original frame: [64, 256, 256]
# CPU downsampled frame: [32, 64, 64]
POOL_Z = 2
POOL_Y = 4
POOL_X = 4


class FrameCountCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv3d(1, 8, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(2, 8),
            nn.GELU(),

            nn.Conv3d(8, 16, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, 16),
            nn.GELU(),

            nn.Conv3d(16, 24, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, 24),
            nn.GELU(),

            nn.AdaptiveAvgPool3d(1),
        )

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(24, 24),
            nn.GELU(),
            nn.Linear(24, 1),
            nn.Softplus(),
        )

    def forward(self, x):
        x = self.features(x)
        return self.head(x).squeeze()


def frame_sort_key(path):
    try:
        return int(path.stem)
    except ValueError:
        return path.stem


def get_frame_files(sample_dir):
    files = sorted(
        sample_dir.glob("*.pt"),
        key=frame_sort_key,
    )

    if len(files) != NUM_FRAMES:
        raise RuntimeError(
            f"{sample_dir.name}: expected {NUM_FRAMES} frames, "
            f"found {len(files)}"
        )

    return files


def load_frame(path):
    data = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    if isinstance(data, dict):
        for key in ("image", "data", "volume", "tensor"):
            if key in data:
                data = data[key]
                break
        else:
            raise RuntimeError(
                f"Could not find image tensor in {path}. "
                f"Keys: {list(data.keys())}"
            )

    x = torch.as_tensor(data).float()

    if x.ndim == 4 and x.shape[0] == 1:
        x = x[0]

    if x.ndim != 3:
        raise RuntimeError(
            f"{path}: expected [Z,Y,X], got {tuple(x.shape)}"
        )

    if not torch.isfinite(x).all():
        raise RuntimeError(
            f"{path}: frame contains NaN/Inf values"
        )

    return x.contiguous()


def downsample_frame(x):
    # CPU average pooling: [Z,Y,X] -> [32,64,64].
    # This happens before the tensor ever reaches the GPU.
    x = x.unsqueeze(0).unsqueeze(0)
    x = F.avg_pool3d(
        x,
        kernel_size=(POOL_Z, POOL_Y, POOL_X),
        stride=(POOL_Z, POOL_Y, POOL_X),
    )
    return x.squeeze(0)


def load_estimated_count(graph_path):
    graph = torch.load(
        graph_path,
        map_location="cpu",
        weights_only=False,
    )
    estimated = graph.get(
        "estimated_number_of_nodes",
        None,
    )
    return float(estimated) if estimated is not None else None


def log_ratio_loss(pred, target):
    log_pred = torch.log(pred.clamp_min(1e-3))
    log_target = torch.log(target.clamp_min(1e-3))
    return F.smooth_l1_loss(
        log_pred,
        log_target,
        beta=0.1,
    )


def gpu_sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(
        args.device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    )

    image_dir = Path(args.image_dir)
    graph_dir = Path(args.graph_dir)
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    samples = []

    for graph_path in sorted(graph_dir.glob("*.pt")):
        estimated = load_estimated_count(graph_path)

        if estimated is None:
            continue

        sample_dir = image_dir / graph_path.stem

        if not sample_dir.is_dir():
            continue

        samples.append({
            "name": graph_path.stem,
            "image_dir": sample_dir,
            "target": estimated,
        })

    if not samples:
        raise RuntimeError(
            "No samples with estimated_number_of_nodes were found."
        )

    model = FrameCountCNN().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    print(f"Samples:           {len(samples)}")
    print(f"Frames per sample: {NUM_FRAMES}")
    print(f"Device:            {device}")
    print(
        f"Model parameters:  "
        f"{sum(p.numel() for p in model.parameters()):,}"
    )
    print(
        f"Frame input:       "
        f"[64,256,256] -> [32,64,64]"
    )
    print("AMP:               False")
    print("CUDA sync:         True")

    start_epoch = 0
    best_loss = float("inf")

    if args.resume:
        print(f"Loading checkpoint: {args.resume}")

        saved = torch.load(
            args.resume,
            map_location=device,
            weights_only=False,
        )

        model.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(
            saved["optimizer_state_dict"]
        )

        start_epoch = saved.get("epoch", 0)
        best_loss = saved.get(
            "best_loss",
            float("inf"),
        )

        print(
            f"Resuming from epoch {start_epoch} | "
            f"best loss {best_loss:.6f}"
        )

    for epoch in range(start_epoch, args.epochs):
        model.train()

        shuffled_samples = samples.copy()
        random.shuffle(shuffled_samples)

        epoch_loss = 0.0
        epoch_abs_error = 0.0
        epoch_target = 0.0
        epoch_prediction = 0.0

        print()
        print("=" * 90)
        print(f"EPOCH {epoch + 1}/{args.epochs}")
        print("=" * 90)

        for sample_idx, sample in enumerate(
            shuffled_samples,
            1,
        ):
            frame_files = get_frame_files(
                sample["image_dir"]
            )

            target = torch.tensor(
                sample["target"],
                dtype=torch.float32,
                device=device,
            )

            # ---------------------------------------------------------
            # PASS 1:
            # Entire sample is evaluated without autograd.
            # Only one downsampled frame is on the GPU at a time.
            # ---------------------------------------------------------
            total_pred = torch.zeros(
                (),
                dtype=torch.float32,
                device=device,
            )

            with torch.inference_mode():
                for frame_path in frame_files:
                    frame = load_frame(frame_path)
                    frame = downsample_frame(frame)

                    frame = frame.to(
                        device=device,
                        non_blocking=True,
                    )

                    frame_pred = model(frame)
                    total_pred.add_(
                        frame_pred.float()
                    )

                    del frame
                    del frame_pred

            gpu_sync(device)

            # ---------------------------------------------------------
            # Compute dL/dS where S = sum(frame_predictions).
            # ---------------------------------------------------------
            S = total_pred.detach().requires_grad_(True)
            loss = log_ratio_loss(S, target)

            dL_dS = torch.autograd.grad(
                loss,
                S,
            )[0].detach()

            if not torch.isfinite(dL_dS):
                print(
                    f"[WARN] non-finite dL/dS for "
                    f"{sample['name']} — skipping"
                )

                del S
                del loss
                del dL_dS
                del total_pred
                del target

                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

                continue

            # ---------------------------------------------------------
            # PASS 2:
            # One frame at a time, one computation graph at a time.
            #
            # This gives:
            # dL/dtheta =
            # dL/dS * sum(d(frame_prediction)/dtheta)
            #
            # which is the same gradient as the original 100-frame
            # graph, without retaining all 100 graphs.
            # ---------------------------------------------------------
            optimizer.zero_grad(
                set_to_none=True
            )

            for frame_path in frame_files:
                frame = load_frame(frame_path)
                frame = downsample_frame(frame)

                frame = frame.to(
                    device=device,
                    non_blocking=True,
                )

                pred_i = model(frame)

                pred_i.backward(dL_dS)

                del frame
                del pred_i

            gpu_sync(device)

            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    args.grad_clip,
                )

            optimizer.step()

            gpu_sync(device)

            pred_value = float(
                total_pred.detach()
            )
            target_value = float(target)

            loss_value = float(
                loss.detach()
            )

            absolute_error = abs(
                pred_value - target_value
            )

            epoch_loss += loss_value
            epoch_abs_error += absolute_error
            epoch_target += target_value
            epoch_prediction += pred_value

            if (
                sample_idx % args.print_every == 0
                or sample_idx == 1
                or sample_idx == len(shuffled_samples)
            ):
                avg_frame_pred = (
                    pred_value / NUM_FRAMES
                )

                if device.type == "cuda":
                    allocated = (
                        torch.cuda.memory_allocated(device)
                        / 1024**2
                    )
                    reserved = (
                        torch.cuda.memory_reserved(device)
                        / 1024**2
                    )
                    peak = (
                        torch.cuda.max_memory_allocated(device)
                        / 1024**2
                    )
                    memory_text = (
                        f" | GPU {allocated:.0f}/"
                        f"{reserved:.0f} MB | "
                        f"peak {peak:.0f} MB"
                    )
                    torch.cuda.reset_peak_memory_stats(
                        device
                    )
                else:
                    memory_text = ""

                print(
                    f"sample {sample_idx:4d}/"
                    f"{len(shuffled_samples)} | "
                    f"{sample['name']} | "
                    f"target {target_value:8.1f} | "
                    f"pred {pred_value:8.1f} | "
                    f"error "
                    f"{pred_value - target_value:+8.1f} | "
                    f"avg/frame {avg_frame_pred:6.2f} | "
                    f"loss {loss_value:.6f}"
                    f"{memory_text}"
                )

            del S
            del loss
            del dL_dS
            del total_pred
            del target

            gc.collect()

            if device.type == "cuda":
                torch.cuda.empty_cache()

        n = len(shuffled_samples)

        avg_loss = epoch_loss / n
        avg_abs_error = epoch_abs_error / n
        avg_target = epoch_target / n
        avg_prediction = epoch_prediction / n

        print()
        print(f"Epoch {epoch + 1} summary")
        print(
            f"  average loss:       {avg_loss:.6f}"
        )
        print(
            f"  average target:     {avg_target:.2f}"
        )
        print(
            f"  average prediction: {avg_prediction:.2f}"
        )
        print(
            f"  average abs error:  {avg_abs_error:.2f}"
        )

        checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_loss": best_loss,
            "args": vars(args),
        }

        latest_path = (
            ckpt_dir / "checkpoint_latest.pt"
        )

        torch.save(
            checkpoint,
            latest_path,
        )
        print(f"Saved: {latest_path}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            checkpoint["best_loss"] = best_loss

            best_path = (
                ckpt_dir / "checkpoint_best.pt"
            )

            torch.save(
                checkpoint,
                best_path,
            )

            print(
                f"New best | loss {best_loss:.6f}"
            )
            print(f"Saved: {best_path}")

        epoch_path = (
            ckpt_dir
            / f"checkpoint_epoch_{epoch + 1}.pt"
        )

        torch.save(
            checkpoint,
            epoch_path,
        )

        print(f"Saved: {epoch_path}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image-dir",
        type=str,
        default=DEFAULT_IMAGE_DIR,
    )
    parser.add_argument(
        "--graph-dir",
        type=str,
        default=DEFAULT_GRAPH_DIR,
    )
    parser.add_argument(
        "--ckpt-dir",
        type=str,
        default=DEFAULT_CKPT_DIR,
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--print-every",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
