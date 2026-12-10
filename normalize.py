from pathlib import Path
import gc
import os

import numpy as np
import torch


INPUT_DIR = Path(
    r"biohub-cell-tracking-pt"
)

OUTPUT_DIR = Path(
    r"biohub-cell-tracking-pt-normalized"
)

P_LOW = 0.01
P_HIGH = 0.995


def is_already_normalized(data):
    norm = data.get("normalization")

    if not isinstance(norm, dict):
        return False

    return (
        data["image"].dtype == torch.float32
        and norm.get("method") == "per_frame_percentile"
        and norm.get("low_percentile") == P_LOW * 100.0
        and norm.get("high_percentile") == P_HIGH * 100.0
    )


def normalize_frame(frame):
    frame_np = frame.numpy().astype(
        np.float32,
        copy=True
    )

    low, high = np.percentile(
        frame_np,
        [P_LOW * 100.0, P_HIGH * 100.0]
    )

    scale = high - low

    if scale <= 0:
        frame_np.fill(0.0)
    else:
        np.subtract(frame_np, low, out=frame_np)
        np.divide(frame_np, scale, out=frame_np)
        np.clip(frame_np, 0.0, 1.0, out=frame_np)

    return torch.from_numpy(frame_np)


files = sorted(INPUT_DIR.glob("*.pt"))

print(f"Found {len(files)} source files")

for file_idx, pt_path in enumerate(files, 1):

    dataset_name = pt_path.stem

    output_dir = OUTPUT_DIR / dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[{file_idx}/{len(files)}] {dataset_name}")

    data = torch.load(
        pt_path,
        weights_only=False,
        mmap=True,
    )

    image = data["image"]

    T, Z, Y, X = image.shape

    already_normalized = is_already_normalized(data)

    if already_normalized:
        print("    Source is already normalized")
        print("    Splitting only")
    else:
        print("    Source is uint16")
        print("    Normalizing each frame")

    success = True

    for t in range(T):

        frame_number = t + 1

        output_path = (
            output_dir /
            f"{dataset_name}_{frame_number}.pt"
        )

        if output_path.exists():
            print(
                f"    frame {frame_number}/100 already exists"
            )
            continue

        print(
            f"    frame {frame_number}/100: reading",
            flush=True
        )

        frame = image[t]

        if already_normalized:
            # Make a standalone small tensor
            frame_out = torch.tensor(
                frame,
                dtype=torch.float32
            )
        else:
            frame_out = normalize_frame(frame)

        print(
            f"    frame {frame_number}/100: saving",
            flush=True
        )

        frame_data = {
            "image": frame_out,
            "dataset": dataset_name,
            "frame": t,
            "axis_order": ("z", "y", "x"),
            "voxel_size_um": {
                "z": 1.625,
                "y": 0.40625,
                "x": 0.40625,
            },
            "normalization": data.get(
                "normalization",
                {
                    "method": "per_frame_percentile",
                    "low_percentile": P_LOW * 100.0,
                    "high_percentile": P_HIGH * 100.0,
                    "output_range": [0.0, 1.0],
                }
            ),
        }

        torch.save(
            frame_data,
            output_path
        )

        print(
            f"    frame {frame_number}/100: saved",
            flush=True
        )

        del frame
        del frame_out
        del frame_data

        gc.collect()

    # --------------------------------------------------
    # Verify ALL frames
    # --------------------------------------------------

    if success:
        missing = []

        for t in range(1, T + 1):
            p = (
                output_dir /
                f"{dataset_name}_{t}.pt"
            )

            if not p.exists():
                missing.append(p)

        if missing:
            print(
                f"    Missing {len(missing)} frame files"
            )
            print(
                "    Original NOT deleted"
            )
        else:
            print(
                "    All 100 frame files created"
            )

            del image
            del data
            gc.collect()

            os.remove(pt_path)

            print(
                f"    Deleted source: {pt_path.name}"
            )


print("\nDone!")