"""
Estimate a per-frame node (cell) count from the single whole-sample
`estimated_number_of_nodes` value stored in each graph .pt file.

Method: for each frame, count bright local-maxima ("blobs") in the already
normalized image, then distribute the known total across frames in
proportion to each frame's blob count:

    estimated_nodes_t = total_estimate * (patches_t / sum(patches))

This is a proxy, not ground truth -- good enough to get a sensible per-frame
weighting, not to trust as exact.

Requires: pip install scipy scikit-image
"""

from pathlib import Path
import re
import gc

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from skimage.feature import peak_local_max


IMAGE_DIR = Path(r"C:\biotrack\biohub-cell-tracking-pt-normalized")
GRAPH_DIR = Path(r"C:\biotrack\biohub-cell-tracking-pt-graphs")
OUTPUT_DIR = Path(r"C:\biotrack\biohub-cell-tracking-pt-node-estimates")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Physical radius (micrometers) used to build the local-maxima footprint and
# the smoothing sigma -- roughly half a typical nucleus diameter. Tune this
# against one real frame (see the snippet at the bottom of this file) before
# trusting the counts on the full dataset.
BLOB_RADIUS_UM = 2.0
THRESH_PERCENTILE = 95.0

FRAME_RE = re.compile(r"_(\d+)\.pt$")


def frame_number(path):
    return int(FRAME_RE.search(path.name).group(1))


def count_peaks(frame_np, voxel_size_um):
    vz, vy, vx = voxel_size_um["z"], voxel_size_um["y"], voxel_size_um["x"]

    # Anisotropic sigma so the smoothing covers the same *physical* radius
    # in all 3 axes, even though your Z voxels (1.625 um) are ~4x coarser
    # than Y/X (0.40625 um).
    sigma = (
        BLOB_RADIUS_UM / vz / 2,
        BLOB_RADIUS_UM / vy / 2,
        BLOB_RADIUS_UM / vx / 2,
    )
    smoothed = gaussian_filter(frame_np, sigma=sigma)

    sz = max(1, round(BLOB_RADIUS_UM / vz))
    sy = max(1, round(BLOB_RADIUS_UM / vy))
    sx = max(1, round(BLOB_RADIUS_UM / vx))
    footprint = np.ones((2 * sz + 1, 2 * sy + 1, 2 * sx + 1), dtype=bool)

    # Adaptive per-frame threshold rather than a fixed value, since overall
    # brightness can still vary frame to frame after normalization.
    thresh = np.percentile(smoothed, THRESH_PERCENTILE)

    peaks = peak_local_max(
        smoothed,
        footprint=footprint,
        threshold_abs=thresh,
        exclude_border=False,
    )
    return len(peaks)


dataset_dirs = sorted(d for d in IMAGE_DIR.iterdir() if d.is_dir())
print(f"Found {len(dataset_dirs)} datasets")

for ds_idx, dataset_dir in enumerate(dataset_dirs, 1):
    dataset_name = dataset_dir.name
    output_path = OUTPUT_DIR / f"{dataset_name}.pt"

    print(f"\n[{ds_idx}/{len(dataset_dirs)}] {dataset_name}")

    if output_path.exists():
        print("    Already exists, skipping")
        continue

    graph_path = GRAPH_DIR / f"{dataset_name}.pt"
    if not graph_path.exists():
        print(f"    No graph file at {graph_path}, skipping")
        continue

    graph_data = torch.load(graph_path, weights_only=False)
    total_estimate = graph_data.get("estimated_number_of_nodes")

    if total_estimate is None:
        print("    No estimated_number_of_nodes in graph file, skipping")
        continue

    frame_files = sorted(dataset_dir.glob(f"{dataset_name}_*.pt"), key=frame_number)

    if not frame_files:
        print("    No frame files found, skipping")
        continue

    print(f"    {len(frame_files)} frames, total estimate = {total_estimate}")

    frame_numbers = []
    patch_counts = []

    for fpath in frame_files:
        fnum = frame_number(fpath)

        print(f"    frame {fnum}/{len(frame_files)}: reading", flush=True)

        frame_data = torch.load(fpath, weights_only=False)

        frame_np = frame_data["image"].numpy()
        voxel_size_um = frame_data["voxel_size_um"]

        n_peaks = count_peaks(frame_np, voxel_size_um)

        frame_numbers.append(fnum)
        patch_counts.append(n_peaks)

        print(f"    frame {fnum}/{len(frame_files)}: {n_peaks} patches", flush=True)

        del frame_data, frame_np
        gc.collect()

    patch_counts = np.array(patch_counts, dtype=np.float64)

    if patch_counts.sum() == 0:
        print("    All patch counts are zero, cannot distribute -- skipping")
        continue

    per_frame_estimate = total_estimate * (patch_counts / patch_counts.sum())

    out_data = {
        "dataset": dataset_name,
        "frame_numbers": torch.tensor(frame_numbers, dtype=torch.long),
        "patch_counts": torch.tensor(patch_counts, dtype=torch.float32),
        "estimated_nodes_per_frame": torch.tensor(per_frame_estimate, dtype=torch.float32),
        "estimated_number_of_nodes_total": total_estimate,
        "method": "gaussian_smooth_peak_local_max",
        "blob_radius_um": BLOB_RADIUS_UM,
        "threshold_percentile": THRESH_PERCENTILE,
    }

    torch.save(out_data, output_path)
    print(f"    saved: {output_path}")

print("\nDone!")


# --------------------------------------------------------------------------
# To tune BLOB_RADIUS_UM / THRESH_PERCENTILE against one real frame first:
#
#   import torch
#   d = torch.load(r"C:\biotrack\biohub-cell-tracking-pt-normalized\<dataset>\<dataset>_1.pt", weights_only=False)
#   n = count_peaks(d["image"].numpy(), d["voxel_size_um"])
#   print(n)
#
# and compare `n` against a rough eyeballed cell count in that frame
# (e.g. a max-intensity projection viewed in napari or matplotlib).
# --------------------------------------------------------------------------