"""
Post-process the per-frame node estimates already saved by
estimate_nodes_per_frame.py: flag frames whose raw patch count is way out of
line with its neighbors (imaging artifacts, normalization amplifying noise
in a low-signal frame, etc.), and recompute the per-frame estimate using a
median-smoothed patch count so one bad frame doesn't grab a wildly
disproportionate share of the dataset's total.

Cheap: reuses the already-computed patch_counts, no need to re-run blob
detection on the images.

Requires: pip install scipy
"""

from pathlib import Path
import csv

import numpy as np
import torch
from scipy.ndimage import median_filter


NODE_ESTIMATE_DIR = Path(r"C:\biotrack\biohub-cell-tracking-pt-node-estimates")
OUTPUT_DIR = Path(r"C:\biotrack\biohub-cell-tracking-pt-node-estimates-smoothed")
REPORT_PATH = Path(r"C:\biotrack\node_estimate_anomalies.csv")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Window needs to be wider than the longest run of consecutive bad frames
# you expect, or the median itself gets contaminated by the anomaly. 11
# frames caught a 4-frame-wide spike cleanly in testing; widen it if you see
# anomalies that span more consecutive frames than that.
MEDIAN_WINDOW = 11
FLAG_RATIO = 1.5  # flag a frame if its raw count is >1.5x or <1/1.5x its local median

files = sorted(NODE_ESTIMATE_DIR.glob("*.pt"))
print(f"Scanning {len(files)} datasets")

flagged_rows = []

for f_idx, fpath in enumerate(files, 1):
    d = torch.load(fpath, weights_only=False)
    dataset_name = d["dataset"]
    total = d["estimated_number_of_nodes_total"]
    frame_numbers = d["frame_numbers"].numpy()
    raw_counts = d["patch_counts"].numpy().astype(np.float64)

    print(f"[{f_idx}/{len(files)}] {dataset_name}")

    if len(raw_counts) < MEDIAN_WINDOW:
        smoothed_counts = raw_counts.copy()
    else:
        smoothed_counts = median_filter(raw_counts, size=MEDIAN_WINDOW, mode="nearest")

    ratio = np.divide(
        raw_counts, smoothed_counts,
        out=np.ones_like(raw_counts),
        where=smoothed_counts > 0,
    )
    bad = np.where((ratio > FLAG_RATIO) | (ratio < 1 / FLAG_RATIO))[0]

    for idx in bad:
        print(
            f"    frame {int(frame_numbers[idx])}: {int(raw_counts[idx])} patches "
            f"(local median ~{smoothed_counts[idx]:.0f}) -- FLAGGED"
        )
        flagged_rows.append({
            "dataset": dataset_name,
            "frame": int(frame_numbers[idx]),
            "raw_patch_count": int(raw_counts[idx]),
            "local_median": round(float(smoothed_counts[idx]), 1),
        })

    if smoothed_counts.sum() == 0:
        print("    smoothed counts all zero, skipping")
        continue

    smoothed_estimate = total * (smoothed_counts / smoothed_counts.sum())

    out_data = dict(d)
    out_data["patch_counts_raw"] = torch.tensor(raw_counts, dtype=torch.float32)
    out_data["patch_counts_smoothed"] = torch.tensor(smoothed_counts, dtype=torch.float32)
    out_data["estimated_nodes_per_frame_raw"] = d["estimated_nodes_per_frame"]
    out_data["estimated_nodes_per_frame"] = torch.tensor(smoothed_estimate, dtype=torch.float32)
    out_data["flagged_frame_indices"] = torch.tensor(bad, dtype=torch.long)
    out_data["median_filter_window"] = MEDIAN_WINDOW

    torch.save(out_data, OUTPUT_DIR / fpath.name)

if flagged_rows:
    with open(REPORT_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset", "frame", "raw_patch_count", "local_median"])
        writer.writeheader()
        writer.writerows(flagged_rows)
    print(f"\n{len(flagged_rows)} suspicious frames written to {REPORT_PATH}")
else:
    print("\nNo suspicious frames found")

print("Done!")