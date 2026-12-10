from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch


THRESHOLDS_UM = (5.0, 10.0, 15.0, 20.0)
VOXEL_SIZE_UM = (1.625, 0.40625, 0.40625)  # z, y, x


def count_pairs_within_thresholds(coords_zyx: torch.Tensor):
    """Count each unordered same-frame node pair exactly once."""
    n = coords_zyx.shape[0]
    total_pairs = n * (n - 1) // 2
    counts = {threshold: 0 for threshold in THRESHOLDS_UM}

    if n < 2:
        return total_pairs, counts

    scale = torch.tensor(VOXEL_SIZE_UM, dtype=torch.float32)
    coords_um = coords_zyx.float() * scale

    # torch.pdist gives every unique unordered pair (i < j) exactly once.
    distances = torch.pdist(coords_um, p=2)

    for threshold in THRESHOLDS_UM:
        counts[threshold] = int((distances < threshold).sum().item())

    return total_pairs, counts


def main():
    parser = argparse.ArgumentParser(
        description="Statistics of same-frame GT node-pair distances."
    )
    parser.add_argument(
        "--graph-root",
        default=r"C:\biotrack\biohub-cell-tracking-pt-graphs",
    )
    parser.add_argument(
        "--output",
        default="node_pair_distance_stats.csv",
    )
    parser.add_argument(
        "--summary-output",
        default="node_pair_distance_summary.txt",
    )
    args = parser.parse_args()

    graph_root = Path(args.graph_root)
    graph_files = sorted(graph_root.glob("*.pt"))
    if not graph_files:
        raise RuntimeError(f"No .pt graph files found under {graph_root}")

    global_total_pairs = 0
    global_counts = {threshold: 0 for threshold in THRESHOLDS_UM}
    frame_rows = []
    total_samples = 0
    total_frames = 0

    for graph_path in graph_files:
        graph = torch.load(graph_path, map_location="cpu", weights_only=False)

        required = ("node_t", "node_z", "node_y", "node_x")
        missing = [k for k in required if k not in graph]
        if missing:
            print(f"Skipping {graph_path.name}: missing {missing}")
            continue

        node_t = torch.as_tensor(graph["node_t"])
        node_z = torch.as_tensor(graph["node_z"])
        node_y = torch.as_tensor(graph["node_y"])
        node_x = torch.as_tensor(graph["node_x"])

        sample_name = graph_path.stem
        total_samples += 1

        unique_frames = torch.unique(node_t, sorted=True)

        for frame in unique_frames.tolist():
            mask = node_t == frame
            coords = torch.stack(
                [node_z[mask], node_y[mask], node_x[mask]], dim=1
            )

            total_pairs, counts = count_pairs_within_thresholds(coords)
            global_total_pairs += total_pairs
            for threshold in THRESHOLDS_UM:
                global_counts[threshold] += counts[threshold]

            n_nodes = int(coords.shape[0])
            total_frames += 1

            row = {
                "sample_name": sample_name,
                "frame": int(frame),
                "num_nodes": n_nodes,
                "total_pairs": total_pairs,
            }
            for threshold in THRESHOLDS_UM:
                key = f"pairs_lt_{int(threshold)}um"
                pct_key = f"percent_of_all_pairs_lt_{int(threshold)}um"
                row[key] = counts[threshold]
                row[pct_key] = (
                    100.0 * counts[threshold] / total_pairs
                    if total_pairs else 0.0
                )

            frame_rows.append(row)

            print(
                f"{sample_name} frame {int(frame):3d}: "
                f"nodes={n_nodes:4d}, pairs={total_pairs:6d}, "
                f"<5={counts[5.0]:5d}, <10={counts[10.0]:5d}, "
                f"<15={counts[15.0]:5d}, <20={counts[20.0]:5d}"
            )

    if global_total_pairs == 0:
        raise RuntimeError("No same-frame node pairs were found.")

    fieldnames = [
        "sample_name", "frame", "num_nodes", "total_pairs",
        "pairs_lt_5um", "percent_of_all_pairs_lt_5um",
        "pairs_lt_10um", "percent_of_all_pairs_lt_10um",
        "pairs_lt_15um", "percent_of_all_pairs_lt_15um",
        "pairs_lt_20um", "percent_of_all_pairs_lt_20um",
    ]

    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(frame_rows)

    global_percent = {
        threshold: 100.0 * global_counts[threshold] / global_total_pairs
        for threshold in THRESHOLDS_UM
    }

    frames_with_threshold = {
        threshold: sum(
            row[f"pairs_lt_{int(threshold)}um"] > 0
            for row in frame_rows
        )
        for threshold in THRESHOLDS_UM
    }

    with open(args.summary_output, "w") as f:
        f.write("SAME-FRAME GT NODE PAIR DISTANCE STATISTICS\n")
        f.write("=" * 55 + "\n\n")
        f.write(f"Graph folder: {graph_root}\n")
        f.write(f"Samples analyzed: {total_samples}\n")
        f.write(f"Frames analyzed:  {total_frames}\n")
        f.write(
            f"Total same-frame unordered pairs: {global_total_pairs}\n\n"
        )

        f.write("GLOBAL PAIR COUNTS\n")
        f.write("-" * 55 + "\n")
        for threshold in THRESHOLDS_UM:
            f.write(
                f"< {threshold:g} um: {global_counts[threshold]:,} pairs  "
                f"({global_percent[threshold]:.4f}% of all same-frame pairs)\n"
            )

        f.write("\nFRAMES CONTAINING AT LEAST ONE SUCH PAIR\n")
        f.write("-" * 55 + "\n")
        for threshold in THRESHOLDS_UM:
            f.write(
                f"< {threshold:g} um: {frames_with_threshold[threshold]:,} / "
                f"{total_frames:,} frames  "
                f"({100.0 * frames_with_threshold[threshold] / total_frames:.2f}%)\n"
            )

    print("\n" + "=" * 55)
    print("GLOBAL RESULTS")
    print("=" * 55)
    print(f"Samples analyzed: {total_samples}")
    print(f"Frames analyzed:  {total_frames}")
    print(f"Total same-frame unordered pairs: {global_total_pairs:,}\n")
    for threshold in THRESHOLDS_UM:
        print(
            f"< {threshold:g} um: {global_counts[threshold]:,} pairs "
            f"({global_percent[threshold]:.4f}%)"
        )

    print("\nFrames with at least one pair:")
    for threshold in THRESHOLDS_UM:
        print(
            f"< {threshold:g} um: {frames_with_threshold[threshold]:,}/"
            f"{total_frames:,} "
            f"({100.0 * frames_with_threshold[threshold] / total_frames:.2f}%)"
        )

    print(f"\nPer-frame CSV: {args.output}")
    print(f"Summary:       {args.summary_output}")


if __name__ == "__main__":
    main()
