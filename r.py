from pathlib import Path
import csv
import math
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment

GRAPH_DIR = Path(r"C:\biotrack\biohub-cell-tracking-pt-graphs")
PRED_DIR = Path(r"C:\biotrack\biohub-cell-tracking-predictions")
OUT_DIR = Path(r"C:\biotrack\biohub-prediction-comparison")

NUM_FRAMES = 100
MATCH_RADIUS_UM = 7.0
VOXEL = torch.tensor([0.40625, 0.40625, 1.625])  # x,y,z


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def frame_idx(t, f):
    return torch.where(t.long() == f)[0]


def gt_xyz(g, f):
    i = frame_idx(g["node_t"], f)
    if len(i) == 0:
        return torch.empty((0, 3))
    return torch.stack(
        [g["node_x"][i], g["node_y"][i], g["node_z"][i]], 1
    ).float()


def pred_xyz(p, f):
    i = frame_idx(p["t"], f)
    if len(i) == 0:
        return torch.empty((0, 3)), torch.empty(0)
    xyz = torch.stack(
        [p["x"][i], p["y"][i], p["z"][i]], 1
    ).float()
    return xyz, p["confidence"][i].float()


def match_nodes(pred, gt):
    if len(pred) == 0 or len(gt) == 0:
        return []

    d = torch.cdist(
        pred * VOXEL,
        gt * VOXEL,
    ).numpy()

    cost = np.where(
        d <= MATCH_RADIUS_UM,
        d,
        MATCH_RADIUS_UM * 10 + d,
    )

    pi, gi = linear_sum_assignment(cost)

    return [
        (int(p), int(g), float(d[p, g]))
        for p, g in zip(pi, gi)
        if d[p, g] <= MATCH_RADIUS_UM
    ]


def safe_div(a, b):
    return a / b if b else 0.0


def corr(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def log_loss(pred, target):
    pred = torch.tensor(max(float(pred), 1e-3))
    target = torch.tensor(max(float(target), 1e-3))
    return float(
        F.smooth_l1_loss(
            torch.log(pred),
            torch.log(target),
            beta=0.1,
        )
    )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    graphs = {p.stem: p for p in GRAPH_DIR.glob("*.pt")}
    preds = {p.stem: p for p in PRED_DIR.glob("*.pt")}
    names = sorted(set(graphs) & set(preds))

    print(f"Graph files:       {len(graphs)}")
    print(f"Prediction files:  {len(preds)}")
    print(f"Common samples:    {len(names)}")
    print()

    sample_rows = []
    frame_rows = []

    est_all = []
    gt_all = []
    pred_all = []

    total_est = total_gt = total_pred = 0
    total_tp = total_fp = total_fn = 0

    all_dist = []
    all_tp_conf = []
    all_fp_conf = []

    for n, name in enumerate(names, 1):
        g = load(graphs[name])
        p = load(preds[name])

        estimated = g.get("estimated_number_of_nodes")
        if estimated is None:
            continue
        estimated = float(estimated)

        actual = int(len(g["node_t"]))
        predicted = int(len(p["t"]))

        sample_tp = sample_fp = sample_fn = 0
        sample_dist = []
        sample_tp_conf = []
        sample_fp_conf = []

        for f in range(NUM_FRAMES):
            gx = gt_xyz(g, f)
            px, conf = pred_xyz(p, f)

            gt_count = len(gx)
            pred_count = len(px)

            matches = match_nodes(px, gx)
            tp = len(matches)
            fp = pred_count - tp
            fn = gt_count - tp

            sample_tp += tp
            sample_fp += fp
            sample_fn += fn

            matched_pred = set()

            for pi, gi, d in matches:
                matched_pred.add(pi)
                sample_dist.append(d)
                sample_tp_conf.append(float(conf[pi]))

            for pi in range(pred_count):
                if pi not in matched_pred:
                    sample_fp_conf.append(float(conf[pi]))

            frame_error = pred_count - gt_count

            frame_rows.append({
                "sample": name,
                "frame": f,
                "gt_count": gt_count,
                "pred_count": pred_count,
                "count_error": frame_error,
                "abs_count_error": abs(frame_error),
                "matched": tp,
                "missed": fn,
                "matched percentage": safe_div(tp, tp + fn),
                "mean_match_distance_um":
                    float(np.mean([x[2] for x in matches]))
                    if matches else 0.0,
            })

        precision = safe_div(
            sample_tp, sample_tp + sample_fp
        )
        recall = safe_div(
            sample_tp, sample_tp + sample_fn
        )
        f1 = safe_div(
            2 * sample_tp,
            2 * sample_tp + sample_fp + sample_fn
        )

        sample_frame_rows = [
            r for r in frame_rows if r["sample"] == name
        ]

        gt_frames = np.array(
            [r["gt_count"] for r in sample_frame_rows],
            dtype=float,
        )
        pred_frames = np.array(
            [r["pred_count"] for r in sample_frame_rows],
            dtype=float,
        )

        frame_err = pred_frames - gt_frames

        sample_rows.append({
            "sample": name,
            "estimated_n": estimated,
            "actual_gt_n": actual,
            "predicted_n": predicted,

            "pred_minus_estimated": predicted - estimated,
            "abs_error_vs_estimated": abs(predicted - estimated),
            "relative_error_vs_estimated":
                abs(predicted - estimated) / max(estimated, 1),

            "pred_minus_actual": predicted - actual,
            "abs_error_vs_actual": abs(predicted - actual),
            "relative_error_vs_actual":
                abs(predicted - actual) / max(actual, 1),

            "log_smooth_l1_vs_estimated":
                log_loss(predicted, estimated),
            "log_smooth_l1_vs_actual":
                log_loss(predicted, actual),

            "frame_mae": float(np.mean(np.abs(frame_err))),
            "frame_rmse": float(np.sqrt(np.mean(frame_err ** 2))),
            "frame_bias": float(np.mean(frame_err)),

            "tp": sample_tp,
            "fp": sample_fp,
            "fn": sample_fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,

            "mean_match_distance_um":
                float(np.mean(sample_dist))
                if sample_dist else 0.0,
            "median_match_distance_um":
                float(np.median(sample_dist))
                if sample_dist else 0.0,
            "max_match_distance_um":
                float(np.max(sample_dist))
                if sample_dist else 0.0,

            "mean_tp_confidence":
                float(np.mean(sample_tp_conf))
                if sample_tp_conf else 0.0,
            "mean_fp_confidence":
                float(np.mean(sample_fp_conf))
                if sample_fp_conf else 0.0,
        })

        est_all.append(estimated)
        gt_all.append(actual)
        pred_all.append(predicted)

        total_est += int(estimated)
        total_gt += actual
        total_pred += predicted

        total_tp += sample_tp
        total_fp += sample_fp
        total_fn += sample_fn

        all_dist.extend(sample_dist)
        all_tp_conf.extend(sample_tp_conf)
        all_fp_conf.extend(sample_fp_conf)

        print(
            f"[{n:3d}/{len(names)}] {name} | "
            f"es    t {estimated:8.0f} | "
            f"GT {actual:7d} | "
            f"pred {predicted:7d} | "
            f"matched {sample_tp:6d} | "
            f"missed {sample_fn:6d}"
        )

    if not sample_rows:
        raise RuntimeError("No usable samples found.")

    est_all = np.asarray(est_all, dtype=float)
    gt_all = np.asarray(gt_all, dtype=float)
    pred_all = np.asarray(pred_all, dtype=float)

    est_err = pred_all - est_all
    gt_err = pred_all - gt_all

    print()
    print("=" * 90)
    print("OVERALL RESULTS")
    print("=" * 90)

    print("\nNODE COUNTS")
    print(f"Estimated N total:   {total_est:,}")
    print(f"Actual GT N total:   {total_gt:,}")
    print(f"Predicted N total:   {total_pred:,}")

    print("\nESTIMATED N vs ACTUAL GT")
    e = est_all - gt_all
    print(f"Total difference:    {total_est - total_gt:+,}")
    print(f"MAE/sample:          {np.mean(np.abs(e)):.2f}")
    print(
        f"Mean relative error: "
        f"{np.mean(np.abs(e) / np.maximum(gt_all, 1)):.4f}"
    )
    print(f"Correlation:         {corr(est_all, gt_all):.4f}")

    print("\nPREDICTED N vs ESTIMATED N")
    print(f"Total difference:    {total_pred - total_est:+,}")
    print(f"MAE/sample:          {np.mean(np.abs(est_err)):.2f}")
    print(f"RMSE/sample:         {np.sqrt(np.mean(est_err**2)):.2f}")
    print(
        f"Mean abs relative:   "
        f"{np.mean(np.abs(est_err) / np.maximum(est_all, 1)):.4f}"
    )
    print(f"Correlation:         {corr(pred_all, est_all):.4f}")

    print("\nPREDICTED N vs ACTUAL GT")
    print(f"Total difference:    {total_pred - total_gt:+,}")
    print(f"MAE/sample:          {np.mean(np.abs(gt_err)):.2f}")
    print(f"RMSE/sample:         {np.sqrt(np.mean(gt_err**2)):.2f}")
    print(
        f"Mean abs relative:   "
        f"{np.mean(np.abs(gt_err) / np.maximum(gt_all, 1)):.4f}"
    )
    print(f"Correlation:         {corr(pred_all, gt_all):.4f}")

    print("\nCOUNT LOSSES")
    print(
        f"Log SmoothL1 vs estimated: "
        f"{log_loss(total_pred, total_est):.6f}"
    )
    print(
        f"Log SmoothL1 vs actual GT:  "
        f"{log_loss(total_pred, total_gt):.6f}"
    )

    print("\nNODE MATCHING @ 7 µm")
    print(f"Matched:             {total_tp:,}")
    print(f"Missed:              {total_fn:,}")

    precision = safe_div(total_tp, total_tp + total_fp)
    recall = safe_div(total_tp, total_tp + total_fn)
    f1 = safe_div(
        2 * total_tp,
        2 * total_tp + total_fp + total_fn,
    )

    print(f"Precision:           {precision:.6f}")
    print(f"Recall:              {recall:.6f}")
    print(f"F1:                  {f1:.6f}")

    if all_dist:
        print(
            f"Mean match distance: "
            f"{np.mean(all_dist):.4f} µm"
        )
        print(
            f"Median match distance: "
            f"{np.median(all_dist):.4f} µm"
        )
        print(
            f"Max match distance: "
            f"{np.max(all_dist):.4f} µm"
        )

    with open(
        OUT_DIR / "sample_comparison.csv",
        "w",
        newline="",
    ) as f:
        w = csv.DictWriter(
            f,
            fieldnames=sample_rows[0].keys(),
        )
        w.writeheader()
        w.writerows(sample_rows)

    with open(
        OUT_DIR / "frame_comparison.csv",
        "w",
        newline="",
    ) as f:
        w = csv.DictWriter(
            f,
            fieldnames=frame_rows[0].keys(),
        )
        w.writeheader()
        w.writerows(frame_rows)

    print()
    print(f"Saved: {OUT_DIR / 'sample_comparison.csv'}")
    print(f"Saved: {OUT_DIR / 'frame_comparison.csv'}")


    # ============================================================
    # VISUALIZATIONS
    # ============================================================

    # ------------------------------------------------------------
    # 1. Predicted N vs Estimated N
    # ------------------------------------------------------------
    plt.figure(figsize=(9, 7))

    plt.scatter(
        est_all,
        pred_all,
        alpha=0.7,
    )

    lims = [
        min(est_all.min(), pred_all.min()),
        max(est_all.max(), pred_all.max()),
    ]

    plt.plot(
        lims,
        lims,
        linestyle="--",
        linewidth=1.5,
        label="Perfect agreement",
    )

    plt.xlabel("Estimated Node Count")
    plt.ylabel("Predicted Node Count")
    plt.title("Predicted vs Estimated Node Count")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUT_DIR / "predicted_vs_estimated.png",
        dpi=200,
    )
    plt.close()


    # ------------------------------------------------------------
    # 2. Per-sample Recall
    # ------------------------------------------------------------
    sample_names = np.array(
        [r["sample"] for r in sample_rows]
    )

    recalls = np.array(
        [r["recall"] for r in sample_rows],
        dtype=float,
    )

    order = np.argsort(recalls)

    plt.figure(figsize=(12, 6))

    plt.plot(
        np.arange(len(recalls)),
        recalls[order],
        linewidth=1.5,
    )

    plt.scatter(
        np.arange(len(recalls)),
        recalls[order],
        s=18,
    )

    plt.xlabel("Samples (sorted by recall)")
    plt.ylabel("Recall")
    plt.title("Recall Rate Across Samples")
    plt.ylim(0, 1.05)
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        OUT_DIR / "recall_per_sample.png",
        dpi=200,
    )
    plt.close()


    # ------------------------------------------------------------
    # 3. Precision / Recall / F1 per sample
    # ------------------------------------------------------------
    precisions = np.array(
        [r["precision"] for r in sample_rows],
        dtype=float,
    )

    f1s = np.array(
        [r["f1"] for r in sample_rows],
        dtype=float,
    )

    plt.figure(figsize=(12, 6))

    x = np.arange(len(sample_rows))

    plt.plot(
        x,
        precisions,
        label="Precision",
        linewidth=1.2,
    )

    plt.plot(
        x,
        recalls,
        label="Recall",
        linewidth=1.2,
    )

    plt.plot(
        x,
        f1s,
        label="F1",
        linewidth=1.2,
    )

    plt.xlabel("Sample")
    plt.ylabel("Score")
    plt.title("Precision, Recall and F1 Across Samples")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        OUT_DIR / "precision_recall_f1_per_sample.png",
        dpi=200,
    )
    plt.close()

    print()
    print("Visualization files saved:")
    print(f"Saved: {OUT_DIR / 'predicted_vs_estimated.png'}")
    print(f"Saved: {OUT_DIR / 'recall_per_sample.png'}")
    print(
        f"Saved: {OUT_DIR / 'precision_recall_f1_per_sample.png'}"
    )

if __name__ == "__main__":
    main()