from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch


# ============================================================
# Paths and evaluation settings
# ============================================================

PREDICTION_ROOT = Path(r"C:\biotrack\biohub-cell-tracking-predictions")
GRAPH_ROOT = Path(r"C:\biotrack\biohub-cell-tracking-pt-graphs")
IMAGE_ROOT = Path(r"C:\biotrack\biohub-cell-tracking-pt-normalized")
REPORT_ROOT = Path(r"C:\biotrack\biohub-cell-tracking-comparison-report")

# Coordinates are stored as voxel indices in [z, y, x] order.
VOXEL_SIZE_UM = (1.625, 0.40625, 0.40625)
MATCH_RADIUS_UM = 7.0

# Used only for the confidence-weighted soft predicted count.
# These match ModelConfig.count_tau and count_gamma in the training code.
COUNT_TAU = 0.75
COUNT_GAMMA = 0.1


# ============================================================
# Helpers
# ============================================================

def to_numpy(value: Any, field_name: str) -> np.ndarray:
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    arr = np.asarray(value)
    if arr.dtype == object:
        raise TypeError(f"Unsupported object array in {field_name}")
    return arr


def load_pt_dict(path: Path) -> dict:
    data = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(data, dict):
        raise TypeError(f"Expected a dictionary in {path}, got {type(data).__name__}")
    return data


def load_predictions(path: Path) -> dict[str, np.ndarray]:
    data = load_pt_dict(path)
    required = ("x", "y", "z", "t")
    missing = [key for key in required if key not in data]
    if missing:
        raise KeyError(f"{path.name} is missing prediction fields: {missing}")

    pred = {
        key: to_numpy(data[key], f"prediction {key}").reshape(-1).astype(np.float64)
        for key in required
    }
    lengths = {len(v) for v in pred.values()}
    if len(lengths) != 1:
        raise ValueError(f"Prediction coordinate arrays have different lengths in {path}")

    if "confidence" in data:
        confidence = to_numpy(data["confidence"], "prediction confidence").reshape(-1).astype(np.float64)
        if len(confidence) != len(pred["x"]):
            raise ValueError(f"Confidence length does not match coordinates in {path}")
    else:
        confidence = np.full(len(pred["x"]), np.nan, dtype=np.float64)

    pred["confidence"] = confidence
    for key in required:
        if not np.isfinite(pred[key]).all():
            raise ValueError(f"Non-finite values found in prediction field {key} in {path}")
    return pred


def load_ground_truth(path: Path) -> tuple[dict[str, np.ndarray], float | None]:
    graph = load_pt_dict(path)
    required = ("node_t", "node_z", "node_y", "node_x")
    missing = [key for key in required if key not in graph]
    if missing:
        raise KeyError(f"{path.name} is missing GT fields: {missing}")

    gt = {
        "t": to_numpy(graph["node_t"], "GT node_t").reshape(-1).astype(np.float64),
        "z": to_numpy(graph["node_z"], "GT node_z").reshape(-1).astype(np.float64),
        "y": to_numpy(graph["node_y"], "GT node_y").reshape(-1).astype(np.float64),
        "x": to_numpy(graph["node_x"], "GT node_x").reshape(-1).astype(np.float64),
    }
    if len({len(v) for v in gt.values()}) != 1:
        raise ValueError(f"GT coordinate arrays have different lengths in {path}")
    if not all(np.isfinite(v).all() for v in gt.values()):
        raise ValueError(f"Non-finite GT coordinates found in {path}")

    estimated = graph.get("estimated_number_of_nodes")
    if estimated is not None:
        if torch.is_tensor(estimated):
            estimated = float(estimated.detach().cpu().item())
        else:
            estimated = float(estimated)
    return gt, estimated


def get_image_frame_ids(sample_name: str) -> list[int]:
    sample_dir = IMAGE_ROOT / sample_name
    if not sample_dir.is_dir():
        return []
    frame_ids = []
    for path in sample_dir.glob(f"{sample_name}_*.pt"):
        try:
            frame_ids.append(int(path.stem.rsplit("_", 1)[-1]))
        except ValueError:
            continue
    return sorted(set(frame_ids))


def greedy_one_to_one_match(
    pred_zyx: np.ndarray,
    gt_zyx: np.ndarray,
) -> tuple[list[float], list[int], list[int]]:
    """Match closest valid prediction/GT pairs, with each node used at most once."""
    if len(pred_zyx) == 0 or len(gt_zyx) == 0:
        return [], [], []

    scale = np.asarray(VOXEL_SIZE_UM, dtype=np.float64)
    pred_phys = pred_zyx.astype(np.float64) * scale
    gt_phys = gt_zyx.astype(np.float64) * scale
    delta = pred_phys[:, None, :] - gt_phys[None, :, :]
    distances = np.sqrt(np.sum(delta * delta, axis=2))

    pred_idx, gt_idx = np.where(distances <= MATCH_RADIUS_UM)
    if len(pred_idx) == 0:
        return [], [], []

    pair_distances = distances[pred_idx, gt_idx]
    order = np.argsort(pair_distances, kind="stable")
    used_pred: set[int] = set()
    used_gt: set[int] = set()
    matched_distances: list[float] = []
    matched_pred: list[int] = []
    matched_gt: list[int] = []

    for pair in order:
        p = int(pred_idx[pair])
        g = int(gt_idx[pair])
        if p in used_pred or g in used_gt:
            continue
        used_pred.add(p)
        used_gt.add(g)
        matched_pred.append(p)
        matched_gt.append(g)
        matched_distances.append(float(pair_distances[pair]))

    return matched_distances, matched_pred, matched_gt


def soft_count_from_confidence(confidence: np.ndarray) -> float | None:
    finite = confidence[np.isfinite(confidence)]
    if len(finite) != len(confidence):
        return None
    if len(finite) == 0:
        return 0.0
    x = np.clip((finite - COUNT_TAU) / COUNT_GAMMA, -80.0, 80.0)
    return float((1.0 / (1.0 + np.exp(-x))).sum())


def safe_ratio(a: float, b: float) -> float | None:
    return float(a / b) if b else None


def mean_or_none(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def median_or_none(values: list[float]) -> float | None:
    return float(np.median(values)) if values else None


def fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):,.{digits}f}"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    return str(value)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# Evaluation
# ============================================================

def evaluate_sample(sample_name: str, pred_path: Path, graph_path: Path) -> tuple[dict, list[dict]]:
    pred = load_predictions(pred_path)
    gt, estimated_n = load_ground_truth(graph_path)

    pred_t = np.rint(pred["t"]).astype(np.int64)
    gt_t = np.rint(gt["t"]).astype(np.int64)

    image_frames = get_image_frame_ids(sample_name)
    if image_frames:
        n_frames = len(image_frames)
        frame_source = "image frame files"
        frames = sorted(set(image_frames) | set(pred_t.tolist()) | set(gt_t.tolist()))
    else:
        frames = sorted(set(pred_t.tolist()) | set(gt_t.tolist()))
        n_frames = len(frames)
        frame_source = "prediction/GT frame IDs (fallback; empty frames may be absent)"
        print(f"  WARNING: image frames not found for {sample_name}; using observed frame IDs")

    if n_frames == 0:
        raise RuntimeError(f"Could not determine frame count for {sample_name}")

    estimated_per_frame = float(estimated_n) / n_frames if estimated_n is not None else None

    frame_rows: list[dict] = []
    distances_all: list[float] = []
    matched_confidence_all: list[float] = []
    total_matched = 0
    frames_with_gt = 0
    frames_with_predictions = 0
    frames_with_matches = 0
    total_soft_count = 0.0
    soft_count_available = True

    for frame in frames:
        p_mask = pred_t == frame
        g_mask = gt_t == frame
        p_indices = np.flatnonzero(p_mask)
        g_indices = np.flatnonzero(g_mask)

        pred_zyx = np.column_stack((pred["z"][p_mask], pred["y"][p_mask], pred["x"][p_mask]))
        gt_zyx = np.column_stack((gt["z"][g_mask], gt["y"][g_mask], gt["x"][g_mask]))

        distances, matched_pred_local, _ = greedy_one_to_one_match(pred_zyx, gt_zyx)
        n_matched = len(distances)
        total_matched += n_matched
        distances_all.extend(distances)

        frame_confidence = pred["confidence"][p_mask]
        matched_conf = [float(frame_confidence[j]) for j in matched_pred_local if np.isfinite(frame_confidence[j])]
        matched_confidence_all.extend(matched_conf)

        soft_n = soft_count_from_confidence(frame_confidence)
        if soft_n is None:
            soft_count_available = False
        else:
            total_soft_count += soft_n

        n_pred = len(p_indices)
        n_gt = len(g_indices)
        frames_with_gt += int(n_gt > 0)
        frames_with_predictions += int(n_pred > 0)
        frames_with_matches += int(n_matched > 0)

        frame_rows.append({
            "sample": sample_name,
            "frame": int(frame),
            "gt_annotated_nodes": n_gt,
            "predicted_nodes": n_pred,
            "matched_nodes": n_matched,
            "unmatched_gt": n_gt - n_matched,
            "unmatched_predictions": n_pred - n_matched,
            "estimated_target_per_frame": estimated_per_frame,
            "predicted_minus_estimated_per_frame": (
                n_pred - estimated_per_frame if estimated_per_frame is not None else None
            ),
            "soft_predicted_count": soft_n,
            "mean_match_distance_um": mean_or_none(distances),
            "median_match_distance_um": median_or_none(distances),
            "mean_matched_confidence": mean_or_none(matched_conf),
        })

    n_pred_total = len(pred_t)
    n_gt_total = len(gt_t)
    precision = safe_ratio(total_matched, n_pred_total)
    recall = safe_ratio(total_matched, n_gt_total)
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall > 0
        else None
    )

    confidence_finite = pred["confidence"][np.isfinite(pred["confidence"])]
    soft_n_total = total_soft_count if soft_count_available else None

    sample_row = {
        "sample": sample_name,
        "num_frames": n_frames,
        "frame_count_source": frame_source,
        "estimated_number_of_nodes": estimated_n,
        "estimated_nodes_per_frame": estimated_per_frame,
        "predicted_nodes": n_pred_total,
        "predicted_minus_estimated_n": (
            n_pred_total - float(estimated_n) if estimated_n is not None else None
        ),
        "predicted_as_percent_of_estimate": (
            100.0 * n_pred_total / float(estimated_n)
            if estimated_n is not None and float(estimated_n) > 0 else None
        ),
        "soft_predicted_count": soft_n_total,
        "soft_predicted_minus_estimated_n": (
            soft_n_total - float(estimated_n)
            if soft_n_total is not None and estimated_n is not None else None
        ),
        "gt_annotated_nodes": n_gt_total,
        "matched_nodes": total_matched,
        "unmatched_gt_nodes": n_gt_total - total_matched,
        "unmatched_predictions": n_pred_total - total_matched,
        "annotation_match_precision": precision,
        "annotated_gt_recall": recall,
        "f1_vs_sparse_annotations": f1,
        "mean_match_distance_um": mean_or_none(distances_all),
        "median_match_distance_um": median_or_none(distances_all),
        "mean_matched_confidence": mean_or_none(matched_confidence_all),
        "mean_prediction_confidence": mean_or_none(confidence_finite.tolist()),
        "frames_with_gt": frames_with_gt,
        "frames_with_predictions": frames_with_predictions,
        "frames_with_matches": frames_with_matches,
    }
    return sample_row, frame_rows


def build_report(
    sample_rows: list[dict],
    frame_rows: list[dict],
    missing_predictions: list[str],
    missing_graphs: list[str],
    errors: list[str],
) -> dict:
    total_gt = sum(int(r["gt_annotated_nodes"]) for r in sample_rows)
    total_pred = sum(int(r["predicted_nodes"]) for r in sample_rows)
    total_matched = sum(int(r["matched_nodes"]) for r in sample_rows)

    estimate_rows = [r for r in sample_rows if r["estimated_number_of_nodes"] is not None]
    total_estimated = sum(float(r["estimated_number_of_nodes"]) for r in estimate_rows)
    pred_on_estimated_samples = sum(int(r["predicted_nodes"]) for r in estimate_rows)

    precision = safe_ratio(total_matched, total_pred)
    recall = safe_ratio(total_matched, total_gt)
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall > 0
        else None
    )

    soft_values = [r["soft_predicted_count"] for r in sample_rows]
    soft_total = sum(float(v) for v in soft_values if v is not None) if all(v is not None for v in soft_values) else None
    soft_estimate_rows = [r for r in estimate_rows if r["soft_predicted_count"] is not None]
    soft_pred_on_estimated = sum(float(r["soft_predicted_count"]) for r in soft_estimate_rows)
    soft_estimate_total = sum(float(r["estimated_number_of_nodes"]) for r in soft_estimate_rows)

    summary = {
        "samples_compared": len(sample_rows),
        "frames_evaluated": len(frame_rows),
        "total_annotated_gt_nodes": total_gt,
        "total_predicted_nodes": total_pred,
        "total_matched_nodes": total_matched,
        "total_unmatched_gt_nodes": total_gt - total_matched,
        "total_unmatched_predictions": total_pred - total_matched,
        "annotation_match_precision": precision,
        "annotated_gt_recall": recall,
        "f1_vs_sparse_annotations": f1,
        "samples_with_estimated_n": len(estimate_rows),
        "sum_estimated_n": total_estimated,
        "predicted_nodes_on_samples_with_estimated_n": pred_on_estimated_samples,
        "predicted_minus_estimated_n_on_comparable_samples": pred_on_estimated_samples - total_estimated,
        "predicted_as_percent_of_estimated_n": (
            100.0 * pred_on_estimated_samples / total_estimated if total_estimated > 0 else None
        ),
        "soft_predicted_count_all_samples": soft_total,
        "soft_predicted_count_on_samples_with_estimated_n": soft_pred_on_estimated,
        "soft_predicted_minus_estimated_n": soft_pred_on_estimated - soft_estimate_total,
        "mean_match_distance_um": mean_or_none([float(r["mean_match_distance_um"]) for r in sample_rows if r["mean_match_distance_um"] is not None]),
        "median_of_sample_median_match_distance_um": median_or_none([float(r["median_match_distance_um"]) for r in sample_rows if r["median_match_distance_um"] is not None]),
        "mean_matched_confidence": mean_or_none([float(r["mean_matched_confidence"]) for r in sample_rows if r["mean_matched_confidence"] is not None]),
        "missing_prediction_files": missing_predictions,
        "missing_graph_files": missing_graphs,
        "errors": errors,
    }

    lines = [
        "BIOHUB PREDICTION vs GROUND-TRUTH REPORT",
        "=" * 76,
        "",
        "OVERALL COUNTS",
        "-" * 76,
        f"Samples compared:                           {fmt(summary['samples_compared'])}",
        f"Frames evaluated:                           {fmt(summary['frames_evaluated'])}",
        f"Annotated GT nodes:                         {fmt(total_gt)}",
        f"Predicted nodes:                             {fmt(total_pred)}",
        f"Matched nodes (one-to-one, within {MATCH_RADIUS_UM:g} um):   {fmt(total_matched)}",
        f"Unmatched GT annotations:                    {fmt(total_gt - total_matched)}",
        f"Unmatched predictions:                      {fmt(total_pred - total_matched)}",
        "",
        "PREDICTION vs ESTIMATED TOTAL N",
        "-" * 76,
        f"Samples with estimated N:                   {fmt(len(estimate_rows))}",
        f"Sum of estimated N:                         {fmt(total_estimated)}",
        f"Predictions on those same samples:           {fmt(pred_on_estimated_samples)}",
        f"Predicted N minus estimated N:              {fmt(pred_on_estimated_samples - total_estimated)}",
        f"Predicted N as % of estimated N:            {fmt(summary['predicted_as_percent_of_estimated_n'])}%",
        f"Confidence-weighted soft predicted N:       {fmt(soft_pred_on_estimated)}",
        f"Soft predicted N minus estimated N:         {fmt(soft_pred_on_estimated - soft_estimate_total)}",
        "",
        "MATCH QUALITY (AGAINST SPARSE ANNOTATIONS)",
        "-" * 76,
        f"Annotation-match precision:                 {fmt(precision)}",
        f"Annotated-GT recall:                        {fmt(recall)}",
        f"F1 vs sparse annotations:                   {fmt(f1)}",
        f"Mean matched distance (um; sample means):   {fmt(summary['mean_match_distance_um'])}",
        f"Median of sample median distances (um):     {fmt(summary['median_of_sample_median_match_distance_um'])}",
        f"Mean confidence of matched predictions:    {fmt(summary['mean_matched_confidence'])}",
        "",
        "SETTINGS",
        "-" * 76,
        f"Voxel size (z,y,x) um:                      {VOXEL_SIZE_UM}",
        f"Matching radius (um):                       {MATCH_RADIUS_UM}",
        f"Soft-count tau / gamma:                     {COUNT_TAU} / {COUNT_GAMMA}",
        f"Predictions:                                {PREDICTION_ROOT}",
        f"GT graphs:                                  {GRAPH_ROOT}",
        f"Image root (frame counts):                  {IMAGE_ROOT}",
        "",
        "INTERPRETATION",
        "-" * 76,
        "GT annotations are sparse. Recall is measured against annotated nodes, not all real cells.",
        "An unmatched prediction is not necessarily a false positive; it may be a real unannotated cell.",
        "The estimated N is the graph's estimated_number_of_nodes total for the whole sample.",
        "Raw predicted N counts saved detections; soft predicted N weights each confidence using",
        "sigmoid((confidence - tau) / gamma), matching the training code's soft-count definition.",
        "Matches are greedy one-to-one pairs, selected by shortest distance among pairs within the radius.",
        "",
        f"Prediction files without graphs:            {len(missing_graphs)}",
        f"Graph files without predictions:            {len(missing_predictions)}",
        f"Samples with errors:                         {len(errors)}",
    ]
    if missing_predictions:
        lines += ["", "Graph samples missing predictions:"] + [f"  {x}" for x in missing_predictions]
    if missing_graphs:
        lines += ["", "Prediction samples missing graphs:"] + [f"  {x}" for x in missing_graphs]
    if errors:
        lines += ["", "Errors:"] + [f"  {x}" for x in errors]

    return {"summary": summary, "report_text": "\n".join(lines) + "\n"}


def main() -> None:
    print("=" * 72)
    print("BIOHUB PREDICTION vs GROUND-TRUTH COMPARISON (FAST)")
    print("=" * 72)
    print(f"Predictions: {PREDICTION_ROOT}")
    print(f"GT graphs:   {GRAPH_ROOT}")
    print(f"Image root:  {IMAGE_ROOT}")
    print("No checkpoint loading, no U-Net inference, and no training-loss recomputation.")
    print()

    for directory in (PREDICTION_ROOT, GRAPH_ROOT):
        if not directory.is_dir():
            raise FileNotFoundError(f"Directory does not exist: {directory}")

    prediction_paths = {p.stem: p for p in PREDICTION_ROOT.glob("*.pt")}
    graph_paths = {p.stem: p for p in GRAPH_ROOT.glob("*.pt")}
    prediction_names = set(prediction_paths)
    graph_names = set(graph_paths)
    common_names = sorted(prediction_names & graph_names)
    missing_predictions = sorted(graph_names - prediction_names)
    missing_graphs = sorted(prediction_names - graph_names)

    print(f"Prediction files: {len(prediction_paths)}")
    print(f"Graph files:      {len(graph_paths)}")
    print(f"Common samples:   {len(common_names)}")
    print()

    sample_rows: list[dict] = []
    frame_rows: list[dict] = []
    errors: list[str] = []

    for i, sample_name in enumerate(common_names, start=1):
        try:
            sample_row, sample_frame_rows = evaluate_sample(
                sample_name, prediction_paths[sample_name], graph_paths[sample_name]
            )
            sample_rows.append(sample_row)
            frame_rows.extend(sample_frame_rows)
            print(
                f"[{i:4d}/{len(common_names):4d}] {sample_name} "
                f"GT={sample_row['gt_annotated_nodes']:,} "
                f"pred={sample_row['predicted_nodes']:,} "
                f"matched={sample_row['matched_nodes']:,} "
                f"est_N={fmt(sample_row['estimated_number_of_nodes'], 1)}"
            )
        except Exception as exc:
            message = f"{sample_name}: {type(exc).__name__}: {exc}"
            errors.append(message)
            print(f"ERROR: {message}")

    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    report = build_report(sample_rows, frame_rows, missing_predictions, missing_graphs, errors)
    (REPORT_ROOT / "report.txt").write_text(report["report_text"], encoding="utf-8")
    (REPORT_ROOT / "summary.json").write_text(json.dumps(report["summary"], indent=2), encoding="utf-8")
    write_csv(REPORT_ROOT / "per_sample.csv", sample_rows)
    write_csv(REPORT_ROOT / "per_frame.csv", frame_rows)

    print()
    print("=" * 72)
    print("OVERALL RESULTS")
    print("=" * 72)
    s = report["summary"]
    print(f"Samples compared:                 {fmt(s['samples_compared'])}")
    print(f"Annotated GT nodes:               {fmt(s['total_annotated_gt_nodes'])}")
    print(f"Predicted nodes:                  {fmt(s['total_predicted_nodes'])}")
    print(f"Matched nodes:                    {fmt(s['total_matched_nodes'])}")
    print(f"Unmatched GT annotations:         {fmt(s['total_unmatched_gt_nodes'])}")
    print(f"Unmatched predictions:            {fmt(s['total_unmatched_predictions'])}")
    print(f"Sum estimated N:                  {fmt(s['sum_estimated_n'])}")
    print(f"Predicted N on estimated samples: {fmt(s['predicted_nodes_on_samples_with_estimated_n'])}")
    print(f"Predicted minus estimated N:      {fmt(s['predicted_minus_estimated_n_on_comparable_samples'])}")
    print(f"Annotation-match precision:       {fmt(s['annotation_match_precision'])}")
    print(f"Annotated-GT recall:              {fmt(s['annotated_gt_recall'])}")
    print(f"F1 vs sparse annotations:         {fmt(s['f1_vs_sparse_annotations'])}")
    print()
    print(f"Reports saved to: {REPORT_ROOT}")
    print("  report.txt")
    print("  per_sample.csv")
    print("  per_frame.csv")
    print("  summary.json")


if __name__ == "__main__":
    main()
