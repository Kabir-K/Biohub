from pathlib import Path
from collections import deque

import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment


# ============================================================
# SETTINGS
# ============================================================

PRED_GRAPH_DIR = Path(r"C:\biotrack\biohub-cell-tracking-pt-graphs-predictions")
GT_GRAPH_DIR = Path(r"C:\biotrack\biohub-cell-tracking-pt-graphs")

# The sample must exist in both directories. Use the filename without .pt.
DATASET_NAME = "6bba_789f8168"

# This is the node's tensor index in the GROUND-TRUTH graph.
# The corresponding prediction node is found automatically by matching.
ROOT_GT_INDEX = 17

# Same matching convention used by the training pipeline / competition.
MATCH_RADIUS_UM = 7.0

# Coordinates in the graph files are voxel coordinates; converted to microns.
VOXEL_SIZE_X_UM = 0.40625
VOXEL_SIZE_Y_UM = 0.40625
VOXEL_SIZE_Z_UM = 1.625


# ============================================================
# LOAD AND VALIDATE GRAPHS
# ============================================================

def load_graph(path: Path, is_prediction: bool):
    if not path.is_file():
        raise FileNotFoundError(path)

    data = torch.load(path, map_location="cpu", weights_only=False)
    required = ["node_t", "node_z", "node_y", "node_x", "edges"]
    missing = [key for key in required if key not in data]
    if missing:
        raise KeyError(f"{path.name} is missing graph fields: {missing}")

    n = len(data["node_t"])
    for key in ("node_z", "node_y", "node_x"):
        if len(data[key]) != n:
            raise ValueError(f"{path.name}: {key} length does not match node_t")

    edges = torch.as_tensor(data["edges"], dtype=torch.long).reshape(-1, 2)
    if edges.numel():
        if int(edges.min()) < 0 or int(edges.max()) >= n:
            raise ValueError(f"{path.name}: edge endpoint is outside [0, {n})")

    data["edges"] = edges
    return data


def node_xyz_um(graph):
    """Return node coordinates as [N,3] in (x,y,z) micrometres."""
    xyz = torch.stack(
        [graph["node_x"], graph["node_y"], graph["node_z"]], dim=1
    ).float()
    scale = xyz.new_tensor(
        [VOXEL_SIZE_X_UM, VOXEL_SIZE_Y_UM, VOXEL_SIZE_Z_UM]
    )
    return xyz * scale


# ============================================================
# ONE-TO-ONE NODE MATCHING, INDEPENDENTLY PER FRAME
# ============================================================

def match_prediction_nodes_to_gt(pred_graph, gt_graph):
    """Return pred_to_gt and gt_to_pred arrays (-1 means unmatched).

    Uses Hungarian assignment on physical centroid distances, with matches
    accepted only at <= MATCH_RADIUS_UM.
    """
    n_pred = len(pred_graph["node_t"])
    n_gt = len(gt_graph["node_t"])
    pred_to_gt = torch.full((n_pred,), -1, dtype=torch.long)
    gt_to_pred = torch.full((n_gt,), -1, dtype=torch.long)
    pred_match_distance = torch.full((n_pred,), float("nan"), dtype=torch.float32)

    pred_xyz_um = node_xyz_um(pred_graph)
    gt_xyz_um = node_xyz_um(gt_graph)
    pred_t = torch.as_tensor(pred_graph["node_t"]).long()
    gt_t = torch.as_tensor(gt_graph["node_t"]).long()

    common_frames = sorted(set(pred_t.tolist()) & set(gt_t.tolist()))

    for frame in common_frames:
        pred_indices = torch.where(pred_t == frame)[0]
        gt_indices = torch.where(gt_t == frame)[0]
        if pred_indices.numel() == 0 or gt_indices.numel() == 0:
            continue

        distances = torch.cdist(
            pred_xyz_um[pred_indices], gt_xyz_um[gt_indices]
        ).numpy()

        # Force the assignment to prefer every valid (<= radius) match over
        # any invalid match, then discard invalid pairs after Hungarian.
        invalid_cost = MATCH_RADIUS_UM * 10.0
        cost = np.where(distances <= MATCH_RADIUS_UM, distances,
                        invalid_cost + distances)
        rows, cols = linear_sum_assignment(cost)

        for row, col in zip(rows.tolist(), cols.tolist()):
            distance = float(distances[row, col])
            if distance <= MATCH_RADIUS_UM:
                pred_idx = int(pred_indices[row])
                gt_idx = int(gt_indices[col])
                pred_to_gt[pred_idx] = gt_idx
                gt_to_pred[gt_idx] = pred_idx
                pred_match_distance[pred_idx] = distance

    return pred_to_gt, gt_to_pred, pred_match_distance


# ============================================================
# DESCENDANT LINEAGE EXTRACTION
# ============================================================

def build_children(edges):
    """Build an adjacency table from a tensor, NumPy array, or edge-pair list."""
    children = {}
    if torch.is_tensor(edges) or isinstance(edges, np.ndarray):
        edge_rows = edges.tolist()
    else:
        edge_rows = edges

    for src, dst in edge_rows:
        children.setdefault(int(src), []).append(int(dst))
    return children


def get_descendant_lineage(root_index, edges):
    """Return descendants and traversed edges reachable from root_index."""
    children = build_children(edges)
    visited = set()
    lineage_edges = []
    stack = [int(root_index)]

    while stack:
        current = stack.pop()
        if current in visited:
            continue
        visited.add(current)

        for child in children.get(current, []):
            lineage_edges.append((current, child))
            if child not in visited:
                stack.append(child)

    return visited, lineage_edges, children


def sorted_nodes(nodes, graph):
    node_t = torch.as_tensor(graph["node_t"])
    return sorted(nodes, key=lambda i: (int(node_t[i]), int(i)))


# ============================================================
# PLOTTING
# ============================================================

def draw_lineage_2d(ax, graph, nodes, edges, root_index, title):
    t = torch.as_tensor(graph["node_t"])
    y_um = torch.as_tensor(graph["node_y"]).float() * VOXEL_SIZE_Y_UM
    children = build_children(edges)

    for src, dst in edges:
        ax.plot(
            [float(t[src]), float(t[dst])],
            [float(y_um[src]), float(y_um[dst])],
            linewidth=1.8,
            alpha=0.85,
        )

    for i in sorted_nodes(nodes, graph):
        is_division = len(children.get(i, [])) >= 2
        ax.scatter(
            float(t[i]), float(y_um[i]),
            s=150 if is_division else 38,
            marker="o",
            edgecolors="black" if is_division else "none",
            linewidths=0.8,
            zorder=3,
        )
        ax.annotate(
            f"[{i}]", (float(t[i]), float(y_um[i])),
            xytext=(4, 3), textcoords="offset points", fontsize=7,
        )

    ax.scatter(
        float(t[root_index]), float(y_um[root_index]),
        s=230, marker="*", edgecolors="black", linewidths=0.8, zorder=5,
    )
    ax.set_xlabel("Time frame")
    ax.set_ylabel("Y (µm)")
    ax.set_title(title)
    ax.grid(True, alpha=0.25)


def draw_lineage_3d(ax, graph, nodes, edges, root_index, title):
    xyz_um = node_xyz_um(graph)
    children = build_children(edges)

    for src, dst in edges:
        ax.plot(
            [float(xyz_um[src, 0]), float(xyz_um[dst, 0])],
            [float(xyz_um[src, 1]), float(xyz_um[dst, 1])],
            [float(xyz_um[src, 2]), float(xyz_um[dst, 2])],
            linewidth=1.8,
            alpha=0.85,
        )

    for i in sorted_nodes(nodes, graph):
        x, y, z = [float(v) for v in xyz_um[i]]
        is_division = len(children.get(i, [])) >= 2
        ax.scatter(
            x, y, z,
            s=150 if is_division else 38,
            marker="o",
            edgecolors="black" if is_division else "none",
            linewidths=0.8,
            depthshade=True,
        )
        ax.text(x, y, z, f" [{i}]", fontsize=6)

    x, y, z = [float(v) for v in xyz_um[root_index]]
    ax.scatter(x, y, z, s=230, marker="*", edgecolors="black", linewidths=0.8)
    ax.text(x, y, z, " ROOT", fontsize=9, fontweight="bold")
    ax.set_xlabel("X (µm)")
    ax.set_ylabel("Y (µm)")
    ax.set_zlabel("Z (µm)")
    ax.set_title(title)


def main():
    pred_path = PRED_GRAPH_DIR / f"{DATASET_NAME}.pt"
    gt_path = GT_GRAPH_DIR / f"{DATASET_NAME}.pt"

    pred_graph = load_graph(pred_path, is_prediction=True)
    gt_graph = load_graph(gt_path, is_prediction=False)

    if not (0 <= ROOT_GT_INDEX < len(gt_graph["node_t"])):
        raise IndexError(
            f"ROOT_GT_INDEX={ROOT_GT_INDEX} is outside GT node range "
            f"[0, {len(gt_graph['node_t'])})"
        )

    pred_to_gt, gt_to_pred, pred_match_distance = match_prediction_nodes_to_gt(
        pred_graph, gt_graph
    )

    # The user's root index is defined in the GT tensor. Map that exact GT node
    # to its corresponding detector-prediction node.
    root_pred_index = int(gt_to_pred[ROOT_GT_INDEX])
    if root_pred_index < 0:
        root_t = int(gt_graph["node_t"][ROOT_GT_INDEX])
        raise RuntimeError(
            f"GT root index {ROOT_GT_INDEX} (frame {root_t}) has no matched "
            f"prediction within {MATCH_RADIUS_UM} µm. Choose a matched GT root."
        )

    # GT lineage: all GT edges descending from the selected GT root.
    gt_nodes, gt_lineage_edges, gt_children = get_descendant_lineage(
        ROOT_GT_INDEX, gt_graph["edges"]
    )

    # Prediction lineage: retain only predicted edges whose SOURCE and TARGET
    # detections both match some GT node. This excludes matched->unmatched,
    # unmatched->matched, and unmatched->unmatched edges. We intentionally do
    # not require the matched GT endpoint pair itself to be a GT edge.
    pred_edges = pred_graph["edges"]
    keep = []
    for src, dst in pred_edges.tolist():
        keep.append(pred_to_gt[src] >= 0 and pred_to_gt[dst] >= 0)
    keep_mask = torch.tensor(keep, dtype=torch.bool)
    matched_to_matched_edges = pred_edges[keep_mask] if keep else pred_edges.new_empty((0, 2))

    pred_nodes, pred_lineage_edges, pred_children = get_descendant_lineage(
        root_pred_index, matched_to_matched_edges
    )

    gt_node_ids = gt_graph.get("node_ids")
    gt_root_id = int(gt_node_ids[ROOT_GT_INDEX]) if gt_node_ids is not None else None
    pred_root_id = pred_graph.get("node_ids")
    pred_root_id = int(pred_root_id[root_pred_index]) if pred_root_id is not None else root_pred_index
    root_distance = float(pred_match_distance[root_pred_index])

    total_pred_nodes = len(pred_graph["node_t"])
    total_gt_nodes = len(gt_graph["node_t"])
    matched_pred_count = int((pred_to_gt >= 0).sum())
    matched_gt_count = int((gt_to_pred >= 0).sum())

    print("=" * 88)
    print("MATCHED-NODE LINEAGE COMPARISON")
    print("=" * 88)
    print(f"Dataset:                       {DATASET_NAME}")
    print(f"GT root tensor index:           {ROOT_GT_INDEX}")
    print(f"GT root GEFF ID:                {gt_root_id}")
    print(f"GT root frame:                  {int(gt_graph['node_t'][ROOT_GT_INDEX])}")
    print(f"Matched prediction root index:  {root_pred_index}")
    print(f"Prediction root node ID:        {pred_root_id}")
    print(f"Root matching distance:         {root_distance:.4f} µm")
    print(f"Node matching radius:           {MATCH_RADIUS_UM:.2f} µm")
    print()
    print(f"GT nodes:                       {total_gt_nodes:,}")
    print(f"Prediction nodes:               {total_pred_nodes:,}")
    print(f"GT nodes matched:                {matched_gt_count:,}")
    print(f"Prediction nodes matched:       {matched_pred_count:,}")
    print(f"Prediction edges total:         {len(pred_edges):,}")
    print(f"Prediction edges with both endpoints matched: {len(matched_to_matched_edges):,}")
    print()
    print(f"GT lineage:                     {len(gt_nodes):,} nodes, {len(gt_lineage_edges):,} edges")
    print(f"Filtered prediction lineage:    {len(pred_nodes):,} nodes, {len(pred_lineage_edges):,} edges")
    print("Prediction filter: both edge endpoints must match a GT node; edge itself need not be a GT edge.")
    print("=" * 88)

    # 2 rows (time-vs-Y and 3D), 2 columns (prediction and GT): datasets are
    # directly side by side for easier visual comparison.
    fig = plt.figure(figsize=(19, 13))
    ax_pred_2d = fig.add_subplot(2, 2, 1)
    ax_gt_2d = fig.add_subplot(2, 2, 2)
    ax_pred_3d = fig.add_subplot(2, 2, 3, projection="3d")
    ax_gt_3d = fig.add_subplot(2, 2, 4, projection="3d")

    draw_lineage_2d(
        ax_pred_2d, pred_graph, pred_nodes, pred_lineage_edges,
        root_pred_index, "Prediction lineage (matched endpoints only)"
    )
    draw_lineage_2d(
        ax_gt_2d, gt_graph, gt_nodes, gt_lineage_edges,
        ROOT_GT_INDEX, "Ground-truth lineage"
    )
    draw_lineage_3d(
        ax_pred_3d, pred_graph, pred_nodes, pred_lineage_edges,
        root_pred_index, "Prediction 3D lineage (matched endpoints only)"
    )
    draw_lineage_3d(
        ax_gt_3d, gt_graph, gt_nodes, gt_lineage_edges,
        ROOT_GT_INDEX, "Ground-truth 3D lineage"
    )

    fig.suptitle(
        f"{DATASET_NAME} | GT root index {ROOT_GT_INDEX} ↔ prediction root {root_pred_index}",
        fontsize=14,
    )
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
