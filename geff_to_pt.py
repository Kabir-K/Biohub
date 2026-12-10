"""
Convert every .geff ground-truth graph to a clean tensor .pt file.

Kept SEPARATE from your image .pt directory on purpose: dataset name is shared
between the .zarr and .geff (e.g. 6bba_fc5f39dc.zarr + 6bba_fc5f39dc.geff), so
saving both as "{dataset_name}.pt" in the same folder would silently overwrite
one with the other. This writes to its own graphs/ folder instead.

Requires: pip install geff networkx
"""

from pathlib import Path
import geff
import torch

input_dir = Path(
    r"C:\Users\naren\Downloads\biohub-cell-tracking-during-development\train"
)

output_dir = Path(
    r"C:\biotrack\biohub-cell-tracking-pt-graphs"
)
output_dir.mkdir(parents=True, exist_ok=True)

geff_dirs = list(input_dir.rglob("*.geff"))
print(f"Found {len(geff_dirs)} geff files")

for i, geff_path in enumerate(geff_dirs, 1):
    dataset_name = geff_path.stem
    output_path = output_dir / f"{dataset_name}.pt"

    if output_path.exists():
        print(f"[{i}/{len(geff_dirs)}] Already exists: {dataset_name}")
        continue

    print(f"[{i}/{len(geff_dirs)}] Converting: {dataset_name}")

    graph, metadata = geff.read(str(geff_path))

    # geff.read()'s node/edge iteration order is NOT guaranteed to match the
    # raw zarr store's node ordering -- but idx_of_id is built from this same
    # iteration (node_ids below), so edges/out_degree/division_nodes stay
    # internally consistent regardless of what order the store used.
    node_ids = list(graph.nodes())
    idx_of_id = {nid: i for i, nid in enumerate(node_ids)}

    node_t = torch.tensor([graph.nodes[n]['t'] for n in node_ids], dtype=torch.long)
    node_z = torch.tensor([graph.nodes[n]['z'] for n in node_ids], dtype=torch.float32)
    node_y = torch.tensor([graph.nodes[n]['y'] for n in node_ids], dtype=torch.float32)
    node_x = torch.tensor([graph.nodes[n]['x'] for n in node_ids], dtype=torch.float32)

    # edges as 0-based indices into node_ids (easy to index into node_t/z/y/x directly)
    # -- plus the original geff ids too, for cross-checking against the raw file
    edges_idx = torch.tensor(
        [[idx_of_id[s], idx_of_id[t]] for s, t in graph.edges()], dtype=torch.long
    )
    edges_orig_id = torch.tensor(list(graph.edges()), dtype=torch.long)

    # out-degree per node + which nodes are divisions (out-degree >= 2), precomputed
    # so later analysis (e.g. the brightness-before-division check) doesn't need
    # to rebuild this every time
    out_degree = torch.zeros(len(node_ids), dtype=torch.long)
    for s_idx, t_idx in edges_idx.tolist():
        out_degree[s_idx] += 1
    division_nodes = torch.where(out_degree >= 2)[0]

    estimated_n = None
    extra = getattr(metadata, "extra", None)
    if extra and "estimated_number_of_nodes" in extra:
        estimated_n = extra["estimated_number_of_nodes"]

    data = {
        "dataset": dataset_name,
        "node_ids": torch.tensor(node_ids, dtype=torch.long),  # original geff ids, index i <-> node_t/z/y/x[i]
        "node_t": node_t,
        "node_z": node_z,
        "node_y": node_y,
        "node_x": node_x,
        "edges": edges_idx,          # (M, 2) source_idx, target_idx -- indices into the node_* tensors
        "edges_orig_id": edges_orig_id,  # (M, 2) same edges, original geff node ids
        "out_degree": out_degree,            # (N,) number of outgoing edges per node
        "division_nodes": division_nodes,    # (D,) indices where out_degree >= 2
        "estimated_number_of_nodes": estimated_n,
        "voxel_size_um": {"z": 1.625, "y": 0.40625, "x": 0.40625},
        # node_id_to_index deliberately NOT stored: it's O(N) and trivial to
        # rebuild from node_ids when needed --
        # idx_of_id = {nid.item(): i for i, nid in enumerate(data["node_ids"])}
    }
    torch.save(data, output_path)

    print(f"    nodes: {len(node_ids)}  edges: {len(graph.edges())}  "
          f"divisions: {len(division_nodes)}  estimated_total: {estimated_n}")
    print(f"    saved: {output_path}")

print("Done!")