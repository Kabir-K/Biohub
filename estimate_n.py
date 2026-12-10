import torch
from pathlib import Path

GRAPH_DIR = Path(
    r"C:\biotrack\biohub-cell-tracking-pt-graphs"
)

files = sorted(GRAPH_DIR.glob("*.pt"))

print(f"Found {len(files)} graph files\n")

print(
    f"{'Dataset':<30}"
    f"{'GEFF nodes':>15}"
    f"{'Estimated total':>20}"
)

print("-" * 65)

for path in files:

    data = torch.load(
        path,
        weights_only=False
    )

    dataset = data["dataset"]
    geff_nodes = len(data["node_ids"])
    estimated = data["estimated_number_of_nodes"]

    print(
        f"{dataset:<30}"
        f"{geff_nodes:>15}"
        f"{str(estimated):>20}"
    )