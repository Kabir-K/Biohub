from pathlib import Path
import torch
import numpy as np
import random
import json
from collections import Counter


# ============================================================
# CONFIG
# ============================================================

IMAGE_PT_DIR = Path(r"C:\biotrack\biohub-cell-tracking-pt")
GRAPH_PT_DIR = Path(r"C:\biotrack\biohub-cell-tracking-pt-graphs")

MAX_SAMPLES = 50             # ONLY process first 50 datasets
K_FRAMES_BACK = 6            # how many frames before the event to trace
N_CONTROL_PER_SAMPLE = 3     # random non-dividing tracks per dataset
RADIUS = 3                   # local-neighborhood half-width (voxels)
SEED = 0

random.seed(SEED)
np.random.seed(SEED)


# ============================================================
# LOCAL INTENSITY PERCENTILE
# ============================================================

def local_max_percentile(
    frame_np,
    sorted_flat,
    z,
    y,
    x,
    radius=RADIUS
):
    """
    Calculate the percentile of the local maximum intensity
    around a tracked cell.
    """

    Z, Y, X = frame_np.shape

    z0, z1 = max(0, z - radius), min(Z, z + radius + 1)
    y0, y1 = max(0, y - radius), min(Y, y + radius + 1)
    x0, x1 = max(0, x - radius), min(X, x + radius + 1)

    local_max = frame_np[z0:z1, y0:y1, x0:x1].max()

    percentile = (
        np.searchsorted(sorted_flat, local_max)
        / sorted_flat.size
        * 100
    )

    return float(percentile)


# ============================================================
# TRACE LINEAGE BACKWARD
# ============================================================

def trace_back(idx, pred, k):
    """
    Trace a node backward through its parent lineage.

    Returns up to k nodes, ordered from oldest -> newest.
    """

    chain = [idx]

    while len(chain) < k and chain[-1] in pred:
        chain.append(pred[chain[-1]])

    return list(reversed(chain))


# ============================================================
# RESULTS
# ============================================================

results = {
    "divisions": [],
    "controls": [],
    "params": {
        "MAX_SAMPLES": MAX_SAMPLES,
        "K_FRAMES_BACK": K_FRAMES_BACK,
        "N_CONTROL_PER_SAMPLE": N_CONTROL_PER_SAMPLE,
        "RADIUS": RADIUS,
        "seed": SEED
    }
}


# ============================================================
# FIND GRAPH FILES
# ============================================================

all_graph_files = sorted(GRAPH_PT_DIR.glob("*.pt"))

# ONLY FIRST 50
graph_files = all_graph_files[:MAX_SAMPLES]

print(f"Found {len(all_graph_files)} total graph files")
print(f"Processing ONLY the first {len(graph_files)} datasets")
print()


# ============================================================
# PROCESS DATASETS
# ============================================================

for gi, gpath in enumerate(graph_files, 1):

    dataset_name = gpath.stem

    img_path = IMAGE_PT_DIR / f"{dataset_name}.pt"

    # --------------------------------------------------------
    # Check matching image file
    # --------------------------------------------------------

    if not img_path.exists():

        print(
            f"[{gi}/{len(graph_files)}] "
            f"{dataset_name}: "
            f"no matching image .pt, skipping"
        )

        continue


    # --------------------------------------------------------
    # Load graph
    # --------------------------------------------------------

    gd = torch.load(
        gpath,
        weights_only=False
    )

    node_ids = gd["node_ids"].tolist()
    node_t = gd["node_t"].tolist()
    node_z = gd["node_z"].tolist()
    node_y = gd["node_y"].tolist()
    node_x = gd["node_x"].tolist()
    edges = gd["edges"].tolist()


    # --------------------------------------------------------
    # Build parent dictionary
    #
    # pred[child] = parent
    # --------------------------------------------------------

    pred = {}

    # Number of children for every parent
    succ_count = Counter()

    for s, t in edges:

        pred[t] = s
        succ_count[s] += 1


    # --------------------------------------------------------
    # Identify division events
    #
    # A node with >=2 children is considered a division parent.
    # --------------------------------------------------------

    division_idxs = [
        i
        for i, c in succ_count.items()
        if c >= 2
    ]


    # --------------------------------------------------------
    # If no divisions, skip this dataset
    # --------------------------------------------------------

    if not division_idxs:

        print(
            f"[{gi}/{len(graph_files)}] "
            f"{dataset_name}: no divisions, skipping"
        )

        del gd

        continue


    print(
        f"[{gi}/{len(graph_files)}] "
        f"{dataset_name}: "
        f"{len(division_idxs)} division(s), "
        f"{len(node_ids)} nodes"
    )


    # --------------------------------------------------------
    # Load image
    #
    # Expected shape:
    # (T, Z, Y, X)
    # --------------------------------------------------------

    img_data = torch.load(
        img_path,
        weights_only=False
    )

    video = img_data["image"].numpy()

    del img_data


    # --------------------------------------------------------
    # Cache sorted frame intensities
    #
    # This avoids sorting the same frame repeatedly.
    # --------------------------------------------------------

    sorted_cache = {}


    def pct_at(idx):

        t = node_t[idx]

        if t not in sorted_cache:

            sorted_cache[t] = np.sort(
                video[t].ravel()
            )

        return local_max_percentile(
            video[t],
            sorted_cache[t],
            int(node_z[idx]),
            int(node_y[idx]),
            int(node_x[idx])
        )


    # ========================================================
    # DIVISION EVENTS
    # ========================================================

    for div_idx in division_idxs:

        chain = trace_back(
            div_idx,
            pred,
            K_FRAMES_BACK
        )

        trace = []

        for i in chain:

            trace.append({
                "t": node_t[i],
                "percentile": pct_at(i)
            })


        results["divisions"].append({

            "dataset": dataset_name,

            "node_id": node_ids[div_idx],

            "trace": trace

        })


    # ========================================================
    # CONTROLS
    #
    # Random non-dividing tracked cells with a full
    # K-frame history.
    # ========================================================

    candidates = [

        i

        for i in range(len(node_ids))

        if (
            i not in division_idxs
            and
            len(
                trace_back(
                    i,
                    pred,
                    K_FRAMES_BACK
                )
            ) == K_FRAMES_BACK
        )

    ]


    # Randomize candidates
    random.shuffle(candidates)


    # Take up to N_CONTROL_PER_SAMPLE
    for idx in candidates[:N_CONTROL_PER_SAMPLE]:

        chain = trace_back(
            idx,
            pred,
            K_FRAMES_BACK
        )

        trace = []

        for i in chain:

            trace.append({
                "t": node_t[i],
                "percentile": pct_at(i)
            })


        results["controls"].append({

            "dataset": dataset_name,

            "node_id": node_ids[idx],

            "trace": trace

        })


    # --------------------------------------------------------
    # Free memory
    # --------------------------------------------------------

    del video
    del sorted_cache
    del gd


# ============================================================
# SAVE RESULTS
# ============================================================

out_path = Path(
    "division_intensity_check_first50.json"
)

with open(
    out_path,
    "w"
) as f:

    json.dump(
        results,
        f,
        indent=2
    )


# ============================================================
# SUMMARY FUNCTION
# ============================================================

def summarize(entries, label):

    if not entries:

        print(
            f"{label}: no entries"
        )

        return


    # Percentile at the event/latest frame
    last = np.array([

        e["trace"][-1]["percentile"]

        for e in entries

    ])


    # Every traced frame
    allp = np.array([

        p["percentile"]

        for e in entries

        for p in e["trace"]

    ])


    print(
        f"{label} "
        f"(n_events={len(entries)}, "
        f"n_frame_samples={len(allp)}):"
    )

    print(
        f"    last-frame-before-event percentile: "
        f"mean={last.mean():.1f}  "
        f"median={np.median(last):.1f}"
    )

    print(
        f"    all traced frames percentile:        "
        f"mean={allp.mean():.1f}  "
        f"median={np.median(allp):.1f}"
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 60)
print("SUMMARY")
print("=" * 60)

summarize(
    results["divisions"],
    "DIVISIONS"
)

summarize(
    results["controls"],
    "CONTROLS (non-dividing)"
)


print()
print(
    f"Datasets available: {len(all_graph_files)}"
)

print(
    f"Datasets processed: {len(graph_files)}"
)

print(
    f"Total division events processed: "
    f"{len(results['divisions'])}"
)

print(
    f"Total control tracks processed: "
    f"{len(results['controls'])}"
)

print()
print(
    f"Full per-event traces written to: "
    f"{out_path.resolve()}"
)