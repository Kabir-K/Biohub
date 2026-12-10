from pathlib import Path
import torch
import random
import matplotlib.pyplot as plt
from matplotlib.widgets import RectangleSelector


# ============================================================
# CONFIGURATION
# ============================================================

SAMPLE_PATH = Path(
    #r"C:\biotrack\biohub-cell-tracking-pt-graphs\6bba_fc5f39dc.pt"
    r"C:\biotrack\biohub-cell-tracking-pt-graphs\6bba_61ecbe65.pt"
)

NUM_ROOTS = 5
RANDOM_SEED = 42

# Physical voxel spacing: (z, y, x) in μm
VOXEL_SIZE_UM = (
    1.625,
    0.40625,
    0.40625,
)


# ============================================================
# LOAD SAMPLE
# ============================================================

data = torch.load(
    SAMPLE_PATH,
    weights_only=False
)

z = data["node_z"]
y = data["node_y"]
x = data["node_x"]
t = data["node_t"]
edges = data["edges"]

num_nodes = len(t)

print(f"Sample: {SAMPLE_PATH.name}")
print(f"Nodes : {num_nodes:,}")
print(f"Edges : {len(edges):,}")


# ============================================================
# BUILD FORWARD ADJACENCY
# ============================================================

outgoing = {
    i: []
    for i in range(num_nodes)
}

for src, dst in edges.tolist():

    src_t = t[src].item()
    dst_t = t[dst].item()

    # Only follow t -> t+1
    if dst_t == src_t + 1:
        outgoing[src].append(dst)


# ============================================================
# FIND ROOTS AT t=0
# ============================================================

root_candidates = [
    i
    for i in range(num_nodes)
    if t[i].item() == 0
]

if not root_candidates:
    raise RuntimeError(
        "No nodes found at t=0."
    )

if NUM_ROOTS > len(root_candidates):
    NUM_ROOTS = len(root_candidates)

random.seed(RANDOM_SEED)

roots = random.sample(
    root_candidates,
    NUM_ROOTS
)

print("\nSelected roots:")

for root in roots:

    print(
        f"  Node {root}: "
        f"(z={z[root].item()}, "
        f"y={y[root].item()}, "
        f"x={x[root].item()})"
    )


# ============================================================
# TRACK EACH ROOT
# ============================================================

def track_root(root):

    visited = set()
    stack = [root]

    while stack:

        node = stack.pop()

        if node in visited:
            continue

        visited.add(node)

        for child in outgoing[node]:
            stack.append(child)

    return visited


tracks = []

for root in roots:

    nodes = track_root(root)

    tracks.append(nodes)

    print(
        f"Root {root}: "
        f"{len(nodes):,} nodes tracked"
    )


# ============================================================
# PHYSICAL COORDINATES
# ============================================================

def physical_coords(node):

    px = (
        x[node].item()
        * VOXEL_SIZE_UM[2]
    )

    py = (
        y[node].item()
        * VOXEL_SIZE_UM[1]
    )

    pz = (
        z[node].item()
        * VOXEL_SIZE_UM[0]
    )

    return px, py, pz


# ============================================================
# CREATE FIGURE
# ============================================================

fig = plt.figure(
    figsize=(12, 10)
)

ax = fig.add_subplot(
    111,
    projection="3d"
)


# ============================================================
# DIFFERENT COLOR FOR EACH ROOT
# ============================================================

colors = plt.cm.tab10.colors


# ============================================================
# PLOT EACH TRACK
# ============================================================

all_plot_nodes = []

for root_index, (root, nodes) in enumerate(
    zip(roots, tracks)
):

    color = colors[
        root_index % len(colors)
    ]

    all_plot_nodes.extend(
        list(nodes)
    )


    # --------------------------------------------------------
    # Plot nodes
    # --------------------------------------------------------

    px = []
    py = []
    pz = []

    for node in nodes:

        x_um, y_um, z_um = physical_coords(
            node
        )

        px.append(x_um)
        py.append(y_um)
        pz.append(z_um)


    ax.scatter(
        px,
        py,
        pz,
        s=18,
        alpha=0.8,
        color=color,
        label=f"Root {root}"
    )


    # --------------------------------------------------------
    # Plot edges
    # --------------------------------------------------------

    for src in nodes:

        for dst in outgoing[src]:

            if dst not in nodes:
                continue

            x1, y1, z1 = physical_coords(src)
            x2, y2, z2 = physical_coords(dst)

            ax.plot(
                [x1, x2],
                [y1, y2],
                [z1, z2],
                color=color,
                linewidth=1.5,
                alpha=0.7
            )


    # --------------------------------------------------------
    # Highlight root
    # --------------------------------------------------------

    root_x, root_y, root_z = physical_coords(
        root
    )

    ax.scatter(
        root_x,
        root_y,
        root_z,
        s=140,
        marker="*",
        color=color,
        edgecolor="black",
        linewidth=1.0,
        zorder=10
    )


# ============================================================
# LABELS
# ============================================================

ax.set_xlabel("X (μm)")
ax.set_ylabel("Y (μm)")
ax.set_zlabel("Z (μm)")

ax.set_title(
    f"Random Root Lineages — {SAMPLE_PATH.stem}"
)

ax.legend()


# ============================================================
# SAVE ORIGINAL LIMITS
# ============================================================

original_xlim = ax.get_xlim3d()
original_ylim = ax.get_ylim3d()
original_zlim = ax.get_zlim3d()


# ============================================================
# RESET VIEW
# ============================================================

def reset_view(event=None):

    ax.set_xlim3d(
        original_xlim
    )

    ax.set_ylim3d(
        original_ylim
    )

    ax.set_zlim3d(
        original_zlim
    )

    fig.canvas.draw_idle()


# Press R to reset
def on_key(event):

    if event.key.lower() == "r":
        reset_view()


fig.canvas.mpl_connect(
    "key_press_event",
    on_key
)


# ============================================================
# BOX SELECTION / ZOOM
# ============================================================

def zoom_to_box(
    eclick,
    erelease
):

    # Need valid coordinates
    if (
        eclick.xdata is None
        or eclick.ydata is None
        or erelease.xdata is None
        or erelease.ydata is None
    ):
        return


    # --------------------------------------------------------
    # Selected X/Y region
    # --------------------------------------------------------

    x1 = min(
        eclick.xdata,
        erelease.xdata
    )

    x2 = max(
        eclick.xdata,
        erelease.xdata
    )

    y1 = min(
        eclick.ydata,
        erelease.ydata
    )

    y2 = max(
        eclick.ydata,
        erelease.ydata
    )


    # Ignore extremely tiny selections
    if (
        abs(x2 - x1) < 1e-6
        or abs(y2 - y1) < 1e-6
    ):
        return


    # --------------------------------------------------------
    # Find nodes inside the selected X/Y region
    # --------------------------------------------------------

    selected_z = []

    for node in all_plot_nodes:

        px, py, pz = physical_coords(
            node
        )

        if (
            x1 <= px <= x2
            and
            y1 <= py <= y2
        ):
            selected_z.append(pz)


    # --------------------------------------------------------
    # Zoom X/Y
    # --------------------------------------------------------

    ax.set_xlim3d(
        x1,
        x2
    )

    ax.set_ylim3d(
        y1,
        y2
    )


    # --------------------------------------------------------
    # Zoom Z to nodes inside selected region
    # --------------------------------------------------------

    if selected_z:

        z_min = min(selected_z)
        z_max = max(selected_z)

        z_range = z_max - z_min

        if z_range == 0:
            padding = 1.0
        else:
            padding = z_range * 0.05

        ax.set_zlim3d(
            z_min - padding,
            z_max + padding
        )

    else:

        # No nodes inside the box:
        # retain the current Z range
        pass


    fig.canvas.draw_idle()


# Rectangle selector
rectangle_selector = RectangleSelector(
    ax,
    zoom_to_box,
    useblit=False,
    button=[1],
    minspanx=5,
    minspany=5,
    spancoords="pixels",
    interactive=True,
)


# ============================================================
# SHOW
# ============================================================

plt.tight_layout()

print("\nControls:")
print("  Click + drag : select a box and zoom")
print("  R            : reset to original view")
print("  Right/middle mouse : rotate/pan using Matplotlib controls")

plt.show()