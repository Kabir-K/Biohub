import torch
import matplotlib.pyplot as plt


# ============================================================
# SETTINGS
# ============================================================

PATH = r"C:\biotrack\biohub-cell-tracking-pt-graphs-predictions\6bba_789f8168.pt"

# Choose ONE tensor node index
ROOT_INDEX = 17


# ============================================================
# LOAD
# ============================================================

data = torch.load(
    PATH,
    weights_only=False
)

node_ids = data["node_ids"]
node_t   = data["node_t"]
node_z   = data["node_z"]
node_y   = data["node_y"]
node_x   = data["node_x"]
edges    = data["edges"]


# ============================================================
# BUILD CHILDREN TABLE
# ============================================================

children = {}

for src, dst in edges.tolist():
    children.setdefault(src, []).append(dst)


# ============================================================
# GET COMPLETE DESCENDANT LINEAGE
# ============================================================

visited = set()
lineage_edges = []

stack = [ROOT_INDEX]

while stack:

    current = stack.pop()

    if current in visited:
        continue

    visited.add(current)

    for child in children.get(current, []):

        lineage_edges.append((current, child))

        if child not in visited:
            stack.append(child)


lineage_nodes = list(visited)


# ============================================================
# SORT NODES BY TIME
# ============================================================

lineage_nodes.sort(
    key=lambda i: (
        node_t[i].item(),
        i
    )
)


# ============================================================
# PRINT ROOT
# ============================================================

print("=" * 80)
print("ROOT")
print("=" * 80)

print(
    f"index={ROOT_INDEX}"
)

print(
    f"GEFF ID={node_ids[ROOT_INDEX].item()}"
)

print(
    f"t={node_t[ROOT_INDEX].item()}"
)

print(
    f"(z,y,x)=("
    f"{node_z[ROOT_INDEX].item()}, "
    f"{node_y[ROOT_INDEX].item()}, "
    f"{node_x[ROOT_INDEX].item()})"
)

print(
    f"\nLineage contains "
    f"{len(lineage_nodes)} nodes and "
    f"{len(lineage_edges)} edges."
)


# ============================================================
# FIND GENERATION / DIVISION LEVEL
# ============================================================

generation = {
    ROOT_INDEX: 0
}

queue = [ROOT_INDEX]

while queue:

    parent = queue.pop(0)

    for child in children.get(parent, []):

        if child not in generation:

            generation[child] = (
                generation[parent] + 1
            )

            queue.append(child)


# ============================================================
# PLOT
# ============================================================

fig = plt.figure(figsize=(16, 8))


# ============================================================
# LEFT: LINEAGE TRAJECTORY
# ============================================================

ax1 = fig.add_subplot(121)

# Draw edges
for src, dst in lineage_edges:

    ax1.plot(
        [
            node_t[src].item(),
            node_t[dst].item()
        ],
        [
            node_y[src].item(),
            node_y[dst].item()
        ],
        linewidth=2
    )


# Draw nodes
for i in lineage_nodes:

    t = node_t[i].item()
    y = node_y[i].item()

    n_children = len(
        children.get(i, [])
    )

    # Larger node = division
    size = 180 if n_children >= 2 else 60

    ax1.scatter(
        t,
        y,
        s=size
    )

    ax1.text(
        t,
        y,
        f" [{i}]",
        fontsize=9,
        fontweight="bold"
    )


ax1.set_xlabel("Time")
ax1.set_ylabel("Y coordinate")
ax1.set_title(
    f"Lineage of root [{ROOT_INDEX}]"
)

ax1.grid(
    True,
    alpha=0.25
)


# ============================================================
# RIGHT: ACTUAL 3D TRAJECTORY
# ============================================================

ax2 = fig.add_subplot(
    122,
    projection="3d"
)

# Draw edges
for src, dst in lineage_edges:

    ax2.plot(
        [
            node_x[src].item(),
            node_x[dst].item()
        ],
        [
            node_y[src].item(),
            node_y[dst].item()
        ],
        [
            node_z[src].item(),
            node_z[dst].item()
        ],
        linewidth=2
    )


# Draw nodes
for i in lineage_nodes:

    x = node_x[i].item()
    y = node_y[i].item()
    z = node_z[i].item()

    n_children = len(
        children.get(i, [])
    )

    size = 180 if n_children >= 2 else 60

    ax2.scatter(
        x,
        y,
        z,
        s=size
    )

    ax2.text(
        x,
        y,
        z,
        f" [{i}]",
        fontsize=8
    )


ax2.set_xlabel("X")
ax2.set_ylabel("Y")
ax2.set_zlabel("Z")

ax2.set_title(
    "Physical 3D trajectory"
)


# ============================================================
# ROOT HIGHLIGHT
# ============================================================

ax1.scatter(
    node_t[ROOT_INDEX].item(),
    node_y[ROOT_INDEX].item(),
    s=300
)

ax1.text(
    node_t[ROOT_INDEX].item(),
    node_y[ROOT_INDEX].item(),
    " ROOT",
    fontsize=11,
    fontweight="bold"
)

ax2.scatter(
    node_x[ROOT_INDEX].item(),
    node_y[ROOT_INDEX].item(),
    node_z[ROOT_INDEX].item(),
    s=300
)

ax2.text(
    node_x[ROOT_INDEX].item(),
    node_y[ROOT_INDEX].item(),
    node_z[ROOT_INDEX].item(),
    " ROOT",
    fontsize=11,
    fontweight="bold"
)


plt.tight_layout()
plt.show()