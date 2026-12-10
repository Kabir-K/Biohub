from pathlib import Path
import torch


GRAPH_DIR = Path(
    r"C:\biotrack\biohub-cell-tracking-pt-graphs"
)


# ============================================================
# GLOBAL STATISTICS
# ============================================================

global_total_nodes = 0

global_no_incoming = 0
global_no_outgoing = 0
global_no_both = 0


# ============================================================
# FIND FILES
# ============================================================

files = sorted(GRAPH_DIR.glob("*.pt"))

print(f"Found {len(files)} graph files\n")


# ============================================================
# PROCESS EACH SAMPLE
# ============================================================

for path in files:

    data = torch.load(
        path,
        weights_only=False
    )

    t = data["node_t"]
    edges = data["edges"]

    total_nodes = len(t)


    # --------------------------------------------------------
    # Incoming / outgoing edge count for every node
    # --------------------------------------------------------

    incoming_count = torch.zeros(
        total_nodes,
        dtype=torch.int32
    )

    outgoing_count = torch.zeros(
        total_nodes,
        dtype=torch.int32
    )

    for src, dst in edges.tolist():

        outgoing_count[src] += 1
        incoming_count[dst] += 1


    # --------------------------------------------------------
    # Per-sample statistics
    # --------------------------------------------------------

    file_no_incoming = 0
    file_no_outgoing = 0
    file_no_both = 0


    for i in range(total_nodes):

        node_t = t[i].item()

        has_incoming = incoming_count[i] > 0
        has_outgoing = outgoing_count[i] > 0


        # ----------------------------------------------------
        # No incoming edge
        # Exclude t=0
        # ----------------------------------------------------

        if node_t != 0 and not has_incoming:
            file_no_incoming += 1


        # ----------------------------------------------------
        # No outgoing edge
        # Exclude t=99
        # ----------------------------------------------------

        if node_t != 99 and not has_outgoing:
            file_no_outgoing += 1


        # ----------------------------------------------------
        # Neither incoming nor outgoing
        # Exclude both t=0 and t=99
        # ----------------------------------------------------

        if (
            node_t != 0
            and node_t != 99
            and not has_incoming
            and not has_outgoing
        ):
            file_no_both += 1


    # --------------------------------------------------------
    # Global totals
    # --------------------------------------------------------

    global_total_nodes += total_nodes

    global_no_incoming += file_no_incoming
    global_no_outgoing += file_no_outgoing
    global_no_both += file_no_both


    # --------------------------------------------------------
    # Print per-sample
    # --------------------------------------------------------

    print(
        f"{path.stem:<25}"
        f"nodes={total_nodes:>6}"
        f"  no incoming={file_no_incoming:>5}"
        f"  no outgoing={file_no_outgoing:>5}"
        f"  neither={file_no_both:>5}"
    )


# ============================================================
# GLOBAL SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("GLOBAL NODE EDGE STATISTICS")
print("=" * 80)

print(
    f"Total nodes                  : "
    f"{global_total_nodes:,}"
)

print(
    f"Nodes without incoming edge : "
    f"{global_no_incoming:,}"
    f"  (excluding t=0)"
)

print(
    f"Nodes without outgoing edge : "
    f"{global_no_outgoing:,}"
    f"  (excluding t=99)"
)

print(
    f"Nodes without either edge   : "
    f"{global_no_both:,}"
    f"  (excluding t=0 and t=99)"
)