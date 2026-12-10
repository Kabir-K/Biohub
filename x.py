from pathlib import Path
import torch
import math


GRAPH_DIR = Path(
    r"C:\biotrack\biohub-cell-tracking-pt-graphs"
)

# Physical voxel spacing in micrometres
# (z, y, x)
VOXEL_SIZE_UM = (1.625, 0.40625, 0.40625)


# ============================================================
# GLOBAL EDGE DISTANCE STATISTICS
# ============================================================

global_min = float("inf")
global_max = float("-inf")
global_sum = 0.0
global_count = 0


# ============================================================
# GLOBAL NEIGHBOUR COMPARISON STATISTICS
# ============================================================

# Only t -> t+1 edges are considered here.

global_t1_edge_count = 0
global_closer_sum = 0
global_closer_max = 0


# Distribution:
# How many t -> t+1 edges have exactly
# 0, 1, 2, 3, 4, or 5 closer neighbours?

closer_count_distribution = {
    0: 0,
    1: 0,
    2: 0,
    3: 0,
    4: 0,
    5: 0,
}


# ============================================================
# GLOBAL MAXIMUM EDGE
# ============================================================

max_edge_file = None
max_edge_src = None
max_edge_dst = None
max_edge_t_src = None
max_edge_t_dst = None

max_edge_coords_src = None
max_edge_coords_dst = None

max_edge_distance = None


# ============================================================
# GLOBAL MAXIMUM CLOSER-NEIGHBOUR CASE
# ============================================================

max_closer_file = None
max_closer_src = None
max_closer_dst = None
max_closer_src_t = None
max_closer_dst_t = None
max_closer_edge_distance = None
max_closer_count = 0


# ============================================================
# FIND FILES
# ============================================================

files = sorted(GRAPH_DIR.glob("*.pt"))

print(f"Found {len(files)} graph files\n")


# ============================================================
# HEADER
# ============================================================

print(
    f"{'Dataset':<25}"
    f"{'All Edges':>12}"
    f"{'t→t+1 Edges':>14}"
    f"{'Min (μm)':>14}"
    f"{'Max (μm)':>14}"
    f"{'Avg (μm)':>14}"
    f"{'Avg Closer':>14}"
    f"{'Max Closer':>14}"
)

print("-" * 125)


# ============================================================
# PROCESS EACH SAMPLE
# ============================================================

for path in files:

    data = torch.load(
        path,
        weights_only=False
    )

    z = data["node_z"]
    y = data["node_y"]
    x = data["node_x"]
    t = data["node_t"]
    edges = data["edges"]


    # ========================================================
    # PER-SAMPLE EDGE DISTANCE STATISTICS
    # ========================================================

    file_min = float("inf")
    file_max = float("-inf")
    file_sum = 0.0
    file_count = 0


    # ========================================================
    # PER-SAMPLE NEIGHBOUR STATISTICS
    # ========================================================

    file_t1_edge_count = 0
    file_closer_sum = 0
    file_closer_max = 0


    # ========================================================
    # GROUP NODES BY FRAME
    # ========================================================

    frame_nodes = {}

    for i, time_value in enumerate(t.tolist()):
        frame_nodes.setdefault(time_value, []).append(i)


    # ========================================================
    # PROCESS EVERY EDGE
    # ========================================================

    for src, dst in edges.tolist():

        src_t = t[src].item()
        dst_t = t[dst].item()


        # ----------------------------------------------------
        # Physical distance of the edge
        # ----------------------------------------------------

        dz = z[dst].item() - z[src].item()
        dy = y[dst].item() - y[src].item()
        dx = x[dst].item() - x[src].item()

        physical_dz = dz * VOXEL_SIZE_UM[0]
        physical_dy = dy * VOXEL_SIZE_UM[1]
        physical_dx = dx * VOXEL_SIZE_UM[2]

        distance = math.sqrt(
            physical_dz ** 2 +
            physical_dy ** 2 +
            physical_dx ** 2
        )


        # ====================================================
        # BASIC EDGE STATISTICS
        # ====================================================

        file_min = min(file_min, distance)
        file_max = max(file_max, distance)
        file_sum += distance
        file_count += 1

        global_min = min(global_min, distance)
        global_max = max(global_max, distance)
        global_sum += distance
        global_count += 1


        # ====================================================
        # GLOBAL MAXIMUM EDGE
        # ====================================================

        if distance == global_max:

            max_edge_file = path.stem
            max_edge_src = src
            max_edge_dst = dst

            max_edge_t_src = src_t
            max_edge_t_dst = dst_t

            max_edge_coords_src = (
                z[src].item(),
                y[src].item(),
                x[src].item()
            )

            max_edge_coords_dst = (
                z[dst].item(),
                y[dst].item(),
                x[dst].item()
            )

            max_edge_distance = distance


        # ====================================================
        # NEIGHBOUR COMPARISON
        #
        # ALL t -> t+1 EDGES
        # ====================================================

        if dst_t == src_t + 1:

            next_frame_nodes = frame_nodes.get(
                dst_t,
                []
            )

            closer_count = 0


            # ------------------------------------------------
            # Compare source to EVERY node in t+1
            # ------------------------------------------------

            for neighbour in next_frame_nodes:

                ndz = (
                    z[neighbour].item() -
                    z[src].item()
                )

                ndy = (
                    y[neighbour].item() -
                    y[src].item()
                )

                ndx = (
                    x[neighbour].item() -
                    x[src].item()
                )


                # Convert to physical coordinates
                nphysical_dz = (
                    ndz * VOXEL_SIZE_UM[0]
                )

                nphysical_dy = (
                    ndy * VOXEL_SIZE_UM[1]
                )

                nphysical_dx = (
                    ndx * VOXEL_SIZE_UM[2]
                )


                # Physical Euclidean distance
                neighbour_distance = math.sqrt(
                    nphysical_dz ** 2 +
                    nphysical_dy ** 2 +
                    nphysical_dx ** 2
                )


                # Strictly closer than connected target
                if neighbour_distance < distance:
                    closer_count += 1


            # =================================================
            # UPDATE NEIGHBOUR STATISTICS
            # =================================================

            file_t1_edge_count += 1
            file_closer_sum += closer_count
            file_closer_max = max(
                file_closer_max,
                closer_count
            )

            global_t1_edge_count += 1
            global_closer_sum += closer_count
            global_closer_max = max(
                global_closer_max,
                closer_count
            )


            # ------------------------------------------------
            # Distribution for 0-5
            # ------------------------------------------------

            if closer_count <= 5:
                closer_count_distribution[
                    closer_count
                ] += 1


            # =================================================
            # TRACK MAXIMUM CLOSER CASE
            # =================================================

            if closer_count > max_closer_count:

                max_closer_count = closer_count

                max_closer_file = path.stem
                max_closer_src = src
                max_closer_dst = dst

                max_closer_src_t = src_t
                max_closer_dst_t = dst_t

                max_closer_edge_distance = distance


    # ========================================================
    # PER-SAMPLE RESULTS
    # ========================================================

    if file_count == 0:

        print(
            f"{path.stem:<25}"
            f"{0:>12}"
            f"{0:>14}"
            f"{'N/A':>14}"
            f"{'N/A':>14}"
            f"{'N/A':>14}"
            f"{'N/A':>14}"
            f"{'N/A':>14}"
        )

    else:

        file_avg = file_sum / file_count

        if file_t1_edge_count > 0:
            file_avg_closer = (
                file_closer_sum /
                file_t1_edge_count
            )
        else:
            file_avg_closer = 0.0

        print(
            f"{path.stem:<25}"
            f"{file_count:>12}"
            f"{file_t1_edge_count:>14}"
            f"{file_min:>14.4f}"
            f"{file_max:>14.4f}"
            f"{file_avg:>14.4f}"
            f"{file_avg_closer:>14.2f}"
            f"{file_closer_max:>14}"
        )


# ============================================================
# GLOBAL EDGE SUMMARY
# ============================================================

print("\n" + "=" * 100)
print("GLOBAL EDGE DISTANCE SUMMARY")
print("=" * 100)

if global_count == 0:

    print("No edges found.")

else:

    global_avg = global_sum / global_count

    print(
        f"Total edges      : "
        f"{global_count:,}"
    )

    print(
        f"Minimum distance : "
        f"{global_min:.4f} μm"
    )

    print(
        f"Maximum distance : "
        f"{global_max:.4f} μm"
    )

    print(
        f"Average distance : "
        f"{global_avg:.4f} μm"
    )


# ============================================================
# GLOBAL NEIGHBOUR SUMMARY
# ============================================================

print("\n" + "=" * 100)
print("CLOSER t+1 NEIGHBOURS FOR ALL t → t+1 EDGES")
print("=" * 100)

if global_t1_edge_count == 0:

    print("No t → t+1 edges found.")

else:

    global_avg_closer = (
        global_closer_sum /
        global_t1_edge_count
    )

    print(
        f"t → t+1 edges analyzed : "
        f"{global_t1_edge_count:,}"
    )

    print(
        f"Average closer neighbours : "
        f"{global_avg_closer:.4f}"
    )

    print(
        f"Maximum closer neighbours : "
        f"{global_closer_max}"
    )


# ============================================================
# CLOSER-NEIGHBOUR DISTRIBUTION
# ============================================================

print("\n" + "=" * 100)
print("DISTRIBUTION OF CLOSER NEIGHBOURS")
print("=" * 100)

for count in range(6):

    number_of_edges = closer_count_distribution[count]

    percentage = (
        number_of_edges /
        global_t1_edge_count *
        100
        if global_t1_edge_count > 0
        else 0.0
    )

    print(
        f"{count} closer neighbour(s) : "
        f"{number_of_edges:,}"
        f"  ({percentage:.2f}%)"
    )


# ============================================================
# EDGES WITH MORE THAN 5 CLOSER NEIGHBOURS
# ============================================================

more_than_5 = (
    global_t1_edge_count
    - sum(
        closer_count_distribution.values()
    )
)

if more_than_5 > 0:

    print(
        f">5 closer neighbour(s) : "
        f"{more_than_5:,}"
    )


# ============================================================
# GLOBAL MAXIMUM EDGE
# ============================================================

if global_count > 0:

    print("\n" + "=" * 100)
    print("GLOBAL MAXIMUM EDGE")
    print("=" * 100)

    print(
        f"Dataset : "
        f"{max_edge_file}"
    )

    print(
        f"Distance: "
        f"{max_edge_distance:.6f} μm"
    )

    print("\nEdge:")

    print(
        f"  Node A index = "
        f"{max_edge_src}"
    )

    print(
        f"  Node B index = "
        f"{max_edge_dst}"
    )

    print("\nFrame:")

    print(
        f"  Node A t = "
        f"{max_edge_t_src}"
    )

    print(
        f"  Node B t = "
        f"{max_edge_t_dst}"
    )

    print("\nCoordinates (voxels):")

    print(
        f"  Node A = "
        f"(z={max_edge_coords_src[0]}, "
        f"y={max_edge_coords_src[1]}, "
        f"x={max_edge_coords_src[2]})"
    )

    print(
        f"  Node B = "
        f"(z={max_edge_coords_dst[0]}, "
        f"y={max_edge_coords_dst[1]}, "
        f"x={max_edge_coords_dst[2]})"
    )


# ============================================================
# MAXIMUM CLOSER-NEIGHBOUR CASE
# ============================================================

if global_t1_edge_count > 0:

    print("\n" + "=" * 100)
    print("EDGE WITH MOST CLOSER t+1 NEIGHBOURS")
    print("=" * 100)

    print(
        f"Dataset : "
        f"{max_closer_file}"
    )

    print(
        f"Edge distance : "
        f"{max_closer_edge_distance:.6f} μm"
    )

    print(
        f"Closer neighbours : "
        f"{max_closer_count}"
    )

    print("\nEdge:")

    print(
        f"  Node A index = "
        f"{max_closer_src}"
    )

    print(
        f"  Node B index = "
        f"{max_closer_dst}"
    )

    print("\nFrame:")

    print(
        f"  Node A t = "
        f"{max_closer_src_t}"
    )

    print(
        f"  Node B t = "
        f"{max_closer_dst_t}"
    )