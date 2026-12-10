import zarr
import numpy as np
import napari

# image volume
z = zarr.open(r"C:\Users\naren\Desktop\6bba_fc5f39dc.zarr", mode="r")
img = z["0"][:]   # shape: (100, 64, 256, 256)
print("img:", img.shape, img.dtype)

# geff graph
g = zarr.open(r"C:\Users\naren\Desktop\6bba_fc5f39dc.geff", mode="r")
print(g.tree())

node_ids = g["nodes"]["ids"][:]
t_vals   = g["nodes"]["props"]["t"]["values"][:]
x_vals   = g["nodes"]["props"]["x"]["values"][:]
y_vals   = g["nodes"]["props"]["y"]["values"][:]
z_vals   = g["nodes"]["props"]["z"]["values"][:]

edges = g["edges"]["ids"][:]

print("nodes:", node_ids.shape)
print("edges:", edges.shape)
print("first nodes:", list(zip(node_ids[:5], t_vals[:5], z_vals[:5], y_vals[:5], x_vals[:5])))
print("first edges:", edges[:5])

# napari image expects the 4D array as (t, z, y, x)
viewer = napari.Viewer(ndisplay=3)
viewer.add_image(img, name="image", contrast_limits=(0, np.percentile(img, 99.5)))

# points in napari should be (t, z, y, x)
points = np.stack([t_vals, z_vals, y_vals, x_vals], axis=1)
viewer.add_points(points, name="geff_nodes", size=2, face_color="red")

napari.run()