from pathlib import Path
import zarr

root = Path(r"C:\Users\naren\Downloads\biohub-cell-tracking-during-development\train")

seen = set()

for zarr_path in root.rglob("*.zarr"):
    try:
        g = zarr.open(str(zarr_path), mode="r")
        shape = g["0"].shape
        dtype = g["0"].dtype

        key = (shape, str(dtype))
        if key not in seen:
            seen.add(key)
            print(f"{shape}  {dtype}  <- {zarr_path}")

    except Exception as e:
        print(f"{zarr_path} -> error: {e}")