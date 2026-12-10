from pathlib import Path
import zarr
import torch

# --------------------------------------------------
# Directories
# --------------------------------------------------

input_dir = Path(
    r"C:\Users\naren\Downloads\biohub-cell-tracking-during-development\train"
)

output_dir = Path(
    r"C:\biotrack\biohub-cell-tracking-pt"
)

output_dir.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Convert every Zarr
# --------------------------------------------------

zarr_files = list(input_dir.rglob("*.zarr"))

print(f"Found {len(zarr_files)} Zarr files")

for i, zarr_path in enumerate(zarr_files, 1):

    # Dataset name without .zarr
    dataset_name = zarr_path.stem

    output_path = output_dir / f"{dataset_name}.pt"

    # Skip if already converted
    if output_path.exists():
        print(f"[{i}/{len(zarr_files)}] Already exists: {dataset_name}")
        continue

    print(f"[{i}/{len(zarr_files)}] Converting: {dataset_name}")

    # Open Zarr
    root = zarr.open(str(zarr_path), mode="r")

    # Image is stored at array "0"
    image = root["0"][:]

    print(f"    shape: {image.shape}")
    print(f"    dtype: {image.dtype}")

    # Convert numpy -> torch
    image_tensor = torch.from_numpy(image)

    # Store image + metadata
    data = {
        "image": image_tensor,
        "axis_order": ("t", "z", "y", "x"),
        "voxel_size_um": {
            "z": 1.625,
            "y": 0.40625,
            "x": 0.40625,
        },
        "dataset": dataset_name,
    }

    torch.save(data, output_path)

    print(f"    saved: {output_path}")
    print()


print("Done!")