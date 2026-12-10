from pathlib import Path
import torch

PT_DIR = Path(r"C:\biotrack\biohub-cell-tracking-pt-normalized\6bba_1d0d8384")

for p in sorted(PT_DIR.glob("*.pt")):
    try:
        data = torch.load(p, weights_only=False)

        img = data["image"]
        axis_order = data["axis_order"]
        frame = data["frame"]

        print(
            p.name,
            "| dtype:", img.dtype,
            "| min:", img.min().item(),
            "| axis:", axis_order,
            "| frame:", frame,
            "| max:", img.max().item(),
            img.shape,
        )

    except Exception as e:
        print(p.name, "| ERROR:", e)