#!/usr/bin/env python3
"""Fine-tune a compact YOLO detector on the prepared single-class data set."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--deliverable", type=Path, required=True)
    parser.add_argument("--model", default="yolo26n.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()

    model = YOLO(args.model)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device="cpu",
        workers=0,
        seed=42,
        deterministic=True,
        project=str(args.project),
        name="train",
        exist_ok=True,
        optimizer="AdamW",
        lr0=0.001,
        patience=20,
        degrees=5.0,
        translate=0.05,
        scale=0.20,
        fliplr=0.5,
        mosaic=0.20,
        plots=True,
        verbose=True,
    )
    # Ultralytics normalizes a relative project directory below runs/detect.
    # The trainer's save_dir is authoritative and also works with absolute
    # project paths.
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    if not best.exists():
        raise FileNotFoundError(f"Training completed without {best}")
    args.deliverable.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, args.deliverable / "best.pt")
    print(f"Saved trained model: {args.deliverable / 'best.pt'}")


if __name__ == "__main__":
    main()
