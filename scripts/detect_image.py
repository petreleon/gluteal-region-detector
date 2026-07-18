#!/usr/bin/env python3
"""Run the trained mini detector and draw its highest-confidence rectangle."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("model/best.pt"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--confidence", type=float, default=0.20)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    image = cv2.imread(str(args.input))
    if image is None:
        raise FileNotFoundError(args.input)
    model = YOLO(args.model)
    result = model.predict(image, imgsz=args.imgsz, conf=args.confidence, iou=0.35, verbose=False)[0]

    if result.boxes is not None and len(result.boxes):
        scores = result.boxes.conf.cpu().numpy()
        box = result.boxes.xyxy.cpu().numpy()[int(scores.argmax())]
        x1, y1, x2, y2 = (int(value) for value in box)
        score = float(scores.max())
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 215, 255), 3)
        cv2.putText(
            image,
            f"gluteal_region {score:.2f}",
            (x1, max(24, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 215, 255),
            2,
        )
    else:
        cv2.putText(image, "No detection", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), image)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
