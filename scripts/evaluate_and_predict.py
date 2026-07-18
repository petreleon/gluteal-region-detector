#!/usr/bin/env python3
"""Evaluate the trained detector on the held-out split and draw predictions."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import yaml
from ultralytics import YOLO


def draw_test_predictions(
    model: YOLO,
    image_dir: Path,
    output_dir: Path,
    confidence: float,
    imgsz: int,
) -> list[dict]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict] = []
    for image_path in sorted(image_dir.glob("*.jpg")):
        image = cv2.imread(str(image_path))
        result = model.predict(image, imgsz=imgsz, conf=confidence, iou=0.35, verbose=False)[0]
        predicted = []
        if result.boxes is not None:
            for box, score in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()):
                x1, y1, x2, y2 = (int(value) for value in box)
                predicted.append({"xyxy": [x1, y1, x2, y2], "confidence": round(float(score), 4)})
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 215, 255), 3)
                cv2.putText(
                    image,
                    f"pred {score:.2f}",
                    (x1, max(24, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 215, 255),
                    2,
                )
        # Ground truth is blue; prediction is yellow.
        label_path = image_path.parent.parent.parent / "labels" / "test" / f"{image_path.stem}.txt"
        values = [float(value) for value in label_path.read_text().split()]
        _, cx, cy, width, height = values
        ih, iw = image.shape[:2]
        gx1, gy1 = int((cx - width / 2) * iw), int((cy - height / 2) * ih)
        gx2, gy2 = int((cx + width / 2) * iw), int((cy + height / 2) * ih)
        cv2.rectangle(image, (gx1, gy1), (gx2, gy2), (255, 80, 0), 2)
        cv2.putText(image, "ground truth", (gx1, min(ih - 8, gy2 + 24)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 80, 0), 2)
        cv2.imwrite(str(output_dir / image_path.name), image)
        summaries.append({"image": image_path.name, "predictions": predicted})
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work-project", type=Path, required=True)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.model)
    metrics = model.val(
        data=str(args.data),
        split="test",
        imgsz=args.imgsz,
        batch=4,
        device="cpu",
        workers=0,
        project=str(args.work_project.resolve()),
        name="test_metrics",
        exist_ok=True,
        plots=True,
    )
    yaml_config = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    data_root = Path(yaml_config["path"])
    if not data_root.is_absolute():
        data_root = (args.data.resolve().parent / data_root).resolve()
    test_images = data_root / yaml_config["test"]
    predictions = draw_test_predictions(
        model,
        test_images,
        args.output / "test_predictions",
        args.confidence,
        args.imgsz,
    )
    report = {
        "split": "test",
        "images": len(predictions),
        "confidence_threshold": args.confidence,
        "image_size": args.imgsz,
        "metrics": {
            "precision": round(float(metrics.box.mp), 4),
            "recall": round(float(metrics.box.mr), 4),
            "map50": round(float(metrics.box.map50), 4),
            "map50_95": round(float(metrics.box.map), 4),
        },
        "per_image_predictions": predictions,
        "legend": "blue = reference label; yellow = trained model prediction",
    }
    (args.output / "test_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    val_dir = args.work_project.resolve() / "test_metrics"
    for name in [
        "confusion_matrix.png",
        "confusion_matrix_normalized.png",
        "BoxPR_curve.png",
        "BoxF1_curve.png",
        "BoxP_curve.png",
        "BoxR_curve.png",
        "val_batch0_labels.jpg",
        "val_batch0_pred.jpg",
    ]:
        source = val_dir / name
        if source.exists():
            shutil.copy2(source, args.output / name)
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
