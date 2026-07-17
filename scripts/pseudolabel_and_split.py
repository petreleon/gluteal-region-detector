#!/usr/bin/env python3
"""Create a YOLO data set from rear-view photos using a pose-model teacher.

The teacher finds shoulder and hip keypoints.  A transparent geometric rule
converts those landmarks into a gluteal-region rectangle; every generated box
is saved in pixels in annotations.json and in YOLO's normalized format.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO


def gluteal_box(keypoints: np.ndarray, image_width: int, image_height: int) -> list[int] | None:
    """Return an xyxy box from COCO shoulders (5, 6) and hips (11, 12)."""
    left_shoulder, right_shoulder = keypoints[5], keypoints[6]
    left_hip, right_hip = keypoints[11], keypoints[12]
    required = [left_shoulder, right_shoulder, left_hip, right_hip]
    if any(point.shape[0] < 3 or point[2] < 0.45 for point in required):
        return None

    shoulder_center = (left_shoulder[:2] + right_shoulder[:2]) / 2.0
    hip_center = (left_hip[:2] + right_hip[:2]) / 2.0
    hip_width = float(np.linalg.norm(left_hip[:2] - right_hip[:2]))
    torso_height = float(np.linalg.norm(hip_center - shoulder_center))

    if hip_width < 18 or torso_height < 30:
        return None

    # The shoulders-to-hips vector supplies scale; this works for upright,
    # rear-view walkers/runners, the scene type deliberately selected here.
    x1 = int(max(0, min(left_hip[0], right_hip[0]) - 0.32 * hip_width))
    x2 = int(min(image_width - 1, max(left_hip[0], right_hip[0]) + 0.32 * hip_width))
    y1 = int(max(0, hip_center[1] - 0.22 * torso_height))
    y2 = int(min(image_height - 1, hip_center[1] + 0.58 * torso_height))
    if x2 - x1 < 16 or y2 - y1 < 16:
        return None
    return [x1, y1, x2, y2]


def appears_rear_view(keypoints: np.ndarray) -> bool:
    """Reject a subject with confidently visible COCO facial landmarks.

    COCO indices 0--4 are nose, eyes and ears.  This is deliberately
    conservative: face-visible frames are outside the mini model's scope.
    """
    if keypoints.shape[1] < 3:
        return False
    return float(np.max(keypoints[:5, 2])) < 0.35


def yolo_label(box: list[int], width: int, height: int) -> str:
    x1, y1, x2, y2 = box
    center_x = ((x1 + x2) / 2) / width
    center_y = ((y1 + y2) / 2) / height
    box_width = (x2 - x1) / width
    box_height = (y2 - y1) / height
    return f"0 {center_x:.6f} {center_y:.6f} {box_width:.6f} {box_height:.6f}\n"


def make_contact_sheet(entries: list[dict], path: Path, columns: int = 4) -> None:
    cards: list[np.ndarray] = []
    for entry in entries:
        image = cv2.imread(str(entry["image_path"]))
        x1, y1, x2, y2 = entry["box_xyxy"]
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 3)
        image = cv2.resize(image, (240, 180))
        cv2.putText(image, entry["id"], (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
        cv2.putText(image, entry["id"], (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
        cards.append(image)
    if not cards:
        return
    rows = []
    blank = np.full_like(cards[0], 245)
    for start in range(0, len(cards), columns):
        row = cards[start : start + columns]
        row += [blank] * (columns - len(row))
        rows.append(np.hstack(row))
    cv2.imwrite(str(path), np.vstack(rows))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True, help="Directory made by download_commons.py")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pose-model", default="yolo26n-pose.pt")
    parser.add_argument(
        "--selected-list",
        type=Path,
        help="Optional manually reviewed raw image IDs (one per line).",
    )
    parser.add_argument(
        "--auto-rear-filter",
        action="store_true",
        help="Reject subjects with face keypoints; less reliable than manual review.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    source_records = json.loads((args.input / "sources.json").read_text(encoding="utf-8"))
    selected_ids: set[str] | None = None
    if args.selected_list:
        selected_ids = {
            line.strip()
            for line in args.selected_list.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
    args.output.mkdir(parents=True, exist_ok=True)
    teacher = YOLO(args.pose_model)
    accepted: list[dict] = []

    for source in source_records:
        if selected_ids is not None and Path(source["local_filename"]).stem not in selected_ids:
            continue
        raw_path = args.input / "raw" / source["local_filename"]
        image = cv2.imread(str(raw_path))
        if image is None:
            continue
        height, width = image.shape[:2]
        result = teacher.predict(image, imgsz=640, conf=0.35, verbose=False)[0]
        if result.keypoints is None or result.keypoints.data is None:
            continue
        boxes = [
            box
            for keypoints in result.keypoints.data.cpu().numpy()
            if (not args.auto_rear_filter or appears_rear_view(keypoints))
            and (box := gluteal_box(keypoints, width, height)) is not None
        ]
        # This small demo trains only clean, single-subject examples; it avoids
        # ambiguous crowds and gives the label geometry a consistent meaning.
        if len(boxes) != 1:
            continue
        image_id = f"gluteal_{len(accepted) + 1:03d}"
        accepted.append(
            {
                "id": image_id,
                "raw_path": str(raw_path),
                "box_xyxy": boxes[0],
                "width": width,
                "height": height,
                "source": source,
            }
        )
        print(f"ACCEPT {image_id}: {source['title']}")

    if len(accepted) < 24:
        raise RuntimeError(f"Only {len(accepted)} usable single-subject images; need at least 24.")

    random.Random(args.seed).shuffle(accepted)
    count = len(accepted)
    test_count = max(5, round(count * 0.15))
    val_count = max(5, round(count * 0.15))
    while count - test_count - val_count < 14:
        if val_count > 5:
            val_count -= 1
        elif test_count > 5:
            test_count -= 1
        else:
            raise RuntimeError("Need at least 24 images for the requested split.")
    splits = {
        "train": accepted[: count - val_count - test_count],
        "val": accepted[count - val_count - test_count : count - test_count],
        "test": accepted[count - test_count :],
    }

    data_root = args.output / "dataset"
    for split, entries in splits.items():
        image_dir = data_root / "images" / split
        label_dir = data_root / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        for entry in entries:
            target_image = image_dir / f"{entry['id']}.jpg"
            image = cv2.imread(entry["raw_path"])
            cv2.imwrite(str(target_image), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            (label_dir / f"{entry['id']}.txt").write_text(
                yolo_label(entry["box_xyxy"], entry["width"], entry["height"]), encoding="utf-8"
            )
            entry["split"] = split
            entry["image_path"] = str(target_image)

    config = {
        "path": str(data_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "gluteal_region"},
    }
    (args.output / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    annotations = [{key: value for key, value in entry.items() if key != "raw_path"} for entry in accepted]
    (args.output / "annotations.json").write_text(
        json.dumps(annotations, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    for split, entries in splits.items():
        make_contact_sheet(entries, args.output / f"labels_{split}.jpg")
    print(
        "Prepared "+ ", ".join(f"{split}={len(entries)}" for split, entries in splits.items())
        + f" from {len(source_records)} downloaded sources."
    )


if __name__ == "__main__":
    main()
