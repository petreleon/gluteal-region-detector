#!/usr/bin/env python3
"""Combine prepared YOLO data sets while preserving the baseline test split."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import yaml


def load_annotations(root: Path) -> list[dict]:
    return json.loads((root / "annotations.json").read_text(encoding="utf-8"))


def source_paths(root: Path, entry: dict) -> tuple[Path, Path]:
    split = entry["split"]
    image = root / "dataset" / "images" / split / f"{entry['id']}.jpg"
    label = root / "dataset" / "labels" / split / f"{entry['id']}.txt"
    if not image.exists() or not label.exists():
        raise FileNotFoundError(f"Missing prepared pair for {entry['id']} in {root}")
    return image, label


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--extra", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    args = parser.parse_args()

    baseline = load_annotations(args.baseline)
    extra = load_annotations(args.extra)
    baseline_ids = {entry["source"]["unsplash_id"] for entry in baseline}
    extra_ids = {entry["source"]["unsplash_id"] for entry in extra}
    overlap = baseline_ids & extra_ids
    if overlap:
        raise RuntimeError(f"Source leakage between data sets: {sorted(overlap)}")

    fixed_test = [("base", args.baseline, entry) for entry in baseline if entry["split"] == "test"]
    pool = [("base", args.baseline, entry) for entry in baseline if entry["split"] != "test"]
    pool += [("extra", args.extra, entry) for entry in extra]
    random.Random(args.seed).shuffle(pool)
    val_count = max(8, round(len(pool) * args.val_fraction))
    assignments = {
        "train": pool[val_count:],
        "val": pool[:val_count],
        "test": fixed_test,
    }

    dataset_root = args.output / "dataset"
    if dataset_root.exists() and any(dataset_root.iterdir()):
        raise FileExistsError(f"Output dataset already exists and is not empty: {dataset_root}")
    combined_annotations: list[dict] = []
    for split, records in assignments.items():
        image_dir = dataset_root / "images" / split
        label_dir = dataset_root / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        for origin, source_root, entry in records:
            source_image, source_label = source_paths(source_root, entry)
            combined_id = f"{origin}_{entry['id']}"
            target_image = image_dir / f"{combined_id}.jpg"
            target_label = label_dir / f"{combined_id}.txt"
            shutil.copy2(source_image, target_image)
            shutil.copy2(source_label, target_label)
            combined_entry = dict(entry)
            combined_entry["id"] = combined_id
            combined_entry["split"] = split
            combined_entry["origin"] = origin
            combined_entry["image_path"] = str(target_image.resolve())
            combined_annotations.append(combined_entry)

    config = {
        "path": str(dataset_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "gluteal_region"},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "data.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    (args.output / "annotations.json").write_text(
        json.dumps(combined_annotations, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    manifest = {
        "seed": args.seed,
        "validation_fraction": args.val_fraction,
        "baseline_sources": len(baseline),
        "extra_sources": len(extra),
        "source_overlap": 0,
        "fixed_test_source_ids": [
            entry["source"]["unsplash_id"] for _, _, entry in fixed_test
        ],
        "counts": {split: len(records) for split, records in assignments.items()},
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
