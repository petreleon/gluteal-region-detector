#!/usr/bin/env python3
"""Copy the public COCO128 sample into the experiment's traceable raw format."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True, help="Extracted coco128 directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    image_paths = sorted((args.input / "images" / "train2017").glob("*.jpg"))
    if len(image_paths) != 128:
        raise RuntimeError(f"Expected COCO128's 128 images, found {len(image_paths)}")
    raw_dir = args.output / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    sources = []
    for image_path in image_paths:
        filename = f"coco_{image_path.name}"
        shutil.copy2(image_path, raw_dir / filename)
        image_id = image_path.stem
        sources.append(
            {
                "local_filename": filename,
                "title": f"COCO 2017 image {image_id}",
                "source_collection": "Ultralytics COCO128 sample (derived from COCO 2017)",
                "source_url": f"https://cocodataset.org/#explore?id={int(image_id)}",
                "archive_url": "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip",
                "coco_image_id": int(image_id),
            }
        )
    (args.output / "sources.json").write_text(json.dumps(sources, indent=2), encoding="utf-8")
    print(f"Imported {len(sources)} distinct online COCO photographs into {raw_dir}")


if __name__ == "__main__":
    main()
