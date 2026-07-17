#!/usr/bin/env python3
"""Create numbered contact sheets for manual rear-view image review."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np


def make_card(image_path: Path, width: int, height: int) -> np.ndarray | None:
    image = cv2.imread(str(image_path))
    if image is None:
        return None
    source_height, source_width = image.shape[:2]
    scale = min(width / source_width, height / source_height)
    resized = cv2.resize(
        image,
        (max(1, round(source_width * scale)), max(1, round(source_height * scale))),
    )
    card = np.full((height + 28, width, 3), 245, dtype=np.uint8)
    x = (width - resized.shape[1]) // 2
    y = 28 + (height - resized.shape[0]) // 2
    card[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    cv2.putText(card, image_path.stem, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 2)
    return card


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-sheet", type=int, default=50)
    parser.add_argument("--columns", type=int, default=5)
    parser.add_argument("--card-width", type=int, default=220)
    parser.add_argument("--card-height", type=int, default=160)
    args = parser.parse_args()

    images = sorted(
        path
        for path in args.input.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not images:
        raise RuntimeError(f"No images found in {args.input}")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    for sheet_index, start in enumerate(range(0, len(images), args.per_sheet), start=1):
        cards = [
            card
            for path in images[start : start + args.per_sheet]
            if (card := make_card(path, args.card_width, args.card_height)) is not None
        ]
        rows = math.ceil(len(cards) / args.columns)
        blank = np.full_like(cards[0], 245)
        cards += [blank] * (rows * args.columns - len(cards))
        sheet = np.vstack(
            [np.hstack(cards[row * args.columns : (row + 1) * args.columns]) for row in range(rows)]
        )
        target = (
            args.output
            if len(images) <= args.per_sheet
            else args.output.with_name(f"{args.output.stem}_{sheet_index:02d}{args.output.suffix}")
        )
        cv2.imwrite(str(target), sheet)
        print(target)


if __name__ == "__main__":
    main()
