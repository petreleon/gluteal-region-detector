#!/usr/bin/env python3
"""Download a compact, source-traceable rear-view candidate set from Unsplash.

This uses Unsplash's public search endpoint and saves only medium-resolution
copies.  The accompanying JSON keeps the photo page, creator, direct source
URL and search phrase for each downloaded image.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen


SEARCH_URL = "https://unsplash.com/napi/search/photos"
USER_AGENT = "gluteal-region-mini-detector/1.0 (educational local experiment)"
QUERIES = [
    "adult man walking back view",
    "adult woman walking back view",
    "adult man running back view",
    "adult woman running back view",
    "adult hiker back view",
]
UNWANTED_WORDS = {"child", "children", "boy", "girl", "teen", "toddler", "baby"}


def get_json(url: str) -> dict:
    request = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urlopen(request, timeout=45) as response:
        return json.load(response)


def download(url: str, target: Path) -> bool:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urlopen(request, timeout=60) as response:
            data = response.read()
    except OSError as exc:
        print(f"SKIP {target.name}: {exc}")
        return False
    if len(data) < 12_000:
        return False
    target.write_bytes(data)
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=80)
    parser.add_argument("--per-query", type=int, default=25)
    args = parser.parse_args()
    raw_dir = args.output / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    candidates: list[dict] = []
    seen_ids: set[str] = set()
    for query in QUERIES:
        url = f"{SEARCH_URL}?{urlencode({'query': query, 'per_page': args.per_query, 'page': 1})}"
        response = get_json(url)
        for item in response.get("results", []):
            description = " ".join(
                value or "" for value in [item.get("alt_description"), item.get("description"), item.get("slug")]
            ).lower()
            if item["id"] in seen_ids or any(word in description for word in UNWANTED_WORDS):
                continue
            seen_ids.add(item["id"])
            candidates.append(
                {
                    "unsplash_id": item["id"],
                    "title": item.get("alt_description") or item.get("slug") or item["id"],
                    "photo_page": item["links"]["html"],
                    "download_location": item["links"].get("download_location"),
                    "creator": item.get("user", {}).get("name"),
                    "creator_page": item.get("user", {}).get("links", {}).get("html"),
                    "query": query,
                    "image_url": item["urls"]["regular"],
                }
            )
        time.sleep(0.5)

    saved: list[dict] = []
    for index, record in enumerate(candidates[: args.limit], start=1):
        filename = f"unsplash_{index:03d}.jpg"
        if download(record["image_url"], raw_dir / filename):
            record["local_filename"] = filename
            saved.append(record)
            print(f"[{len(saved):02d}] {record['title']}")
        time.sleep(0.35)
    (args.output / "sources.json").write_text(json.dumps(saved, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Downloaded {len(saved)} distinct Unsplash candidates to {raw_dir}")


if __name__ == "__main__":
    main()
