#!/usr/bin/env python3
"""Download a small, traceable photo set from Wikimedia Commons.

The selected Wikimedia categories contain adult people seen from behind.  The
script stores the original Commons file page, thumbnail URL and licence fields
alongside every local file so that the experiment remains auditable.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from urllib.parse import urlencode, quote
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "gluteal-region-mini-detector/1.0 (educational local experiment)"
CATEGORIES = [
    "Category:Walking female people seen from behind",
    "Category:Walking male people seen from behind",
    "Category:Running people seen from behind",
    "Category:People walking in nature seen from behind",
]


def fetch_json(params: dict) -> dict:
    request = Request(f"{API}?{urlencode(params)}", headers={"User-Agent": USER_AGENT})
    for attempt in range(5):
        try:
            with urlopen(request, timeout=45) as response:
                return json.load(response)
        except HTTPError as exc:
            if exc.code != 429 or attempt == 4:
                raise
            retry_after = exc.headers.get("Retry-After")
            delay = float(retry_after) if retry_after else 2.0 * (attempt + 1)
            print(f"Wikimedia rate limit; waiting {delay:.0f}s before retrying")
            time.sleep(delay)
        except URLError:
            if attempt == 4:
                raise
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError("unreachable")


def category_titles(category: str, limit: int) -> list[str]:
    titles: list[str] = []
    continuation: dict[str, str] = {}
    while len(titles) < limit:
        data = fetch_json(
            {
                "action": "query",
                "format": "json",
                "formatversion": "2",
                "list": "categorymembers",
                "cmtitle": category,
                "cmtype": "file",
                "cmlimit": min(100, limit - len(titles)),
                **continuation,
            }
        )
        time.sleep(0.5)
        titles.extend(item["title"] for item in data["query"]["categorymembers"])
        continuation = data.get("continue", {})
        if not continuation:
            break
    return titles[:limit]


def image_records(titles: list[str]) -> list[dict]:
    records: list[dict] = []
    for start in range(0, len(titles), 40):
        batch = titles[start : start + 40]
        data = fetch_json(
            {
                "action": "query",
                "format": "json",
                "formatversion": "2",
                "prop": "imageinfo",
                "titles": "|".join(batch),
                "iiprop": "url|size|extmetadata",
                "iiurlwidth": "960",
            }
        )
        time.sleep(0.5)
        for page in data.get("query", {}).get("pages", []):
            info = (page.get("imageinfo") or [{}])[0]
            if not info.get("thumburl"):
                continue
            extension = Path(page["title"]).suffix.lower()
            if extension not in {".jpg", ".jpeg", ".png"}:
                continue
            metadata = info.get("extmetadata", {})
            records.append(
                {
                    "title": page["title"],
                    "commons_file_page": "https://commons.wikimedia.org/wiki/"
                    + quote(page["title"].replace(" ", "_")),
                    "thumbnail_url": info["thumburl"],
                    "original_url": info.get("url"),
                    "source_width": info.get("width"),
                    "source_height": info.get("height"),
                    "license": metadata.get("LicenseShortName", {}).get("value", "unknown"),
                    "artist": metadata.get("Artist", {}).get("value", "unknown"),
                    "credit": metadata.get("Credit", {}).get("value", "unknown"),
                }
            )
    return records


def download(record: dict, destination: Path) -> bool:
    request = Request(record["thumbnail_url"], headers={"User-Agent": USER_AGENT})
    try:
        with urlopen(request, timeout=60) as response:
            payload = response.read()
    except OSError as exc:
        print(f"SKIP {record['title']}: {exc}")
        return False
    if len(payload) < 10_000:
        print(f"SKIP {record['title']}: thumbnail too small")
        return False
    destination.write_bytes(payload)
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--per-category", type=int, default=35)
    args = parser.parse_args()

    raw_dir = args.output / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    titles: list[str] = []
    for category in CATEGORIES:
        titles.extend(category_titles(category, args.per_category))
    titles = list(dict.fromkeys(titles))[: args.limit]
    records = image_records(titles)

    downloaded: list[dict] = []
    for index, record in enumerate(records, start=1):
        extension = Path(record["title"]).suffix.lower().replace(".jpeg", ".jpg")
        filename = f"commons_{index:03d}{extension}"
        if download(record, raw_dir / filename):
            record["local_filename"] = filename
            downloaded.append(record)
            print(f"[{len(downloaded):02d}] {record['title']}")
        time.sleep(0.12)

    (args.output / "sources.json").write_text(
        json.dumps(downloaded, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Downloaded {len(downloaded)} traceable Commons thumbnails to {raw_dir}")


if __name__ == "__main__":
    main()
