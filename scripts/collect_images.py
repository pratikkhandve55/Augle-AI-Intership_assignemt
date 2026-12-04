"""Collect high-resolution image files from Wikimedia Commons via Playwright."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlparse

from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIR = ROOT / "data" / "images"
MANIFEST = ROOT / "data" / "sources.jsonl"


def safe_extension(url: str) -> str:
    suffix = Path(urlparse(url).path).suffix.lower()
    return suffix if suffix in {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"} else ".jpg"


async def get_with_backoff(request, url: str, *, params=None, headers=None):
    """Retry temporary rate limits and server errors with increasing delays."""
    for attempt in range(6):
        response = await request.get(url, params=params, headers=headers, timeout=60000)
        if response.status not in {429, 500, 502, 503, 504}:
            return response
        retry_after = response.headers.get("retry-after")
        delay = float(retry_after) if retry_after and retry_after.isdigit() else min(5 * (2 ** attempt), 60)
        print(f"HTTP {response.status}; waiting {delay:g}s before retry {attempt + 1}/6")
        await asyncio.sleep(delay)
    return response


async def collect(query: str, limit: int, headless: bool, reset: bool, contact: str) -> None:
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    if reset:
        for path in IMAGE_DIR.iterdir():
            if path.is_file():
                path.unlink()
        MANIFEST.unlink(missing_ok=True)

    seen_hashes: set[str] = set()
    seen_urls: set[str] = set()
    existing_count = 0
    if MANIFEST.exists():
        for line in MANIFEST.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
                local_file = IMAGE_DIR / record["file_name"]
                if local_file.is_file():
                    existing_count += 1
                    seen_hashes.add(record.get("sha256", ""))
                    seen_urls.add(record.get("image_url", ""))
            except (json.JSONDecodeError, KeyError):
                continue

    if existing_count >= limit:
        print(f"Already have {existing_count} images; target is {limit}. Nothing to collect.")
        return

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=headless)
        user_agent = f"AIInternDatasetPipeline/1.0 ({contact}) Playwright"
        request_headers = {"User-Agent": user_agent, "Api-User-Agent": user_agent}
        context = await browser.new_context(
            viewport={"width": 1440, "height": 1000},
            extra_http_headers=request_headers,
        )
        page = await context.new_page()
        await page.goto("https://commons.wikimedia.org/wiki/Main_Page", wait_until="domcontentloaded", timeout=60000)
        downloaded = existing_count
        continuation: dict[str, str] = {}
        with MANIFEST.open("a", encoding="utf-8") as manifest:
            while downloaded < limit:
                params = {
                    "action": "query",
                    "generator": "search",
                    "gsrsearch": query,
                    "gsrnamespace": "6",
                    "gsrlimit": "50",
                    "prop": "imageinfo",
                    "iiprop": "url|size|extmetadata",
                    "format": "json",
                    **continuation,
                }
                response = await get_with_backoff(page.request, "https://commons.wikimedia.org/w/api.php", params=params, headers=request_headers)
                if not response.ok:
                    raise RuntimeError(f"Wikimedia API returned HTTP {response.status} after retries")
                payload = await response.json()
                pages = payload.get("query", {}).get("pages", [])
                if isinstance(pages, dict):
                    pages = list(pages.values())
                if not pages:
                    break

                for item in pages:
                    info_list = item.get("imageinfo", [])
                    if not info_list or downloaded >= limit:
                        continue
                    info = info_list[0]
                    width, height = int(info.get("width", 0)), int(info.get("height", 0))
                    if max(width, height) < 1200 or min(width, height) < 600:
                        continue
                    image_url = info.get("url")
                    if not image_url or image_url in seen_urls:
                        continue
                    try:
                        # Keep a respectful gap between file requests to avoid triggering rate limits.
                        await asyncio.sleep(1.5)
                        image_response = await get_with_backoff(page.request, image_url, headers=request_headers)
                        if not image_response.ok:
                            print(f"Skipping {item.get('title', 'image')}: HTTP {image_response.status} after retries")
                            continue
                        body = await image_response.body()
                        digest = hashlib.sha256(body).hexdigest()
                        if digest in seen_hashes or len(body) < 30_000:
                            continue
                        target = IMAGE_DIR / f"{digest[:16]}{safe_extension(image_url)}"
                        target.write_bytes(body)
                        metadata = info.get("extmetadata", {})
                        record = {
                            "file_name": target.name,
                            "image_url": image_url,
                            "source_page": item.get("canonicalurl", ""),
                            "width": width,
                            "height": height,
                            "sha256": digest,
                            "bytes": len(body),
                            "license": metadata.get("LicenseShortName", {}).get("value", ""),
                            "artist": metadata.get("Artist", {}).get("value", ""),
                        }
                        manifest.write(json.dumps(record, ensure_ascii=False) + "\n")
                        manifest.flush()
                        seen_hashes.add(digest)
                        seen_urls.add(image_url)
                        downloaded += 1
                        print(f"[{downloaded}/{limit}] {target.name} {width}x{height} ({len(body) // 1024} KB)")
                    except Exception as exc:
                        print(f"Skipping {item.get('title', 'image')}: {exc}")

                continuation = payload.get("continue", {})
                if not continuation:
                    break
        await browser.close()
    print(f"Collection now has {downloaded} high-resolution images; target: {limit}.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", default="industrial robotic arm")
    parser.add_argument("--limit", type=int, default=150)
    parser.add_argument("--headed", action="store_true", help="Show the Chromium window for inspection")
    parser.add_argument("--reset", action="store_true", help="Delete prior downloaded images and manifest before collecting")
    parser.add_argument("--contact", default=os.environ.get("WIKIMEDIA_CONTACT"), help="Your contact email or public URL for Wikimedia's User-Agent policy")
    args = parser.parse_args()
    contact = args.contact or input("Enter your contact email or public URL for Wikimedia (not saved in the dataset): ").strip()
    if not contact:
        parser.error("A contact email or public URL is required for Wikimedia requests.")
    asyncio.run(collect(args.query, args.limit, not args.headed, args.reset, contact))


if __name__ == "__main__":
    main()
