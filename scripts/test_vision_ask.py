#!/usr/bin/env python3
"""Test POST /api/gemini/vision/ask against dev-api.flipops.app. Pulls image(s) from URL(s)."""

import json
import base64
import sys
import urllib.request
import urllib.error

BASE = "https://dev-api.flipops.app"

# Default mime by extension
MIME_BY_EXT = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".gif": "image/gif", ".webp": "image/webp"}


def fetch_image_as_base64(image_url: str) -> tuple[str, str]:
    """Fetch image from URL, return (base64_data, mime_type)."""
    req = urllib.request.Request(image_url, headers={"User-Agent": "FlipOps-Test/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
        ctype = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype and ctype.startswith("image/"):
            mime = ctype
        else:
            path = (resp.url or image_url).split("?")[0]
            ext = path[path.rfind(".") :].lower() if "." in path else ""
            mime = MIME_BY_EXT.get(ext, "image/jpeg")
        return base64.b64encode(data).decode("ascii"), mime


def main():
    if len(sys.argv) < 2:
        print("Usage: python test_vision_ask.py <image_url> [image_url ...]")
        sys.exit(1)
    image_urls = sys.argv[1:]
    images = []
    for u in image_urls:
        print("Fetching:", u, flush=True)
        b64, mime = fetch_image_as_base64(u)
        images.append({"base64": b64, "mimeType": mime})
    url = f"{BASE}/api/gemini/vision/ask"
    body = {
        "images": images,
        "prompt": "Is this a BUY, CAUTION, or PASS for an eBay reseller? Reply with JSON: {\"verdict\": \"BUY\"|\"CAUTION\"|\"PASS\", \"reason\": \"one sentence\"}.",
        "json": True,
        "temperature": 0.2,
    }
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            out = json.loads(resp.read().decode())
            print("Status:", resp.status)
            print("Response:", json.dumps(out, indent=2))
    except urllib.error.HTTPError as e:
        print("HTTP Error:", e.code)
        print(e.read().decode())
    except Exception as e:
        print("Error:", e)


if __name__ == "__main__":
    main()
