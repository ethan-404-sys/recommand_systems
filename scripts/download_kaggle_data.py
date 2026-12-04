"""Download core Kaggle datasets (Instacart & The Complete Journey) using ~/.kaggle/access_token."""

from __future__ import annotations

import argparse
import os
import pathlib
import sys
import urllib.error
import urllib.request
import zipfile

DEFAULT_TOKEN_PATH = pathlib.Path(
    os.environ.get("KAGGLE_TOKEN_PATH", str(pathlib.Path.home() / ".kaggle" / "access_token"))
)
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent

DATASETS = [
    (
        "instacart",
        "https://www.kaggle.com/api/v1/datasets/download/psparks/instacart-market-basket-analysis",
        PROJECT_ROOT / "data" / "raw" / "instacart" / "instacart.zip",
    ),
    (
        "complete_journey",
        "https://www.kaggle.com/api/v1/datasets/download/frtgnn/dunnhumby-the-complete-journey",
        PROJECT_ROOT / "data" / "raw" / "complete_journey" / "complete_journey.zip",
    ),
]


def download_file(name: str, url: str, dest: pathlib.Path, token: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and zipfile.is_zipfile(dest):
        print(f"[{name}] Already downloaded and valid zip: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return

    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "User-Agent": "slate-basket-downloader/1.0",
        },
    )
    print(f"[{name}] Downloading from {url} ...")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            total = resp.headers.get("Content-Length")
            total_bytes = int(total) if total and total.isdigit() else None
            tmp = dest.with_suffix(".zip.part")
            downloaded = 0
            next_report = 25 * 1024 * 1024
            with tmp.open("wb") as f:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    if downloaded >= next_report:
                        if total_bytes:
                            pct = 100.0 * downloaded / total_bytes
                            print(f"  [{name}] {downloaded / 1e6:.1f} / {total_bytes / 1e6:.1f} MB ({pct:.1f}%)", flush=True)
                        else:
                            print(f"  [{name}] {downloaded / 1e6:.1f} MB downloaded", flush=True)
                        next_report += 25 * 1024 * 1024
            tmp.replace(dest)
    except urllib.error.HTTPError as exc:
        body = exc.read(500).decode("utf-8", errors="replace")
        print(f"[{name}] HTTP {exc.code}: {body}", file=sys.stderr)
        sys.exit(1)

    if not zipfile.is_zipfile(dest):
        print(f"[{name}] Downloaded file is not a valid zip archive: {dest}", file=sys.stderr)
        sys.exit(1)
    print(f"[{name}] Done: {dest} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download core Kaggle datasets (Instacart & Complete Journey).")
    parser.add_argument(
        "--token-path",
        type=pathlib.Path,
        default=DEFAULT_TOKEN_PATH,
        help="Path to Kaggle Bearer access_token file (or set KAGGLE_TOKEN_PATH).",
    )
    args = parser.parse_args()
    token_path = args.token_path
    if not token_path.exists():
        print(f"Missing Kaggle token at {token_path}", file=sys.stderr)
        sys.exit(1)
    token = token_path.read_text(encoding="utf-8").strip()
    for name, url, dest in DATASETS:
        download_file(name, url, dest, token)


if __name__ == "__main__":
    main()
