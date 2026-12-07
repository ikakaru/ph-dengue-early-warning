#!/usr/bin/env python3
"""Download and unpack the Zenodo dengue dataset.

The script is idempotent: if the workbook is already present it exits without
touching the network. Use ``--force`` to re-download the archive.

Usage:
    python3 scripts/fetch_data.py
    python3 scripts/fetch_data.py --force
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

# Allow ``python3 scripts/fetch_data.py`` from the repository root.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402  (import after sys.path bootstrap)

ARCHIVE = config.RAW_DIR / "dengue-env.zip"


def download(url: str, destination: Path) -> None:
    """Stream ``url`` to ``destination`` atomically."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=".dengue-download-", suffix=".zip", dir=destination.parent
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    request = urllib.request.Request(
        url, headers={"User-Agent": "dengue-ews-fetch/1.0"}
    )
    try:
        print(f"[fetch] downloading {url}")
        with urllib.request.urlopen(request, timeout=180) as response, tmp_path.open(
            "wb"
        ) as handle:
            shutil.copyfileobj(response, handle, length=1024 * 1024)
        os.replace(tmp_path, destination)
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        tmp_path.unlink(missing_ok=True)
        raise SystemExit(
            f"[fetch] download failed: {exc}\n"
            f"        URL: {url}\n"
            "        Check your connection and retry, or place the archive at "
            f"{destination} manually."
        ) from exc
    print(f"[fetch] saved archive ({destination.stat().st_size / 1024 / 1024:.1f} MB)")


def safe_extract(archive: Path, destination: Path) -> None:
    """Extract ``archive`` into ``destination``, rejecting path traversal."""
    destination = destination.resolve()
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            target = (destination / member.filename).resolve()
            if target != destination and destination not in target.parents:
                raise SystemExit(
                    f"[fetch] refusing unsafe archive member: {member.filename!r}"
                )
        zf.extractall(destination)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download the Zenodo regional dengue dataset into data/raw/."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-download the archive even if the workbook already exists",
    )
    args = parser.parse_args()

    workbook = config.RAW_XLSX
    if workbook.exists() and not args.force:
        print(f"[fetch] workbook already present: {workbook}")
        print("[fetch] nothing to do (use --force to re-download)")
        return

    config.RAW_DIR.mkdir(parents=True, exist_ok=True)

    if args.force or not ARCHIVE.exists():
        if args.force:
            print("[fetch] --force: re-downloading archive")
        download(config.ZENODO_URL, ARCHIVE)
    else:
        print(f"[fetch] using existing archive: {ARCHIVE}")

    if not zipfile.is_zipfile(ARCHIVE):
        raise SystemExit(
            f"[fetch] not a valid zip archive: {ARCHIVE}\n"
            "        Re-run with --force to download it again."
        )

    print(f"[fetch] extracting -> {config.RAW_DIR}")
    safe_extract(ARCHIVE, config.RAW_DIR)

    if not workbook.exists():
        raise SystemExit(
            f"[fetch] expected workbook not found after extraction: {workbook}\n"
            "        The archive layout may have changed; inspect data/raw/."
        )
    print(f"[fetch] ready: {workbook}")


if __name__ == "__main__":
    main()
