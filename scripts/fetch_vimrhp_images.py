"""CLI script to download and verify only the required ViMRHP images."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.image_fetcher import fetch_images_from_remote_zip

DEFAULT_FASHION_ZIP_URL = (
    "https://huggingface.co/datasets/trucmtnguyen/ViMRHP/resolve/main/Fashion.zip"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Selectively fetch needed images from ViMRHP remote ZIP archive."
    )
    parser.add_argument("--url", type=str, default=DEFAULT_FASHION_ZIP_URL)
    parser.add_argument("--paths-file", type=str, required=True, help="Path to needed_image_paths.txt")
    parser.add_argument("--output-dir", type=str, required=True, help="Target directory for images")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent HTTP download workers")
    parser.add_argument("--dry-run", action="store_true", help="Only verify index matching without downloading")
    parser.add_argument("--no-verify", action="store_true", help="Skip Pillow image verification")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    paths_file = Path(args.paths_file)
    if not paths_file.exists():
        print(f"Không tìm thấy tệp danh sách ảnh: {paths_file}")
        return 1

    requested = [
        line.strip()
        for line in paths_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    report = fetch_images_from_remote_zip(
        url=args.url,
        requested_paths=requested,
        output_dir=Path(args.output_dir),
        max_workers=args.workers,
        verify_images=not args.no_verify,
        dry_run=args.dry_run,
    )
    print(
        f"Kết quả: requested={report.total_requested} | matched={report.matched_in_zip} | "
        f"already_exists={report.already_exists} | downloaded={report.downloaded} | "
        f"missing_in_zip={report.missing_in_zip} | failed={report.failed} | "
        f"compressed_mb={report.total_compressed_mb} MB | time={report.elapsed_sec}s"
    )
    return 0 if report.failed == 0 and report.missing_in_zip == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
