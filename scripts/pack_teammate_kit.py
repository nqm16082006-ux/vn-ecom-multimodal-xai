"""Pack a lightweight teammate labeling kit ZIP containing only test + optional Kappa shared images."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.gold_sync import pack_teammate_kit
from src.utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create lightweight ZIP kit for teammate Gold labeling.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--data-dir", type=str, required=True, help="Directory containing annotation_*.csv and images/")
    parser.add_argument("--output-zip", type=str, default="", help="Output ZIP path")
    parser.add_argument("--kappa-samples", type=int, default=120, help="Shared val samples for Cohen's Kappa (0 to disable)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    seed = int(cfg["project"]["seed"])

    data_dir = Path(args.data_dir)
    test_csv = data_dir / "annotation_test_multitask.csv"
    val_csv = data_dir / "annotation_val_multitask.csv"
    images_dir = data_dir / "images"
    out_zip = Path(args.output_zip) if args.output_zip else data_dir / "teammate_test_kit.zip"

    report = pack_teammate_kit(
        test_csv=test_csv,
        val_csv=val_csv,
        images_dir=images_dir,
        output_zip=out_zip,
        kappa_samples=args.kappa_samples,
        seed=seed,
    )
    print("Đóng gói bộ gán nhãn cho đồng đội thành công:")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["missing_images"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
