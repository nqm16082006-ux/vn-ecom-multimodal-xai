"""Merge completed Gold annotation CSVs (val + teammate test) into processed JSONL and compute Cohen's Kappa."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.gold_sync import merge_gold_labels_into_processed
from src.utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge human Gold labels and compute Cohen's Kappa.")
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--val-csv", type=str, required=True, help="Completed annotation_val_multitask.csv")
    parser.add_argument("--test-csv", type=str, required=True, help="Completed annotation_test_multitask.csv from teammate")
    parser.add_argument("--processed-dir", type=str, required=True, help="Directory containing val.jsonl and test.jsonl")
    parser.add_argument("--kappa-csv", type=str, default="", help="Optional completed annotation_kappa_shared.csv from teammate")
    parser.add_argument("--strict", action="store_true", help="Fail if any row in val/test CSV is unlabeled")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    metrics_dir = PROJECT_ROOT / cfg["paths"]["metrics_dir"]
    metrics_dir.mkdir(parents=True, exist_ok=True)

    kappa_path = Path(args.kappa_csv) if args.kappa_csv else None
    report = merge_gold_labels_into_processed(
        val_csv=Path(args.val_csv),
        test_csv=Path(args.test_csv),
        processed_dir=Path(args.processed_dir),
        kappa_teammate_csv=kappa_path,
        strict_complete=args.strict,
    )

    out_report = metrics_dir / "gold_sync_report.json"
    out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Đã gộp nhãn Gold & lưu báo cáo tại: {out_report}")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
