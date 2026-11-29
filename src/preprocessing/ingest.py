"""Raw e-commerce data ingestion, normalization, PII masking, and merging."""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

PHONE_PATTERN = re.compile(r"(?<!\d)(?:\+?84|0)(?:[\s.\-]?\d){8,10}(?!\d)")
EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
URL_PATTERN = re.compile(r"https?://\S+")


@dataclass
class UnifiedSample:
    """Canonical schema matching data/labeling_guide.md."""

    sample_id: str
    product_id: str
    review_id: str
    user_hash: str
    platform: str
    category: str
    product_title: str
    product_desc: str
    price: float
    seller_image_paths: list[str]
    review_text: str
    rating: int
    review_image_paths: list[str]
    timestamp: str
    is_fake_review: int | None = None
    is_misleading_desc: int | None = None
    annotator_note: str = ""


@dataclass
class IngestStats:
    """Summary statistics produced by dataset merging."""

    total_read: int = 0
    kept_samples: int = 0
    dropped_missing_ids: int = 0
    dropped_missing_images: int = 0
    dropped_duplicates: int = 0
    unique_products: int = 0
    platform_counts: dict[str, int] = field(default_factory=dict)
    category_counts: dict[str, int] = field(default_factory=dict)


def hash_user_id(raw_user_id: Any) -> str:
    """Hash raw user identifier using SHA-256 to avoid storing PII."""
    text = str(raw_user_id or "anonymous").strip()
    if not text:
        text = "anonymous"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def mask_pii(text: Any) -> str:
    """Mask phone numbers, email addresses, and tracking URLs in text."""
    if text is None:
        return ""
    cleaned = str(text).strip()
    cleaned = PHONE_PATTERN.sub("[PHONE]", cleaned)
    cleaned = EMAIL_PATTERN.sub("[EMAIL]", cleaned)
    cleaned = URL_PATTERN.sub("[URL]", cleaned)
    return " ".join(cleaned.split())


def _parse_image_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return []
        if raw.startswith("["):
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    return [str(v).strip() for v in parsed if str(v).strip()]
            except json.JSONDecodeError:
                pass
        sep = ";" if ";" in raw else ","
        return [part.strip() for part in raw.split(sep) if part.strip()]
    return []


def _parse_timestamp(value: Any) -> str:
    if value is None or str(value).strip() == "":
        return ""
    if isinstance(value, (int, float)) or (isinstance(value, str) and value.isdigit()):
        ts = float(value)
        if ts > 1e12:  # milliseconds
            ts /= 1000.0
        tz = dt.timezone(dt.timedelta(hours=7))
        return dt.datetime.fromtimestamp(ts, tz=tz).isoformat(timespec="seconds")
    return str(value).strip()


def _parse_optional_label(value: Any) -> int | None:
    if value is None or str(value).strip() == "" or str(value).strip().lower() == "null":
        return None
    val = int(float(value))
    return 1 if val >= 1 else 0


def _first_present(record: dict[str, Any], keys: tuple[str, ...], default: Any = None) -> Any:
    for key in keys:
        if key in record and record[key] not in (None, ""):
            return record[key]
    return default


def load_records(file_path: Path) -> list[dict[str, Any]]:
    """Load raw records from .jsonl, .json, or .csv."""
    suffix = file_path.suffix.lower()
    if suffix == ".jsonl":
        records: list[dict[str, Any]] = []
        with file_path.open("r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped:
                    records.append(json.loads(stripped))
        return records

    if suffix == ".json":
        payload = json.loads(file_path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return [r for r in payload if isinstance(r, dict)]
        if isinstance(payload, dict):
            for key in ("data", "items", "reviews", "records", "ratings"):
                nested = payload.get(key)
                if isinstance(nested, list):
                    return [r for r in nested if isinstance(r, dict)]
            return [payload]
        return []

    if suffix == ".csv":
        with file_path.open("r", encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    raise ValueError(f"Định dạng chưa hỗ trợ: {file_path}")


def build_product_lookup(product_files: list[Path]) -> dict[str, dict[str, Any]]:
    """Index product metadata by product_id for joining with separate review exports."""
    lookup: dict[str, dict[str, Any]] = {}
    for pfile in product_files:
        for row in load_records(pfile):
            pid = _first_present(row, ("product_id", "itemid", "item_id", "id"))
            if pid is not None:
                lookup[str(pid).strip()] = row
    return lookup


def normalize_record(
    raw: dict[str, Any],
    product_lookup: dict[str, dict[str, Any]] | None = None,
    default_platform: str = "shopee",
) -> UnifiedSample | None:
    """Normalize one raw dictionary into UnifiedSample; return None if missing IDs."""
    product_id = _first_present(raw, ("product_id", "itemid", "item_id"))
    review_id = _first_present(raw, ("review_id", "cmtid", "comment_id", "id"))
    if product_id is None or review_id is None:
        return None

    pid_str = str(product_id).strip()
    rid_str = str(review_id).strip()
    if not pid_str or not rid_str:
        return None

    prod_meta = product_lookup.get(pid_str, {}) if product_lookup else {}
    merged = {**prod_meta, **raw}

    platform = str(_first_present(merged, ("platform", "source"), default_platform)).strip().lower()
    category = str(_first_present(merged, ("category", "cat_name"), "khac")).strip().lower()

    raw_user = _first_present(merged, ("user_hash", "user_id", "userid", "author_id"), "")
    user_hash = (
        str(raw_user).strip()
        if ("user_hash" in merged and len(str(raw_user)) == 32)
        else hash_user_id(raw_user)
    )

    title = mask_pii(_first_present(merged, ("product_title", "title", "name"), ""))
    desc = mask_pii(_first_present(merged, ("product_desc", "description", "desc"), ""))
    review_text = mask_pii(_first_present(merged, ("review_text", "comment", "content", "text"), ""))

    raw_price = _first_present(merged, ("price", "item_price"), 0.0)
    try:
        price = float(raw_price)
    except (TypeError, ValueError):
        price = 0.0

    raw_rating = _first_present(merged, ("rating", "rating_star", "stars"), 5)
    try:
        rating = max(1, min(5, int(float(raw_rating))))
    except (TypeError, ValueError):
        rating = 5

    seller_imgs = _parse_image_list(
        _first_present(merged, ("seller_image_paths", "seller_images", "product_images"))
    )
    review_imgs = _parse_image_list(
        _first_present(merged, ("review_image_paths", "review_images", "images"))
    )
    timestamp = _parse_timestamp(_first_present(merged, ("timestamp", "ctime", "created_at"), ""))

    is_fake = _parse_optional_label(_first_present(merged, ("is_fake_review",)))
    is_misleading = _parse_optional_label(_first_present(merged, ("is_misleading_desc",)))
    note = str(_first_present(merged, ("annotator_note", "note"), "")).strip()

    sample_id = str(_first_present(merged, ("sample_id",), f"{platform}_{pid_str}_{rid_str}"))

    return UnifiedSample(
        sample_id=sample_id,
        product_id=pid_str,
        review_id=rid_str,
        user_hash=user_hash,
        platform=platform,
        category=category,
        product_title=title,
        product_desc=desc,
        price=price,
        seller_image_paths=seller_imgs,
        review_text=review_text,
        rating=rating,
        review_image_paths=review_imgs,
        timestamp=timestamp,
        is_fake_review=is_fake,
        is_misleading_desc=is_misleading,
        annotator_note=note,
    )


def merge_raw_sources(
    input_files: list[Path],
    output_path: Path,
    product_files: list[Path] | None = None,
    require_images: bool = True,
    default_platform: str = "shopee",
) -> IngestStats:
    """Merge and normalize multiple raw datasets into a deduplicated JSONL file."""
    product_lookup = build_product_lookup(product_files or [])
    stats = IngestStats()
    seen_keys: set[tuple[str, str, str]] = set()
    platform_counter: Counter[str] = Counter()
    category_counter: Counter[str] = Counter()
    unique_products: set[str] = set()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    kept_records: list[UnifiedSample] = []

    for in_file in input_files:
        for row in load_records(in_file):
            stats.total_read += 1
            sample = normalize_record(
                row,
                product_lookup=product_lookup,
                default_platform=default_platform,
            )
            if sample is None:
                stats.dropped_missing_ids += 1
                continue

            if require_images and (not sample.review_image_paths or not sample.seller_image_paths):
                stats.dropped_missing_images += 1
                continue

            dedup_key = (sample.platform, sample.product_id, sample.review_id)
            if dedup_key in seen_keys:
                stats.dropped_duplicates += 1
                continue

            seen_keys.add(dedup_key)
            kept_records.append(sample)
            unique_products.add(sample.product_id)
            platform_counter[sample.platform] += 1
            category_counter[sample.category] += 1

    with output_path.open("w", encoding="utf-8") as f:
        for item in kept_records:
            f.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")

    stats.kept_samples = len(kept_records)
    stats.unique_products = len(unique_products)
    stats.platform_counts = dict(platform_counter)
    stats.category_counts = dict(category_counter)
    return stats
