"""Vietnamese text cleaning, teencode normalization, and word segmentation for PhoBERT."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

HTML_TAG_PAT = re.compile(r"<[^>]+>")
URL_PAT = re.compile(r"https?://\S+|www\.\S+")
PHONE_PAT = re.compile(r"(?<!\d)(?:\+?84|0)(?:[\s.\-]?\d){8,10}(?!\d)")
EMAIL_PAT = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
MULTI_SPACE_PAT = re.compile(r"\s+")
ELONGATED_CHAR_PAT = re.compile(r"([a-zA-Zà-ỹÀ-Ỹ])\1{2,}")

# Conservative multi-character Vietnamese e-commerce teencode map.
# Deliberately excludes ambiguous 1-char tokens ("m", "k", "b", "v", "r") so
# clothing sizes ("size M"), heights ("1m6"), currency ("150 k"), and pronouns ("mình"/"mày")
# are never distorted; PhoBERT disambiguates them from sentence context.
TEENCODE_MAP: dict[str, str] = {
    "ko": "không",
    "kh": "không",
    "khong": "không",
    "hok": "không",
    "sp": "sản phẩm",
    "sz": "size",
    "mn": "mọi người",
    "mng": "mọi người",
    "đc": "được",
    "dc": "được",
    "dk": "được",
    "vs": "với",
    "cx": "cũng",
    "cg": "cũng",
    "rùi": "rồi",
    "oke": "ổn",
    "okela": "ổn",
    "oki": "ổn",
    "ship": "giao hàng",
    "tks": "cảm ơn",
    "thanks": "cảm ơn",
    "thik": "thích",
    "đep": "đẹp",
    "đẹpp": "đẹp",
    "from": "form",
    "dden": "đen",
    "ntn": "như thế nào",
    "nv": "nhân viên",
    "hd": "hướng dẫn",
    "ib": "nhắn tin",
    "mik": "mình",
    "mk": "mình",
    "nhm": "nhưng mà",
    "shopp": "shop",
}

TOKEN_BOUNDARY_PAT = re.compile(r"\b(" + "|".join(re.escape(k) for k in TEENCODE_MAP) + r")\b", re.IGNORECASE)


def clean_vietnamese_text(text: Any, normalize_teencode: bool = True) -> str:
    """Normalize Unicode NFC, strip HTML/PII, collapse repeated letters, and expand teencode."""
    if text is None:
        return ""
    s = unicodedata.normalize("NFC", str(text))
    s = HTML_TAG_PAT.sub(" ", s)
    s = URL_PAT.sub(" ", s)
    s = PHONE_PAT.sub(" ", s)
    s = EMAIL_PAT.sub(" ", s)
    # Collapse extreme elongation like "đẹpppp" -> "đẹp" while preserving valid Vietnamese double chars
    s = ELONGATED_CHAR_PAT.sub(r"\1", s)
    if normalize_teencode:
        s = TOKEN_BOUNDARY_PAT.sub(lambda m: TEENCODE_MAP[m.group(1).lower()], s)
    s = MULTI_SPACE_PAT.sub(" ", s).strip()
    return s


def format_structured_tags(tags: dict[str, Any] | None) -> str:
    """Convert Shopee structured tags dict into concise Vietnamese text prefix."""
    if not tags or not isinstance(tags, dict):
        return ""
    label_map = {
        "mau_sac": "Màu sắc",
        "chat_lieu": "Chất liệu",
        "dung_voi_mo_ta": "Đúng với mô tả",
        "tinh_nang_noi_bat": "Tính năng nổi bật",
    }
    parts: list[str] = []
    for k, v in tags.items():
        val = str(v or "").strip()
        if not val:
            continue
        pretty_k = label_map.get(k, k.replace("_", " "))
        parts.append(f"{pretty_k}: {val}")
    return " | ".join(parts)


def segment_vietnamese_text(text: str, method: str = "pyvi") -> str:
    """Apply Vietnamese word segmentation required by vinai/phobert-base-v2."""
    cleaned = text.strip()
    if not cleaned:
        return ""

    method_norm = method.strip().lower()
    if method_norm == "pyvi":
        from pyvi import ViTokenizer

        return ViTokenizer.tokenize(cleaned)

    if method_norm == "underthesea":
        from underthesea import word_tokenize

        return word_tokenize(cleaned, format="text")

    raise ValueError(f"Unsupported Vietnamese word segmenter: {method}")


def prepare_phobert_texts(
    record: dict[str, Any],
    segmenter: str = "pyvi",
) -> tuple[str, str]:
    """Build PhoBERT word-segmented (ad_text_phobert, review_text_phobert) for one sample."""
    ad_parts = [
        str(record.get("ad_text") or record.get("product_title") or "").strip(),
        str(record.get("product_desc") or "").strip(),
        str(record.get("ocr_ad_text") or "").strip(),
    ]
    ad_raw = " | ".join(p for p in ad_parts if p)
    # Never apply teencode expansion on seller ad_text to protect sizes (S/M/L/XL) & SKU codes
    ad_clean = clean_vietnamese_text(ad_raw, normalize_teencode=False)

    tag_prefix = format_structured_tags(record.get("structured_tags"))
    rev_body = str(record.get("clean_review_text") or record.get("review_text") or "").strip()
    rev_raw = f"{tag_prefix} | {rev_body}" if tag_prefix and rev_body else (tag_prefix or rev_body)
    rev_clean = clean_vietnamese_text(rev_raw, normalize_teencode=True)

    return (
        segment_vietnamese_text(ad_clean, method=segmenter),
        segment_vietnamese_text(rev_clean, method=segmenter),
    )
