"""Selective image extraction from remote (or local) ZIP64 archives via HTTP Range requests."""

from __future__ import annotations

import io
import json
import struct
import threading
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import httpx
from PIL import Image


@dataclass
class FetchReport:
    """Summary of selective zip image extraction."""

    total_requested: int = 0
    matched_in_zip: int = 0
    already_exists: int = 0
    downloaded: int = 0
    missing_in_zip: int = 0
    failed: int = 0
    total_compressed_mb: float = 0.0
    elapsed_sec: float = 0.0


class _TailCachedZipStream(io.RawIOBase):
    """Seekable read-only stream backed by tail bytes of a remote ZIP file."""

    def __init__(self, total_size: int, tail_offset: int, tail_bytes: bytes) -> None:
        self.total_size = total_size
        self.tail_offset = tail_offset
        self.tail_bytes = tail_bytes
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.total_size + offset
        self.pos = max(0, min(self.pos, self.total_size))
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, size: int = -1) -> bytes:
        if size == 0 or self.pos >= self.total_size:
            return b""
        if self.pos < self.tail_offset:
            raise RuntimeError(
                f"Read requested at {self.pos} before cached tail offset {self.tail_offset}"
            )
        rel = self.pos - self.tail_offset
        chunk = self.tail_bytes[rel:] if size < 0 else self.tail_bytes[rel : rel + size]
        self.pos += len(chunk)
        return chunk


def load_remote_zip_index(url: str, timeout: float = 60.0) -> tuple[int, list[zipfile.ZipInfo]]:
    """Download only the EOCD + Central Directory of a remote ZIP/ZIP64 file."""
    with httpx.Client(follow_redirects=True, timeout=timeout) as client:
        head = client.head(url)
        head.raise_for_status()
        total_size = int(head.headers["content-length"])

        eocd_window = min(65536, total_size)
        eocd_start = total_size - eocd_window
        eocd_resp = client.get(url, headers={"Range": f"bytes={eocd_start}-{total_size - 1}"})
        eocd_resp.raise_for_status()
        tail_buf = eocd_resp.content

        idx64 = tail_buf.rfind(b"PK\x06\x06")
        if idx64 != -1:
            cd_size, cd_offset = struct.unpack("<QQ", tail_buf[idx64 + 40 : idx64 + 56])
        else:
            idx32 = tail_buf.rfind(b"PK\x05\x06")
            if idx32 == -1:
                raise ValueError("Cannot locate ZIP End of Central Directory")
            cd_size, cd_offset = struct.unpack("<II", tail_buf[idx32 + 12 : idx32 + 20])

        if cd_offset < eocd_start:
            cd_resp = client.get(
                url, headers={"Range": f"bytes={cd_offset}-{eocd_start - 1}"}
            )
            cd_resp.raise_for_status()
            full_tail = cd_resp.content + tail_buf
            tail_offset = cd_offset
        else:
            full_tail = tail_buf
            tail_offset = eocd_start

    stream = _TailCachedZipStream(total_size=total_size, tail_offset=tail_offset, tail_bytes=full_tail)
    with zipfile.ZipFile(stream, mode="r") as zf:  # type: ignore[arg-type]
        infos = zf.infolist()
    return total_size, infos


def match_requested_members(
    requested_paths: Iterable[str],
    infos: list[zipfile.ZipInfo],
    zip_prefixes: tuple[str, ...] = ("", "Fashion/"),
) -> tuple[list[tuple[str, zipfile.ZipInfo]], list[str]]:
    """Map requested relative image paths to ZipInfo entries."""
    by_name: dict[str, zipfile.ZipInfo] = {info.filename: info for info in infos if not info.is_dir()}
    matched: list[tuple[str, zipfile.ZipInfo]] = []
    missing: list[str] = []

    for rel_path in requested_paths:
        clean = rel_path.strip().lstrip("/")
        if not clean:
            continue
        found: zipfile.ZipInfo | None = None
        for prefix in zip_prefixes:
            candidate = f"{prefix}{clean}"
            if candidate in by_name:
                found = by_name[candidate]
                break
        if found is not None:
            matched.append((clean, found))
        else:
            missing.append(clean)
    return matched, missing


def coalesce_ranges(
    items: list[tuple[str, zipfile.ZipInfo]],
    max_gap_bytes: int = 32_768,
    max_chunk_bytes: int = 2_097_152,
    header_overhead: int = 512,
) -> list[tuple[int, int, list[tuple[str, zipfile.ZipInfo]]]]:
    """Group nearby ZipInfo entries into larger HTTP byte-range batches."""
    if not items:
        return []

    sorted_items = sorted(items, key=lambda pair: pair[1].header_offset)
    batches: list[tuple[int, int, list[tuple[str, zipfile.ZipInfo]]]] = []

    cur_start = sorted_items[0][1].header_offset
    cur_end = cur_start + header_overhead + sorted_items[0][1].compress_size
    cur_group: list[tuple[str, zipfile.ZipInfo]] = [sorted_items[0]]

    for rel_path, info in sorted_items[1:]:
        item_start = info.header_offset
        item_end = item_start + header_overhead + info.compress_size
        gap = item_start - cur_end
        new_span = max(cur_end, item_end) - cur_start

        if gap <= max_gap_bytes and new_span <= max_chunk_bytes:
            cur_end = max(cur_end, item_end)
            cur_group.append((rel_path, info))
        else:
            batches.append((cur_start, cur_end, cur_group))
            cur_start = item_start
            cur_end = item_end
            cur_group = [(rel_path, info)]

    batches.append((cur_start, cur_end, cur_group))
    return batches


def extract_member_from_buffer(buf: bytes, buf_start: int, info: zipfile.ZipInfo) -> bytes:
    """Parse local ZIP header inside buffer, decompress payload, and verify CRC-32."""
    local_rel = info.header_offset - buf_start
    if local_rel < 0 or local_rel + 30 > len(buf):
        raise ValueError(f"Buffer out of bounds for {info.filename}")
    if buf[local_rel : local_rel + 4] != b"PK\x03\x04":
        raise ValueError(f"Invalid local file header signature for {info.filename}")

    fn_len, extra_len = struct.unpack("<HH", buf[local_rel + 26 : local_rel + 30])
    data_start = local_rel + 30 + fn_len + extra_len
    data_end = data_start + info.compress_size
    if data_end > len(buf):
        raise ValueError(f"Truncated payload for {info.filename}")

    raw_payload = buf[data_start:data_end]
    if info.compress_type == zipfile.ZIP_STORED:
        out = raw_payload
    elif info.compress_type == zipfile.ZIP_DEFLATED:
        out = zlib.decompress(raw_payload, -15)
    else:
        raise ValueError(f"Unsupported compression type {info.compress_type} for {info.filename}")

    if (zlib.crc32(out) & 0xFFFFFFFF) != info.CRC:
        raise ValueError(f"CRC mismatch for {info.filename}")
    return out


def verify_image_bytes(img_bytes: bytes) -> bool:
    """Verify image integrity with Pillow."""
    try:
        with Image.open(io.BytesIO(img_bytes)) as im:
            im.verify()
        return True
    except Exception:
        return False


def fetch_images_from_remote_zip(
    url: str,
    requested_paths: list[str],
    output_dir: Path,
    zip_prefixes: tuple[str, ...] = ("", "Fashion/"),
    max_workers: int = 8,
    verify_images: bool = True,
    dry_run: bool = False,
    progress_every: int = 500,
) -> FetchReport:
    """Fetch only the requested images from a remote ZIP64 archive."""
    t0 = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)

    total_size, infos = load_remote_zip_index(url)
    matched, missing = match_requested_members(requested_paths, infos, zip_prefixes=zip_prefixes)

    pending: list[tuple[str, zipfile.ZipInfo]] = []
    already_exists = 0
    for rel_path, info in matched:
        dest = output_dir / rel_path
        if dest.exists() and dest.stat().st_size > 0:
            already_exists += 1
        else:
            pending.append((rel_path, info))

    total_compressed_mb = sum(info.compress_size for _, info in pending) / (1024 * 1024)
    report = FetchReport(
        total_requested=len([p for p in requested_paths if p.strip()]),
        matched_in_zip=len(matched),
        already_exists=already_exists,
        missing_in_zip=len(missing),
        total_compressed_mb=round(total_compressed_mb, 2),
    )

    if dry_run or not pending:
        report.elapsed_sec = round(time.time() - t0, 2)
        return report

    batches = coalesce_ranges(pending)
    print(
        f"Index loaded ({len(infos)} zip entries) | Matched: {len(matched)} | "
        f"Already local: {already_exists} | To download: {len(pending)} "
        f"({total_compressed_mb:.1f} MB compressed) in {len(batches)} HTTP batches"
    )

    lock = threading.Lock()
    done_count = 0
    failed_items: list[tuple[str, str]] = []
    thread_local = threading.local()

    def get_client() -> httpx.Client:
        if not hasattr(thread_local, "client"):
            thread_local.client = httpx.Client(follow_redirects=True, timeout=60.0)
        return thread_local.client

    def process_batch(batch: tuple[int, int, list[tuple[str, zipfile.ZipInfo]]]) -> tuple[int, int]:
        start, end, group = batch
        clamped_end = min(end, total_size) - 1
        client = get_client()

        resp: httpx.Response | None = None
        for attempt in range(4):
            try:
                resp = client.get(url, headers={"Range": f"bytes={start}-{clamped_end}"})
                if resp.status_code in (200, 206):
                    break
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(1.5 * (2**attempt))
                    continue
                resp.raise_for_status()
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(1.5 * (2**attempt))

        if resp is None or resp.status_code not in (200, 206):
            return 0, len(group)

        buf = resp.content
        ok_n = 0
        fail_n = 0
        for rel_path, info in group:
            try:
                img_bytes = extract_member_from_buffer(buf, start, info)
                if verify_images and not verify_image_bytes(img_bytes):
                    raise ValueError("Invalid image data")
                dest = output_dir / rel_path
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix(dest.suffix + ".tmp")
                tmp.write_bytes(img_bytes)
                tmp.replace(dest)
                ok_n += 1
            except Exception as exc:
                fail_n += 1
                with lock:
                    failed_items.append((rel_path, str(exc)))
        return ok_n, fail_n

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(process_batch, b) for b in batches]
        for fut in as_completed(futures):
            try:
                ok_n, fail_n = fut.result()
            except Exception as exc:
                ok_n, fail_n = 0, 1
                with lock:
                    failed_items.append(("batch_error", str(exc)))
            with lock:
                report.downloaded += ok_n
                report.failed += fail_n
                done_count += ok_n + fail_n
                if progress_every > 0 and done_count % progress_every < max(1, ok_n + fail_n):
                    elapsed = time.time() - t0
                    print(
                        f"Progress: {report.downloaded}/{len(pending)} downloaded "
                        f"| failed={report.failed} | elapsed={elapsed:.1f}s",
                        flush=True,
                    )

    if failed_items:
        fail_log = output_dir / "_fetch_failures.json"
        fail_log.write_text(
            json.dumps(failed_items[:200], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    report.elapsed_sec = round(time.time() - t0, 2)
    report_path = output_dir / "_fetch_report.json"
    report_path.write_text(json.dumps(asdict(report), ensure_ascii=False, indent=2), encoding="utf-8")
    return report
