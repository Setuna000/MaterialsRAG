from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path
from typing import Dict, Tuple

import fitz


_REF_HEADER_RE = re.compile(
    r"(?im)^[ \t]*(?:\d+\.?\s+)?(?:references|bibliography|works\s+cited)\s*$"
)
_KEEP_AFTER_REF_RE = re.compile(
    r"(?im)^[ \t]*(?:\d+\.?\s+)?("
    r"data\s+availability(?:\s+statement)?|"
    r"code\s+availability(?:\s+statement)?|"
    r"data\s+and\s+code\s+availability|"
    r"availability\s+of\s+data(?:\s+and\s+materials)?|"
    r"methods|"
    r"experimental\s+section|"
    r"computational\s+methods|"
    r"supporting\s+information"
    r")\b.*$"
)
_STOP_KEEP_RE = re.compile(
    r"(?im)^[ \t]*(?:\d+\.?\s+)?("
    r"acknowledg(?:e)?ments?|"
    r"author\s+contributions?|"
    r"competing\s+interests?|"
    r"conflict(?:s)?\s+of\s+interest|"
    r"funding|"
    r"ethics\s+declarations?|"
    r"additional\s+information|"
    r"publisher(?:'|’)s\s+note"
    r")\b.*$"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_pdf_text(pdf_path: Path) -> Tuple[str, int]:
    pages = []
    with fitz.open(pdf_path) as doc:
        page_count = len(doc)
        for page in doc:
            pages.append(page.get_text("text"))
    return "\n".join(pages), page_count


def smart_truncate_paper(raw_text: str, max_chars: int = 80000) -> Tuple[str, Dict[str, int]]:
    """
    Remove bulky References/Bibliography list while preserving trailing
    Data Availability / Code Availability / Methods blocks that often appear
    after or around references in materials science journals (Nature/RSC/ACS).
    """
    text = unicodedata.normalize("NFKC", raw_text).replace("\r\n", "\n").replace("\r", "\n")
    raw_len = len(text)

    # Only treat a References header in the latter half (or after 35% of doc) as bibliography
    ref_match = None
    for m in _REF_HEADER_RE.finditer(text):
        if m.start() >= int(raw_len * 0.35):
            ref_match = m
            break

    trimmed_ref_chars = 0
    preserved_tail_chars = 0

    if ref_match is not None:
        main_body = text[: ref_match.start()].rstrip()
        after_ref = text[ref_match.end() :]

        # Scan after references for Data Availability / Code Availability / Methods sections
        kept_blocks = []
        keep_matches = list(_KEEP_AFTER_REF_RE.finditer(after_ref))
        for idx, km in enumerate(keep_matches):
            start = km.start()
            # End at next keep header or stop header or 8000 chars cap per trailing block
            next_bound = keep_matches[idx + 1].start() if idx + 1 < len(keep_matches) else len(after_ref)
            stop_m = _STOP_KEEP_RE.search(after_ref, pos=km.end(), endpos=next_bound)
            end = stop_m.start() if stop_m else next_bound
            block = after_ref[start:end].strip()
            if block:
                kept_blocks.append(block[:8000])

        if kept_blocks:
            tail = "\n\n[PRESERVED TRAILING SECTIONS]\n" + "\n\n".join(kept_blocks)
            preserved_tail_chars = len(tail)
            cleaned = main_body + "\n\n" + tail
        else:
            cleaned = main_body
        trimmed_ref_chars = max(0, raw_len - len(cleaned))
    else:
        cleaned = text

    if len(cleaned) > max_chars:
        # Keep first 80% + last 20% so trailing Data Availability / Conclusion survive
        head_len = int(max_chars * 0.8)
        tail_len = max_chars - head_len - 40
        cleaned = cleaned[:head_len] + "\n\n[... TRUNCATED MIDDLE ...]\n\n" + cleaned[-tail_len:]

    stats = {
        "raw_chars": raw_len,
        "clean_chars": len(cleaned),
        "trimmed_ref_chars": trimmed_ref_chars,
        "preserved_tail_chars": preserved_tail_chars,
    }
    return cleaned, stats


def preprocess_pdf(pdf_path: Path, cache_dir: Path, max_chars: int = 80000) -> Dict:
    cache_dir.mkdir(parents=True, exist_ok=True)
    fp = sha256_file(pdf_path)
    txt_cache = cache_dir / f"{fp}.txt"
    meta_cache = cache_dir / f"{fp}.meta.json"

    import json

    if txt_cache.is_file() and meta_cache.is_file():
        meta = json.loads(meta_cache.read_text(encoding="utf-8"))
        meta["text"] = txt_cache.read_text(encoding="utf-8")
        meta["cached"] = True
        return meta

    raw_text, page_count = extract_pdf_text(pdf_path)
    clean_text, stats = smart_truncate_paper(raw_text, max_chars=max_chars)
    txt_cache.write_text(clean_text, encoding="utf-8")
    meta = {
        "paper_id": pdf_path.stem,
        "filename": pdf_path.name,
        "fingerprint": fp,
        "page_count": page_count,
        **stats,
    }
    meta_cache.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    meta["text"] = clean_text
    meta["cached"] = False
    return meta
