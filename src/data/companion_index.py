"""Shared companion 16-bit PNG indexing and view-ranking utilities for the 4-view manifest builder."""

from __future__ import annotations

import os
import re
import struct
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

_RIGHT_META_RE = re.compile(
    r"^(?P<prefix>.+)_(?P<side>[LRB])_(?P<view>[A-Za-z0-9-]+)_[^_]+\.png$",
    re.IGNORECASE,
)


def canonical_view(view: Optional[str]) -> str:
    """Map raw DICOM/EMBED view string into 'CC', 'MLO', or 'OTHER'."""
    v = str(view or "").strip().upper()
    if "MLO" in v:
        return "MLO"
    if "CC" in v:
        return "CC"
    return "OTHER"


def read_png_dimensions(path: str | Path) -> Tuple[int, int]:
    """Read (width, height) from PNG IHDR header in O(1) without decoding pixels."""
    p = Path(path)
    with p.open("rb") as f:
        header = f.read(24)
    if len(header) >= 24 and header[:8] == b"\x89PNG\r\n\x1a\n" and header[12:16] == b"IHDR":
        width, height = struct.unpack(">II", header[16:24])
        return int(width), int(height)
    from PIL import Image

    with Image.open(p) as im:
        return int(im.width), int(im.height)


def _parse_filename_meta(file_name: str) -> Optional[Dict[str, str]]:
    m = _RIGHT_META_RE.match(os.path.basename(file_name))
    if not m:
        return None
    return {
        "prefix": m.group("prefix"),
        "side": m.group("side").upper(),
        "view": m.group("view").upper(),
    }


def index_companion_images(
    companion_dirs: Optional[Sequence[str | Path]] = None,
    companion_index_paths: Optional[Sequence[str | Path]] = None,
) -> Dict[Tuple[str, str, str], List[Dict[str, Any]]]:
    """Index available 16-bit PNGs by (f'{empi_anon}_{acc_anon}', side, canonical_view)."""
    index: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    seen_files: set[str] = set()

    for idx_path in companion_index_paths or []:
        p = Path(idx_path)
        if not p.is_file():
            continue
        df = pd.read_parquet(p) if p.suffix.lower() == ".parquet" else pd.read_csv(p)
        cols = {c.lower(): c for c in df.columns}
        fn_col = cols.get("file_name") or cols.get("png_name") or cols.get("filename")
        if not fn_col:
            continue
        for row in df.to_dict(orient="records"):
            status_col = cols.get("status")
            if status_col and str(row.get(status_col) or "").strip().lower() != "ok":
                continue
            bd_col = cols.get("bit_depth")
            if bd_col is not None and row.get(bd_col) is not None:
                try:
                    if int(row.get(bd_col)) != 16:
                        continue
                except (TypeError, ValueError):
                    pass
            fn = str(row.get(fn_col) or "").strip()
            if not fn or fn in seen_files:
                continue
            empi = str(row.get(cols.get("empi_anon", ""), "") or "").strip()
            acc = str(row.get(cols.get("acc_anon", ""), "") or "").strip()
            prefix = f"{empi}_{acc}" if (empi and acc) else ""
            side = str(row.get(cols.get("side", ""), "") or "").strip().upper()
            raw_view = str(row.get(cols.get("view", ""), "") or "").strip().upper()
            if not (prefix and side and raw_view):
                parsed = _parse_filename_meta(fn)
                if not parsed:
                    continue
                prefix = prefix or parsed["prefix"]
                side = side or parsed["side"]
                raw_view = raw_view or parsed["view"]
            cview = canonical_view(raw_view)
            if cview not in ("CC", "MLO"):
                continue
            w_col = cols.get("width") or cols.get("crop_w")
            h_col = cols.get("height") or cols.get("crop_h")
            width = int(row.get(w_col, 0) or 0) if w_col else 0
            height = int(row.get(h_col, 0) or 0) if h_col else 0
            src_dir = str(row.get(cols.get("source_dir", ""), "") or "").strip()
            if not src_dir and cols.get("png_full_path"):
                fp_full = str(row.get(cols["png_full_path"]) or "").strip()
                if fp_full:
                    src_dir = os.path.dirname(fp_full)
            seen_files.add(fn)
            index[(prefix, side, cview)].append(
                {
                    "file_name": fn,
                    "prefix": prefix,
                    "side": side,
                    "view": raw_view,
                    "canonical_view": cview,
                    "width": width,
                    "height": height,
                    "is_spot_mag": bool(row.get(cols.get("is_spot_mag", ""), False)) or ("SPOT" in raw_view or "MAG" in raw_view),
                    "source_dir": src_dir,
                }
            )

    for cdir in companion_dirs or []:
        d = Path(cdir)
        if not d.is_dir():
            continue
        try:
            entries = list(os.scandir(d))
        except OSError:
            continue
        for entry in entries:
            if not (entry.is_file() and entry.name.lower().endswith(".png")):
                continue
            if entry.name in seen_files:
                continue
            parsed = _parse_filename_meta(entry.name)
            if not parsed:
                continue
            cview = canonical_view(parsed["view"])
            if cview not in ("CC", "MLO"):
                continue
            seen_files.add(entry.name)
            index[(parsed["prefix"], parsed["side"], cview)].append(
                {
                    "file_name": entry.name,
                    "prefix": parsed["prefix"],
                    "side": parsed["side"],
                    "view": parsed["view"],
                    "canonical_view": cview,
                    "width": 0,
                    "height": 0,
                    "is_spot_mag": "SPOT" in parsed["view"].upper() or "MAG" in parsed["view"].upper(),
                    "source_dir": str(d),
                }
            )

    return index


def _rank_view_candidate(item: Dict[str, Any]) -> Tuple[int, int, int]:
    """Rank view candidates deterministically: standard FFDM > spot/mag, annotated > unannotated, larger area."""
    is_std = 0 if bool(item.get("is_spot_mag", False)) else 1
    has_ann = 1 if len(item.get("annotations", [])) > 0 else 0
    area = int(item.get("width", 0)) * int(item.get("height", 0))
    return (is_std, has_ann, area)


def _format_view_entry(
    img: Dict[str, Any],
    anns: List[Dict[str, Any]],
    supervise: bool,
    is_companion_recovered: bool,
    source: str,
) -> Dict[str, Any]:
    return {
        "image_id": int(img.get("id", -1)),
        "file_name": str(img["file_name"]),
        "width": int(img.get("width", 0)),
        "height": int(img.get("height", 0)),
        "empi_anon": str(img.get("empi_anon", "")),
        "acc_anon": str(img.get("acc_anon", "")),
        "side": str(img.get("side", "")).upper(),
        "view": str(img.get("view", "")),
        "canonical_view": canonical_view(img.get("view")),
        "exam_source": str(img.get("exam_source", "unknown")),
        "is_spot_mag": bool(img.get("is_spot_mag", False)),
        "tissueden_clean": img.get("tissueden_clean"),
        "manufacturer": str(img.get("manufacturer") or "Unknown"),
        "is_positive": bool(img.get("is_positive", len(anns) > 0)),
        "is_healthy_patient": bool(img.get("is_healthy_patient", False)),
        "supervise": bool(supervise),
        "is_companion_recovered": bool(is_companion_recovered),
        "source": source,
        "annotations": [dict(a) for a in anns] if supervise else [],
    }


def _find_recovered_companion(
    key: Tuple[str, str, str],
    target_cview: str,
    companion_index: Dict[Tuple[str, str, str], List[Dict[str, Any]]],
    excluded_files: set[str],
    companion_dirs: Optional[Sequence[str | Path]] = None,
) -> Optional[Dict[str, Any]]:
    prefix = f"{key[0]}_{key[1]}"
    cands = [
        c
        for c in companion_index.get((prefix, key[2], target_cview), [])
        if c["file_name"] not in excluded_files
    ]
    if not cands:
        return None
    best = dict(max(cands, key=lambda c: (0 if c.get("is_spot_mag") else 1, int(c.get("width", 0)) * int(c.get("height", 0)))))
    if best["width"] <= 0 or best["height"] <= 0:
        for d in [best.get("source_dir", "")] + [str(x) for x in (companion_dirs or [])]:
            if not d:
                continue
            fp = Path(d) / best["file_name"]
            if fp.is_file():
                best["width"], best["height"] = read_png_dimensions(fp)
                break
    return {
        "id": -1,
        "file_name": best["file_name"],
        "width": int(best.get("width", 0)),
        "height": int(best.get("height", 0)),
        "empi_anon": key[0],
        "acc_anon": key[1],
        "side": key[2],
        "view": best.get("view", target_cview),
        "exam_source": "companion_nb03",
        "is_spot_mag": bool(best.get("is_spot_mag", False)),
        "tissueden_clean": None,
        "manufacturer": "Unknown",
        "is_positive": False,
        "is_healthy_patient": False,
    }
