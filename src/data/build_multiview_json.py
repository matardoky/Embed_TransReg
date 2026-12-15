"""Build paired ipsilateral (CC, MLO) JSON datasets from 08a COCO splits."""

from __future__ import annotations

import json
import os
import re
import struct
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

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


def _parse_filename_meta(file_name: str) -> Optional[Dict[str, str]]:
    m = _RIGHT_META_RE.match(os.path.basename(file_name))
    if not m:
        return None
    return {
        "prefix": m.group("prefix"),
        "side": m.group("side").upper(),
        "view": m.group("view").upper(),
    }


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


def build_split_pairs(
    coco_json_path: str | Path,
    split_name: str,
    companion_index: Optional[Dict[Tuple[str, str, str], List[Dict[str, Any]]]] = None,
    companion_dirs: Optional[Sequence[str | Path]] = None,
) -> Dict[str, Any]:
    """Convert one 08a COCO split JSON into paired ipsilateral (CC, MLO) records."""
    data = json.loads(Path(coco_json_path).read_text(encoding="utf-8"))
    images: List[Dict[str, Any]] = data.get("images", [])
    annotations: List[Dict[str, Any]] = data.get("annotations", [])
    categories: List[Dict[str, Any]] = data.get("categories", [{"id": 1, "name": "Mass"}])
    companion_index = companion_index or {}

    anns_by_img: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for a in annotations:
        anns_by_img[int(a["image_id"])].append(a)

    # Group by (empi_anon, acc_anon, side)
    groups: Dict[Tuple[str, str, str], Dict[str, List[Dict[str, Any]]]] = defaultdict(
        lambda: {"CC": [], "MLO": [], "OTHER": []}
    )
    all_08a_files = {str(im["file_name"]) for im in images}

    for im in images:
        im_copy = dict(im)
        im_copy["annotations"] = anns_by_img.get(int(im["id"]), [])
        cview = canonical_view(im.get("view"))
        key = (
            str(im.get("empi_anon", "")),
            str(im.get("acc_anon", "")),
            str(im.get("side", "")).upper(),
        )
        groups[key][cview].append(im_copy)

    pairs: List[Dict[str, Any]] = []
    pair_idx = 0
    stats = {
        "split": split_name,
        "n_original_images": len(images),
        "n_original_annotations": len(annotations),
        "n_pairs_total": 0,
        "n_both_supervised": 0,
        "n_paired_with_dup_companion": 0,
        "n_recovered_companion": 0,
        "n_mono_view_fallback": 0,
        "n_supervised_cc": 0,
        "n_supervised_mlo": 0,
        "n_supervised_other": 0,
    }

    for key in sorted(groups.keys()):
        buckets = groups[key]
        ccs = sorted(buckets["CC"], key=_rank_view_candidate, reverse=True)
        mlos = sorted(buckets["MLO"], key=_rank_view_candidate, reverse=True)
        others = sorted(buckets["OTHER"], key=_rank_view_candidate, reverse=True)

        if ccs and mlos:
            cc0, ml0 = ccs[0], mlos[0]
            pair_idx += 1
            pairs.append(
                {
                    "pair_id": f"{split_name}_{pair_idx:06d}",
                    "empi_anon": key[0],
                    "acc_anon": key[1],
                    "side": key[2],
                    "has_both_views": True,
                    "pairing_type": "both_supervised",
                    "cc": _format_view_entry(cc0, cc0["annotations"], True, False, "08a"),
                    "mlo": _format_view_entry(ml0, ml0["annotations"], True, False, "08a"),
                }
            )
            stats["n_both_supervised"] += 1

            # Pair extra supervised CC images with ml0 (supervise=False to prevent double counting)
            for extra_cc in ccs[1:]:
                pair_idx += 1
                pairs.append(
                    {
                        "pair_id": f"{split_name}_{pair_idx:06d}",
                        "empi_anon": key[0],
                        "acc_anon": key[1],
                        "side": key[2],
                        "has_both_views": True,
                        "pairing_type": "dup_companion_context",
                        "cc": _format_view_entry(extra_cc, extra_cc["annotations"], True, False, "08a"),
                        "mlo": _format_view_entry(ml0, [], False, False, "08a_context"),
                    }
                )
                stats["n_paired_with_dup_companion"] += 1

            for extra_mlo in mlos[1:]:
                pair_idx += 1
                pairs.append(
                    {
                        "pair_id": f"{split_name}_{pair_idx:06d}",
                        "empi_anon": key[0],
                        "acc_anon": key[1],
                        "side": key[2],
                        "has_both_views": True,
                        "pairing_type": "dup_companion_context",
                        "cc": _format_view_entry(cc0, [], False, False, "08a_context"),
                        "mlo": _format_view_entry(extra_mlo, extra_mlo["annotations"], True, False, "08a"),
                    }
                )
                stats["n_paired_with_dup_companion"] += 1

        elif ccs or mlos:
            present_view = "CC" if ccs else "MLO"
            missing_view = "MLO" if ccs else "CC"
            present_list = ccs if ccs else mlos
            recovered = _find_recovered_companion(
                key, missing_view, companion_index, all_08a_files, companion_dirs
            )
            for item in present_list:
                pair_idx += 1
                sup_entry = _format_view_entry(item, item["annotations"], True, False, "08a")
                comp_entry = (
                    _format_view_entry(recovered, [], False, True, "nb03_companion")
                    if recovered is not None
                    else None
                )
                has_both = comp_entry is not None
                ptype = "recovered_companion" if has_both else "mono_view_fallback"
                pairs.append(
                    {
                        "pair_id": f"{split_name}_{pair_idx:06d}",
                        "empi_anon": key[0],
                        "acc_anon": key[1],
                        "side": key[2],
                        "has_both_views": has_both,
                        "pairing_type": ptype,
                        "cc": sup_entry if present_view == "CC" else comp_entry,
                        "mlo": sup_entry if present_view == "MLO" else comp_entry,
                    }
                )
                if has_both:
                    stats["n_recovered_companion"] += 1
                else:
                    stats["n_mono_view_fallback"] += 1

        # Preserve any non-CC/MLO view from 08a safely as mono-view record
        for other_im in others:
            pair_idx += 1
            sup_entry = _format_view_entry(other_im, other_im["annotations"], True, False, "08a")
            pairs.append(
                {
                    "pair_id": f"{split_name}_{pair_idx:06d}",
                    "empi_anon": key[0],
                    "acc_anon": key[1],
                    "side": key[2],
                    "has_both_views": False,
                    "pairing_type": "mono_view_other",
                    "cc": sup_entry,
                    "mlo": None,
                }
            )
            stats["n_mono_view_fallback"] += 1
            stats["n_supervised_other"] += 1

    # Strict preservation invariant on supervised images
    supervised_ids_list: List[int] = []
    for p in pairs:
        for slot in ("cc", "mlo"):
            v = p.get(slot)
            if v and v.get("supervise"):
                supervised_ids_list.append(int(v["image_id"]))
                if p["pairing_type"] != "mono_view_other":
                    if slot == "cc":
                        stats["n_supervised_cc"] += 1
                    else:
                        stats["n_supervised_mlo"] += 1

    orig_ids = [int(im["id"]) for im in images]
    assert len(supervised_ids_list) == len(orig_ids), (
        f"Image count mismatch in {split_name}: {len(supervised_ids_list)} != {len(orig_ids)}"
    )
    assert set(supervised_ids_list) == set(orig_ids), (
        f"Supervised image ID set mismatch in {split_name}"
    )

    stats["n_pairs_total"] = len(pairs)
    n_paired_pairs = len(pairs) - stats["n_mono_view_fallback"]
    stats["paired_rate_pct"] = round(100.0 * n_paired_pairs / max(len(pairs), 1), 2)
    stats["patients"] = sorted({p["empi_anon"] for p in pairs if p.get("empi_anon")})

    return {
        "info": {
            "source_json": str(coco_json_path),
            "split": split_name,
            "schema": "embed_transreg_multiview_pairs_v1",
        },
        "categories": categories,
        "stats": {k: v for k, v in stats.items() if k != "patients"},
        "pairs": pairs,
        "_patients_internal": stats["patients"],
    }


def build_all_multiview_splits(
    split_jsons: Dict[str, str | Path],
    output_dir: str | Path,
    companion_dirs: Optional[Sequence[str | Path]] = None,
    companion_index_paths: Optional[Sequence[str | Path]] = None,
) -> Dict[str, Any]:
    """Build train/val/test multi-view pair JSONs, verify zero patient leakage, and write manifest."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    comp_idx = index_companion_images(companion_dirs=companion_dirs, companion_index_paths=companion_index_paths)
    results: Dict[str, Dict[str, Any]] = {}
    patients_by_split: Dict[str, set[str]] = {}

    for split_name, json_path in split_jsons.items():
        if not json_path or not Path(json_path).is_file():
            continue
        built = build_split_pairs(
            coco_json_path=json_path,
            split_name=split_name,
            companion_index=comp_idx,
            companion_dirs=companion_dirs,
        )
        patients_by_split[split_name] = set(built.pop("_patients_internal"))
        target_json = out_path / f"multiview_pairs_{split_name}.json"
        target_json.write_text(json.dumps(built), encoding="utf-8")
        results[split_name] = {
            "json_path": str(target_json),
            **built["stats"],
        }

    # Zero patient leakage check across Train / Val / Test
    tr_p = patients_by_split.get("train", set())
    va_p = patients_by_split.get("val", set())
    te_p = patients_by_split.get("test", set())
    if tr_p and va_p:
        assert tr_p.isdisjoint(va_p), f"Patient leakage between train and val: {len(tr_p & va_p)}"
    if tr_p and te_p:
        assert tr_p.isdisjoint(te_p), f"Patient leakage between train and test: {len(tr_p & te_p)}"
    if va_p and te_p:
        assert va_p.isdisjoint(te_p), f"Patient leakage between val and test: {len(va_p & te_p)}"

    manifest = {
        "schema": "embed_transreg_multiview_manifest_v1",
        "n_indexed_companion_groups": len(comp_idx),
        "splits": results,
    }
    manifest_path = out_path / "multiview_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
