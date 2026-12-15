"""Recover and decode missing 16-bit ipsilateral (CC <-> MLO) companion DICOMs for TransReg v2+."""

from __future__ import annotations

import hashlib
import json
import os
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from src.data.build_multiview_json import canonical_view

_JOURNAL_COLUMNS: List[str] = [
    "anon_dicom_path",
    "png_name",
    "png_full_path",
    "empi_anon",
    "acc_anon",
    "side",
    "view",
    "split",
    "companion_source",
    "is_spot_mag",
    "bit_depth",
    "margin_px",
    "flip_horz",
    "orig_w",
    "orig_h",
    "crop_x1",
    "crop_y1",
    "crop_w",
    "crop_h",
    "status",
]


def _norm_id_str(val: Any) -> str:
    """Normalize string/numeric identifier without losing integer formatting."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        if float(val).is_integer():
            return str(int(val))
        return str(val).strip()
    s = str(val).strip()
    return "" if s.lower() in ("nan", "none", "<na>") else s


def _parse_spot_mag_int(val: Any) -> int:
    """Parse EMBED spot_mag column safely across numeric/string representations."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return 0
    if isinstance(val, bool):
        return int(val)
    try:
        f = float(val)
        if np.isnan(f):
            return 0
        return int(round(f))
    except (TypeError, ValueError):
        s = str(val).strip().lower()
        if s in ("true", "1", "yes"):
            return 1
        return 0


def check_flip_horz(ds: Any, meta_side: Optional[str] = None) -> bool:
    """Match NB 08a horizontal chest-wall orientation rule."""
    lat = str(getattr(ds, "ImageLaterality", None) or getattr(ds, "Laterality", None) or meta_side or "").strip().upper()
    po = getattr(ds, "PatientOrientation", None)
    if po is None or len(po) < 1:
        return False
    p0 = str(po[0]).strip().upper()
    return (lat == "L" and "A" in p0) or (lat == "R" and "P" in p0)


def decode_dicom(dcm_path: str, bit_depth: int = 16, meta_side: Optional[str] = None) -> Tuple[np.ndarray, bool, int, int]:
    """Decode DICOM into uint16/uint8 image matching NB 08a bit-for-bit."""
    import pydicom

    ds = pydicom.dcmread(dcm_path)
    flip_h = check_flip_horz(ds, meta_side)
    arr = ds.pixel_array.astype(np.float32)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    orig_h, orig_w = arr.shape[:2]
    if arr.min() < 0:
        arr -= arr.min()
    if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        arr = arr.max() - arr
    if flip_h:
        arr = np.fliplr(arr).copy()
    step = max(1, min(orig_h, orig_w) // 400)
    lo, hi = np.percentile(arr[::step, ::step], (0.5, 99.5))
    arr = np.clip((arr - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    img = np.round(arr * 65535.0).astype(np.uint16) if bit_depth == 16 else np.round(arr * 255.0).astype(np.uint8)
    return img, flip_h, int(orig_w), int(orig_h)


def segment_breast(img: np.ndarray, margin: int = 15) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Crop breast foreground with unified margin matching NB 08a bit-for-bit."""
    h, w = img.shape[:2]
    u8 = (img >> 8).astype(np.uint8) if img.dtype == np.uint16 else img.astype(np.uint8)
    scale = min(1.0, 1024.0 / max(h, w))
    work = (
        cv2.resize(u8, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else u8
    )
    lo, hi = np.percentile(work, (5, 99))
    binary = (work > max(5.0, lo + 0.05 * max(hi - lo, 1.0))).astype(np.uint8) * 255
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    n_lbl, _, stats_cc, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n_lbl <= 1:
        return img.copy(), (0, 0, int(w), int(h))
    best = int(np.argmax(stats_cc[1:, cv2.CC_STAT_AREA])) + 1
    bx, by, bw, bh = stats_cc[best, :4]
    x1, y1 = max(0, int(bx / scale) - margin), max(0, int(by / scale) - margin)
    x2, y2 = min(w, int((bx + bw) / scale) + margin), min(h, int((by + bh) / scale) + margin)
    if x2 <= x1 + 16 or y2 <= y1 + 16:
        return img.copy(), (0, 0, int(w), int(h))
    return img[y1:y2, x1:x2].copy(), (int(x1), int(y1), int(x2 - x1), int(y2 - y1))


def resolve_dcm(anon_path: str, root: str) -> Optional[str]:
    """Resolve EMBED anon_dicom_path onto Drive / local filesystem matching NB 08a."""
    p = str(anon_path).replace("\\", "/")
    if os.path.isfile(p):
        return p
    for tag in ("anon_dicom/", "images/"):
        if tag in p:
            cand = os.path.join(root, p.split(tag, 1)[1].lstrip("/"))
            if os.path.isfile(cand):
                return cand
    if "cohort_" in p:
        cand = os.path.join(root, "cohort_" + p.split("cohort_", 1)[1].lstrip("/"))
        if os.path.isfile(cand):
            return cand
    return None


def deterministic_png_name(empi_anon: str, acc_anon: str, side: str, view: str, anon_dicom_path: str) -> str:
    """Compute NB 08a-compatible deterministic PNG filename."""
    ap_norm = str(anon_dicom_path).replace("\\", "/")
    h10 = hashlib.md5(ap_norm.encode("utf-8")).hexdigest()[:10]
    return f"{_norm_id_str(empi_anon)}_{_norm_id_str(acc_anon)}_{str(side).strip().upper()}_{str(view).strip().upper()}_{h10}.png"


def find_missing_companion_slots(split_jsons: Dict[str, str | Path]) -> Dict[str, Any]:
    """Identify every (empi_anon, acc_anon, side) exam lacking its opposite CC/MLO view in 08a COCO JSONs."""
    missing_slots_by_split: Dict[str, List[Dict[str, str]]] = {}
    all_08a_files: set[str] = set()
    patients_by_split: Dict[str, set[str]] = {}

    for split_name, json_path in split_jsons.items():
        if not json_path or not Path(json_path).is_file():
            continue
        data = json.loads(Path(json_path).read_text(encoding="utf-8"))
        images: List[Dict[str, Any]] = data.get("images", [])

        groups: Dict[Tuple[str, str, str], set[str]] = defaultdict(set)
        split_pats: set[str] = set()
        for im in images:
            all_08a_files.add(os.path.basename(str(im["file_name"])))
            empi = _norm_id_str(im.get("empi_anon", ""))
            acc = _norm_id_str(im.get("acc_anon", ""))
            side = str(im.get("side", "")).strip().upper()
            if empi:
                split_pats.add(empi)
            cview = canonical_view(im.get("view"))
            if cview in ("CC", "MLO"):
                groups[(empi, acc, side)].add(cview)

        slots: List[Dict[str, str]] = []
        for (empi, acc, side) in sorted(groups.keys()):
            present = groups[(empi, acc, side)]
            if "CC" in present and "MLO" not in present:
                slots.append(
                    {
                        "split": str(split_name),
                        "empi_anon": empi,
                        "acc_anon": acc,
                        "side": side,
                        "present_cview": "CC",
                        "target_cview": "MLO",
                    }
                )
            elif "MLO" in present and "CC" not in present:
                slots.append(
                    {
                        "split": str(split_name),
                        "empi_anon": empi,
                        "acc_anon": acc,
                        "side": side,
                        "present_cview": "MLO",
                        "target_cview": "CC",
                    }
                )
        missing_slots_by_split[str(split_name)] = slots
        patients_by_split[str(split_name)] = split_pats

    return {
        "missing_slots_by_split": missing_slots_by_split,
        "all_08a_files": all_08a_files,
        "patients_by_split": patients_by_split,
    }


def _read_parquet_metadata_index(
    parquet_path: Optional[str | Path],
    needed_prefixes: set[Tuple[str, str, str]],
    source_tag: str,
    require_2d: bool = False,
    exclude_spot_mag: bool = False,
    excluded_pats: Optional[set[str]] = None,
) -> Dict[Tuple[str, str, str, str], List[Dict[str, Any]]]:
    """Read required columns from EMBED parquet and index candidate companion DICOMs by (empi, acc, side, cview)."""
    idx: Dict[Tuple[str, str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    if not parquet_path or not Path(parquet_path).is_file() or not needed_prefixes:
        return idx

    p = Path(parquet_path)
    desired_cols = [
        "anon_dicom_path",
        "empi_anon",
        "acc_anon",
        "ImageLateralityFinal",
        "ViewPosition",
        "FinalImageType",
        "spot_mag",
    ]
    read_cols: Optional[List[str]] = None
    try:
        import pyarrow.parquet as pq

        avail = set(pq.read_schema(str(p)).names)
        read_cols = [c for c in desired_cols if c in avail]
    except Exception:
        read_cols = None

    df = pd.read_parquet(str(p), columns=read_cols) if read_cols else pd.read_parquet(str(p))
    if df.empty or "anon_dicom_path" not in df.columns:
        return idx

    needed_empis = {k[0] for k in needed_prefixes}
    # Fast vectorized prefilter on empi_anon before row-wise canonical ranking
    empis_norm = df["empi_anon"].map(_norm_id_str)
    mask = empis_norm.isin(needed_empis)
    if excluded_pats:
        mask = mask & (~empis_norm.isin(excluded_pats))
    sub = df.loc[mask]
    if sub.empty:
        return idx

    has_img_type = "FinalImageType" in sub.columns
    has_spot = "spot_mag" in sub.columns
    lat_col = "ImageLateralityFinal" if "ImageLateralityFinal" in sub.columns else None
    view_col = "ViewPosition" if "ViewPosition" in sub.columns else None
    if lat_col is None or view_col is None:
        return idx

    for row in sub.to_dict(orient="records"):
        ap = str(row.get("anon_dicom_path") or "").strip()
        if not ap:
            continue
        empi = _norm_id_str(row.get("empi_anon"))
        acc = _norm_id_str(row.get("acc_anon"))
        side = str(row.get(lat_col) or "").strip().upper()
        if (empi, acc, side) not in needed_prefixes:
            continue

        raw_view = str(row.get(view_col) or "").strip().upper()
        cview = canonical_view(raw_view)
        if cview not in ("CC", "MLO"):
            continue

        img_type = str(row.get("FinalImageType") or "2D").strip() if has_img_type else "2D"
        is_2d = img_type.upper() == "2D"
        if require_2d and not is_2d:
            continue

        spot_int = _parse_spot_mag_int(row.get("spot_mag")) if has_spot else 0
        is_spot = (spot_int != 0) or ("SPOT" in raw_view) or ("MAG" in raw_view)
        if exclude_spot_mag and is_spot:
            continue

        idx[(empi, acc, side, cview)].append(
            {
                "anon_dicom_path": ap,
                "empi_anon": empi,
                "acc_anon": acc,
                "side": side,
                "view": raw_view,
                "canonical_view": cview,
                "companion_source": source_tag,
                "is_2d": is_2d,
                "is_spot_mag": is_spot,
                "is_exact_std_view": int(raw_view in ("CC", "MLO")),
            }
        )
    return idx


def _rank_companion_candidate(cand: Dict[str, Any]) -> Tuple[int, int, int, int, str]:
    """Rank best companion DICOM: standard CC/MLO > non-spot > 2D > screening > lexicographical path."""
    return (
        int(cand.get("is_exact_std_view", 0)),
        1 if not bool(cand.get("is_spot_mag", False)) else 0,
        1 if bool(cand.get("is_2d", True)) else 0,
        1 if cand.get("companion_source") == "screening" else 0,
        str(cand.get("anon_dicom_path", "")),
    )


def select_companion_dicoms(
    missing_slots_by_split: Dict[str, List[Dict[str, str]]],
    screening_parquet: Optional[str | Path],
    diagnostic_parquet: Optional[str | Path] = None,
    excluded_files: Optional[Iterable[str]] = None,
    val_pats: Optional[set[str]] = None,
    test_pats: Optional[set[str]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Select one optimal companion DICOM per missing slot with strict Screening-only Val/Test & zero leakage."""
    excl = {os.path.basename(str(f)) for f in (excluded_files or ())}
    val_set = set(val_pats or ())
    test_set = set(test_pats or ())
    vt_excluded = val_set | test_set

    all_prefixes: set[Tuple[str, str, str]] = set()
    train_prefixes: set[Tuple[str, str, str]] = set()
    for sp, slots in missing_slots_by_split.items():
        for sl in slots:
            key3 = (sl["empi_anon"], sl["acc_anon"], sl["side"])
            all_prefixes.add(key3)
            if sp == "train":
                train_prefixes.add(key3)

    scr_idx = _read_parquet_metadata_index(
        screening_parquet,
        needed_prefixes=all_prefixes,
        source_tag="screening",
        require_2d=False,
        exclude_spot_mag=False,
        excluded_pats=None,
    )

    # Diagnostic parquet may ONLY supply Train companions, strictly 2D FFDM non-spot and 0 Val/Test patients
    dx_idx = _read_parquet_metadata_index(
        diagnostic_parquet,
        needed_prefixes=train_prefixes,
        source_tag="diagnostic",
        require_2d=True,
        exclude_spot_mag=True,
        excluded_pats=vt_excluded,
    )

    by_dicom: Dict[str, Dict[str, Any]] = {}
    summary_splits: Dict[str, Dict[str, int]] = {}

    for split_name, slots in missing_slots_by_split.items():
        sp_stats = {
            "missing_slots": len(slots),
            "matched_screening": 0,
            "matched_diagnostic": 0,
            "matched_total": 0,
            "unmatched": 0,
        }
        for sl in slots:
            key4 = (sl["empi_anon"], sl["acc_anon"], sl["side"], sl["target_cview"])
            scr_cands = [
                c
                for c in scr_idx.get(key4, [])
                if deterministic_png_name(c["empi_anon"], c["acc_anon"], c["side"], c["view"], c["anon_dicom_path"]) not in excl
            ]
            chosen: Optional[Dict[str, Any]] = None
            if scr_cands:
                chosen = max(scr_cands, key=_rank_companion_candidate)
                sp_stats["matched_screening"] += 1
            elif split_name == "train":
                dx_cands = [
                    c
                    for c in dx_idx.get(key4, [])
                    if deterministic_png_name(c["empi_anon"], c["acc_anon"], c["side"], c["view"], c["anon_dicom_path"]) not in excl
                ]
                if dx_cands:
                    chosen = max(dx_cands, key=_rank_companion_candidate)
                    assert chosen["empi_anon"] not in vt_excluded, (
                        f"Patient leakage blocked for Diagnostic companion in Train: {chosen['empi_anon']}"
                    )
                    sp_stats["matched_diagnostic"] += 1

            if chosen is None:
                sp_stats["unmatched"] += 1
                continue

            sp_stats["matched_total"] += 1
            ap = chosen["anon_dicom_path"]
            if ap not in by_dicom:
                rec = dict(chosen)
                rec["split"] = str(split_name)
                rec["png_name"] = deterministic_png_name(
                    rec["empi_anon"], rec["acc_anon"], rec["side"], rec["view"], ap
                )
                by_dicom[ap] = rec

        summary_splits[split_name] = sp_stats

    candidates = sorted(by_dicom.values(), key=lambda c: (c["split"], c["png_name"]))
    summary = {
        "total_candidates": len(candidates),
        "splits": summary_splits,
    }
    return candidates, summary


def _atomic_write_parquet(df: pd.DataFrame, dst_path: Path) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_path.with_name(f"{dst_path.name}.tmp.{os.getpid()}")
    df.to_parquet(str(tmp), index=False)
    os.replace(str(tmp), str(dst_path))


def _decode_single_candidate(
    cand: Dict[str, Any],
    dicom_root: str,
    out_img_dir: str,
    bit_depth: int,
    margin_px: int,
    decode_fn: Optional[Callable[[Dict[str, Any]], Tuple[np.ndarray, bool, int, int]]] = None,
) -> Dict[str, Any]:
    ap = str(cand["anon_dicom_path"])
    png_name = str(
        cand.get("png_name")
        or deterministic_png_name(cand["empi_anon"], cand["acc_anon"], cand["side"], cand["view"], ap)
    )
    out_path = os.path.join(out_img_dir, png_name)

    try:
        if decode_fn is not None:
            img, fh, ow, oh = decode_fn(cand)
        else:
            dcm_file = resolve_dcm(ap, dicom_root)
            if dcm_file is None:
                return {"anon_dicom_path": ap, "status": "missing_dcm", "error": f"DICOM not found: {ap}"}
            img, fh, ow, oh = decode_dicom(dcm_file, bit_depth=bit_depth, meta_side=cand.get("side"))

        crop, (cx1, cy1, cw, ch) = segment_breast(img, margin=margin_px)
        tmp_png = f"{out_path}.tmp.{os.getpid()}.png"
        if not cv2.imwrite(tmp_png, crop):
            raise OSError(f"cv2.imwrite failed on {tmp_png}")
        os.replace(tmp_png, out_path)
        return {
            "anon_dicom_path": ap,
            "png_name": png_name,
            "png_full_path": out_path,
            "empi_anon": str(cand["empi_anon"]),
            "acc_anon": str(cand["acc_anon"]),
            "side": str(cand["side"]).upper(),
            "view": str(cand["view"]).upper(),
            "split": str(cand.get("split", "")),
            "companion_source": str(cand.get("companion_source", "screening")),
            "is_spot_mag": bool(cand.get("is_spot_mag", False)),
            "bit_depth": int(bit_depth),
            "margin_px": int(margin_px),
            "flip_horz": bool(fh),
            "orig_w": int(ow),
            "orig_h": int(oh),
            "crop_x1": int(cx1),
            "crop_y1": int(cy1),
            "crop_w": int(cw),
            "crop_h": int(ch),
            "status": "ok",
        }
    except Exception as exc:
        return {"anon_dicom_path": ap, "status": "error", "error": repr(exc)}


def _worker_decode_task(task: Tuple[Dict[str, Any], str, str, int, int]) -> Dict[str, Any]:
    cand, dicom_root, out_img_dir, bit_depth, margin_px = task
    return _decode_single_candidate(
        cand=cand,
        dicom_root=dicom_root,
        out_img_dir=out_img_dir,
        bit_depth=bit_depth,
        margin_px=margin_px,
        decode_fn=None,
    )


def _write_companion_zip(journal_rows: Sequence[Dict[str, Any]], out_img_dir: Path, zip_path: Path) -> int:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = zip_path.with_name(f"{zip_path.name}.tmp.{os.getpid()}")
    seen: set[str] = set()
    written = 0
    with zipfile.ZipFile(str(tmp_zip), mode="w", compression=zipfile.ZIP_STORED) as zf:
        for row in sorted(journal_rows, key=lambda r: str(r.get("png_name", ""))):
            if row.get("status") != "ok":
                continue
            fn = str(row.get("png_name") or "")
            if not fn or fn in seen:
                continue
            cand_p = out_img_dir / fn
            if not cand_p.is_file() and row.get("png_full_path"):
                cand_p = Path(str(row["png_full_path"]))
            if cand_p.is_file():
                zf.write(str(cand_p), arcname=fn)
                seen.add(fn)
                written += 1
    os.replace(str(tmp_zip), str(zip_path))
    return written


def decode_companion_batch(
    candidates: Sequence[Dict[str, Any]],
    dicom_root: str | Path,
    out_img_dir: str | Path,
    journal_parquet: str | Path,
    bit_depth: int = 16,
    margin_px: int = 15,
    workers: int = 4,
    zip_path: Optional[str | Path] = None,
    decode_fn: Optional[Callable[[Dict[str, Any]], Tuple[np.ndarray, bool, int, int]]] = None,
) -> Dict[str, Any]:
    """Incrementally decode missing 16-bit companion DICOMs into PNGs, journal parquet, and optional ZIP_STORED archive."""
    out_dir = Path(out_img_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    j_path = Path(journal_parquet)
    j_path.parent.mkdir(parents=True, exist_ok=True)

    disk_pngs: Optional[set[str]] = None
    try:
        with os.scandir(out_dir) as it:
            disk_pngs = {e.name for e in it if e.name.lower().endswith(".png")}
    except OSError:
        disk_pngs = None

    journal: Dict[str, Dict[str, Any]] = {}
    if j_path.is_file():
        df_old = pd.read_parquet(str(j_path))
        for r in df_old.to_dict(orient="records"):
            if (
                str(r.get("status") or "").lower() == "ok"
                and int(r.get("bit_depth", -1)) == int(bit_depth)
                and int(r.get("margin_px", -1)) == int(margin_px)
            ):
                fn = str(r.get("png_name") or "")
                if disk_pngs is not None and fn not in disk_pngs:
                    continue
                journal[str(r["anon_dicom_path"])] = r

    todo = [dict(c) for c in candidates if str(c["anon_dicom_path"]) not in journal]
    newly_decoded = 0
    errors: List[Dict[str, Any]] = []

    if todo:
        use_pool = int(workers) > 1 and decode_fn is None and len(todo) > 1
        if use_pool:
            tasks = [(c, str(dicom_root), str(out_dir), int(bit_depth), int(margin_px)) for c in todo]
            with ProcessPoolExecutor(max_workers=int(workers)) as ex:
                for res in tqdm(
                    ex.map(_worker_decode_task, tasks),
                    total=len(tasks),
                    desc=f"DICOM->PNG Companions ({bit_depth}b)",
                ):
                    if res.get("status") == "ok":
                        journal[res["anon_dicom_path"]] = res
                        newly_decoded += 1
                        if newly_decoded % 100 == 0:
                            _atomic_write_parquet(
                                pd.DataFrame(list(journal.values()), columns=_JOURNAL_COLUMNS), j_path
                            )
                    else:
                        errors.append(res)
        else:
            for c in tqdm(todo, total=len(todo), desc=f"DICOM->PNG Companions ({bit_depth}b)", disable=decode_fn is not None):
                res = _decode_single_candidate(
                    cand=c,
                    dicom_root=str(dicom_root),
                    out_img_dir=str(out_dir),
                    bit_depth=int(bit_depth),
                    margin_px=int(margin_px),
                    decode_fn=decode_fn,
                )
                if res.get("status") == "ok":
                    journal[res["anon_dicom_path"]] = res
                    newly_decoded += 1
                    if newly_decoded % 100 == 0:
                        _atomic_write_parquet(
                            pd.DataFrame(list(journal.values()), columns=_JOURNAL_COLUMNS), j_path
                        )
                else:
                    errors.append(res)

    all_rows = list(journal.values())
    df_out = pd.DataFrame(all_rows, columns=_JOURNAL_COLUMNS) if all_rows else pd.DataFrame(columns=_JOURNAL_COLUMNS)
    _atomic_write_parquet(df_out, j_path)

    zip_written = 0
    if zip_path is not None and all_rows:
        zp = Path(zip_path)
        if newly_decoded > 0 or not zp.is_file():
            zip_written = _write_companion_zip(all_rows, out_dir, zp)

    return {
        "candidates_requested": len(candidates),
        "reused_from_journal": len(candidates) - len(todo),
        "newly_decoded": newly_decoded,
        "errors_count": len(errors),
        "errors_sample": errors[:5],
        "journal_total_ok": len(all_rows),
        "journal_parquet": str(j_path),
        "out_img_dir": str(out_dir),
        "zip_path": str(zip_path) if zip_path is not None else None,
        "zip_files_written": zip_written,
    }
