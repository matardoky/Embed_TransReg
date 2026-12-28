"""Extraction légère (en-têtes seuls) de `PixelSpacing` DICOM pour la calibration physique en **mm**.

Règle clinique ACR / IARC : la distance mamelon-lésion (`PNL`) et l'écart `|PNL_MLO - PNL_CC|`
sont définis en **millimètres physiques** (`<= 10 mm = 1 cm`), indépendants du constructeur
(`Hologic ~0.07 mm/px`, `GE ~0.10 mm/px`) et de la taille du sein.

Comme les PNG 16-bit EMBED sont recadrés à l'échelle 1:1 (sans redimensionnement),
`1 pixel PNG = exactement mm_per_px` mm.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from src.data.companion_index import canonical_view


def _norm_id(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        return str(int(val)) if float(val).is_integer() else str(val).strip()
    s = str(val).strip()
    return "" if s.lower() in ("nan", "none", "<na>") else s


def _parse_spacing_pair(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        if len(val) >= 2:
            r, c = float(val[0]), float(val[1])
            if r > 0.0 and c > 0.0 and np.isfinite(r) and np.isfinite(c):
                return 0.5 * (r + c)
        elif len(val) == 1:
            v = float(val[0])
            if v > 0.0 and np.isfinite(v):
                return v
    except (TypeError, ValueError):
        return None
    return None


def extract_mm_per_px_from_dataset(ds: Any) -> Tuple[Optional[float], str]:
    """Extrait `(mm_per_px, source)` depuis un header DICOM `pydicom`."""
    ps = _parse_spacing_pair(getattr(ds, "PixelSpacing", None))
    if ps is not None:
        return float(ps), "PixelSpacing"

    ips = _parse_spacing_pair(getattr(ds, "ImagerPixelSpacing", None))
    if ips is not None:
        mag_raw = getattr(ds, "EstimatedRadiographicMagnificationFactor", None)
        try:
            mag = float(mag_raw) if mag_raw is not None else 1.0
        except (TypeError, ValueError):
            mag = 1.0
        if mag > 0.5 and mag < 4.0 and abs(mag - 1.0) > 1e-3:
            return float(ips / mag), "ImagerPixelSpacing/Mag"
        return float(ips), "ImagerPixelSpacing"
    return None, "missing"


def _resolve_dcm_path(anon_path: str, dicom_root: Path) -> Optional[Path]:
    s = str(anon_path or "").strip()
    if not s:
        return None
    p = Path(s)
    if p.is_file():
        return p
    # Chemins EMBED typiques : "/cohort_1/..." ou "images/cohort_1/..."
    s_rel = s.lstrip("/\\").replace("\\", "/")
    if s_rel.startswith("images/"):
        s_rel = s_rel[len("images/"):]
    cand = dicom_root / s_rel
    if cand.is_file():
        return cand
    return None


def _collect_views_from_exams_jsons(exams_jsons: Sequence[Path]) -> Dict[str, Dict[str, Any]]:
    views: Dict[str, Dict[str, Any]] = {}
    for jp in exams_jsons:
        doc = json.loads(Path(jp).read_text(encoding="utf-8"))
        for ex in doc.get("exams", []):
            empi = _norm_id(ex.get("empi_anon"))
            acc = _norm_id(ex.get("acc_anon"))
            for v in (ex.get("views") or {}).values():
                if not isinstance(v, dict) or not v.get("file_name"):
                    continue
                fn = str(v["file_name"])
                views[fn] = {
                    "file_name": fn,
                    "empi_anon": _norm_id(v.get("empi_anon") or empi),
                    "acc_anon": _norm_id(v.get("acc_anon") or acc),
                    "side": str(v.get("side", "")).strip().upper(),
                    "canonical_view": canonical_view(v.get("canonical_view", "")),
                    "manufacturer": str(v.get("manufacturer", "Unknown")),
                }
    return views


def _build_dicom_path_lookup(
    table_paths: Sequence[Path],
    journal_paths: Sequence[Path] = (),
) -> Tuple[Dict[str, str], Dict[Tuple[str, str, str, str], List[str]]]:
    by_png_name: Dict[str, str] = {}
    by_key: Dict[Tuple[str, str, str, str], List[str]] = defaultdict(list)

    for jp in journal_paths:
        jp = Path(jp)
        if not jp.is_file():
            continue
        df = pd.read_parquet(jp) if jp.suffix.lower() == ".parquet" else pd.read_csv(jp)
        if "png_name" in df.columns and "anon_dicom_path" in df.columns:
            for pn, dp in zip(df["png_name"], df["anon_dicom_path"]):
                pn_s, dp_s = str(pn or "").strip(), str(dp or "").strip()
                if pn_s and dp_s and pn_s not in by_png_name:
                    by_png_name[pn_s] = dp_s

    for tp in table_paths:
        tp = Path(tp)
        if not tp.is_file():
            continue
        cols_want = ["empi_anon", "acc_anon", "ImageLateralityFinal", "side", "ViewPosition", "anon_dicom_path"]
        df = pd.read_parquet(tp) if tp.suffix.lower() == ".parquet" else pd.read_csv(tp, usecols=lambda c: c in cols_want, low_memory=False)
        if "anon_dicom_path" not in df.columns:
            continue
        side_col = "ImageLateralityFinal" if "ImageLateralityFinal" in df.columns else "side"
        for empi, acc, sd, vw, dp in zip(
            df["empi_anon"], df["acc_anon"], df[side_col], df["ViewPosition"], df["anon_dicom_path"]
        ):
            dp_s = str(dp or "").strip()
            if not dp_s:
                continue
            key = (_norm_id(empi), _norm_id(acc), str(sd or "").strip().upper(), canonical_view(vw))
            by_key[key].append(dp_s)
    return by_png_name, by_key


def build_pixel_spacing_cache(
    exams_jsons: Sequence[Path],
    dicom_root: Path,
    table_paths: Sequence[Path],
    out_json: Path,
    journal_paths: Sequence[Path] = (),
) -> Dict[str, Any]:
    """Construit `pixel_spacing_cache.json` par lecture header DICOM (`stop_before_pixels=True`)."""
    import pydicom

    dicom_root = Path(dicom_root)
    views = _collect_views_from_exams_jsons(exams_jsons)
    by_png_name, by_key = _build_dicom_path_lookup(table_paths, journal_paths)

    by_file_name: Dict[str, Dict[str, Any]] = {}
    man_vals: Dict[str, List[float]] = defaultdict(list)
    n_missing_path, n_missing_tag = 0, 0

    for fn, vm in tqdm(views.items(), desc="Extraction PixelSpacing (headers DICOM)"):
        dp_cands: List[str] = []
        if fn in by_png_name:
            dp_cands.append(by_png_name[fn])
        key = (vm["empi_anon"], vm["acc_anon"], vm["side"], vm["canonical_view"])
        dp_cands.extend(by_key.get(key, []))

        dcm_fp: Optional[Path] = None
        for cand in dp_cands:
            dcm_fp = _resolve_dcm_path(cand, dicom_root)
            if dcm_fp is not None:
                break
        if dcm_fp is None:
            n_missing_path += 1
            continue

        try:
            ds = pydicom.dcmread(str(dcm_fp), stop_before_pixels=True)
            mm, src = extract_mm_per_px_from_dataset(ds)
            man = str(getattr(ds, "Manufacturer", "") or vm["manufacturer"] or "Unknown").strip()
        except Exception:
            n_missing_tag += 1
            continue
        if mm is None:
            n_missing_tag += 1
            continue

        by_file_name[fn] = {
            "mm_per_px": round(float(mm), 6),
            "source": src,
            "manufacturer": man,
        }
        man_vals[man].append(float(mm))

    summary_by_man = {
        m: {
            "n": len(vs),
            "median_mm_per_px": round(float(np.median(vs)), 5),
            "min_mm_per_px": round(float(np.min(vs)), 5),
            "max_mm_per_px": round(float(np.max(vs)), 5),
        }
        for m, vs in sorted(man_vals.items())
    }
    doc = {
        "schema": "embed_pixel_spacing_v1",
        "n_views_total": len(views),
        "n_resolved": len(by_file_name),
        "n_missing_dicom_path": n_missing_path,
        "n_missing_spacing_tag": n_missing_tag,
        "summary_by_manufacturer": summary_by_man,
        "by_file_name": by_file_name,
    }
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{out_json}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(str(tmp), str(out_json))

    print(
        f"✅ PixelSpacing extrait : {len(by_file_name):,}/{len(views):,} vues "
        f"(dicom introuvable={n_missing_path}, tag absent={n_missing_tag}) → {out_json}",
        flush=True,
    )
    for m, st in summary_by_man.items():
        print(f"   • {m}: n={st['n']:,} | méd={st['median_mm_per_px']:.4f} mm/px [{st['min_mm_per_px']:.4f}, {st['max_mm_per_px']:.4f}]")
    return doc


def load_pixel_spacing_cache(cache_path: Optional[Any]) -> Dict[str, float]:
    """Charge `{file_name: mm_per_px}` depuis `pixel_spacing_cache.json` (vide si absent)."""
    if not cache_path:
        return {}
    p = Path(cache_path)
    if not p.is_file():
        return {}
    doc = json.loads(p.read_text(encoding="utf-8"))
    raw = doc.get("by_file_name", doc) if isinstance(doc, dict) else {}
    out: Dict[str, float] = {}
    for k, v in raw.items():
        mm = v.get("mm_per_px") if isinstance(v, dict) else v
        try:
            f = float(mm)
            if f > 0.0 and np.isfinite(f):
                out[str(k)] = f
        except (TypeError, ValueError):
            continue
    return out


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Extrait PixelSpacing DICOM (headers seuls) vers pixel_spacing_cache.json.")
    p.add_argument("--exams-jsons", nargs="+", required=True)
    p.add_argument("--dicom-root", required=True)
    p.add_argument("--tables", nargs="+", required=True, help="Parquets/CSV contenant anon_dicom_path.")
    p.add_argument("--journals", nargs="*", default=(), help="Journaux de décodage compagnons optionnels.")
    p.add_argument("--out-json", required=True)
    args = p.parse_args(argv)
    build_pixel_spacing_cache(
        exams_jsons=[Path(x) for x in args.exams_jsons],
        dicom_root=Path(args.dicom_root),
        table_paths=[Path(x) for x in args.tables],
        journal_paths=[Path(x) for x in args.journals],
        out_json=Path(args.out_json),
    )


if __name__ == "__main__":
    main()
