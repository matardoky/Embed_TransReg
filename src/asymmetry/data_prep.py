"""Préparation incrémentale crash-safe des PNG 16-bit natifs manquants et extraction `PixelSpacing`.

Garanties :
- **1 seule lecture DICOM (`pydicom.dcmread`)** par vue manquante (header `PixelSpacing` + pixels 16-bit).
- **Zéro redimensionnement sur disque** : les nouveaux PNG sont décodés avec la même règle exacte que
  `decode_dicom` + `segment_breast(margin=15)` (`08a/09/10`).
- **Lecture seule sur `08a/09/10`** : les PNG déjà présents sur Drive ne sont jamais redécodés.
- **Extraction `PixelSpacing` parallélisée** (`ThreadPoolExecutor`) avec checkpoints atomiques & `tqdm`.
- **Archive unique `asym_cohort_16bit.zip` (`ZIP_STORED`)** avec pré-vérification *fail-fast* (`file_size > 0`),
  staging SSD local conditionnel (garde-fou disque `1.15x`) et transfert atomique vers Drive.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable

from src.asymmetry.cohort_builder import REQUIRED_4VIEWS
from src.data.decode_missing_companions import check_flip_horz, segment_breast
from src.data.extract_pixel_spacing import extract_mm_per_px_from_dataset


def extract_pixel_spacing_from_dicom(dcm_path: str) -> Dict[str, Any]:
    """Lit uniquement l'en-tête DICOM (`stop_before_pixels=True`) et extrait `mm_per_px`."""
    import pydicom

    ds = pydicom.dcmread(dcm_path, stop_before_pixels=True)
    mm_per_px, source = extract_mm_per_px_from_dataset(ds)
    return {
        "mm_per_px": mm_per_px,
        "source": source,
        "manufacturer": str(getattr(ds, "Manufacturer", "") or "").strip(),
    }


def _decode_dataset_to_u16(ds: Any, meta_side: Optional[str] = None) -> Tuple[np.ndarray, bool, int, int]:
    """Convertit un `pydicom.Dataset` déjà lu en `uint16` (parité bit-à-bit avec `decode_dicom`)."""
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
    img16 = np.round(arr * 65535.0).astype(np.uint16)
    return img16, flip_h, int(orig_w), int(orig_h)


def build_canonical_png_name(empi_anon: str, acc_anon: str, view_key: str, dicom_path: str) -> str:
    """Construit un nom PNG 16-bit déterministe compatible avec `companion_index.py`."""
    h10 = hashlib.md5(str(dicom_path).encode("utf-8")).hexdigest()[:10]
    return f"{empi_anon}_{acc_anon}_{view_key}_{h10}.png"


def resolve_dicom_full_path(anon_dicom_path: str, dicom_roots: Sequence[str | Path]) -> Optional[Path]:
    """Résout le chemin DICOM EMBED à partir de `anon_dicom_path` et des racines Drive/locales."""
    raw = str(anon_dicom_path or "").strip()
    if not raw:
        return None
    p = Path(raw)
    if p.is_file():
        return p
    norm = raw.replace("\\", "/")
    idx = norm.find("cohort_")
    rel_candidates = [norm[idx:]] if idx >= 0 else []
    rel_candidates.append(norm.lstrip("/"))
    rel_candidates.append(Path(norm).name)
    for root in dicom_roots:
        r = Path(root)
        for rel in rel_candidates:
            cand = r / rel
            if cand.is_file():
                return cand
    return None


def _decode_one_view_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    """Lit 1 seule fois le DICOM, extrait `PixelSpacing` et sauvegarde le PNG 16-bit (`margin=15`)."""
    import pydicom

    dcm_full = task["dicom_full_path"]
    out_png = task["out_png_path"]
    side = task["side"]
    tmp_png = f"{out_png}.tmp.{os.getpid()}.png"
    try:
        ds = pydicom.dcmread(dcm_full)
        mm_per_px, ps_source = extract_mm_per_px_from_dataset(ds)
        manufacturer = str(getattr(ds, "Manufacturer", "") or "").strip()
        img16, flip_h, orig_w, orig_h = _decode_dataset_to_u16(ds, meta_side=side)
        cropped, (cx1, cy1, cw, ch) = segment_breast(img16, margin=15)

        Path(out_png).parent.mkdir(parents=True, exist_ok=True)
        ok = cv2.imwrite(tmp_png, cropped)
        if not ok:
            raise IOError(f"cv2.imwrite a échoué pour {out_png}")
        os.replace(tmp_png, out_png)
        return {
            "status": "ok",
            "error": "",
            "anon_dicom_path": task["anon_dicom_path"],
            "png_name": Path(out_png).name,
            "png_full_path": str(out_png),
            "empi_anon": task["empi_anon"],
            "acc_anon": task["acc_anon"],
            "view_key": task["view_key"],
            "bit_depth": 16,
            "margin_px": 15,
            "flip_horz": bool(flip_h),
            "orig_w": int(orig_w),
            "orig_h": int(orig_h),
            "crop_x1": int(cx1),
            "crop_y1": int(cy1),
            "crop_w": int(cw),
            "crop_h": int(ch),
            "mm_per_px": mm_per_px,
            "ps_source": ps_source,
            "manufacturer": manufacturer,
        }
    except Exception as exc:
        if os.path.exists(tmp_png):
            try:
                os.remove(tmp_png)
            except OSError:
                pass
        return {
            "status": "error",
            "error": str(exc),
            "anon_dicom_path": task["anon_dicom_path"],
            "png_name": Path(out_png).name,
            "png_full_path": str(out_png),
            "empi_anon": task["empi_anon"],
            "acc_anon": task["acc_anon"],
            "view_key": task["view_key"],
            "bit_depth": 16,
            "margin_px": 15,
            "flip_horz": False,
            "orig_w": 0,
            "orig_h": 0,
            "crop_x1": 0,
            "crop_y1": 0,
            "crop_w": 0,
            "crop_h": 0,
            "mm_per_px": None,
            "ps_source": "",
            "manufacturer": "",
        }


def _ps_header_worker(item: Tuple[str, str]) -> Tuple[str, Optional[Dict[str, Any]]]:
    png_name, dcm_full = item
    try:
        ps_info = extract_pixel_spacing_from_dicom(dcm_full)
        if isinstance(ps_info, dict) and ps_info.get("mm_per_px"):
            return png_name, ps_info
    except Exception:
        pass
    return png_name, None


def _atomic_save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{path}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(str(tmp), str(path))


def _atomic_save_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{path}.tmp.{os.getpid()}")
    df.to_parquet(tmp, index=False)
    os.replace(str(tmp), str(path))


def decode_missing_cohort_views(
    cohort_df: pd.DataFrame,
    out_png_dir: str | Path,
    journal_path: str | Path,
    pixel_spacing_json_path: str | Path,
    dicom_roots: Sequence[str | Path],
    existing_pixel_spacing_cache: Optional[Mapping[str, Any]] = None,
    num_workers: int = 4,
    checkpoint_every: int = 200,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Décode uniquement les vues sans PNG existant (1x `dcmread`, reprise atomique) et enrichit `pixel_spacing_asym.json`."""
    out_dir = Path(out_png_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    j_path = Path(journal_path)
    ps_path = Path(pixel_spacing_json_path)

    # Charger journal existant pour reprise crash-safe
    done_records: Dict[str, Dict[str, Any]] = {}
    if j_path.is_file():
        prev_df = pd.read_parquet(j_path)
        for r in prev_df.to_dict(orient="records"):
            if str(r.get("status", "")).lower() == "ok":
                done_records[str(r["png_name"])] = r

    ps_map: Dict[str, Any] = dict(existing_pixel_spacing_cache or {})
    if ps_path.is_file():
        with open(ps_path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
            if isinstance(loaded, dict):
                ps_map.update(loaded.get("by_png", loaded))

    out_cohort = cohort_df.copy()
    tasks: List[Dict[str, Any]] = []
    seen_targets: set[str] = set()
    missing_dicoms = 0
    missing_examples: List[str] = []
    ps_only_tasks: List[Tuple[str, str]] = []
    seen_ps: set[str] = set()

    for vkey in REQUIRED_4VIEWS:
        side = vkey.split("_")[0]
        resolved_col: List[str] = []
        for row in out_cohort.itertuples(index=False):
            existing_png = str(getattr(row, f"png_{vkey}", "") or "").strip()
            dcm_raw = str(getattr(row, f"dicom_{vkey}", "") or "").strip()
            if existing_png:
                resolved_col.append(existing_png)
                if existing_png not in ps_map and existing_png not in seen_ps and dcm_raw:
                    dcm_full = resolve_dicom_full_path(dcm_raw, dicom_roots)
                    if dcm_full is not None:
                        seen_ps.add(existing_png)
                        ps_only_tasks.append((existing_png, str(dcm_full)))
                continue

            target_name = build_canonical_png_name(str(row.pid_str), str(row.acc_str), vkey, dcm_raw)
            resolved_col.append(target_name)
            target_path = out_dir / target_name
            if target_name in done_records and target_path.is_file():
                continue
            if target_name in seen_targets:
                continue
            dcm_full = resolve_dicom_full_path(dcm_raw, dicom_roots)
            if dcm_full is None:
                missing_dicoms += 1
                if len(missing_examples) < 5:
                    missing_examples.append(dcm_raw)
                continue
            seen_targets.add(target_name)
            tasks.append(
                {
                    "anon_dicom_path": dcm_raw,
                    "dicom_full_path": str(dcm_full),
                    "out_png_path": str(target_path),
                    "empi_anon": str(row.pid_str),
                    "acc_anon": str(row.acc_str),
                    "view_key": vkey,
                    "side": side,
                }
            )
        out_cohort[f"resolved_png_{vkey}"] = resolved_col

    # 1. Extraction parallélisée des headers PixelSpacing manquants (PNG existants)
    ps_new_from_existing = 0
    if ps_only_tasks:
        io_workers = min(8, max(1, int(num_workers) * 2))
        with ThreadPoolExecutor(max_workers=io_workers) as tpool:
            futs = [tpool.submit(_ps_header_worker, item) for item in ps_only_tasks]
            for idx_i, fut in enumerate(
                tqdm(as_completed(futs), total=len(futs), desc="PixelSpacing headers (existants)"),
                start=1,
            ):
                png_name, ps_info = fut.result()
                if ps_info is not None:
                    ps_map[png_name] = ps_info
                    ps_new_from_existing += 1
                if idx_i % max(1, checkpoint_every) == 0:
                    _atomic_save_json(ps_path, {"schema": "pixel_spacing_asym_v1", "by_png": ps_map})
        _atomic_save_json(ps_path, {"schema": "pixel_spacing_asym_v1", "by_png": ps_map})

    # 2. Décodage incrémental des vues manquantes (1x dcmread par DICOM)
    n_ok_new = 0
    n_err_new = 0
    error_examples: List[str] = []

    def _record_result(res: Dict[str, Any]) -> None:
        nonlocal n_ok_new, n_err_new
        if res["status"] == "ok":
            done_records[res["png_name"]] = res
            n_ok_new += 1
            if res.get("mm_per_px"):
                ps_map[res["png_name"]] = {
                    "mm_per_px": float(res["mm_per_px"]),
                    "source": res.get("ps_source", ""),
                    "manufacturer": res.get("manufacturer", ""),
                }
        else:
            n_err_new += 1
            if len(error_examples) < 5:
                error_examples.append(f"{res.get('png_name')}: {res.get('error')}")

    if tasks:
        if num_workers <= 1:
            for idx_i, t in enumerate(tqdm(tasks, total=len(tasks), desc="Décodage 16-bit delta"), start=1):
                _record_result(_decode_one_view_worker(t))
                if idx_i % max(1, checkpoint_every) == 0:
                    _atomic_save_parquet(pd.DataFrame(list(done_records.values())), j_path)
                    _atomic_save_json(ps_path, {"schema": "pixel_spacing_asym_v1", "by_png": ps_map})
        else:
            with ProcessPoolExecutor(max_workers=int(num_workers)) as pool:
                futs = [pool.submit(_decode_one_view_worker, t) for t in tasks]
                for idx_i, fut in enumerate(
                    tqdm(as_completed(futs), total=len(futs), desc=f"Décodage 16-bit delta ({num_workers}w)"),
                    start=1,
                ):
                    _record_result(fut.result())
                    if idx_i % max(1, checkpoint_every) == 0:
                        _atomic_save_parquet(pd.DataFrame(list(done_records.values())), j_path)
                        _atomic_save_json(ps_path, {"schema": "pixel_spacing_asym_v1", "by_png": ps_map})

    if done_records:
        _atomic_save_parquet(pd.DataFrame(list(done_records.values())), j_path)
    _atomic_save_json(ps_path, {"schema": "pixel_spacing_asym_v1", "by_png": ps_map})

    summary = {
        "tasks_scheduled": len(tasks),
        "decoded_ok_new": n_ok_new,
        "decoded_err_new": n_err_new,
        "error_examples": error_examples,
        "missing_dicoms": missing_dicoms,
        "missing_examples": missing_examples,
        "ps_headers_new_from_existing": ps_new_from_existing,
        "total_journal_ok": len(done_records),
        "total_pixel_spacing_entries": len(ps_map),
    }
    return out_cohort, summary


def _collect_needed_png_names(cohort_df: pd.DataFrame) -> List[str]:
    needed: set[str] = set()
    for vkey in REQUIRED_4VIEWS:
        col = f"resolved_png_{vkey}" if f"resolved_png_{vkey}" in cohort_df.columns else f"png_{vkey}"
        if col not in cohort_df.columns:
            continue
        for val in cohort_df[col].dropna().astype(str):
            bn = Path(val.strip()).name
            if bn:
                needed.add(bn)
    return sorted(needed)


def _index_local_pngs(png_dirs: Sequence[str | Path], needed: set[str]) -> Dict[str, Path]:
    local_lookup: Dict[str, Path] = {}
    for d in png_dirs:
        dp = Path(d)
        if not dp.is_dir():
            continue
        for fp in dp.rglob("*.png"):
            bn = fp.name
            if ".tmp." in bn:
                continue
            if bn in needed and bn not in local_lookup and fp.stat().st_size > 0:
                local_lookup[bn] = fp
    return local_lookup


def _copy_file_chunked(src: Path, dst: Path, buf_bytes: int = 16 * 1024 * 1024, desc: str = "") -> None:
    total = int(src.stat().st_size)
    with open(src, "rb") as f_in, open(dst, "wb") as f_out, tqdm(
        total=total, unit="B", unit_scale=True, desc=desc or f"Copie {src.name}"
    ) as bar:
        while True:
            buf = f_in.read(int(buf_bytes))
            if not buf:
                break
            f_out.write(buf)
            bar.update(len(buf))


def _read_png_bytes_item(item: Tuple[str, Path]) -> Tuple[str, bytes, str]:
    name, fp = item
    return name, fp.read_bytes(), (fp.parent.name or "local_dir")


def build_unified_cohort_zip(
    cohort_df: pd.DataFrame,
    out_zip_path: str | Path,
    png_dirs: Sequence[str | Path] = (),
    source_zip_paths: Sequence[str | Path] = (),
    fallback_png_dirs: Sequence[str | Path] = (),
    manifest_path: Optional[str | Path] = None,
    staging_dir: Optional[str | Path] = None,
    skip_if_complete: bool = True,
    strict: bool = True,
    copy_buf_bytes: int = 16 * 1024 * 1024,
    read_workers: int = 16,
    stage_source_zips_locally: bool = True,
) -> Dict[str, Any]:
    """Assemble une archive unique `ZIP_STORED` contenant 100 % des PNG 16-bit de `cohort_df`.

    - **Idempotent & sûr** : `skip_if_complete` vérifie la présence **et** `file_size > 0` de chaque PNG.
    - **Fail-fast (< 2 s)** : pré-vérifie tous les PNG requis (`png_dirs` + en-têtes `.zip` + `fallback_png_dirs`).
    - **Rapide sur Colab** :
      - Télécharge les `.zip` sources **1 par 1** en séquentiel sur `staging_dir` (si espace libre suffisant)
        puis supprime chaque `.zip` temporaire aussitôt après extraction locale (évite `Disk Full`).
      - Lit les PNG individuels (`png_delta_16bit` + fallback) en parallèle (`read_workers` threads par paquets de 64).
      - Transfère l'archive finale vers Drive en une seule copie séquentielle avec barre `tqdm`.
    """
    needed_sorted = _collect_needed_png_names(cohort_df)
    needed = set(needed_sorted)
    zip_path = Path(out_zip_path)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    mf_path = Path(manifest_path) if manifest_path is not None else zip_path.with_name(f"{zip_path.stem}_manifest.json")

    if skip_if_complete and zip_path.is_file() and needed:
        try:
            with zipfile.ZipFile(str(zip_path), mode="r") as zf_chk:
                present_ok = {
                    Path(info.filename).name
                    for info in zf_chk.infolist()
                    if (not info.is_dir()) and info.file_size > 0
                }
            if needed.issubset(present_ok):
                size_bytes = int(zip_path.stat().st_size)
                return {
                    "status": "already_complete",
                    "zip_path": str(zip_path),
                    "needed_count": len(needed_sorted),
                    "written_count": len(needed_sorted),
                    "missing_count": 0,
                    "missing_examples": [],
                    "zip_size_bytes": size_bytes,
                    "zip_size_gb": round(size_bytes / (1024 ** 3), 3),
                    "source_counts": {},
                    "used_local_staging": False,
                    "staged_source_zips": False,
                }
        except zipfile.BadZipFile:
            pass

    # 1. Pré-scan fail-fast (headers seuls, O(N) rapide avant toute copie)
    local_lookup = _index_local_pngs(png_dirs, needed)
    pre_found = set(local_lookup.keys())
    estimated_bytes = sum(int(fp.stat().st_size) for fp in local_lookup.values())
    zip_plan: List[Tuple[Path, List[zipfile.ZipInfo]]] = []
    remaining_pre = needed - pre_found

    for szp in source_zip_paths:
        zp = Path(szp)
        if not zp.is_file() or not remaining_pre:
            continue
        chosen_infos: List[zipfile.ZipInfo] = []
        with zipfile.ZipFile(str(zp), mode="r") as zf_scan:
            for info in zf_scan.infolist():
                if info.is_dir() or info.file_size <= 0:
                    continue
                bn = Path(info.filename).name
                if bn in remaining_pre:
                    chosen_infos.append(info)
                    remaining_pre.remove(bn)
                    pre_found.add(bn)
                    estimated_bytes += int(info.file_size)
                    if not remaining_pre:
                        break
        if chosen_infos:
            chosen_infos.sort(key=lambda x: x.header_offset)
            zip_plan.append((zp, chosen_infos))

    # 1c. Lookup direct O(1) (zéro rglob FUSE) dans `fallback_png_dirs` pour les seuls fichiers absents des .zip
    if remaining_pre and fallback_png_dirs:
        fb_recovered = 0
        for bn in sorted(list(remaining_pre)):
            for fdir in fallback_png_dirs:
                cand = Path(fdir) / bn
                if cand.is_file() and cand.stat().st_size > 0:
                    local_lookup[bn] = cand
                    pre_found.add(bn)
                    remaining_pre.remove(bn)
                    estimated_bytes += int(cand.stat().st_size)
                    fb_recovered += 1
                    break
        if fb_recovered > 0:
            print(f"ℹ️ {fb_recovered} PNG absents des .zip récupérés directement depuis fallback_png_dirs.")

    pre_missing = sorted(needed - pre_found)
    if strict and pre_missing:
        raise FileNotFoundError(
            f"Fail-fast : {len(pre_missing)}/{len(needed_sorted)} PNG introuvables avant assemblage "
            f"(exemples={pre_missing[:5]})."
        )

    # 2. Choix du staging SSD local avec garde-fou disque
    use_local_staging = False
    stage_src_zips = False
    st_dir_valid: Optional[Path] = None
    tmp_build_zip = zip_path.with_name(f"{zip_path.name}.tmp.{os.getpid()}")
    tmp_drive_zip = zip_path.with_name(f"{zip_path.name}.tmp.{os.getpid()}")
    tmp_src_zip: Optional[Path] = None

    if staging_dir is not None:
        st_dir = Path(staging_dir)
        if st_dir.is_dir():
            try:
                free_bytes = int(shutil.disk_usage(str(st_dir)).free)
                required_out = int(max(estimated_bytes, 1) * 1.15)
                if free_bytes >= required_out and st_dir.resolve() != zip_path.parent.resolve():
                    st_dir_valid = st_dir
                    tmp_build_zip = st_dir / f"{zip_path.name}.staging.{os.getpid()}"
                    use_local_staging = True
                    max_src_zip_bytes = max((int(zp.stat().st_size) for zp, _ in zip_plan), default=0)
                    if stage_source_zips_locally and max_src_zip_bytes > 0:
                        if free_bytes >= int((estimated_bytes + max_src_zip_bytes) * 1.10):
                            stage_src_zips = True
                            tmp_src_zip = st_dir / f"_src_tmp.{os.getpid()}.zip"
                elif st_dir.resolve() != zip_path.parent.resolve():
                    print(
                        f"⚠️ Espace libre insuffisant dans {st_dir} ({free_bytes / (1024**3):.1f} Go libres < "
                        f"{required_out / (1024**3):.1f} Go requis) — repli direct sur {zip_path.parent}."
                    )
            except OSError:
                pass

    written: set[str] = set()
    source_counts: Dict[str, int] = {}

    try:
        with zipfile.ZipFile(str(tmp_build_zip), mode="w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf_out:
            # A. Archives sources (.zip) : copie séquentielle 1-par-1 sur SSD local si possible, puis suppression
            for zp, infos in zip_plan:
                src_key = zp.name
                copied_here = 0
                open_zp = zp
                if stage_src_zips and tmp_src_zip is not None and st_dir_valid is not None:
                    if tmp_src_zip.exists():
                        tmp_src_zip.unlink()
                    _copy_file_chunked(zp, tmp_src_zip, buf_bytes=copy_buf_bytes, desc=f"Téléchargement {zp.name}")
                    open_zp = tmp_src_zip

                target_names = {Path(i.filename).name for i in infos}
                with zipfile.ZipFile(str(open_zp), mode="r") as zf_in:
                    in_infos = sorted(
                        [i for i in zf_in.infolist() if (not i.is_dir()) and Path(i.filename).name in target_names],
                        key=lambda x: x.header_offset,
                    )
                    for info in tqdm(in_infos, desc=f"Extraction {zp.name}"):
                        bn = Path(info.filename).name
                        if bn in written:
                            continue
                        with zf_in.open(info, "r") as f_src, zf_out.open(bn, "w", force_zip64=True) as f_dst:
                            shutil.copyfileobj(f_src, f_dst, length=int(copy_buf_bytes))
                        written.add(bn)
                        copied_here += 1

                if open_zp == tmp_src_zip and tmp_src_zip is not None and tmp_src_zip.exists():
                    tmp_src_zip.unlink()
                if copied_here > 0:
                    source_counts[src_key] = source_counts.get(src_key, 0) + copied_here

            # B. PNG individuels (`png_delta_16bit` + fallback) lus en parallèle par paquets de 64
            single_items = [(name, local_lookup[name]) for name in needed_sorted if name in local_lookup and name not in written]
            if single_items:
                nw = max(1, int(read_workers))
                if nw == 1:
                    for item in tqdm(single_items, desc="PNG individuels"):
                        name, data, src_key = _read_png_bytes_item(item)
                        zi = zipfile.ZipInfo(name)
                        zi.compress_type = zipfile.ZIP_STORED
                        zf_out.writestr(zi, data)
                        written.add(name)
                        source_counts[src_key] = source_counts.get(src_key, 0) + 1
                else:
                    with ThreadPoolExecutor(max_workers=nw) as pool, tqdm(
                        total=len(single_items), desc=f"PNG individuels ({nw}t)"
                    ) as pbar:
                        for idx_b in range(0, len(single_items), 64):
                            batch = single_items[idx_b : idx_b + 64]
                            for name, data, src_key in pool.map(_read_png_bytes_item, batch):
                                zi = zipfile.ZipInfo(name)
                                zi.compress_type = zipfile.ZIP_STORED
                                zf_out.writestr(zi, data)
                                written.add(name)
                                source_counts[src_key] = source_counts.get(src_key, 0) + 1
                                pbar.update(1)

        missing = sorted(needed - written)
        if strict and missing:
            raise FileNotFoundError(
                f"Archive unifiée incomplète : {len(missing)}/{len(needed_sorted)} PNG manquants "
                f"(exemples={missing[:5]})."
            )

        if use_local_staging:
            _copy_file_chunked(tmp_build_zip, tmp_drive_zip, buf_bytes=copy_buf_bytes, desc=f"Upload -> {zip_path.name}")
            os.replace(str(tmp_drive_zip), str(zip_path))
        else:
            os.replace(str(tmp_build_zip), str(zip_path))
    finally:
        for leftover in (tmp_src_zip, tmp_build_zip, tmp_drive_zip):
            if leftover is not None and leftover.exists():
                try:
                    leftover.unlink()
                except OSError:
                    pass

    size_bytes = int(zip_path.stat().st_size)
    summary = {
        "schema": "asym_cohort_16bit_zip_manifest_v1",
        "status": "ok" if not missing else "partial",
        "zip_path": str(zip_path),
        "needed_count": len(needed_sorted),
        "written_count": len(written),
        "missing_count": len(missing),
        "missing_examples": missing[:10],
        "zip_size_bytes": size_bytes,
        "zip_size_gb": round(size_bytes / (1024 ** 3), 3),
        "source_counts": source_counts,
        "used_local_staging": bool(use_local_staging),
        "staged_source_zips": bool(stage_src_zips),
    }
    _atomic_save_json(mf_path, summary)
    return summary
