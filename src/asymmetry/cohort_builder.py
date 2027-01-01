"""Construction déterministe, sans fuite et auditable de la cohorte 4-vues d'asymétrie bilatérale (t = 0).

Garanties CLAIM :
- Respect strict de `EMBED_patient_splits.json` (`seed=42`, 0 patiente partagée entre Train / Val / Test).
- Cibles histologiques prouvées : `final_path_severity in {0, 1}` (dépistage + suivi diagnostique).
- Cancers d'intervalle 1 an (`is_interval_cancer_1yr`) isolés dans `interval_stress_test` par défaut.
- Lésions haut risque (`final_path_severity == 2`, ADH/LCIS) strictement exclues des négatifs.
- Négatifs : au plus **1 examen par patiente**, stratifiés par densité `tissueden_clean` :
  - Train : ratio `1:5` (`~2/3` témoins sains 1 an `N/B`, `~1/3` faux rappels / biopsies bénignes `A`),
  - Val & Test : ratio `1:8` (`75 %` témoins sains 1 an `N/B`, `25 %` faux rappels / biopsies bénignes `A`).
- Déduplication multi-DICOM (45.7 % des examens) strictement **aveugle aux annotations `n_roi`** :
  priorité aux PNG déjà présents dans `08a/09/10`, puis tri déterministe par `(Rows * Columns)` décroissant
  et `anon_dicom_path` croissant.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

REQUIRED_4VIEWS: Tuple[str, str, str, str] = ("L_CC", "R_CC", "L_MLO", "R_MLO")

_PNG_META_RE = re.compile(
    r"^(?P<empi>[^_]+)_(?P<acc>[^_]+)_(?P<side>[LRB])_(?P<view>[A-Za-z0-9-]+)_[^_]+\.png$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CohortConfig:
    """Configuration figée de la cohorte 4-vues `t = 0`."""

    seed: int = 42
    train_neg_ratio: float = 5.0
    val_neg_ratio: float = 8.0
    test_neg_ratio: float = 8.0
    train_healthy_frac: float = 2.0 / 3.0
    val_healthy_frac: float = 0.75
    test_healthy_frac: float = 0.75
    max_neg_exams_per_patient: int = 1
    include_interval_in_train: bool = False
    prefer_existing_pngs_in_sampling: bool = True


def _norm_id(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        return str(int(val)) if float(val).is_integer() else str(val).strip()
    s = str(val).strip()
    s = re.sub(r"\.0$", "", s)
    return "" if s.lower() in ("nan", "none", "<na>") else s


def _canonical_view(view: Any) -> str:
    v = str(view or "").strip().upper()
    if "MLO" in v:
        return "MLO"
    if "CC" in v:
        return "CC"
    return "OTHER"


def load_patient_splits_map(splits_json_path: str | Path) -> Dict[str, str]:
    """Charge `EMBED_patient_splits.json` en dictionnaire `{empi_str: split}`."""
    with open(splits_json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    src = raw["splits"] if (isinstance(raw, dict) and "splits" in raw) else raw
    mapping: Dict[str, str] = {}
    for split_name in ("train", "val", "test"):
        for pid in src.get(split_name, []):
            mapping[_norm_id(pid)] = split_name
    return mapping


def index_existing_png_journals(
    journal_paths: Sequence[str | Path],
) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Indexe les PNG 16-bit existants (08a, 09, 10) par `(acc_str, view_key)` et par `anon_dicom_path`.

    Retourne un dictionnaire contenant :
    - `by_acc_view`: `{(acc_str, view_key): [records]}`
    - `by_dicom`: `{anon_dicom_path: record}`
    """
    by_acc_view: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    by_dicom: Dict[str, Dict[str, Any]] = {}
    seen_png: Set[str] = set()

    for jp in journal_paths:
        p = Path(jp)
        if not p.is_file():
            continue
        jdf = pd.read_parquet(p) if p.suffix.lower() == ".parquet" else pd.read_csv(p)
        cols = {c.lower(): c for c in jdf.columns}
        if "status" in cols:
            jdf = jdf[jdf[cols["status"]].astype(str).str.lower() == "ok"]
        if "bit_depth" in cols:
            jdf = jdf[jdf[cols["bit_depth"]].fillna(16).astype(int) == 16]

        fn_col = cols.get("png_name") or cols.get("file_name") or cols.get("filename")
        fp_col = cols.get("png_full_path")
        dcm_col = cols.get("anon_dicom_path") or cols.get("dicom_path")

        for row in jdf.to_dict(orient="records"):
            fn = Path(str(row.get(fn_col) or "")).name if fn_col else ""
            if not fn or fn in seen_png:
                continue
            empi = _norm_id(row.get(cols.get("empi_anon", ""), ""))
            acc = _norm_id(row.get(cols.get("acc_anon", ""), ""))
            side = str(row.get(cols.get("side", ""), "") or "").strip().upper()
            vraw = str(row.get(cols.get("view", ""), "") or "").strip().upper()
            if not (empi and acc and side and vraw):
                m = _PNG_META_RE.match(fn)
                if not m:
                    continue
                empi = empi or _norm_id(m.group("empi"))
                acc = acc or _norm_id(m.group("acc"))
                side = side or m.group("side").upper()
                vraw = vraw or m.group("view").upper()
            cview = _canonical_view(vraw)
            if side not in ("L", "R") or cview not in ("CC", "MLO"):
                continue
            view_key = f"{side}_{cview}"
            dcm = str(row.get(dcm_col) or "").strip() if dcm_col else ""
            rec = {
                "png_name": fn,
                "png_full_path": str(row.get(fp_col) or "").strip() if fp_col else "",
                "anon_dicom_path": dcm,
                "empi_anon": empi,
                "acc_anon": acc,
                "view_key": view_key,
                "source_journal": p.name,
            }
            seen_png.add(fn)
            by_acc_view.setdefault((acc, view_key), []).append(rec)
            if dcm and dcm not in by_dicom:
                by_dicom[dcm] = rec

    return {"by_acc_view": by_acc_view, "by_dicom": by_dicom}


def select_canonical_view_dicoms(
    df_views: pd.DataFrame,
    existing_index: Optional[Mapping[str, Any]] = None,
) -> pd.DataFrame:
    """Sélectionne exactement 1 DICOM canonique par `(acc_str, view_key)` de façon **aveugle aux labels/n_roi**.

    Ordre de priorité purement technique (jamais basé sur `n_roi`, `asses` ou `path_severity`) :
    1. DICOM déjà décodé en PNG 16-bit dans `existing_index` (`by_dicom` puis `by_acc_view`) ;
    2. Plus grande résolution native `(Rows * Columns)` ;
    3. Ordre lexicographique déterministe sur `anon_dicom_path`.
    """
    by_dicom = (existing_index or {}).get("by_dicom", {})
    by_acc_view = (existing_index or {}).get("by_acc_view", {})

    work = df_views[["acc_str", "view_key", "anon_dicom_path", "Rows", "Columns"]].drop_duplicates(
        subset=["acc_str", "view_key", "anon_dicom_path"]
    ).copy()
    work["dcm_str"] = work["anon_dicom_path"].astype(str).str.strip()
    work["has_existing_dcm"] = work["dcm_str"].isin(by_dicom).astype(int)
    work["area_px"] = (
        pd.to_numeric(work["Rows"], errors="coerce").fillna(0.0)
        * pd.to_numeric(work["Columns"], errors="coerce").fillna(0.0)
    )
    # Tri 100 % déterministe, strictement aveugle aux annotations cliniques
    work = work.sort_values(
        by=["acc_str", "view_key", "has_existing_dcm", "area_px", "dcm_str"],
        ascending=[True, True, False, False, True],
        kind="mergesort",
    )
    chosen = work.drop_duplicates(subset=["acc_str", "view_key"], keep="first").copy()

    png_names: List[str] = []
    png_sources: List[str] = []
    for row in chosen.itertuples(index=False):
        rec = by_dicom.get(row.dcm_str)
        if rec is None:
            cands = by_acc_view.get((row.acc_str, row.view_key))
            if cands:
                rec = sorted(cands, key=lambda r: r["png_name"])[0]
        if rec is not None:
            png_names.append(rec["png_name"])
            png_sources.append(rec["source_journal"])
        else:
            png_names.append("")
            png_sources.append("")
    chosen["existing_png_name"] = png_names
    chosen["existing_png_source"] = png_sources
    return chosen[["acc_str", "view_key", "anon_dicom_path", "existing_png_name", "existing_png_source"]]


def _stratified_sample_negatives(
    pool_df: pd.DataFrame,
    n_target: int,
    rng: np.random.Generator,
    max_per_patient: int = 1,
    prefer_existing_pngs: bool = True,
) -> pd.DataFrame:
    """Tire au plus `n_target` examens négatifs stratifiés par densité `tissueden_clean`, max 1 examen/patiente."""
    if n_target <= 0 or len(pool_df) == 0:
        return pool_df.iloc[0:0].copy()

    # 1. Dédupliquer au niveau patiente (max 1 examen/patiente) de manière déterministe
    work = pool_df.copy()
    work["_rand"] = rng.random(len(work))
    if max_per_patient == 1:
        sort_cols = ["pid_str", "has_4v_existing", "_rand"] if prefer_existing_pngs else ["pid_str", "_rand"]
        sort_asc = [True, False, True] if prefer_existing_pngs else [True, True]
        work = work.sort_values(sort_cols, ascending=sort_asc, kind="mergesort")
        work = work.drop_duplicates(subset=["pid_str"], keep="first")
    elif max_per_patient > 1:
        work = work.sort_values(["pid_str", "_rand"], kind="mergesort")
        work = work.groupby("pid_str", sort=False).head(max_per_patient)

    if len(work) <= n_target:
        return work.drop(columns=["_rand"]).reset_index(drop=True)

    # 2. Allocation proportionnelle par densité tissueden_clean
    den_counts = work["tissueden_clean"].fillna(-1).value_counts().sort_index()
    raw_alloc = (den_counts / float(den_counts.sum())) * float(n_target)
    alloc = np.floor(raw_alloc).astype(int)
    rem = int(n_target - int(alloc.sum()))
    if rem > 0:
        frac = (raw_alloc - alloc).sort_values(ascending=False)
        for k in frac.index[:rem]:
            if alloc[k] < den_counts[k]:
                alloc[k] += 1

    sampled_parts: List[pd.DataFrame] = []
    for den_val, k_take in alloc.items():
        if k_take <= 0:
            continue
        sub = work[work["tissueden_clean"].fillna(-1) == den_val].copy()
        if prefer_existing_pngs:
            # Prioriser les 4-vues déjà sur disque dans chaque strate de densité (sans jamais casser la strate)
            sub = sub.sort_values(["has_4v_existing", "_rand"], ascending=[False, True], kind="mergesort")
        else:
            sub = sub.sort_values("_rand", ascending=True, kind="mergesort")
        sampled_parts.append(sub.iloc[: int(k_take)])

    out = pd.concat(sampled_parts, ignore_index=True)
    # Compléter si arrondis inférieurs à n_target
    if len(out) < n_target:
        picked_accs = set(out["acc_str"])
        rest = work[~work["acc_str"].isin(picked_accs)].sort_values("_rand", kind="mergesort")
        out = pd.concat([out, rest.iloc[: int(n_target - len(out))]], ignore_index=True)
    return out.drop(columns=["_rand"]).reset_index(drop=True)


def build_asymmetry_cohort(
    screening_df: pd.DataFrame,
    patient_splits_map: Mapping[str, str],
    existing_index: Optional[Mapping[str, Any]] = None,
    config: Optional[CohortConfig] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Construit la cohorte figée 4-vues `t = 0` + audit complet JSON (zéro fuite patiente)."""
    cfg = config or CohortConfig()
    rng = np.random.default_rng(int(cfg.seed))

    df = screening_df.copy()
    df["pid_str"] = df["empi_anon"].map(_norm_id)
    df["acc_str"] = df["acc_anon"].map(_norm_id)
    df["split"] = df["pid_str"].map(patient_splits_map)
    df = df[df["split"].isin(["train", "val", "test"])].copy()

    # Filtrage strict 2D FFDM non-spot_mag & vues CC/MLO L/R
    if "FinalImageType" in df.columns:
        df = df[df["FinalImageType"].astype(str).str.upper() == "2D"]
    if "spot_mag" in df.columns:
        df = df[pd.to_numeric(df["spot_mag"], errors="coerce").fillna(0).astype(int) == 0]
    df["cview"] = df["ViewPosition"].map(_canonical_view)
    df["side_u"] = df["side"].astype(str).str.strip().str.upper()
    df = df[df["side_u"].isin(["L", "R"]) & df["cview"].isin(["CC", "MLO"])].copy()
    df["view_key"] = df["side_u"] + "_" + df["cview"]

    # Garder uniquement les examens complets 4 vues
    views_per_acc = df.groupby("acc_str")["view_key"].agg(set)
    req_set = set(REQUIRED_4VIEWS)
    valid4_accs = views_per_acc[views_per_acc.map(lambda s: req_set.issubset(s))].index
    df4 = df[df["acc_str"].isin(valid4_accs)].copy()

    # 1 DICOM canonique par (acc_str, view_key), strictement aveugle aux labels/n_roi
    canon_views = select_canonical_view_dicoms(df4, existing_index=existing_index)

    # Agrégation clinique niveau examen (vectorisée)
    fps = pd.to_numeric(df4["final_path_severity"], errors="coerce")
    df4["is_fin_c"] = fps.isin([0, 1])
    df4["is_inv"] = fps.isin([0])
    df4["is_dcis"] = fps.isin([1])
    df4["is_hr"] = fps.isin([2])
    df4["is_ben_biop"] = fps.isin([3, 4])
    df4["is_rec"] = df4["asses"].astype(str).str.upper() == "A"
    df4["is_int"] = df4["is_interval_cancer_1yr"].fillna(False).astype(bool) if "is_interval_cancer_1yr" in df4.columns else False
    df4["is_h1y"] = df4["is_confirmed_1yr_healthy"].fillna(False).astype(bool) if "is_confirmed_1yr_healthy" in df4.columns else False

    df4["fin_L"] = df4["is_fin_c"] & (df4["side_u"] == "L")
    df4["fin_R"] = df4["is_fin_c"] & (df4["side_u"] == "R")
    df4["int_L"] = df4["is_int"] & (df4["side_u"] == "L")
    df4["int_R"] = df4["is_int"] & (df4["side_u"] == "R")

    # Morphologie principale de l'examen cancer (priorité Mass > ArchDistortion > Asymmetry > Calcification)
    morph_col = "lesion_class" if "lesion_class" in df4.columns else None
    if morph_col is not None:
        m_prio = {"Mass": 1, "ArchDistortion": 2, "Asymmetry": 3, "Calcification": 4}
        df4["_m_rank"] = df4[morph_col].map(m_prio).fillna(99).astype(int)
    else:
        df4["_m_rank"] = 99

    ex = df4.groupby("acc_str", sort=True).agg(
        pid_str=("pid_str", "first"),
        split=("split", "first"),
        manufacturer=("Manufacturer", "first"),
        tissueden_clean=("tissueden_clean", "first"),
        age_at_study=("age_at_study", "first") if "age_at_study" in df4.columns else ("pid_str", lambda _: np.nan),
        fin_L=("fin_L", "any"),
        fin_R=("fin_R", "any"),
        inv=("is_inv", "any"),
        dcis=("is_dcis", "any"),
        hr=("is_hr", "any"),
        ben_biop=("is_ben_biop", "any"),
        rec_any=("is_rec", "any"),
        int_L=("int_L", "any"),
        int_R=("int_R", "any"),
        h1y_all=("is_h1y", "all"),
        _m_rank=("_m_rank", "min"),
    ).reset_index()

    rank_to_morph = {1: "Mass", 2: "ArchDistortion", 3: "Asymmetry", 4: "Calcification"}
    ex["primary_morphology"] = ex["_m_rank"].map(rank_to_morph).fillna("Unknown")
    ex = ex.drop(columns=["_m_rank"])

    ex["fin_any"] = ex["fin_L"] | ex["fin_R"]
    ex["int_any"] = ex["int_L"] | ex["int_R"]
    ex["histology"] = np.where(
        ex["inv"], "Invasive", np.where(ex["dcis"], "DCIS", "NonCancer")
    )

    # Joindre les 4 chemins DICOM + PNG existants
    piv_dcm = canon_views.pivot(index="acc_str", columns="view_key", values="anon_dicom_path")
    piv_png = canon_views.pivot(index="acc_str", columns="view_key", values="existing_png_name")
    piv_dcm.columns = [f"dicom_{c}" for c in piv_dcm.columns]
    piv_png.columns = [f"png_{c}" for c in piv_png.columns]
    ex = ex.merge(piv_dcm.reset_index(), on="acc_str", how="left")
    ex = ex.merge(piv_png.reset_index(), on="acc_str", how="left")
    ex["n_existing_png"] = sum((ex[f"png_{v}"].fillna("") != "").astype(int) for v in REQUIRED_4VIEWS)
    ex["has_4v_existing"] = ex["n_existing_png"] == 4

    # Construire la sélection par split
    selected_parts: List[pd.DataFrame] = []
    split_specs = {
        "train": (cfg.train_neg_ratio, cfg.train_healthy_frac),
        "val": (cfg.val_neg_ratio, cfg.val_healthy_frac),
        "test": (cfg.test_neg_ratio, cfg.test_healthy_frac),
    }

    for sp in ("train", "val", "test"):
        neg_ratio, healthy_frac = split_specs[sp]
        sub = ex[ex["split"] == sp].copy()

        # 1. Positifs t=0 (100 % conservés)
        pos_t0 = sub[sub["fin_any"]].copy()
        pos_t0["cohort_role"] = "positive_t0"
        pos_t0["y_exam"] = 1
        pos_t0["y_left"] = pos_t0["fin_L"].astype(int)
        pos_t0["y_right"] = pos_t0["fin_R"].astype(int)
        pos_t0["is_bilateral_cancer"] = (pos_t0["fin_L"] & pos_t0["fin_R"]).astype(int)
        pos_t0["is_interval_only"] = 0

        # 2. Cancers d'intervalle 1 an (hors fin_any) -> stress-test séparé par défaut
        pos_int = sub[sub["int_any"] & (~sub["fin_any"])].copy()
        pos_int["cohort_role"] = "positive_interval_1yr" if (sp == "train" and cfg.include_interval_in_train) else "interval_stress_test"
        pos_int["y_exam"] = 1
        pos_int["y_left"] = pos_int["int_L"].astype(int)
        pos_int["y_right"] = pos_int["int_R"].astype(int)
        pos_int["is_bilateral_cancer"] = (pos_int["int_L"] & pos_int["int_R"]).astype(int)
        pos_int["is_interval_only"] = 1

        # Patientes positives à ne jamais inclure dans les négatifs
        pos_pids = set(pos_t0["pid_str"]) | set(pos_int["pid_str"])

        # 3. Pools négatifs stricts (exclusion High-Risk path=2 & patientes positives)
        neg_base = sub[(~sub["fin_any"]) & (~sub["int_any"]) & (~sub["hr"]) & (~sub["pid_str"].isin(pos_pids))].copy()
        pool_healthy = neg_base[neg_base["h1y_all"] & (~neg_base["rec_any"])].copy()
        pool_hard = neg_base[neg_base["rec_any"]].copy()

        n_pos_ref = len(pos_t0) + (len(pos_int) if (sp == "train" and cfg.include_interval_in_train) else 0)
        n_neg_total = int(round(float(n_pos_ref) * float(neg_ratio)))
        n_healthy_target = int(round(float(n_neg_total) * float(healthy_frac)))
        n_hard_target = max(0, n_neg_total - n_healthy_target)

        # Tirer d'abord les hard negatives (prioriser les biopsies bénignes prouvées dans le pool A,
        # puis faux rappels, max 1 examen/patiente), puis les sains sur patientes disjointes.
        hard_sel = _stratified_sample_negatives(
            pool_hard,
            n_target=n_hard_target,
            rng=rng,
            max_per_patient=cfg.max_neg_exams_per_patient,
            prefer_existing_pngs=cfg.prefer_existing_pngs_in_sampling,
        )
        hard_sel["cohort_role"] = np.where(hard_sel["ben_biop"], "neg_benign_biopsy", "neg_false_recall")
        hard_pids = set(hard_sel["pid_str"])

        pool_healthy_disjoint = pool_healthy[~pool_healthy["pid_str"].isin(hard_pids)].copy()
        healthy_sel = _stratified_sample_negatives(
            pool_healthy_disjoint,
            n_target=n_healthy_target,
            rng=rng,
            max_per_patient=cfg.max_neg_exams_per_patient,
            prefer_existing_pngs=cfg.prefer_existing_pngs_in_sampling,
        )
        healthy_sel["cohort_role"] = "neg_healthy_1yr"

        for neg_part in (healthy_sel, hard_sel):
            neg_part["y_exam"] = 0
            neg_part["y_left"] = 0
            neg_part["y_right"] = 0
            neg_part["is_bilateral_cancer"] = 0
            neg_part["is_interval_only"] = 0

        selected_parts.extend([pos_t0, pos_int, healthy_sel, hard_sel])

    cohort = pd.concat(selected_parts, ignore_index=True)
    cohort = cohort.sort_values(["split", "cohort_role", "acc_str"], kind="mergesort").reset_index(drop=True)

    # Assertions CLAIM strictes (zéro fuite patiente inter-splits)
    pids_by_split = {sp: set(cohort.loc[cohort["split"] == sp, "pid_str"]) for sp in ("train", "val", "test")}
    assert len(pids_by_split["train"] & pids_by_split["val"]) == 0, "FUITE PATIENTE Train ∩ Val !"
    assert len(pids_by_split["train"] & pids_by_split["test"]) == 0, "FUITE PATIENTE Train ∩ Test !"
    assert len(pids_by_split["val"] & pids_by_split["test"]) == 0, "FUITE PATIENTE Val ∩ Test !"

    # Audit JSON complet
    audit: Dict[str, Any] = {
        "schema": "asym_cohort_t0_audit_v1",
        "config": cfg.__dict__,
        "total_exams_selected": int(len(cohort)),
        "total_unique_patients": int(cohort["pid_str"].nunique()),
        "patient_overlap_check": {
            "train_val": 0,
            "train_test": 0,
            "val_test": 0,
        },
        "splits": {},
    }
    for sp in ("train", "val", "test"):
        sc = cohort[cohort["split"] == sp]
        sc_main = sc[sc["cohort_role"] != "interval_stress_test"]
        pos_m = sc_main[sc_main["y_exam"] == 1]
        neg_m = sc_main[sc_main["y_exam"] == 0]
        audit["splits"][sp] = {
            "n_main_exams": int(len(sc_main)),
            "n_interval_stress": int((sc["cohort_role"] == "interval_stress_test").sum()),
            "n_pos": int(len(pos_m)),
            "n_neg": int(len(neg_m)),
            "neg_to_pos_ratio": round(float(len(neg_m)) / max(float(len(pos_m)), 1.0), 2),
            "roles": sc["cohort_role"].value_counts().to_dict(),
            "pos_laterality": {
                "L_only": int(((pos_m["y_left"] == 1) & (pos_m["y_right"] == 0)).sum()),
                "R_only": int(((pos_m["y_left"] == 0) & (pos_m["y_right"] == 1)).sum()),
                "bilateral": int(((pos_m["y_left"] == 1) & (pos_m["y_right"] == 1)).sum()),
            },
            "neg_max_exams_per_patient": int(neg_m.groupby("pid_str").size().max()) if len(neg_m) > 0 else 0,
            "ready_4v_pngs": int(sc["has_4v_existing"].sum()),
            "views_to_decode": int((4 - sc["n_existing_png"]).sum()),
            "age_median_pos": round(float(pd.to_numeric(pos_m["age_at_study"], errors="coerce").median()), 1)
            if len(pos_m) > 0 and pos_m["age_at_study"].notna().any() else None,
            "age_median_neg": round(float(pd.to_numeric(neg_m["age_at_study"], errors="coerce").median()), 1)
            if len(neg_m) > 0 and neg_m["age_at_study"].notna().any() else None,
            "density_pos": pos_m["tissueden_clean"].value_counts().sort_index().to_dict(),
            "density_neg": neg_m["tissueden_clean"].value_counts().sort_index().to_dict(),
            "vendor_pos": pos_m["manufacturer"].value_counts().to_dict(),
            "vendor_neg": neg_m["manufacturer"].value_counts().to_dict(),
        }

    return cohort, audit
