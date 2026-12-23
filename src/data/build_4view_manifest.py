"""Extension 4-vues (L_CC, R_CC, L_MLO, R_MLO) réutilisant Embed_TransReg/src/data."""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.data.companion_index import (
    _find_recovered_companion,
    _format_view_entry,
    _rank_view_candidate,
    canonical_view,
    index_companion_images,
)
from src.data.decode_missing_companions import (
    _norm_id_str,
    decode_companion_batch,
    select_companion_dicoms,
)

SLOTS_4V: Tuple[Tuple[str, str, str], ...] = (
    ("L_CC", "L", "CC"),
    ("R_CC", "R", "CC"),
    ("L_MLO", "L", "MLO"),
    ("R_MLO", "R", "MLO"),
)


def find_missing_4view_slots(
    split_jsons: Dict[str, str | Path],
    existing_companion_index: Optional[Dict[Tuple[str, str, str], List[Dict[str, Any]]]] = None,
    only_ipsilateral_cc_mlo: bool = False,
) -> Dict[str, Any]:
    """Identifie les slots manquants parmi (L_CC, R_CC, L_MLO, R_MLO) non déjà présents dans 08a/08b ni sur disque.

    Si `only_ipsilateral_cc_mlo=True`, ne recherche que la vue orthogonale (CC <-> MLO) des seins
    déjà présents dans le split (zéro décodage inutile de vues contralatérales).
    """
    comp_idx = existing_companion_index or {}
    missing_slots_by_split: Dict[str, List[Dict[str, str]]] = {}
    all_08a_files: set[str] = set()
    patients_by_split: Dict[str, set[str]] = {}
    reused_existing_count: Dict[str, int] = {}

    for split_name, json_path in split_jsons.items():
        if not json_path or not Path(json_path).is_file():
            continue
        data = json.loads(Path(json_path).read_text(encoding="utf-8"))
        images = data.get("images", [])

        exams: Dict[Tuple[str, str], set[Tuple[str, str]]] = defaultdict(set)
        split_pats: set[str] = set()
        for im in images:
            all_08a_files.add(os.path.basename(str(im["file_name"])))
            empi = _norm_id_str(im.get("empi_anon", ""))
            acc = _norm_id_str(im.get("acc_anon", ""))
            side = str(im.get("side", "")).strip().upper()
            cview = canonical_view(im.get("view"))
            if empi:
                split_pats.add(empi)
            if empi and acc and side in ("L", "R") and cview in ("CC", "MLO"):
                exams[(empi, acc)].add((side, cview))

        slots: List[Dict[str, str]] = []
        n_already_disk = 0
        for (empi, acc) in sorted(exams.keys()):
            present = exams[(empi, acc)]
            present_sides = {s for s, _ in present}
            prefix = f"{empi}_{acc}"
            for _, side, cview in SLOTS_4V:
                if (side, cview) in present:
                    continue
                if only_ipsilateral_cc_mlo and side not in present_sides:
                    continue
                # Déjà décodé dans NB03 ou companion_images_16bit -> inutile de redécoder
                if comp_idx.get((prefix, side, cview)):
                    n_already_disk += 1
                    continue
                slots.append(
                    {
                        "split": str(split_name),
                        "empi_anon": empi,
                        "acc_anon": acc,
                        "side": side,
                        "target_cview": cview,
                    }
                )

        missing_slots_by_split[str(split_name)] = slots
        patients_by_split[str(split_name)] = split_pats
        reused_existing_count[str(split_name)] = n_already_disk

    return {
        "missing_slots_by_split": missing_slots_by_split,
        "all_08a_files": all_08a_files,
        "patients_by_split": patients_by_split,
        "reused_existing_count": reused_existing_count,
    }


def _as_context_only(entry: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if entry is None:
        return None
    cp = dict(entry)
    if cp.get("supervise"):
        cp["supervise"] = False
        cp["annotations"] = []
        cp["source"] = "08a_context"
    return cp


def build_split_exams_4view(
    coco_json_path: str | Path,
    split_name: str,
    companion_index: Dict[Tuple[str, str, str], List[Dict[str, Any]]],
    companion_dirs: Optional[Sequence[str | Path]] = None,
) -> Dict[str, Any]:
    """Assemble un split 08a en enregistrements 4-vues (L_CC, R_CC, L_MLO, R_MLO) par (empi_anon, acc_anon)."""
    data = json.loads(Path(coco_json_path).read_text(encoding="utf-8"))
    images = data.get("images", [])
    annotations = data.get("annotations", [])
    categories = data.get("categories", [{"id": 1, "name": "Mass"}])

    anns_by_img: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for a in annotations:
        anns_by_img[int(a["image_id"])].append(a)

    all_08a_files = {os.path.basename(str(im["file_name"])) for im in images}
    exams: Dict[Tuple[str, str], Dict[str, List[Dict[str, Any]]]] = defaultdict(
        lambda: {"L_CC": [], "R_CC": [], "L_MLO": [], "R_MLO": [], "OTHER": []}
    )

    for im in images:
        im_cp = dict(im)
        im_cp["annotations"] = anns_by_img.get(int(im["id"]), [])
        empi = _norm_id_str(im.get("empi_anon", ""))
        acc = _norm_id_str(im.get("acc_anon", ""))
        side = str(im.get("side", "")).strip().upper()
        cview = canonical_view(im.get("view"))
        slot_key = f"{side}_{cview}" if (side in ("L", "R") and cview in ("CC", "MLO")) else "OTHER"
        exams[(empi, acc)][slot_key].append(im_cp)

    records: List[Dict[str, Any]] = []
    rec_idx = 0
    stats = {
        "split": split_name,
        "n_original_images": len(images),
        "n_original_annotations": len(annotations),
        "n_exams_total": 0,
        "n_complete_4views": 0,
        "n_with_bilateral_pair": 0,
        "n_with_ipsilateral_pair": 0,
        "n_dup_context_records": 0,
        "n_slots_recovered": 0,
        "n_slots_missing": 0,
    }

    for (empi, acc) in sorted(exams.keys()):
        buckets = exams[(empi, acc)]
        primary_views: Dict[str, Optional[Dict[str, Any]]] = {}
        extras: List[Tuple[str, Dict[str, Any]]] = []

        for slot_name, side, cview in SLOTS_4V:
            sup_list = sorted(buckets[slot_name], key=_rank_view_candidate, reverse=True)
            if sup_list:
                primary_views[slot_name] = _format_view_entry(
                    sup_list[0], sup_list[0]["annotations"], True, False, "08a"
                )
                for ex_im in sup_list[1:]:
                    extras.append((slot_name, ex_im))
            else:
                rec = _find_recovered_companion(
                    (empi, acc, side), cview, companion_index, all_08a_files, companion_dirs
                )
                if rec is not None:
                    primary_views[slot_name] = _format_view_entry(rec, [], False, True, "recovered_companion")
                    stats["n_slots_recovered"] += 1
                else:
                    primary_views[slot_name] = None
                    stats["n_slots_missing"] += 1

        # Enregistrement principal de l'examen (si au moins 1 vue supervisée dans L/R CC/MLO)
        if any(v is not None and v.get("supervise") for v in primary_views.values()):
            rec_idx += 1
            n_avail = sum(1 for v in primary_views.values() if v is not None)
            has_bilat = (primary_views["L_CC"] is not None and primary_views["R_CC"] is not None) or (
                primary_views["L_MLO"] is not None and primary_views["R_MLO"] is not None
            )
            has_ipsi = (primary_views["L_CC"] is not None and primary_views["L_MLO"] is not None) or (
                primary_views["R_CC"] is not None and primary_views["R_MLO"] is not None
            )
            records.append(
                {
                    "exam_id": f"{split_name}_{rec_idx:06d}",
                    "empi_anon": empi,
                    "acc_anon": acc,
                    "record_type": "primary_4view",
                    "n_available_views": n_avail,
                    "has_all_4_views": n_avail == 4,
                    "has_bilateral": has_bilat,
                    "has_ipsilateral": has_ipsi,
                    "views": primary_views,
                }
            )
            if n_avail == 4:
                stats["n_complete_4views"] += 1
            if has_bilat:
                stats["n_with_bilateral_pair"] += 1
            if has_ipsi:
                stats["n_with_ipsilateral_pair"] += 1

        # Doublons supervisés (ex. 2 clichés L_CC sur le même examen) -> contexte sans double comptage
        for slot_name, ex_im in extras:
            rec_idx += 1
            dup_views = {k: _as_context_only(v) for k, v in primary_views.items()}
            dup_views[slot_name] = _format_view_entry(ex_im, ex_im["annotations"], True, False, "08a")
            records.append(
                {
                    "exam_id": f"{split_name}_{rec_idx:06d}",
                    "empi_anon": empi,
                    "acc_anon": acc,
                    "record_type": "dup_supervised_context",
                    "n_available_views": sum(1 for v in dup_views.values() if v is not None),
                    "has_all_4_views": all(v is not None for v in dup_views.values()),
                    "has_bilateral": (dup_views["L_CC"] is not None and dup_views["R_CC"] is not None)
                    or (dup_views["L_MLO"] is not None and dup_views["R_MLO"] is not None),
                    "has_ipsilateral": (dup_views["L_CC"] is not None and dup_views["L_MLO"] is not None)
                    or (dup_views["R_CC"] is not None and dup_views["R_MLO"] is not None),
                    "views": dup_views,
                }
            )
            stats["n_dup_context_records"] += 1

        # Préservation éventuelle des vues hors CC/MLO
        for other_im in buckets["OTHER"]:
            rec_idx += 1
            records.append(
                {
                    "exam_id": f"{split_name}_{rec_idx:06d}",
                    "empi_anon": empi,
                    "acc_anon": acc,
                    "record_type": "mono_view_other",
                    "n_available_views": 1,
                    "has_all_4_views": False,
                    "has_bilateral": False,
                    "has_ipsilateral": False,
                    "views": {"L_CC": _format_view_entry(other_im, other_im["annotations"], True, False, "08a"),
                              "R_CC": None, "L_MLO": None, "R_MLO": None},
                }
            )

    # Invariant strict 1:1 : chaque image_id 08a apparaît exactement 1 fois avec supervise=True
    sup_ids = [
        int(v["image_id"])
        for r in records
        for v in r["views"].values()
        if v is not None and v.get("supervise")
    ]
    orig_ids = [int(im["id"]) for im in images]
    assert len(sup_ids) == len(orig_ids) and set(sup_ids) == set(orig_ids), (
        f"Invariant rompu sur {split_name}: {len(sup_ids)} vs {len(orig_ids)}"
    )

    stats["n_exams_total"] = len(records)
    stats["complete_4view_rate_pct"] = round(
        100.0 * stats["n_complete_4views"] / max(len(records) - stats["n_dup_context_records"], 1), 2
    )
    return {
        "info": {"source_json": str(coco_json_path), "split": split_name, "schema": "embed_4view_manifest_v1"},
        "categories": categories,
        "stats": stats,
        "exams": records,
        "_patients": sorted({r["empi_anon"] for r in records if r.get("empi_anon")}),
    }


def _pack_view_record_for_pair(view: Optional[Dict[str, Any]], slot_name: str) -> Optional[Dict[str, Any]]:
    """Convertit une entrée vue de `exams_4view_{split}.json` en enregistrement prêt pour `SymRoI-XAttn`."""
    if view is None:
        return None
    supervise = bool(view.get("supervise", False))
    gt_boxes: List[List[float]] = []
    gt_cancers: List[bool] = []
    gt_subtypes: List[str] = []
    gt_massshapes: List[str] = []
    if supervise:
        for a in view.get("annotations", []):
            if int(a.get("iscrowd", 0)) != 0:
                continue
            x, y, bw, bh = a["bbox"]
            gt_boxes.append([float(x), float(y), float(x + bw), float(y + bh)])
            gt_cancers.append(bool(a.get("is_cancer", False)))
            gt_subtypes.append(str(a.get("subtype_orig") or a.get("lesion_subtype") or "Mass"))
            gt_massshapes.append(str(a.get("massshape") or ""))

    side = str(view.get("side") or slot_name[0]).strip().upper()
    cview = str(view.get("canonical_view") or ("MLO" if "MLO" in slot_name else "CC")).strip().upper()
    return {
        "image_id": int(view.get("image_id", -1)),
        "file_name": str(view["file_name"]),
        "slot": slot_name,
        "canonical_view": cview,
        "side": side,
        "supervise": supervise,
        "tissueden": int(view["tissueden_clean"]) if view.get("tissueden_clean") is not None else 2,
        "manufacturer": str(view.get("manufacturer") or "Unknown"),
        "source": str(view.get("source") or "08a"),
        "gt_boxes": gt_boxes,
        "gt_cancers": gt_cancers,
        "gt_subtypes": gt_subtypes,
        "gt_massshapes": gt_massshapes,
    }


def collect_ipsilateral_pairs(exams_json_path: str | Path) -> List[Dict[str, Any]]:
    """Extrait déterministement toutes les paires ipsilatérales `(CC, MLO)` par sein (`L` et `R`).

    Invariant strict 1:1 :
    - chaque `image_id` `supervise=True` présent dans `exams_4view_{split}.json` apparaît
      **exactement une fois** avec `supervise=True` dans la liste retournée.
    Modes :
    - `"dual_supervised"`       : CC et MLO toutes deux `supervise=True` (1 passe siamoise = 2 vues supervisées) ;
    - `"single_with_companion"` : 1 vue `supervise=True` + 1 compagne orthogonale `supervise=False` (`no_grad`) ;
    - `"mono_fallback"`         : 1 vue `supervise=True` sans compagne (bypass identité propre).
    """
    data = json.loads(Path(exams_json_path).read_text(encoding="utf-8"))
    exams = data.get("exams", [])

    expected_sup_ids: List[int] = []
    pairs: List[Dict[str, Any]] = []
    pair_idx = 0

    for ex in exams:
        views = ex.get("views", {})
        for v in views.values():
            if v is not None and bool(v.get("supervise", False)):
                expected_sup_ids.append(int(v["image_id"]))

        for side, cc_slot, mlo_slot in (("L", "L_CC", "L_MLO"), ("R", "R_CC", "R_MLO")):
            v_cc = _pack_view_record_for_pair(views.get(cc_slot), cc_slot)
            v_mlo = _pack_view_record_for_pair(views.get(mlo_slot), mlo_slot)
            sup_cc = v_cc is not None and v_cc["supervise"]
            sup_mlo = v_mlo is not None and v_mlo["supervise"]
            if not (sup_cc or sup_mlo):
                continue

            pair_idx += 1
            if sup_cc and sup_mlo:
                pair_mode = "dual_supervised"
                view_a, view_b = v_cc, v_mlo
                n_sup = 2
            elif sup_cc:
                pair_mode = "single_with_companion" if v_mlo is not None else "mono_fallback"
                view_a, view_b = v_cc, v_mlo
                n_sup = 1
            else:
                pair_mode = "single_with_companion" if v_cc is not None else "mono_fallback"
                view_a, view_b = v_mlo, v_cc
                n_sup = 1

            pairs.append(
                {
                    "pair_id": f"{ex.get('exam_id', 'ex')}_{side}_{pair_idx:06d}",
                    "exam_id": str(ex.get("exam_id", "")),
                    "empi_anon": str(ex.get("empi_anon", "")),
                    "acc_anon": str(ex.get("acc_anon", "")),
                    "side": side,
                    "pair_mode": pair_mode,
                    "n_supervised": n_sup,
                    "view_a": view_a,
                    "view_b": view_b,
                }
            )

    emitted_sup_ids: List[int] = []
    for p in pairs:
        for key in ("view_a", "view_b"):
            vk = p[key]
            if vk is not None and vk["supervise"]:
                emitted_sup_ids.append(int(vk["image_id"]))

    assert len(emitted_sup_ids) == len(expected_sup_ids) and set(emitted_sup_ids) == set(expected_sup_ids), (
        f"Invariant 1:1 rompu dans collect_ipsilateral_pairs({exams_json_path}): "
        f"émis={len(emitted_sup_ids)} (uniques={len(set(emitted_sup_ids))}) vs attendus={len(expected_sup_ids)}"
    )
    return pairs