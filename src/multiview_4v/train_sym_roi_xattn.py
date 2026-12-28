"""Entraîneur crash-safe & Évaluateur Clinique pour `SymRoI-XAttn` (`CC <-> MLO`, sans `LesionCrop`).

Fonctionnalités clés :
- Dataset de paires ipsilatérales `IpsilateralPairDataset16Bit` (dual 16-bit 6 ch, **zéro `LesionCrop`**,
  `ResizeShortestEdge` natif Detectron2, `FlipH` synchro avec cartes PNL).
- Protocole LP-FT en 2 phases : `3` ép. `LP` (`DINOv2 NB 04` gelé) → `12` ép. `FT` (`LoRA attn 5..23 + MLP 16..23`, eval toutes les `0.5` ép.).
- **Accumulation exacte au nombre de vues supervisées (`target_supervised_views_per_step = 16`)** :
  perte de chaque vue supervisée divisée par `16.0` (poids rigoureusement égal entre paires doubles et simples).
- Optimiseur `AdamW` avec groupes `bridge` (`lr_bridge = 3e-4`), `head` (`1.5e-4`), `backbone` LoRA + LLRD (`0.90`),
  `no_decay` (`gamma_d/r`, `null_key/bias`, `td_gate`, `spm.g2..g4`, `norm`, `bias`) et `TrainableModelEMA`.
- Reprise intra-époque atomique crash-safe sur Drive (`run_state.json`, `keep=2`, `SIGTERM`, fallback anti-corruption).
- Sélection `model_best.pth` sur `0.65 * froc_mean + 0.35 * ap50`, seuils verrouillés CLAIM `tau_Val`,
  évaluation unique `Test Vierge` + audits stratifiés et export `sym_roi_xattn_{val,test}_predictions.json`.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import re
import signal
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Sampler

from src.data.build_4view_manifest import collect_ipsilateral_pairs
from src.data.extract_pixel_spacing import load_pixel_spacing_cache
from src.evaluation.clinical_froc import compute_ap_and_froc, evaluate_at_fixed_threshold
from src.multiview_4v.anatomy_pnl import (
    compute_anatomical_pnl_maps,
    flip_anatomy_maps_horizontal,
    flip_anatomy_maps_vertical,
    rotate_view_and_anatomy,
)
from src.multiview_4v.roi_xattn import SiameseRoIXAttnDetector
from src.multiview_4v.vitdet_v3_backbone import build_vitdet_v3_base_detector


# ==============================================================================
# 1. UTILITAIRES ATOMIQUES & GESTIONNAIRE CRASH-SAFE
# ==============================================================================
def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _format_eta(seconds: float) -> str:
    sec = max(0, int(round(float(seconds))))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}"


def _gpu_mem_str() -> str:
    if torch.cuda.is_available():
        return f"{torch.cuda.max_memory_allocated() / (1024 ** 3):.1f}G"
    return "cpu"


def _atomic_write_text(path: Path, content: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{path}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(str(tmp), str(path))


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False))


def _append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    """Ajoute une ligne JSON compacte et flushée (crash-safe pour reprise Colab / Drive)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


_D2_TELEMETRY_KEYS: Tuple[str, ...] = (
    "roi_head/num_fg_samples",
    "roi_head/num_bg_samples",
    "stage1/roi_head/num_fg_samples",
    "stage1/roi_head/num_bg_samples",
    "stage2/roi_head/num_fg_samples",
    "stage2/roi_head/num_bg_samples",
    "stage0/fast_rcnn/fg_cls_accuracy",
    "stage1/fast_rcnn/fg_cls_accuracy",
    "stage2/fast_rcnn/fg_cls_accuracy",
    "stage0/fast_rcnn/false_negative",
    "stage1/fast_rcnn/false_negative",
    "stage2/fast_rcnn/false_negative",
    "stage0/fast_rcnn/cls_accuracy",
    "stage1/fast_rcnn/cls_accuracy",
    "stage2/fast_rcnn/cls_accuracy",
    "rpn/num_pos_anchors",
    "rpn/num_neg_anchors",
)


def _extract_d2_storage_metrics(storage: Any, window: int = 20) -> Dict[str, float]:
    """Extrait la médiane glissante des métriques Cascade/RPN depuis Detectron2 `EventStorage`."""
    if storage is None or not hasattr(storage, "histories"):
        return {}
    try:
        hist = storage.histories()
    except Exception:
        return {}
    out: Dict[str, float] = {}
    for key in _D2_TELEMETRY_KEYS:
        buf = hist.get(key)
        if buf is None:
            continue
        try:
            val = float(buf.median(int(window)))
        except Exception:
            continue
        if math.isfinite(val):
            out[key] = round(val, 4)
    return out


def _compute_stage1_iou_recall(
    preds_all: Sequence[Dict[str, Any]],
    tgts_all: Sequence[Dict[str, Any]],
) -> Dict[str, float]:
    """Rappel plafond Stage-1 (meilleure IoU atteinte par GT, toutes prédictions confondues)."""
    best_ious: List[float] = []
    for pred, tgt in zip(preds_all, tgts_all):
        gts = np.asarray(tgt.get("boxes", []), dtype=np.float32).reshape(-1, 4)
        if len(gts) == 0:
            continue
        pbs = np.asarray(pred.get("boxes", []), dtype=np.float32).reshape(-1, 4)
        if len(pbs) == 0:
            best_ious.extend([0.0] * len(gts))
            continue
        p_area = np.maximum(0.0, pbs[:, 2] - pbs[:, 0]) * np.maximum(0.0, pbs[:, 3] - pbs[:, 1])
        for gb in gts:
            g_area = max(0.0, float(gb[2] - gb[0])) * max(0.0, float(gb[3] - gb[1]))
            ix1 = np.maximum(gb[0], pbs[:, 0])
            iy1 = np.maximum(gb[1], pbs[:, 1])
            ix2 = np.minimum(gb[2], pbs[:, 2])
            iy2 = np.minimum(gb[3], pbs[:, 3])
            inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
            union = np.maximum(g_area + p_area - inter, 1e-6)
            best_ious.append(float((inter / union).max()))
    if not best_ious:
        return {
            "stage1_recall_iou020": 0.0,
            "stage1_recall_iou050": 0.0,
            "stage1_recall_iou075": 0.0,
        }
    arr = np.asarray(best_ious, dtype=np.float32)
    return {
        "stage1_recall_iou020": round(float((arr >= 0.20).mean()), 4),
        "stage1_recall_iou050": round(float((arr >= 0.50).mean()), 4),
        "stage1_recall_iou075": round(float((arr >= 0.75).mean()), 4),
    }


def _atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{path}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        df.to_csv(f, index=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(str(tmp), str(path))


def _atomic_torch_save(obj: Any, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{path}.tmp.{os.getpid()}")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(str(tmp), str(path))


def _capture_rng_state() -> Dict[str, Any]:
    return {
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }


def _restore_rng_state(rng_doc: Optional[Dict[str, Any]]) -> None:
    if not isinstance(rng_doc, dict):
        return
    try:
        if rng_doc.get("torch_cpu") is not None:
            torch.set_rng_state(rng_doc["torch_cpu"])
        if torch.cuda.is_available() and rng_doc.get("torch_cuda") is not None:
            cuda_states = rng_doc["torch_cuda"]
            if len(cuda_states) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(cuda_states)
        if rng_doc.get("numpy") is not None:
            np.random.set_state(rng_doc["numpy"])
        if rng_doc.get("python") is not None:
            random.setstate(rng_doc["python"])
    except Exception as exc:
        print(f"⚠️ Restauration RNG partielle ({exc}).")


def _prune_old_checkpoints(out_dir: Path, max_to_keep: int, protected: Sequence[str] = ()) -> None:
    keep_n = max(1, int(max_to_keep))
    prot = set(protected or ())
    cands: List[Tuple[int, Path, str]] = []
    for pat in ("ckpt_step_*.pth", "ckpt_ec_step_*.pth"):
        for fp_str in glob.glob(str(Path(out_dir) / pat)):
            fp = Path(fp_str)
            m = re.fullmatch(r"ckpt(?:_ec)?_step_(\d+)\.pth", fp.name)
            if m:
                cands.append((int(m.group(1)), fp, fp.name))
    cands.sort(key=lambda x: x[0], reverse=True)
    for _, fp, bn in cands[keep_n:]:
        if bn in prot:
            continue
        try:
            fp.unlink()
        except OSError:
            pass


def _write_run_state(
    out_dir: Path,
    status: str,
    epoch: int,
    pairs_seen_in_epoch: int,
    total_epochs: float,
    global_opt_step: int,
    stage_idx: int,
    last_ckpt: str,
    best_state: Dict[str, Any],
    early_stopped: bool = False,
) -> None:
    doc = {
        "schema": "sym_roi_xattn_run_state_v1",
        "status": str(status),
        "epoch": int(epoch),
        "pairs_seen_in_epoch": int(pairs_seen_in_epoch),
        "total_epochs": float(total_epochs),
        "global_opt_step": int(global_opt_step),
        "stage_idx": int(stage_idx),
        "last_checkpoint": str(last_ckpt),
        "best_state": best_state,
        "early_stopped": bool(early_stopped),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write_json(Path(out_dir) / "run_state.json", doc)


class EpochResumableSampler(Sampler[int]):
    """Sampler déterministe par époque pour reprise intra-époque exacte sans doublon ni saut."""

    def __init__(self, n_samples: int, seed: int, epoch: int, start_index: int = 0):
        self.n_samples = int(n_samples)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.start_index = max(0, min(int(start_index), self.n_samples))

    def __iter__(self) -> Iterator[int]:
        g = torch.Generator()
        g.manual_seed(self.seed + 10007 * self.epoch)
        perm = torch.randperm(self.n_samples, generator=g).tolist()
        return iter(perm[self.start_index :])

    def __len__(self) -> int:
        return max(0, self.n_samples - self.start_index)


# ==============================================================================
# 2. DONNÉES DUAL 16-BIT SANS LESIONCROP (PARITÉ 08f v3)
# ==============================================================================
def _resolve_image_path(file_name: str, search_dirs: Sequence[Path]) -> Optional[Path]:
    for d in search_dirs:
        cand = Path(d) / file_name
        if cand.is_file():
            return cand
    return None


def _compute_resize_hw(orig_h: int, orig_w: int, min_size: int, max_size: int) -> Tuple[int, int]:
    scale = float(min_size) / float(max(min(orig_h, orig_w), 1))
    if max(orig_h, orig_w) * scale > max_size:
        scale = float(max_size) / float(max(orig_h, orig_w, 1))
    return max(16, int(round(orig_h * scale))), max(16, int(round(orig_w * scale)))


def _apply_mild_photometric_16bit(
    arr6: np.ndarray,
    rng: np.random.Generator,
    target: str = "spm_only",
    return_meta: bool = False,
):
    """Jitter photométrique 16-bit doux en float32 (air strictement masqué à 0.0).

    - `target="spm_only"` (défaut recommandé) : ne modifie que `ch3..5` (`CLAHE16 / Dense16 / Glob16`
      destinés à `SPM v3`) afin de préserver exactement la distribution SSL `NB 04` de `DINOv2` (`ch0..2`).
    - `target="all"` : applique aux 6 canaux (ablation).
    """
    tgt = str(target or "spm_only").lower()
    if tgt not in ("spm_only", "all"):
        raise ValueError(f"photometric_target invalide : {target!r} (attendu 'spm_only' ou 'all')")
    out = arr6.astype(np.float32, copy=True)
    # Masque tissulaire calculé sur le canal linéaire global AVANT modification (seuil 0.025 * 255 = 6.375)
    tissue_mask = (out[0:1] > np.float32(6.375)).astype(np.float32)
    gain = float(rng.uniform(0.92, 1.08))
    bias = float(rng.uniform(-6.0, 6.0))
    gamma = float(rng.uniform(0.92, 1.08))
    sigma_u8 = float(rng.uniform(0.0, 1.8)) if float(rng.random()) < 0.5 else 0.0

    sl = slice(3, 6) if tgt == "spm_only" else slice(0, 6)
    norm = np.clip((out[sl] * gain + bias) / 255.0, 0.0, 1.0)
    norm = np.power(norm, gamma, dtype=np.float32)
    if sigma_u8 > 0.0:
        sigma = sigma_u8 / 255.0
        norm = np.clip(norm + rng.normal(0.0, sigma, size=norm.shape).astype(np.float32), 0.0, 1.0)
    out[sl] = (norm * tissue_mask) * np.float32(255.0)

    if return_meta:
        return out, {
            "applied": True,
            "target": tgt,
            "gain": round(gain, 4),
            "bias": round(bias, 3),
            "gamma": round(gamma, 4),
            "noise_sigma": round(sigma_u8, 3),
        }
    return out


def build_dual_16bit_view_and_anatomy(
    raw_img: np.ndarray,
    canonical_view: str,
    min_size: int = 800,
    max_size: int = 1333,
    do_flip: bool = False,
    do_vflip: bool = False,
    rotate_deg: float = 0.0,
    photometric_prob: float = 0.0,
    photometric_target: str = "spm_only",
    rng: Optional[np.random.Generator] = None,
    skin_erosion_frac: float = 0.03,
    pixel_spacing_mm: Optional[float] = None,
    pnl_norm_mode: str = "pnl",
    mm_scale_ref: float = 100.0,
    gt_boxes_xyxy: Optional[np.ndarray] = None,
    return_aug_meta: bool = False,
):
    """Construit `(tensor_6ch, anatomy_maps, orig_hw, resized_hw)` en fidélité 16-bit stricte (zéro `LesionCrop`).

    Ordre garanti 16-bit :
    1. Cartes anatomiques `PNL` sur le cliché `uint16` natif intact.
    2. `FlipH` et `FlipV` (réservé `CC`) en permutations sans perte sur `uint16` + `anat` + `gt_boxes`.
    3. Encodage 6 canaux `dual_16bit` (`Glob16`, `Dense16`, `CLAHE16` natif `uint16`) en `float32` **avant** toute rotation
       (évite toute contamination des percentiles/tuiles CLAHE par les coins noirs et tout arrondi entier `uint16`).
    4. Rotation affine synchronisée en `float32` sur canaux + `anat` + `gt_boxes`.
    5. `Resize` (`float32`) + jitter photométrique doux (`spm_only` par défaut, air = `0.0`).
    """
    img = raw_img[:, :, 0] if raw_img.ndim == 3 else raw_img
    orig_h, orig_w = int(img.shape[0]), int(img.shape[1])
    cview = "MLO" if "MLO" in str(canonical_view or "").upper() else "CC"
    eff_vflip = bool(do_vflip and cview == "CC")

    boxes_cur: Optional[np.ndarray] = None
    if gt_boxes_xyxy is not None:
        boxes_cur = np.asarray(gt_boxes_xyxy, dtype=np.float32).reshape(-1, 4).copy()

    # 1. Cartes anatomiques calculées sur l'image complète native uint16
    anat = compute_anatomical_pnl_maps(
        img,
        canonical_view=cview,
        skin_erosion_frac=skin_erosion_frac,
        pixel_spacing_mm=pixel_spacing_mm,
        pnl_norm_mode=pnl_norm_mode,
        mm_scale_ref=mm_scale_ref,
    )

    # 2. Flips sans perte (FlipV interdit sur MLO)
    if do_flip:
        img = np.ascontiguousarray(np.fliplr(img))
        anat = flip_anatomy_maps_horizontal(anat, orig_width=float(orig_w))
        if boxes_cur is not None and len(boxes_cur) > 0:
            x1_o = boxes_cur[:, 0].copy()
            x2_o = boxes_cur[:, 2].copy()
            boxes_cur[:, 0] = np.clip(float(orig_w) - x2_o, 0.0, float(orig_w - 1))
            boxes_cur[:, 2] = np.clip(float(orig_w) - x1_o, 1.0, float(orig_w))

    if eff_vflip:
        img = np.ascontiguousarray(np.flipud(img))
        anat = flip_anatomy_maps_vertical(anat, orig_height=float(orig_h))
        if boxes_cur is not None and len(boxes_cur) > 0:
            y1_o = boxes_cur[:, 1].copy()
            y2_o = boxes_cur[:, 3].copy()
            boxes_cur[:, 1] = np.clip(float(orig_h) - y2_o, 0.0, float(orig_h - 1))
            boxes_cur[:, 3] = np.clip(float(orig_h) - y1_o, 1.0, float(orig_h))

    # 3. Encodage 6 canaux dual_16bit en float32 AVANT toute rotation : [Linear x3, CLAHE16, Dense-FG, Global]
    step = max(1, min(orig_h, orig_w) // 300)
    sub = img[::step, ::step]
    lo_g, hi_g = np.percentile(sub, (1.0, 99.0))
    img_f32 = img.astype(np.float32)
    f_glob = np.clip((img_f32 - np.float32(lo_g)) / np.float32(max(float(hi_g - lo_g), 1e-6)), 0.0, 1.0)
    ch_r = (f_glob * np.float32(255.0)).astype(np.float32)

    fg_mask = sub > lo_g
    fg = sub[fg_mask] if int(fg_mask.sum()) >= 64 else sub
    lo_d, hi_d = np.percentile(fg, (25.0, 99.5))
    f_dense = np.clip((img_f32 - np.float32(lo_d)) / np.float32(max(float(hi_d - lo_d), 1e-6)), 0.0, 1.0)
    ch_g = (f_dense * np.float32(255.0)).astype(np.float32)

    u16_norm = np.round(f_glob * np.float32(65535.0)).astype(np.uint16)
    clahe16 = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    ch_b = (clahe16.apply(u16_norm).astype(np.float32) * np.float32(255.0 / 65535.0)).astype(np.float32)

    # 4. Rotation rigide en float32 synchronisée avec anat + gt_boxes (0 bord noir dans percentiles/CLAHE16)
    eff_rot = float(rotate_deg)
    if abs(eff_rot) > 1e-4:
        (ch_r, ch_g, ch_b), anat, boxes_cur = rotate_view_and_anatomy(
            (ch_r, ch_g, ch_b), anat, angle_deg=eff_rot, gt_boxes_xyxy=boxes_cur
        )

    # 5. Resize float32 + photométrie douce masquée (air = 0.0)
    new_h, new_w = _compute_resize_hw(orig_h, orig_w, int(min_size), int(max_size))
    ch_r_rs = cv2.resize(ch_r, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    ch_g_rs = cv2.resize(ch_g, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    ch_b_rs = cv2.resize(ch_b, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    arr6 = np.stack([ch_r_rs, ch_r_rs, ch_r_rs, ch_b_rs, ch_g_rs, ch_r_rs], axis=0)
    photo_meta: Dict[str, Any] = {"applied": False, "target": str(photometric_target).lower()}
    if rng is not None and photometric_prob > 0.0 and float(rng.random()) < float(photometric_prob):
        arr6, photo_meta = _apply_mild_photometric_16bit(
            arr6, rng, target=photometric_target, return_meta=True
        )

    tensor6 = torch.from_numpy(np.ascontiguousarray(arr6, dtype=np.float32))
    if return_aug_meta:
        aug_meta = {
            "do_flip": bool(do_flip),
            "do_vflip": eff_vflip,
            "rotate_deg": round(eff_rot if abs(eff_rot) > 1e-4 else 0.0, 3),
            "photometric": photo_meta,
            "gt_boxes_orig_aug": boxes_cur,
        }
        return tensor6, anat, (orig_h, orig_w), (new_h, new_w), aug_meta
    return tensor6, anat, (orig_h, orig_w), (new_h, new_w)


class IpsilateralPairDataset16Bit(Dataset):
    """Dataset de paires ipsilatérales `(CC, MLO)` 16-bit **sans `LesionCrop`**."""

    def __init__(
        self,
        pairs: Sequence[Dict[str, Any]],
        search_dirs: Sequence[Path],
        is_train: bool = True,
        min_sizes: Sequence[int] = (640, 672, 704, 736, 768, 800),
        max_size: int = 1333,
        flip_prob: float = 0.5,
        vflip_cc_prob: float = 0.0,
        rotate_prob: float = 0.0,
        max_rotate_deg: float = 8.0,
        photometric_prob: float = 0.0,
        photometric_target: str = "spm_only",
        skin_erosion_frac: float = 0.03,
        pixel_spacing_cache: Optional[Dict[str, float]] = None,
        pnl_norm_mode: str = "pnl",
        mm_scale_ref: float = 100.0,
        seed: int = 42,
    ):
        self.pairs = list(pairs)
        self.search_dirs = [Path(d) for d in search_dirs]
        self.is_train = bool(is_train)
        self.min_sizes = tuple(int(s) for s in min_sizes)
        self.max_size = int(max_size)
        self.flip_prob = float(flip_prob) if is_train else 0.0
        self.vflip_cc_prob = float(vflip_cc_prob) if is_train else 0.0
        self.rotate_prob = float(rotate_prob) if is_train else 0.0
        self.max_rotate_deg = max(0.0, float(max_rotate_deg))
        self.photometric_prob = float(photometric_prob) if is_train else 0.0
        self.photometric_target = str(photometric_target or "spm_only").lower()
        self.skin_erosion_frac = float(skin_erosion_frac)
        self.pixel_spacing_cache: Dict[str, float] = dict(pixel_spacing_cache) if pixel_spacing_cache else {}
        self.pnl_norm_mode = str(pnl_norm_mode or "pnl").lower()
        self.mm_scale_ref = float(mm_scale_ref)
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.pairs)

    def _build_one_view(
        self,
        vmeta: Optional[Dict[str, Any]],
        min_sz: int,
        do_flip: Optional[bool] = None,
    ) -> Optional[Dict[str, Any]]:
        if vmeta is None:
            return None
        fp = _resolve_image_path(vmeta["file_name"], self.search_dirs)
        if fp is None:
            return None
        raw = cv2.imread(str(fp), cv2.IMREAD_UNCHANGED)
        if raw is None:
            return None

        cview = str(vmeta.get("canonical_view", "CC"))
        is_cc = "MLO" not in cview.upper()
        if do_flip is None:
            eff_flip = bool(self.is_train and float(self._rng.random()) < self.flip_prob)
        else:
            eff_flip = bool(do_flip)
        do_vflip = bool(self.is_train and is_cc and float(self._rng.random()) < self.vflip_cc_prob)
        rot_deg = (
            float(self._rng.uniform(-self.max_rotate_deg, self.max_rotate_deg))
            if (self.is_train and self.max_rotate_deg > 0.0 and float(self._rng.random()) < self.rotate_prob)
            else 0.0
        )
        gt_raw = (
            np.asarray(vmeta.get("gt_boxes", []), dtype=np.float32).reshape(-1, 4).copy()
            if (self.is_train and bool(vmeta.get("supervise", False)))
            else None
        )
        ps_mm = self.pixel_spacing_cache.get(str(vmeta["file_name"]))
        tensor6, anat, (oh, ow), (nh, nw), aug_meta = build_dual_16bit_view_and_anatomy(
            raw_img=raw,
            canonical_view=cview,
            min_size=min_sz,
            max_size=self.max_size,
            do_flip=eff_flip,
            do_vflip=do_vflip,
            rotate_deg=rot_deg,
            photometric_prob=self.photometric_prob,
            photometric_target=self.photometric_target,
            rng=self._rng,
            skin_erosion_frac=self.skin_erosion_frac,
            pixel_spacing_mm=ps_mm,
            pnl_norm_mode=self.pnl_norm_mode,
            mm_scale_ref=self.mm_scale_ref,
            gt_boxes_xyxy=gt_raw,
            return_aug_meta=True,
        )

        out: Dict[str, Any] = {
            "image_id": int(vmeta["image_id"]),
            "file_name": str(vmeta["file_name"]),
            "canonical_view": cview,
            "side": str(vmeta.get("side", "L")),
            "supervise": bool(vmeta.get("supervise", False)),
            "image": tensor6,
            "height": oh,
            "width": ow,
            "resized_hw": (nh, nw),
            "anatomy": anat,
        }

        if self.is_train and out["supervise"]:
            from detectron2.structures import Boxes, Instances

            gt_b = aug_meta["gt_boxes_orig_aug"]
            if gt_b is None:
                gt_b = np.zeros((0, 4), dtype=np.float32)
            else:
                gt_b = gt_b.copy()
            if len(gt_b) > 0:
                sx = float(nw) / max(float(ow), 1.0)
                sy = float(nh) / max(float(oh), 1.0)
                gt_b[:, [0, 2]] *= sx
                gt_b[:, [1, 3]] *= sy
                gt_b[:, 0] = np.clip(gt_b[:, 0], 0.0, float(nw - 1))
                gt_b[:, 2] = np.clip(gt_b[:, 2], gt_b[:, 0] + 1.0, float(nw))
                gt_b[:, 1] = np.clip(gt_b[:, 1], 0.0, float(nh - 1))
                gt_b[:, 3] = np.clip(gt_b[:, 3], gt_b[:, 1] + 1.0, float(nh))
            inst = Instances((nh, nw))
            inst.gt_boxes = Boxes(torch.from_numpy(gt_b).float())
            inst.gt_classes = torch.zeros((len(gt_b),), dtype=torch.long)
            out["instances"] = inst

        return out

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        pair = self.pairs[idx]
        min_sz = (
            int(self._rng.choice(self.min_sizes))
            if (self.is_train and len(self.min_sizes) > 1)
            else int(self.min_sizes[-1])
        )
        # FlipH tiré une seule fois par paire ipsilatérale : conserve la même latéralité (paroi du même côté)
        # entre CC et MLO en entraînement, comme en Val, Test et 6x TTA-WBF.
        pair_do_flip = bool(self.is_train and float(self._rng.random()) < self.flip_prob)
        va = self._build_one_view(pair["view_a"], min_sz, do_flip=pair_do_flip)
        vb = self._build_one_view(pair["view_b"], min_sz, do_flip=pair_do_flip)
        if va is None:
            raise FileNotFoundError(f"Image supervisée introuvable : {pair['view_a']['file_name']}")
        if pair.get("view_b") is not None and vb is None:
            raise FileNotFoundError(f"Image compagne introuvable : {pair['view_b']['file_name']}")
        return {
            "pair_id": pair["pair_id"],
            "pair_mode": pair["pair_mode"],
            "view_a": va,
            "view_b": vb,
        }


def _worker_init_fn(worker_id: int) -> None:
    wi = torch.utils.data.get_worker_info()
    if wi is not None and hasattr(wi.dataset, "_rng"):
        wi.dataset._rng = np.random.default_rng(int(wi.seed % (2**31)) + int(worker_id))


def pair_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    assert len(batch) == 1, "Utiliser batch_size=1 paire (accumulation contrôlée par nombre exact de vues supervisées)."
    return batch[0]


# ==============================================================================
# 3. OPTIMISEUR LLRD + NO_DECAY, EMA & SCHEDULE 3 PALIERS
# ==============================================================================
def _is_no_decay_param(name: str) -> bool:
    lname = name.lower()
    if lname.endswith(".bias"):
        return True
    for tok in (".norm", "_norm", ".ln", "_ln", ".gn", "_gn", "layernorm", "groupnorm", "pre_norm"):
        if tok in lname:
            return True
    for tok in ("gamma", "null", "td_gate", "spm.g2", "spm.g3", "spm.g4", "pos_embed"):
        if tok in lname:
            return True
    return False


def _block_index_from_name(name: str) -> Optional[int]:
    m = re.search(r"blocks\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def build_siamese_detector(
    cfg_dict: Dict[str, Any],
    use_grad_checkpoint_override: Optional[bool] = None,
):
    """Construit le détecteur siamois bi-vue `SymRoI-XAttn` + `d2_cfg`."""
    eff_cfg = dict(cfg_dict)
    if use_grad_checkpoint_override is not None:
        eff_cfg["use_grad_checkpoint"] = bool(use_grad_checkpoint_override)

    base_det, d2_cfg = build_vitdet_v3_base_detector(eff_cfg)
    model = SiameseRoIXAttnDetector(
        base_detector=base_det,
        comp_top_k=int(eff_cfg.get("comp_top_k", 64)),
        comp_s1_max_proposals=int(eff_cfg.get("comp_s1_max_proposals", 1000)),
        comp_nms_thresh=float(eff_cfg.get("comp_nms_thresh", 0.55)),
        companion_drop_prob=float(eff_cfg.get("companion_drop_prob", 0.05)),
    )
    return model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu")), d2_cfg


def build_sym_roi_xattn_optimizer(model: nn.Module, cfg_dict: Dict[str, Any]) -> torch.optim.AdamW:
    """Construit AdamW avec LR dédiés (`roi_xattn`, `head`, `backbone` LoRA + LLRD) et `no_decay`."""
    lr_bridge = float(cfg_dict.get("lr_bridge", 3.0e-4))
    lr_head = float(cfg_dict.get("lr_head", 1.5e-4))
    lr_bb = float(cfg_dict.get("lr_backbone", 1.0e-4))
    llrd = float(cfg_dict.get("layer_decay", 0.90))
    wd = float(cfg_dict.get("weight_decay", 0.05))
    depth = int(getattr(model.base_detector.backbone.vit_net, "depth", 24))

    groups: Dict[Tuple[str, float, float], List[nn.Parameter]] = {}
    for name, p in model.named_parameters():
        if "roi_xattn." in name:
            lr_g, role = lr_bridge, "bridge"
        elif "backbone.vit_net.model.blocks." in name:
            bidx = _block_index_from_name(name)
            scale = (llrd ** max(0, depth - 1 - bidx)) if bidx is not None else 1.0
            lr_g, role = lr_bb * scale, "backbone"
        elif "backbone.vit_net.model.norm" in name:
            lr_g, role = lr_bb, "backbone"
        else:
            lr_g, role = lr_head, "head"
        wd_g = 0.0 if _is_no_decay_param(name) else wd
        groups.setdefault((role, round(lr_g, 10), wd_g), []).append(p)

    param_groups = [
        {"params": ps, "lr": lr_g, "weight_decay": wd_g, "role": role, "initial_lr": lr_g}
        for (role, lr_g, wd_g), ps in groups.items()
    ]
    return torch.optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)


def _compute_epoch_eval_milestones(n_pairs: int, eval_every_epochs: float) -> List[int]:
    """Calcule les jalons exacts d'évaluation Val dans une époque (zéro doublon `ep 1.00 + 1.04`)."""
    n_pairs = max(1, int(n_pairs))
    ev = float(eval_every_epochs)
    if ev <= 1.0:
        k = max(1, int(round(1.0 / max(1e-6, ev))))
        pts = sorted({max(1, min(n_pairs, int(round(n_pairs * i / k)))) for i in range(1, k + 1)})
        if pts[-1] != n_pairs:
            pts.append(n_pairs)
        return pts
    return [n_pairs]


def resolve_stage_for_epoch(epoch_float: float, stage_epochs: Sequence[float]) -> int:
    """Phase 1 (LP, DINOv2 gelé) tant que `epoch_float < stage_epochs[0]`, puis Phase 2 (FT LoRA)."""
    e1 = float(stage_epochs[0])
    return 1 if epoch_float < e1 - 1e-9 else 2


def compute_step_lr_multiplier(step: int, total_steps: int, warmup_steps: int, min_lr_ratio: float = 0.02) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return max(0.01, float(step + 1) / float(max(1, warmup_steps)))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = max(0.0, min(1.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


class StageAwareEarlyStopper:
    """Early Stopping compatible avec le protocole LP-FT en 2 phases (armé uniquement en Phase 2 FT + grâce)."""

    def __init__(
        self,
        enabled: bool = True,
        patience_evals: int = 4,
        min_delta: float = 0.002,
        min_epoch: float = 6.0,
        required_stage: int = 2,
    ):
        self.enabled = bool(enabled)
        self.patience_evals = max(1, int(patience_evals))
        self.min_delta = float(min_delta)
        self.min_epoch = float(min_epoch)
        self.required_stage = int(required_stage)
        self.best_ref_score: float = -1.0
        self.bad_evals: int = 0
        self.triggered: bool = False
        self.stopped_epoch: Optional[float] = None

    def step(self, score: float, epoch: float, stage_idx: int) -> bool:
        val = float(score)
        if val > self.best_ref_score + self.min_delta:
            self.best_ref_score = val
            self.bad_evals = 0
            return False
        if not self.enabled or int(stage_idx) < self.required_stage or float(epoch) < (self.min_epoch - 1e-9):
            self.bad_evals = 0
            return False
        self.bad_evals += 1
        if self.bad_evals >= self.patience_evals:
            self.triggered = True
            self.stopped_epoch = float(epoch)
            return True
        return False

    def state_dict(self) -> Dict[str, Any]:
        return {
            "best_ref_score": self.best_ref_score,
            "bad_evals": self.bad_evals,
            "triggered": self.triggered,
            "stopped_epoch": self.stopped_epoch,
        }

    def load_state_dict(self, state: Optional[Dict[str, Any]]) -> None:
        if not isinstance(state, dict):
            return
        self.best_ref_score = float(state.get("best_ref_score", self.best_ref_score))
        self.bad_evals = int(state.get("bad_evals", 0))
        self.triggered = bool(state.get("triggered", False))
        self.stopped_epoch = state.get("stopped_epoch")


class TrainableModelEMA:
    """EMA léger couvrant tous les paramètres entraînables du modèle (exclut les poids figés de DINOv2)."""

    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.decay = float(decay)
        self.updates = 0
        self.param_updates: Dict[str, int] = {}
        self.shadow: Dict[str, torch.Tensor] = {}
        self.backup: Dict[str, torch.Tensor] = {}
        for name, p in model.named_parameters():
            if "backbone.vit_net.model." in name and not ("lora_" in name or ".norm." in name or "pos_embed" in name):
                continue
            self.shadow[name] = p.detach().float().cpu().clone()
            self.param_updates[name] = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        # Rampe EMA par paramètre actif : évite toute inertie au dégel de LoRA en Phase 2 (`lora_B=0`)
        for name, p in model.named_parameters():
            if name not in self.shadow or not p.requires_grad:
                continue
            u = self.param_updates.get(name, 0) + 1
            self.param_updates[name] = u
            d = min(self.decay, (1.0 + float(u)) / (10.0 + float(u)))
            self.shadow[name].mul_(d).add_(p.detach().float().cpu(), alpha=1.0 - d)

    def apply_to(self, model: nn.Module) -> None:
        self.backup = {}
        for name, p in model.named_parameters():
            if name in self.shadow:
                self.backup[name] = p.detach().clone()
                p.data.copy_(self.shadow[name].to(device=p.device, dtype=p.dtype))

    def restore(self, model: nn.Module) -> None:
        for name, p in model.named_parameters():
            if name in self.backup:
                p.data.copy_(self.backup[name])
        self.backup = {}

    def state_dict(self) -> Dict[str, Any]:
        return {
            "decay": self.decay,
            "updates": self.updates,
            "param_updates": dict(self.param_updates),
            "shadow": self.shadow,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.decay = float(state.get("decay", self.decay))
        self.updates = int(state.get("updates", 0))
        self.shadow = {k: v.float().cpu().clone() for k, v in state.get("shadow", {}).items()}
        raw_pu = state.get("param_updates")
        if isinstance(raw_pu, dict):
            self.param_updates = {str(k): int(v) for k, v in raw_pu.items()}
        else:
            self.param_updates = {k: self.updates for k in self.shadow}


# ==============================================================================
# 4. ÉVALUATION CLINIQUE (FROC, AP50, SELECT_SCORE, AUDITS STRATIFIÉS CLAIM)
# ==============================================================================
def _collect_supervised_targets_from_pairs(pairs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    tgts: List[Dict[str, Any]] = []
    seen = set()
    for p in pairs:
        for key in ("view_a", "view_b"):
            v = p[key]
            if v is not None and bool(v.get("supervise", False)):
                iid = int(v["image_id"])
                assert iid not in seen, f"Doublon supervise=True sur image_id={iid}"
                seen.add(iid)
                tgts.append(
                    {
                        "image_id": iid,
                        "boxes": np.asarray(v.get("gt_boxes", []), dtype=np.float32).reshape(-1, 4),
                        "is_cancers": list(v.get("gt_cancers", [])),
                        "subtypes": list(v.get("gt_subtypes", [])),
                        "massshapes": list(v.get("gt_massshapes", [])),
                        "tissueden": int(v.get("tissueden", 2)),
                        "manufacturer": str(v.get("manufacturer", "Unknown")),
                        "canonical_view": str(v.get("canonical_view", "CC")),
                        "pair_mode": str(p.get("pair_mode", "unknown")),
                    }
                )
    return tgts


def _subset_audit_row(label: str, sub_preds: List[Dict[str, Any]], sub_tgts: List[Dict[str, Any]]) -> Dict[str, Any]:
    m50 = compute_ap_and_froc(sub_preds, sub_tgts, iou_ap=0.50, iou_froc=0.20, cancer_only=False)
    mcan = compute_ap_and_froc(sub_preds, sub_tgts, iou_ap=0.50, iou_froc=0.20, cancer_only=True)
    n_can = sum(sum(1 for c in t.get("is_cancers", []) if c) for t in sub_tgts)
    return {
        "Strate": label,
        "N_Images": len(sub_tgts),
        "N_Lesions": int(m50["n_gt"]),
        "N_Cancers": int(n_can),
        "FROC_Mean": None if math.isnan(m50["froc_mean"]) else round(float(m50["froc_mean"]), 4),
        "Sens_1FP": None if math.isnan(m50["sens@1.0"]) else round(float(m50["sens@1.0"]), 4),
        "Cancer_Sens_1FP": None if math.isnan(mcan["sens@1.0"]) else round(float(mcan["sens@1.0"]), 4),
        "AP50": None if math.isnan(m50["ap"]) else round(float(m50["ap"]), 4),
    }


def evaluate_predictions_clinical(
    tgts_all: Sequence[Dict[str, Any]],
    preds_by_id: Dict[int, Dict[str, Any]],
    locked_val_thresholds: Optional[Dict[str, Any]] = None,
    select_froc_weight: float = 0.65,
    select_ap50_weight: float = 0.35,
) -> Dict[str, Any]:
    empty = {"boxes": np.zeros((0, 4), dtype=np.float32), "scores": np.zeros((0,), dtype=np.float32)}
    preds_all = [preds_by_id.get(int(t["image_id"]), empty) for t in tgts_all]

    m50 = compute_ap_and_froc(preds_all, tgts_all, iou_ap=0.50, iou_froc=0.20, cancer_only=False)
    m25 = compute_ap_and_froc(preds_all, tgts_all, iou_ap=0.25, iou_froc=0.20, cancer_only=False)
    m75 = compute_ap_and_froc(preds_all, tgts_all, iou_ap=0.75, iou_froc=0.20, cancer_only=False)
    mcan = compute_ap_and_froc(preds_all, tgts_all, iou_ap=0.50, iou_froc=0.20, cancer_only=True)
    s1_rec = _compute_stage1_iou_recall(preds_all, tgts_all)

    froc = 0.0 if math.isnan(m50["froc_mean"]) else float(m50["froc_mean"])
    ap50 = 0.0 if math.isnan(m50["ap"]) else float(m50["ap"])
    ap25 = 0.0 if math.isnan(m25["ap"]) else float(m25["ap"])
    ap75 = 0.0 if math.isnan(m75["ap"]) else float(m75["ap"])
    select_score = float(select_froc_weight) * froc + float(select_ap50_weight) * ap50

    clinical = {
        "froc_mean": round(froc, 4),
        "select_score": round(select_score, 4),
        "sens_0.25fp": round(0.0 if math.isnan(m50["sens@0.25"]) else float(m50["sens@0.25"]), 4),
        "sens_0.5fp": round(0.0 if math.isnan(m50["sens@0.5"]) else float(m50["sens@0.5"]), 4),
        "sens_1.0fp": round(0.0 if math.isnan(m50["sens@1.0"]) else float(m50["sens@1.0"]), 4),
        "sens_2.0fp": round(0.0 if math.isnan(m50["sens@2.0"]) else float(m50["sens@2.0"]), 4),
        "cancer_froc_mean": round(0.0 if math.isnan(mcan["froc_mean"]) else float(mcan["froc_mean"]), 4),
        "cancer_sens_0.5fp": round(0.0 if math.isnan(mcan["sens@0.5"]) else float(mcan["sens@0.5"]), 4),
        "cancer_sens_1.0fp": round(0.0 if math.isnan(mcan["sens@1.0"]) else float(mcan["sens@1.0"]), 4),
        "cancer_sens_2.0fp": round(0.0 if math.isnan(mcan["sens@2.0"]) else float(mcan["sens@2.0"]), 4),
        "ap50": round(ap50, 4),
        "ap25": round(ap25, 4),
        "ap75": round(ap75, 4),
        **s1_rec,
        "composite": round(0.5 * froc + 0.5 * ap50, 4),
    }

    th = m50.get("thresholds", {})
    operating_points = {
        "high_precision_0.25fp": {"target_fppi": 0.25, "score_threshold": round(float(th.get("tau@0.25", 0.5)), 4)},
        "screening_0.5fp": {"target_fppi": 0.50, "score_threshold": round(float(th.get("tau@0.5", 0.3)), 4)},
        "balanced_1.0fp": {"target_fppi": 1.00, "score_threshold": round(float(th.get("tau@1.0", 0.2)), 4)},
        "high_recall_2.0fp": {"target_fppi": 2.00, "score_threshold": round(float(th.get("tau@2.0", 0.1)), 4)},
    }

    def _filt(mask: List[bool], lbl: str):
        idxs = [i for i, keep in enumerate(mask) if keep]
        return _subset_audit_row(lbl, [preds_all[i] for i in idxs], [tgts_all[i] for i in idxs]) if idxs else None

    audits = {
        "densite": [
            r for lbl, m in (
                ("Non-Dense (A/B)", [t["tissueden"] in (1, 2) for t in tgts_all]),
                ("Dense (C/D)", [t["tissueden"] in (3, 4) for t in tgts_all]),
                ("Densite C (3)", [t["tissueden"] == 3 for t in tgts_all]),
                ("Densite D (4)", [t["tissueden"] == 4 for t in tgts_all]),
            ) if (r := _filt(m, lbl)) is not None
        ],
        "view": [
            r for vw in ("CC", "MLO") if (r := _filt([t["canonical_view"] == vw for t in tgts_all], vw)) is not None
        ],
        "pairing": [
            r for pm in ("dual_supervised", "single_with_companion", "mono_fallback")
            if (r := _filt([t["pair_mode"] == pm for t in tgts_all], pm)) is not None
        ],
        "subtypes": [],
    }
    for sname in ("Mass", "Asymmetry", "ArchDistortion"):
        sub_tgts = []
        for t in tgts_all:
            b = np.asarray(t["boxes"], dtype=np.float32).reshape(-1, 4)
            mask = np.asarray([su == sname for su in t["subtypes"]], dtype=bool)
            sub_tgts.append({**t, "boxes": b[mask] if len(b) > 0 else np.zeros((0, 4), dtype=np.float32),
                             "is_cancers": [c for c, k in zip(t["is_cancers"], mask) if k]})
        audits["subtypes"].append(_subset_audit_row(sname, preds_all, sub_tgts))

    locked_rows = []
    if locked_val_thresholds:
        for mname, op in locked_val_thresholds.get("operating_points", {}).items():
            tau = float(op["score_threshold"])
            ev_all = evaluate_at_fixed_threshold(preds_all, tgts_all, tau, iou_froc=0.20, cancer_only=False)
            ev_can = evaluate_at_fixed_threshold(preds_all, tgts_all, tau, iou_froc=0.20, cancer_only=True)
            locked_rows.append({
                "Mode": mname,
                "Val_Target_FPPI": float(op["target_fppi"]),
                "Locked_Tau_Val": round(tau, 4),
                "Realized_Test_FPPI": ev_all["realized_fppi"],
                "Test_Lesion_Sens": ev_all["sensitivity"],
                "Test_Cancer_Sens": ev_can["sensitivity"],
                "Healthy_Spec_0FP": ev_all["healthy_specificity"],
            })

    return {
        "n_supervised_images": len(tgts_all),
        "n_gt_lesions": int(m50["n_gt"]),
        "n_gt_cancers": int(mcan["n_gt"]),
        "clinical": clinical,
        "operating_thresholds": {"operating_points": operating_points},
        "locked_test_eval": locked_rows,
        "audits": audits,
    }


@torch.inference_mode()
def evaluate_model_on_pairs(
    model: SiameseRoIXAttnDetector,
    pairs: Sequence[Dict[str, Any]],
    loader: DataLoader,
    amp_enabled: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
    locked_val_thresholds: Optional[Dict[str, Any]] = None,
    log_every_pairs: int = 50,
    desc: str = "Eval SymRoI-XAttn",
) -> Tuple[Dict[str, Any], Dict[int, Dict[str, Any]]]:
    model.eval()
    device = model.device
    preds_by_id: Dict[int, Dict[str, Any]] = {}
    t0 = time.perf_counter()
    total_pairs = len(loader)
    step_log = max(1, int(log_every_pairs))

    for idx, batch in enumerate(loader, start=1):
        with torch.amp.autocast("cuda", enabled=amp_enabled and device.type == "cuda", dtype=amp_dtype):
            outs = model.forward_pair(batch["view_a"], batch["view_b"], return_attention=False)
        for item in outs:
            inst = item["instances"].to("cpu")
            boxes = inst.pred_boxes.tensor.float().numpy().astype(np.float32) if len(inst) > 0 else np.zeros((0, 4), dtype=np.float32)
            scores = inst.scores.float().numpy().astype(np.float32) if len(inst) > 0 else np.zeros((0,), dtype=np.float32)
            preds_by_id[int(item["image_id"])] = {"boxes": boxes, "scores": scores}

        if idx % step_log == 0 or idx == total_pairs:
            elapsed = time.perf_counter() - t0
            sec_per_pair = elapsed / idx
            if idx == total_pairs:
                print(f"[{desc}] {idx}/{total_pairs} | {sec_per_pair:.2f}s/pair | Total: {_format_eta(elapsed)}", flush=True)
            else:
                eta_s = sec_per_pair * (total_pairs - idx)
                print(f"[{desc}] {idx}/{total_pairs} | {sec_per_pair:.2f}s/pair | ETA: {_format_eta(eta_s)}", flush=True)

    tgts_all = _collect_supervised_targets_from_pairs(pairs)
    eval_res = evaluate_predictions_clinical(tgts_all, preds_by_id, locked_val_thresholds=locked_val_thresholds)
    return eval_res, preds_by_id


def _save_preds_json(preds_by_id: Dict[int, Dict[str, Any]], out_path: Path, meta: Dict[str, Any]) -> None:
    serial = {
        str(k): {
            "boxes": np.round(v["boxes"], 2).tolist(),
            "scores": np.round(v["scores"], 4).tolist(),
        }
        for k, v in preds_by_id.items()
    }
    _atomic_write_json(out_path, {**meta, "preds_by_id": serial})


def _extract_trainable_state_dict(model: SiameseRoIXAttnDetector) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        if "backbone.vit_net.model." in name and not ("lora_" in name or ".norm." in name or "pos_embed" in name):
            continue
        out[name] = p.detach().cpu()
    return out


def _load_trainable_state_dict(model: SiameseRoIXAttnDetector, sd: Dict[str, torch.Tensor]) -> None:
    """Chargement strict : refuse un checkpoint dont les poids ne correspondent pas au modèle."""
    params_map = dict(model.named_parameters())
    expected = set(_extract_trainable_state_dict(model))
    missing = sorted(expected - set(sd))
    unexpected = sorted(set(sd) - set(params_map))
    bad_shape = sorted(n for n, t in sd.items() if n in params_map and params_map[n].shape != t.shape)
    if missing or unexpected or bad_shape:
        raise RuntimeError(
            "Checkpoint incompatible avec le modèle (architecture ou version de code différente) : "
            f"{len(missing)} manquants {missing[:5]}, {len(unexpected)} inconnus {unexpected[:5]}, "
            f"{len(bad_shape)} de forme différente {bad_shape[:5]}"
        )
    with torch.no_grad():
        for name, ten in sd.items():
            params_map[name].copy_(ten.to(device=params_map[name].device, dtype=params_map[name].dtype))


# ==============================================================================
# 5. BOUCLE D'ENTRAÎNEMENT CRASH-SAFE & CLI
# ==============================================================================
def _resolve_amp_dtype(requested: str = "bf16") -> torch.dtype:
    """N'active bf16 que sur GPU Ampere+ (sm_80+) ; bascule proprement en fp16 sur Tesla T4 (sm_75)."""
    req = str(requested or "bf16").lower()
    if req == "bf16" and torch.cuda.is_available():
        maj, _min = torch.cuda.get_device_capability(0)
        if maj >= 8:
            return torch.bfloat16
        print(f"ℹ️ GPU sm_{maj}{_min} sans bf16 matériel natif — bascule automatique vers AMP fp16 + GradScaler.")
        return torch.float16
    return torch.bfloat16 if req == "bf16" and torch.cuda.is_available() else torch.float16


class _NoOpEventStorage:
    def __init__(self, start_iter: int = 0):
        self.iter = int(start_iter)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def step(self) -> None:
        self.iter += 1


def _make_event_storage(start_iter: int = 0):
    """Fournit un EventStorage Detectron2 actif (requis par RPN/CascadeROIHeads en train)."""
    try:
        from detectron2.utils.events import EventStorage

        return EventStorage(int(start_iter))
    except ImportError:
        return _NoOpEventStorage(int(start_iter))


def run_sym_roi_xattn_training(cfg_dict: Dict[str, Any]) -> Dict[str, Any]:
    seed = int(cfg_dict.get("seed", 42))
    seed_everything(seed)

    out_dir = Path(cfg_dict["out_dir"])
    rep_dir = out_dir / "rapports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(out_dir / "sym_roi_xattn_params.json", cfg_dict)

    stage_epochs = tuple(float(x) for x in cfg_dict.get("stage_epochs", (3.0, 12.0)))
    assert len(stage_epochs) == 2, f"stage_epochs doit contenir 2 phases (LP, FT), reçu : {stage_epochs}"
    total_epochs = int(math.ceil(sum(stage_epochs)))
    target_views_per_step = int(cfg_dict.get("target_supervised_views_per_step", 16))
    amp_enabled = bool(cfg_dict.get("amp_enabled", True)) and torch.cuda.is_available()
    amp_dtype = _resolve_amp_dtype(str(cfg_dict.get("amp_dtype", "bf16")))
    use_scaler = amp_enabled and amp_dtype == torch.float16
    eval_every_epochs = float(cfg_dict.get("eval_every_epochs", 0.5))
    log_every_steps = max(1, int(cfg_dict.get("log_every_steps", 5)))
    eval_log_every_pairs = max(1, int(cfg_dict.get("eval_log_every_pairs", 50)))
    ckpt_period = int(cfg_dict.get("checkpoint_period", 50))
    keep_ckpts = int(cfg_dict.get("ckpt_max_to_keep", 2))
    smoke_pairs = cfg_dict.get("smoke_test_pairs")
    run_mode = str(cfg_dict.get("run_mode", "train_only"))

    if run_mode == "val_calibrate":
        from src.multiview_4v.val_diagnostics import run_val_causal_and_calibration
        return run_val_causal_and_calibration(cfg_dict)
    if run_mode == "val_fpn_audit":
        from src.evaluation.fpn_diagnostics import run_val_fpn_audit
        return run_val_fpn_audit(cfg_dict)
    if run_mode == "eval_test_locked":
        from src.multiview_4v.val_diagnostics import run_locked_test_vierge_eval
        return run_locked_test_vierge_eval(cfg_dict)
    if run_mode == "eval_tta_val":
        from src.multiview_4v.val_diagnostics import run_tta_val_calibration
        return run_tta_val_calibration(cfg_dict)
    if run_mode == "eval_tta_test":
        from src.multiview_4v.val_diagnostics import run_tta_locked_test_vierge_eval
        return run_tta_locked_test_vierge_eval(cfg_dict)

    search_dirs = [Path(d) for d in cfg_dict["image_search_dirs"]]
    train_pairs = collect_ipsilateral_pairs(cfg_dict["train_exams_json"])
    val_pairs = collect_ipsilateral_pairs(cfg_dict["val_exams_json"])
    if smoke_pairs:
        n_s = int(smoke_pairs)
        train_pairs, val_pairs = train_pairs[:n_s], val_pairs[: max(4, n_s // 2)]

    print(f"📦 Paires ipsilatérales : Train={len(train_pairs):,} | Val={len(val_pairs):,} (Test Vierge scellé)")
    n_train_sup = sum(int(p["n_supervised"]) for p in train_pairs)
    est_steps_per_ep = max(1, math.ceil(n_train_sup / float(target_views_per_step)))
    total_opt_steps = int(round(total_epochs * est_steps_per_ep))
    warmup_steps = max(1, int(round(float(cfg_dict.get("warmup_length", 0.08)) * total_opt_steps)))

    model, d2_cfg = build_siamese_detector(cfg_dict)
    min_train_d2 = tuple(int(s) for s in d2_cfg.INPUT.MIN_SIZE_TRAIN)
    max_train_d2 = int(d2_cfg.INPUT.MAX_SIZE_TRAIN)
    min_test_d2 = int(d2_cfg.INPUT.MIN_SIZE_TEST)
    max_test_d2 = int(d2_cfg.INPUT.MAX_SIZE_TEST)

    optimizer = build_sym_roi_xattn_optimizer(model, cfg_dict)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if use_scaler else None
    ema = TrainableModelEMA(model, decay=float(cfg_dict.get("ema_decay", 0.995)))

    ps_cache = load_pixel_spacing_cache(cfg_dict.get("pixel_spacing_cache_path"))
    pnl_norm_mode = str(cfg_dict.get("pnl_norm_mode", "pnl")).lower()
    mm_scale_ref = float(cfg_dict.get("mm_scale_ref", 100.0))
    if pnl_norm_mode == "mm":
        if ps_cache:
            print(f"📏 Calibration physique PNL=mm active (ref={mm_scale_ref:.1f} mm → 0.10 = 1 cm) | cache={len(ps_cache):,} vues")
        else:
            print("⚠️ pnl_norm_mode='mm' demandé mais pixel_spacing_cache vide/introuvable → repli sur mode 'pnl'.")

    val_ds = IpsilateralPairDataset16Bit(
        val_pairs, search_dirs, is_train=False,
        min_sizes=(min_test_d2,),
        max_size=max_test_d2,
        skin_erosion_frac=float(cfg_dict.get("skin_erosion_frac", 0.03)),
        pixel_spacing_cache=ps_cache,
        pnl_norm_mode=pnl_norm_mode,
        mm_scale_ref=mm_scale_ref,
    )
    num_workers = int(cfg_dict.get("num_workers", min(4, os.cpu_count() or 2)))
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=num_workers, collate_fn=pair_collate_fn)

    # Reprise crash-safe & Early Stopping Stage-Aware (désactivé par défaut pour terminer le cosine 14 ép. comme 08f v3)
    es_grace = float(cfg_dict.get("early_stopping_ft_grace_epochs", 8.0))
    es_min_ep = float(stage_epochs[0] + es_grace)
    early_stopper = StageAwareEarlyStopper(
        enabled=bool(cfg_dict.get("early_stopping_enabled", False)),
        patience_evals=int(cfg_dict.get("early_stopping_patience_evals", 6)),
        min_delta=float(cfg_dict.get("early_stopping_min_delta", 0.002)),
        min_epoch=es_min_ep,
        required_stage=2,
    )
    start_epoch, start_pair_idx, global_opt_step = 0, 0, 0
    best_score = -1.0
    best_state: Dict[str, Any] = {"select_score": -1.0, "froc_mean": 0.0, "ap50": 0.0, "epoch": 0.0}
    val_history: List[Dict[str, Any]] = []
    train_done = False

    state_file = out_dir / "run_state.json"
    if state_file.is_file() and run_mode != "eval_only":
        try:
            rs = json.loads(state_file.read_text(encoding="utf-8"))
            rs_early = bool(rs.get("early_stopped", False))
            resume_after_es = bool(cfg_dict.get("resume_after_early_stop", True))
            if (not early_stopper.enabled) and resume_after_es and int(rs.get("epoch", 0)) < total_epochs:
                train_done = False
                reason = "après Early Stopping" if rs_early else "session interrompue"
                print(
                    f"♻️ Reprise demandée {reason} (ep={rs.get('epoch')}/{total_epochs}, "
                    f"EARLY_STOPPING_ENABLED=False) — poursuite jusqu'à l'époque {total_epochs}.",
                    flush=True,
                )
            elif rs.get("status") in ("train_completed", "eval_completed") and (out_dir / "model_best.pth").is_file():
                train_done = True
                best_state = dict(rs.get("best_state") or best_state)
        except Exception:
            pass

    if (not train_done) and run_mode != "eval_only":
        ck_cands = sorted(
            glob.glob(str(out_dir / "ckpt_step_*.pth")) + glob.glob(str(out_dir / "ckpt_ec_step_*.pth")),
            key=os.path.getmtime,
            reverse=True,
        )
        for cp in ck_cands:
            try:
                ck = torch.load(cp, map_location="cpu", weights_only=False)
                _load_trainable_state_dict(model, ck["model"])
                optimizer.load_state_dict(ck["optimizer"])
                if scaler is not None and ck.get("scaler") is not None:
                    scaler.load_state_dict(ck["scaler"])
                if ck.get("ema") is not None:
                    ema.load_state_dict(ck["ema"])
                start_epoch = int(ck["epoch"])
                start_pair_idx = int(ck["pairs_seen_in_epoch"])
                global_opt_step = int(ck["global_opt_step"])
                best_score = float(ck.get("best_score", -1.0))
                best_state = dict(ck.get("best_state") or best_state)
                val_history = list(ck.get("history", []))
                early_stopper.load_state_dict(ck.get("early_stopper"))
                if not early_stopper.enabled:
                    early_stopper.triggered = False
                    early_stopper.stopped_epoch = None
                    early_stopper.bad_evals = 0
                _restore_rng_state(ck.get("rng_state"))
                print(f"♻️ Reprise crash-safe depuis {Path(cp).name} : ep={start_epoch}, pair={start_pair_idx}/{len(train_pairs)}, step={global_opt_step}")
                break
            except Exception as exc:
                print(f"⚠️ Checkpoint corrompu ignoré ({cp}) : {exc}")

    # Gestionnaire SIGTERM pour sauvegarde propre avant coupure Colab
    stop_flag = {"requested": False}
    prev_handler = signal.getsignal(signal.SIGTERM)
    def _on_sigterm(signum, frame):
        stop_flag["requested"] = True
    try:
        signal.signal(signal.SIGTERM, _on_sigterm)
    except Exception:
        pass

    def _save_ckpt(name: str, ep: int, p_seen: int, st_idx: int, status: str = "training") -> None:
        _atomic_torch_save({
            "schema": "sym_roi_xattn_ckpt_v1",
            "epoch": ep,
            "pairs_seen_in_epoch": p_seen,
            "global_opt_step": global_opt_step,
            "stage_idx": st_idx,
            "model": _extract_trainable_state_dict(model),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "ema": ema.state_dict(),
            "best_score": best_score,
            "best_state": best_state,
            "early_stopper": early_stopper.state_dict(),
            "history": val_history,
            "rng_state": _capture_rng_state(),
        }, out_dir / name)
        _atomic_write_text(out_dir / "last_checkpoint", name)
        _write_run_state(out_dir, status, ep, p_seen, total_epochs, global_opt_step, st_idx, name, best_state)
        _prune_old_checkpoints(out_dir, keep_ckpts, protected=(name,))

    if run_mode != "eval_only" and not train_done:
        eval_milestones_base = _compute_epoch_eval_milestones(len(train_pairs), eval_every_epochs)
        cur_stage = 0
        loss_window: deque = deque(maxlen=20)

        with _make_event_storage(global_opt_step) as _d2_storage:
            for ep in range(start_epoch, total_epochs):
                p_start = start_pair_idx if ep == start_epoch else 0
                sampler = EpochResumableSampler(len(train_pairs), seed=seed, epoch=ep, start_index=p_start)
                vflip_p = (
                    float(cfg_dict.get("vflip_cc_prob", 0.5))
                    if bool(cfg_dict.get("use_vertical_flip_cc", False))
                    else (float(cfg_dict["vflip_cc_prob"]) if ("use_vertical_flip_cc" not in cfg_dict and "vflip_cc_prob" in cfg_dict) else 0.0)
                )
                tr_ds = IpsilateralPairDataset16Bit(
                    train_pairs, search_dirs, is_train=True,
                    min_sizes=min_train_d2,
                    max_size=max_train_d2,
                    flip_prob=0.5 if cfg_dict.get("use_horizontal_flip", True) else 0.0,
                    vflip_cc_prob=vflip_p,
                    rotate_prob=float(cfg_dict.get("rotate_prob", 0.0)),
                    max_rotate_deg=float(cfg_dict.get("max_rotate_deg", 8.0)),
                    photometric_prob=float(cfg_dict.get("photometric_aug_prob", 0.0)),
                    photometric_target=str(cfg_dict.get("photometric_target", "spm_only")),
                    skin_erosion_frac=float(cfg_dict.get("skin_erosion_frac", 0.03)),
                    pixel_spacing_cache=ps_cache,
                    pnl_norm_mode=pnl_norm_mode,
                    mm_scale_ref=mm_scale_ref,
                    seed=seed + ep,
                )
                tr_loader = DataLoader(
                    tr_ds, batch_size=1, sampler=sampler, num_workers=num_workers,
                    collate_fn=pair_collate_fn, worker_init_fn=_worker_init_fn,
                )

                optimizer.zero_grad(set_to_none=True)
                acc_views = 0
                has_backward_in_step = False
                running_loss = 0.0
                running_loss_terms: Dict[str, float] = {}
                grad_norm_window: List[float] = []
                pairs_seen = p_start
                ep_train_time = 0.0
                ep_pairs_processed = 0
                t_step_start = time.perf_counter()
                if eval_every_epochs <= 1.0:
                    eval_milestones = eval_milestones_base
                else:
                    every_n = max(1, int(round(eval_every_epochs)))
                    eval_milestones = [len(train_pairs)] if ((ep + 1) % every_n == 0 or (ep + 1) == total_epochs) else []
                next_eval_idx = 0
                while next_eval_idx < len(eval_milestones) and eval_milestones[next_eval_idx] <= p_start:
                    next_eval_idx += 1

                print(
                    f"🚀 Début Époque {ep+1}/{total_epochs} (pair {p_start}/{len(train_pairs)} | log tous les {log_every_steps} steps)",
                    flush=True,
                )
                for batch in tr_loader:
                    ep_float = ep + (pairs_seen / max(1, len(train_pairs)))
                    tgt_stage = resolve_stage_for_epoch(ep_float, stage_epochs)
                    if tgt_stage != cur_stage:
                        counts = model.configure_training_stage(tgt_stage)
                        cur_stage = tgt_stage
                        phase_lbl = "LP DINOv2 gelé" if cur_stage == 1 else "FT LoRA 5..23 + MLP 16..23"
                        print(f"🔓 Passage Phase {cur_stage}/2 ({phase_lbl}) @ ep={ep_float:.2f} | params entraînables={counts['trainable']:,}/{counts['total']:,}", flush=True)

                    model.train()
                    with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
                        loss_dict, n_sup = model.forward_pair(batch["view_a"], batch["view_b"], return_attention=False)
                        loss_sum = sum(v for v in loss_dict.values())
                        # Normalisation exacte par 16 vues supervisées -> poids rigoureusement identique paires doubles/simples
                        loss_scaled = loss_sum / float(target_views_per_step)

                    if torch.is_tensor(loss_scaled) and loss_scaled.requires_grad:
                        if scaler is not None:
                            scaler.scale(loss_scaled).backward()
                        else:
                            loss_scaled.backward()
                        has_backward_in_step = True

                    _lv = float(loss_sum.detach().item()) if torch.is_tensor(loss_sum) else float(loss_sum)
                    if math.isfinite(_lv):
                        running_loss += _lv
                    for _lk, _lt in loss_dict.items():
                        _ltv = float(_lt.detach().item()) if torch.is_tensor(_lt) else float(_lt)
                        if math.isfinite(_ltv):
                            _lks = str(_lk)
                            running_loss_terms[_lks] = running_loss_terms.get(_lks, 0.0) + _ltv
                    acc_views += int(n_sup)
                    pairs_seen += 1

                    if acc_views >= target_views_per_step or pairs_seen >= len(train_pairs):
                        grad_norm_val: Optional[float] = None
                        if has_backward_in_step:
                            # Si dernier reliquat < target_views_per_step, renormalise exactement les gradients
                            if acc_views > 0 and acc_views != target_views_per_step:
                                scale_fix = float(target_views_per_step) / float(acc_views)
                                for p in model.parameters():
                                    if p.grad is not None:
                                        p.grad.mul_(scale_fix)

                            mult = compute_step_lr_multiplier(global_opt_step, total_opt_steps, warmup_steps)
                            for pg in optimizer.param_groups:
                                pg["lr"] = float(pg["initial_lr"]) * mult

                            if scaler is not None:
                                scaler.unscale_(optimizer)
                                _gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg_dict.get("clip_grad_norm", 1.0)))
                                scaler.step(optimizer)
                                scaler.update()
                            else:
                                _gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg_dict.get("clip_grad_norm", 1.0)))
                                optimizer.step()
                            _gnf = float(_gn.detach().item()) if torch.is_tensor(_gn) else float(_gn)
                            if math.isfinite(_gnf):
                                grad_norm_val = round(_gnf, 4)
                                grad_norm_window.append(grad_norm_val)

                            optimizer.zero_grad(set_to_none=True)
                            ema.update(model)

                        global_opt_step += 1
                        _d2_storage.step()

                        denom_views = float(max(acc_views, 1))
                        step_loss = running_loss / denom_views
                        loss_terms = {k: round(v / denom_views, 5) for k, v in sorted(running_loss_terms.items())}
                        box_reg_total = sum(v for k, v in loss_terms.items() if "loss_box_reg" in k)
                        cls_total = sum(v for k, v in loss_terms.items() if "loss_cls" in k)
                        box_reg_share = (
                            round(box_reg_total / (box_reg_total + cls_total), 4)
                            if (box_reg_total + cls_total) > 0.0
                            else None
                        )
                        loss_window.append(step_loss)
                        step_dt = max(1e-6, time.perf_counter() - t_step_start)
                        ep_train_time += step_dt
                        ep_pairs_processed = pairs_seen - p_start
                        t_step_start = time.perf_counter()

                        if global_opt_step == 1 or global_opt_step % log_every_steps == 0 or pairs_seen >= len(train_pairs):
                            ep_now = ep + pairs_seen / max(1, len(train_pairs))
                            med_loss = float(np.median(loss_window))
                            sec_per_pair = ep_train_time / max(1, ep_pairs_processed)
                            eta_ep = sec_per_pair * max(0, len(train_pairs) - pairs_seen)
                            lr_by_role: Dict[str, float] = {}
                            for pg in optimizer.param_groups:
                                if any(p.requires_grad for p in pg["params"]):
                                    rname = str(pg.get("role", "other"))
                                    lr_v = float(pg["lr"])
                                    if rname not in lr_by_role or lr_v > lr_by_role[rname]:
                                        lr_by_role[rname] = lr_v
                            lr_active = max(lr_by_role.values(), default=0.0)
                            g = model.bridge.gate_summary()
                            d2_m = _extract_d2_storage_metrics(_d2_storage, window=20)
                            mem_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0
                            _append_jsonl(
                                rep_dir / "train_metrics.jsonl",
                                {
                                    "epoch": round(ep_now, 4),
                                    "step": int(global_opt_step),
                                    "stage": int(cur_stage),
                                    "pairs_seen": int(pairs_seen),
                                    "total_loss": round(step_loss, 5),
                                    "med20_loss": round(med_loss, 5),
                                    "loss_terms": loss_terms,
                                    "box_reg_total": round(box_reg_total, 5),
                                    "cls_total": round(cls_total, 5),
                                    "box_reg_share": box_reg_share,
                                    "grad_norm": grad_norm_val,
                                    "grad_norm_max": round(max(grad_norm_window), 4) if grad_norm_window else grad_norm_val,
                                    "lr_by_role": {k: float(f"{v:.3e}") for k, v in lr_by_role.items()},
                                    "d2": d2_m,
                                    "gates": g,
                                    "sec_per_pair": round(sec_per_pair, 3),
                                    "mem_gb": mem_gb,
                                },
                            )
                            gate_str = f"w_s2/s3: {g['w_norm_s2']:.3f}/{g['w_norm_s3']:.3f} | λd: {g['lambda_d_s2']:.1f}/{g['lambda_d_s3']:.1f} | λr: {g['lambda_r_s2']:.1f}/{g['lambda_r_s3']:.1f}"
                            print(
                                f"[ep {ep_now:.2f}/{total_epochs} | step {global_opt_step}/{total_opt_steps} | pair {pairs_seen}/{len(train_pairs)}] "
                                f"eta_ep: {_format_eta(eta_ep)} | st={cur_stage} | loss: {step_loss:.3f} (med20: {med_loss:.3f}) | "
                                f"lr: {lr_active:.2e} | {gate_str} | "
                                f"{sec_per_pair:.2f}s/pair | mem: {_gpu_mem_str()}",
                                flush=True,
                            )
                            grad_norm_window.clear()

                        acc_views = 0
                        has_backward_in_step = False
                        running_loss = 0.0
                        running_loss_terms = {}

                        if next_eval_idx < len(eval_milestones) and pairs_seen >= eval_milestones[next_eval_idx]:
                            while next_eval_idx < len(eval_milestones) and pairs_seen >= eval_milestones[next_eval_idx]:
                                next_eval_idx += 1
                            ep_tag = round(ep + pairs_seen / max(1, len(train_pairs)), 2)
                            ema.apply_to(model)
                            ev_val, _ = evaluate_model_on_pairs(
                                model, val_pairs, val_loader, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
                                log_every_pairs=eval_log_every_pairs, desc="Eval Val",
                            )
                            gates = model.bridge.gate_summary()
                            ema.restore(model)
                            cl = ev_val["clinical"]
                            rec = {"epoch": ep_tag, "stage": cur_stage, "global_opt_step": global_opt_step, **cl, "gates": gates}
                            val_history.append(rec)
                            _atomic_write_json(rep_dir / "sym_roi_xattn_val_history.json", val_history)
                            val_gate_str = f"w_s2/s3={gates['w_norm_s2']:.3f}/{gates['w_norm_s3']:.3f} | λd={gates['lambda_d_s2']:.1f}/{gates['lambda_d_s3']:.1f} | λr={gates['lambda_r_s2']:.1f}/{gates['lambda_r_s3']:.1f}"
                            print(
                                f"📊 [Val @ ep {ep_tag:.2f} | Phase {cur_stage}/2] FROC={100*cl['froc_mean']:.2f}% "
                                f"| AP50={100*cl['ap50']:.2f}% | AP75={100*cl['ap75']:.2f}% | Select={100*cl['select_score']:.2f}% "
                                f"| Can@1FP={100*cl['cancer_sens_1.0fp']:.1f}% | R@0.2/0.5={100*cl['stage1_recall_iou020']:.1f}/{100*cl['stage1_recall_iou050']:.1f}% | {val_gate_str}",
                                flush=True,
                            )
                            if cl["select_score"] > best_score:
                                best_score = float(cl["select_score"])
                                best_state = {**cl, "epoch": ep_tag, "stage": cur_stage, "gates": gates}
                                ema.apply_to(model)
                                _atomic_torch_save({"model": _extract_trainable_state_dict(model), "best_state": best_state}, out_dir / "model_best.pth")
                                ema.restore(model)
                                print(f"🏆 Nouveau meilleur model_best.pth sauvegardé (Select={100*best_score:.2f}%)", flush=True)

                            if early_stopper.step(cl["select_score"], ep_tag, cur_stage):
                                print(
                                    f"⏹️ Early Stopping Stage-Aware déclenché @ ep {ep_tag:.2f} "
                                    f"({early_stopper.bad_evals}/{early_stopper.patience_evals} évals sans gain >= +{100*early_stopper.min_delta:.2f} pt "
                                    f"| best Select={100*best_score:.2f}%)",
                                    flush=True,
                                )
                                break
                            elif early_stopper.enabled and cur_stage >= early_stopper.required_stage and ep_tag >= early_stopper.min_epoch and early_stopper.bad_evals > 0:
                                print(f"   ⏳ Patience Early Stopping : {early_stopper.bad_evals}/{early_stopper.patience_evals} évals sans gain significatif", flush=True)
                            t_step_start = time.perf_counter()

                        if stop_flag["requested"]:
                            _save_ckpt(f"ckpt_step_{global_opt_step:06d}.pth", ep, pairs_seen, cur_stage, status="training")
                            print("🛑 SIGTERM reçu — checkpoint atomique sauvegardé proprement.", flush=True)
                            raise SystemExit(0)

                        if global_opt_step % ckpt_period == 0:
                            _save_ckpt(f"ckpt_step_{global_opt_step:06d}.pth", ep, pairs_seen, cur_stage, status="training")
                            t_step_start = time.perf_counter()

                if early_stopper.triggered:
                    break
                _save_ckpt(f"ckpt_step_{global_opt_step:06d}.pth", ep + 1, 0, cur_stage, status="training")

        ema.apply_to(model)
        _atomic_torch_save({"model": _extract_trainable_state_dict(model), "best_state": best_state}, out_dir / "model_final.pth")
        ema.restore(model)
        _write_run_state(
            out_dir, "train_completed",
            int(math.ceil(early_stopper.stopped_epoch)) if early_stopper.triggered and early_stopper.stopped_epoch is not None else total_epochs,
            0, total_epochs, global_opt_step, max(cur_stage, 1), "model_final.pth", best_state,
            early_stopped=early_stopper.triggered,
        )

    try:
        signal.signal(signal.SIGTERM, prev_handler)
    except Exception:
        pass

    # Modes `auto` / `eval_only` : évaluation Val uniquement (verrouillage des seuils)
    if run_mode == "train_only":
        return {"status": "train_completed", "best_state": best_state}

    eval_ckpt = out_dir / str(cfg_dict.get("eval_ckpt_name", "model_best.pth"))
    if not eval_ckpt.is_file():
        eval_ckpt = out_dir / "model_final.pth"
    assert eval_ckpt.is_file(), f"❌ Checkpoint introuvable pour évaluation : {eval_ckpt}"
    ck_eval = torch.load(str(eval_ckpt), map_location="cpu", weights_only=False)
    _load_trainable_state_dict(model, ck_eval["model"])

    val_res, val_preds = evaluate_model_on_pairs(
        model, val_pairs, val_loader, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
        log_every_pairs=eval_log_every_pairs, desc="Eval Val Final",
    )
    _save_preds_json(val_preds, rep_dir / "sym_roi_xattn_val_predictions.json", {"split": "val", "ckpt": eval_ckpt.name})
    _atomic_write_json(rep_dir / "sym_roi_xattn_val_operating_thresholds.json", val_res["operating_thresholds"])

    # Le Test Vierge n'est jamais évalué ici : uniquement via `eval_test_locked` / `eval_tta_test`.
    print("🔒 Évaluation Val terminée — Test Vierge non évalué.")
    return {"status": "val_evaluated", "best_state": best_state, "val_clinical": val_res["clinical"]}


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Entraîne, calibre (Val) et évalue SymRoI-XAttn (CC <-> MLO, sans LesionCrop).")
    p.add_argument("params_json", type=str, help="Chemin vers sym_roi_xattn_params.json")
    p.add_argument(
        "--mode",
        type=str,
        default=None,
        choices=("train_only", "val_calibrate", "val_fpn_audit", "eval_test_locked", "eval_tta_val", "eval_tta_test", "auto", "eval_only"),
        help="Surcharge optionnelle de run_mode (train_only | val_calibrate | val_fpn_audit | eval_test_locked | eval_tta_val | eval_tta_test | auto | eval_only)",
    )
    p.add_argument("--fpn-grad-pairs", type=int, default=None, help="Nombre de paires Val pour les normes de gradients FPN (défaut 16).")
    p.add_argument("--fpn-ablation-max-pairs", type=int, default=None, help="Max paires Val pour l'ablation P_k=0 (0 = tout Val).")
    p.add_argument("--tta-scales", type=str, default=None, help="Bords courts séparés par virgules pour TTA natif (ex. 704,800,896).")
    p.add_argument("--tta-no-hflip", action="store_true", help="Désactive le flip horizontal dans le TTA.")
    p.add_argument("--tta-pre-nms", type=float, default=None, help="Seuil NMS intra-vue avant WBF.")
    p.add_argument("--tta-reuse-cache", action="store_true", help="Réutilise le cache des vues TTA s'il correspond.")
    p.add_argument("--tta-no-reuse-cache", action="store_true", help="Ignore le cache et recalcule les passes TTA.")
    args = p.parse_args(argv)
    cfg = json.loads(Path(args.params_json).read_text(encoding="utf-8"))
    if args.mode is not None:
        cfg["run_mode"] = args.mode
    if args.fpn_grad_pairs is not None:
        cfg["fpn_grad_pairs"] = int(args.fpn_grad_pairs)
    if args.fpn_ablation_max_pairs is not None:
        cfg["fpn_ablation_max_pairs"] = int(args.fpn_ablation_max_pairs)
    if args.tta_scales is not None:
        cfg["tta_scales"] = [int(x.strip()) for x in str(args.tta_scales).split(",") if x.strip()]
    if args.tta_no_hflip:
        cfg["tta_hflip"] = False
    if args.tta_pre_nms is not None:
        cfg["tta_pre_nms"] = float(args.tta_pre_nms)
    if args.tta_no_reuse_cache:
        cfg["tta_reuse_cache"] = False
    elif args.tta_reuse_cache:
        cfg["tta_reuse_cache"] = True
    run_sym_roi_xattn_training(cfg)


if __name__ == "__main__":
    main()
