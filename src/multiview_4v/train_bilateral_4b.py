"""Brique 4B — Entraînement & Évaluation Clinique de `BilateralFPNAdapter` sur `08f` (DINOv2-ViTDet Cascade).

Points clés :
1. Zéro fuite & parité 1:1 exacte avec `08f` : seules les vues `supervise=True` participent aux pertes Train
   et au dénominateur FROC/AP sur Val (914) et Test Vierge (933). Les vues contralatérales `supervise=False`
   servent exclusivement de contexte anatomique (`L <-> R`, même incidence).
2. Canonisation directionnelle avant le backbone gelé : la vue contralatérale est retournée horizontalement
   avant le passage `torch.no_grad()` dans DINOv2+SPM si sa paroi thoracique est opposée à celle de la vue cible.
   En Train, un `FlipH` aléatoire synchronisé est appliqué conjointement à la cible et à sa contralatérale.
3. Entraînement 2 phases économique sur L4 24 Go (~5-7 Go VRAM, ~12-15 min/époque) :
   - Phase 1 (warm-up, défaut 1 époque) : seul `bilateral_adapter` (~2.4 M params) est entraîné ;
   - Phase 2 (fine-tuning, défaut 5 époques) : `bilateral_adapter` (`lr_adapter=1.5e-4`) + `RPN` & `CascadeROIHeads`
     (`lr_heads=4e-5`), avec `bf16`/`fp16` AMP (+ GradScaler), gradient accumulation (batch effectif 16) et EMA (`0.995`)
     sur les paramètres entraînables uniquement.
4. Reprise crash-safe totale (Colab / Google Drive) :
   - Checkpoints atomiques légers (~200 Mo : `bilateral_adapter`, `proposal_generator`, `roi_heads`, `optimizer`,
     `scaler`, `EMA`, `epoch`, `samples_seen_in_epoch`, `global_opt_step`, `best_state`, `history`, `RNG`) écrits
     par `.tmp -> flush -> fsync -> os.replace` toutes les `checkpoint_period` steps (~5-7 min), à chaque éval Val,
     en fin d'époque et sur réception de `SIGTERM`.
   - Reprise intra-époque déterministe exacte via `EpochResumableSampler` (aucun échantillon rejoué ni sauté).
   - Conservation roulante (`ckpt_max_to_keep=2`) avec fallback automatique anti-corruption si le dernier checkpoint
     Drive est tronqué/endommagé.
   - Machine d'état explicite `run_state.json` (`training -> train_completed -> eval_completed -> export_completed`)
     et compatibilité rétroactive avec l'ancien `last_4b_checkpoint.pth`.
5. Évaluation finale blind `Test Vierge` (seuils verrouillés CLAIM `tau_Val` + audits Densité / Sous-types / Constructeur)
   et export idempotent optionnel des caches `.pt` pour chaîner immédiatement la **Brique 4A** sur la **Brique 4B**.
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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm.auto import tqdm

from src.multiview_4v.bilateral_fpn_adapter import Bilateral08fDetector
from src.multiview_4v.extract_4view_features import (
    CONTRA_SLOT,
    GRID_3X3_SHIFTS,
    IPSI_SLOT,
    SLOTS_4V,
    build_dual_16bit_tensor_from_raw,
    compute_breast_anatomy,
    compute_candidate_geo_features,
    compute_contra_zone_max_logit,
    load_08f_detector,
    pool_roi_embeddings_from_fpn,
    project_boxes_to_contralateral_grid,
    resolve_image_path,
    safe_logit,
)
from src.multiview_4v.train_rescorer_4a import evaluate_predictions_full, seed_everything


# ==============================================================================
# 1. UTILITAIRES ATOMIQUES & GESTIONNAIRE CRASH-SAFE (COLAB / DRIVE)
# ==============================================================================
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
    _atomic_write_text(path, json.dumps(payload, indent=2))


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
        print(f"⚠️ Restauration RNG partielle ({exc}) — poursuite normale.")


def _write_4b_run_state(
    out_dir: Path,
    status: str,
    epoch: int,
    samples_seen_in_epoch: int,
    total_epochs: int,
    global_opt_step: int,
    total_opt_steps: int,
    last_ckpt: str,
    best_val_froc: float,
    best_val_epoch: Optional[float] = None,
    best_gates: Optional[Dict[str, float]] = None,
) -> None:
    state_doc = {
        "schema": "bilateral_4b_run_state_v2",
        "status": str(status),
        "epoch": int(epoch),
        "samples_seen_in_epoch": int(samples_seen_in_epoch),
        "total_epochs": int(total_epochs),
        "global_opt_step": int(global_opt_step),
        "total_opt_steps": int(total_opt_steps),
        "last_checkpoint": str(last_ckpt),
        "best_state": {
            "froc_mean": float(best_val_froc),
            "epoch": best_val_epoch,
            "gates": best_gates or {},
        },
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write_json(Path(out_dir) / "run_state.json", state_doc)


def _prune_old_4b_checkpoints(out_dir: Path, max_to_keep: int, protected_names: Sequence[str] = ()) -> None:
    keep_n = max(1, int(max_to_keep))
    protected = set(protected_names or ())
    step_files: List[Tuple[int, Path, str]] = []
    for fp_str in glob.glob(str(Path(out_dir) / "ckpt_4b_step_*.pth")):
        fp = Path(fp_str)
        bn = fp.name
        m = re.fullmatch(r"ckpt_4b_step_(\d+)\.pth", bn)
        if m:
            step_files.append((int(m.group(1)), fp, bn))
    step_files.sort(key=lambda x: x[0], reverse=True)
    for _, fp, bn in step_files[keep_n:]:
        if bn in protected:
            continue
        try:
            fp.unlink()
        except OSError:
            pass


def _collect_4b_resume_candidates(out_dir: Path, run_state: Dict[str, Any]) -> List[Path]:
    out_dir = Path(out_dir)
    ordered: List[Path] = []

    lc_path = out_dir / "last_checkpoint"
    if lc_path.is_file():
        try:
            rel = lc_path.read_text(encoding="utf-8").strip()
            if rel:
                ordered.append(out_dir / os.path.basename(rel))
        except OSError:
            pass

    if run_state.get("last_checkpoint"):
        ordered.append(out_dir / os.path.basename(str(run_state["last_checkpoint"])))

    step_files: List[Tuple[int, Path]] = []
    for fp_str in glob.glob(str(out_dir / "ckpt_4b_step_*.pth")):
        fp = Path(fp_str)
        m = re.fullmatch(r"ckpt_4b_step_(\d+)\.pth", fp.name)
        if m:
            step_files.append((int(m.group(1)), fp))
    step_files.sort(key=lambda x: x[0], reverse=True)
    for _, fp in step_files:
        ordered.append(fp)

    # Compatibilité rétroactive avec l'ancien checkpoint unique de fin d'époque
    legacy_ckpt = out_dir / "last_4b_checkpoint.pth"
    if legacy_ckpt.is_file():
        ordered.append(legacy_ckpt)

    dedup: List[Path] = []
    seen: set[str] = set()
    for fp in ordered:
        ap = str(fp.resolve()) if fp.exists() else str(fp)
        if ap not in seen and fp.is_file():
            seen.add(ap)
            dedup.append(fp)
    return dedup


class EpochResumableSampler(Sampler[int]):
    """Sampler déterministe par époque permettant une reprise intra-époque exacte sans doublon ni saut."""

    def __init__(self, n_samples: int, seed: int, epoch: int, start_index: int = 0):
        self.n_samples = int(n_samples)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.start_index = max(0, min(int(start_index), self.n_samples))

    def _epoch_permutation(self) -> List[int]:
        g = torch.Generator()
        g.manual_seed(self.seed + 10007 * self.epoch)
        return torch.randperm(self.n_samples, generator=g).tolist()

    def __iter__(self) -> Iterator[int]:
        perm = self._epoch_permutation()
        return iter(perm[self.start_index :])

    def __len__(self) -> int:
        return max(0, self.n_samples - self.start_index)


# ==============================================================================
# 2. DONNÉES BILATÉRALES & EMA / CHECKPOINTING LÉGER
# ==============================================================================
def _resize_params(orig_h: int, orig_w: int, min_size: int, max_size: int) -> Tuple[int, int, float, float]:
    scale = float(min_size) / float(max(min(orig_h, orig_w), 1))
    if max(orig_h, orig_w) * scale > max_size:
        scale = float(max_size) / float(max(orig_h, orig_w, 1))
    new_h = max(16, int(round(orig_h * scale)))
    new_w = max(16, int(round(orig_w * scale)))
    return new_h, new_w, float(new_w) / max(float(orig_w), 1.0), float(new_h) / max(float(orig_h), 1.0)


def _flip_box_x(bbox: Tuple[float, float, float, float], width: float) -> Tuple[float, float, float, float]:
    x1, y1, x2, y2 = bbox
    nx1 = max(0.0, width - x2)
    nx2 = min(width, width - x1)
    return (nx1, y1, max(nx2, nx1 + 1.0), y2)


def _scale_box(bbox: Tuple[float, float, float, float], sx: float, sy: float) -> Tuple[float, float, float, float]:
    x1, y1, x2, y2 = bbox
    return (x1 * sx, y1 * sy, x2 * sx, y2 * sy)


def collect_supervised_bilateral_records(exams_json_path: Path) -> List[Dict[str, Any]]:
    """Extrait tous les clichés `supervise=True` d'un split 4-vues avec leur vue contralatérale associée."""
    data = json.loads(exams_json_path.read_text(encoding="utf-8"))
    records: List[Dict[str, Any]] = []
    seen_ids: set[int] = set()

    for ex in data.get("exams", []):
        views = ex.get("views", {})
        for slot in SLOTS_4V:
            v = views.get(slot)
            if v is None or not bool(v.get("supervise", False)):
                continue
            im_id = int(v["image_id"])
            if im_id in seen_ids:
                raise RuntimeError(f"Doublon supervise=True sur image_id={im_id} dans {exams_json_path}")
            seen_ids.add(im_id)

            c_slot = CONTRA_SLOT[slot]
            vc = views.get(c_slot)

            gt_boxes, gt_cancers, gt_subtypes, gt_massshapes = [], [], [], []
            for a in v.get("annotations", []):
                if a.get("iscrowd", 0) != 0:
                    continue
                x, y, bw, bh = a["bbox"]
                gt_boxes.append([float(x), float(y), float(x + bw), float(y + bh)])
                gt_cancers.append(bool(a.get("is_cancer", False)))
                gt_subtypes.append(str(a.get("subtype_orig") or a.get("lesion_subtype") or "Mass"))
                gt_massshapes.append(str(a.get("massshape") or ""))

            records.append(
                {
                    "image_id": im_id,
                    "file_name": str(v["file_name"]),
                    "contra_file_name": str(vc["file_name"]) if vc is not None else None,
                    "slot": slot,
                    "canonical_view": str(v.get("canonical_view", "CC" if "CC" in slot else "MLO")),
                    "tissueden": int(v["tissueden_clean"]) if v.get("tissueden_clean") is not None else 2,
                    "manufacturer": str(v.get("manufacturer") or "Unknown"),
                    "gt_boxes_np": np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 4),
                    "gt_cancers": gt_cancers,
                    "gt_subtypes": gt_subtypes,
                    "gt_massshapes": gt_massshapes,
                }
            )
    return records


class BilateralMammogramDataset(Dataset):
    """Dataset PyTorch produisant des paires `(target_input, contra_input)` canonisées en dual 16-bit."""

    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        search_dirs: Sequence[Path],
        is_train: bool = True,
        min_sizes: Sequence[int] = (768, 832, 896, 960, 1024),
        max_size: int = 1536,
        flip_prob: float = 0.5,
    ):
        self.records = list(records)
        self.search_dirs = [Path(d) for d in search_dirs]
        self.is_train = bool(is_train)
        self.min_sizes = tuple(int(s) for s in min_sizes)
        self.max_size = int(max_size)
        self.flip_prob = float(flip_prob) if is_train else 0.0
        self._rng = np.random.default_rng(42)

    def __len__(self) -> int:
        return len(self.records)

    def _load_raw(self, fname: Optional[str]) -> Optional[np.ndarray]:
        if not fname:
            return None
        fp = resolve_image_path(fname, self.search_dirs)
        if fp is None:
            return None
        return cv2.imread(str(fp), cv2.IMREAD_UNCHANGED)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        from detectron2.structures import Boxes, Instances

        rec = self.records[idx]
        raw_t = self._load_raw(rec["file_name"])
        if raw_t is None:
            raise FileNotFoundError(f"Image cible introuvable : {rec['file_name']}")

        anat_t = compute_breast_anatomy(raw_t)
        orig_h_t, orig_w_t = int(anat_t["height"]), int(anat_t["width"])
        tb_t = anat_t["tissue_bbox"]
        chest_t = anat_t["chest_side"]

        min_sz = int(self._rng.choice(self.min_sizes)) if (self.is_train and len(self.min_sizes) > 1) else int(self.min_sizes[-1])
        do_flip_t = bool(self.is_train and self._rng.random() < self.flip_prob)

        if do_flip_t:
            raw_t = np.fliplr(raw_t).copy()
            tb_t = _flip_box_x(tb_t, float(orig_w_t))
            chest_t = "right" if chest_t == "left" else "left"

        tensor_t, _, (nh_t, nw_t) = build_dual_16bit_tensor_from_raw(
            raw_t, min_size_test=min_sz, max_size_test=self.max_size
        )
        sx_t = float(nw_t) / max(float(orig_w_t), 1.0)
        sy_t = float(nh_t) / max(float(orig_h_t), 1.0)
        tb_t_rs = _scale_box(tb_t, sx_t, sy_t)

        target_inp: Dict[str, Any] = {
            "image_id": rec["image_id"],
            "file_name": rec["file_name"],
            "image": tensor_t,
            "height": orig_h_t,
            "width": orig_w_t,
            "tissue_bbox_resized": tb_t_rs,
        }

        if self.is_train:
            gt_b = rec["gt_boxes_np"].copy()
            if len(gt_b) > 0:
                if do_flip_t:
                    x1_old = gt_b[:, 0].copy()
                    x2_old = gt_b[:, 2].copy()
                    gt_b[:, 0] = np.clip(float(orig_w_t) - x2_old, 0.0, float(orig_w_t - 1))
                    gt_b[:, 2] = np.clip(float(orig_w_t) - x1_old, 1.0, float(orig_w_t))
                gt_b[:, [0, 2]] *= sx_t
                gt_b[:, [1, 3]] *= sy_t
                gt_b[:, 0] = np.clip(gt_b[:, 0], 0.0, float(nw_t - 1))
                gt_b[:, 2] = np.clip(gt_b[:, 2], gt_b[:, 0] + 1.0, float(nw_t))
                gt_b[:, 1] = np.clip(gt_b[:, 1], 0.0, float(nh_t - 1))
                gt_b[:, 3] = np.clip(gt_b[:, 3], gt_b[:, 1] + 1.0, float(nh_t))
            inst = Instances((nh_t, nw_t))
            inst.gt_boxes = Boxes(torch.from_numpy(gt_b).float())
            inst.gt_classes = torch.zeros((len(gt_b),), dtype=torch.long)
            target_inp["instances"] = inst

        contra_inp: Optional[Dict[str, Any]] = None
        raw_c = self._load_raw(rec["contra_file_name"])
        if raw_c is not None:
            anat_c = compute_breast_anatomy(raw_c)
            orig_h_c, orig_w_c = int(anat_c["height"]), int(anat_c["width"])
            tb_c = anat_c["tissue_bbox"]
            if anat_c["chest_side"] != chest_t:
                raw_c = np.fliplr(raw_c).copy()
                tb_c = _flip_box_x(tb_c, float(orig_w_c))

            tensor_c, _, (nh_c, nw_c) = build_dual_16bit_tensor_from_raw(
                raw_c, min_size_test=min_sz, max_size_test=self.max_size
            )
            sx_c = float(nw_c) / max(float(orig_w_c), 1.0)
            sy_c = float(nh_c) / max(float(orig_h_c), 1.0)
            contra_inp = {
                "image": tensor_c,
                "height": orig_h_c,
                "width": orig_w_c,
                "tissue_bbox_resized": _scale_box(tb_c, sx_c, sy_c),
            }

        return {"target": target_inp, "contra": contra_inp}


def _worker_init_fn(worker_id: int) -> None:
    w_info = torch.utils.data.get_worker_info()
    if w_info is not None and hasattr(w_info.dataset, "_rng"):
        w_info.dataset._rng = np.random.default_rng(int(w_info.seed % (2**31)) + int(worker_id))


def bilateral_collate_fn(batch: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Optional[Dict[str, Any]]]]:
    return [b["target"] for b in batch], [b["contra"] for b in batch]


class TrainableSubsetEMA:
    """EMA léger uniquement sur les paramètres entraînables de la Brique 4B (adapter + RPN + Cascade)."""

    def __init__(self, model: Bilateral08fDetector, decay: float = 0.995):
        self.decay = float(decay)
        self.updates = 0
        self.shadow: Dict[str, torch.Tensor] = {}
        self.backup: Dict[str, torch.Tensor] = {}
        self.tracked_prefixes = ("bilateral_adapter.", "base_model.proposal_generator.", "base_model.roi_heads.")
        for name, p in model.named_parameters():
            if name.startswith(self.tracked_prefixes):
                self.shadow[name] = p.detach().float().cpu().clone()

    @torch.no_grad()
    def update(self, model: Bilateral08fDetector) -> None:
        self.updates += 1
        d = self.decay
        for name, p in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(d).add_(p.detach().float().cpu(), alpha=1.0 - d)

    def apply_to(self, model: Bilateral08fDetector) -> None:
        self.backup = {}
        for name, p in model.named_parameters():
            if name in self.shadow:
                self.backup[name] = p.detach().clone()
                p.data.copy_(self.shadow[name].to(device=p.device, dtype=p.dtype))

    def restore(self, model: Bilateral08fDetector) -> None:
        for name, p in model.named_parameters():
            if name in self.backup:
                p.data.copy_(self.backup[name])
        self.backup = {}

    def state_dict(self) -> Dict[str, Any]:
        return {"decay": self.decay, "updates": self.updates, "shadow": self.shadow}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.decay = float(state.get("decay", self.decay))
        self.updates = int(state.get("updates", 0))
        self.shadow = {k: v.float().cpu().clone() for k, v in state.get("shadow", {}).items()}


def extract_trainable_state_dict(model: Bilateral08fDetector) -> Dict[str, Any]:
    """Extrait uniquement les poids Brique 4B + RPN + Cascade (~200 Mo au lieu de 1.9 Go)."""
    return {
        "bilateral_adapter": {k: v.detach().cpu() for k, v in model.bilateral_adapter.state_dict().items()},
        "proposal_generator": {k: v.detach().cpu() for k, v in model.base_model.proposal_generator.state_dict().items()},
        "roi_heads": {k: v.detach().cpu() for k, v in model.base_model.roi_heads.state_dict().items()},
    }


def load_trainable_state_dict(model: Bilateral08fDetector, ckpt_state: Dict[str, Any]) -> None:
    model.bilateral_adapter.load_state_dict(ckpt_state["bilateral_adapter"], strict=True)
    model.base_model.proposal_generator.load_state_dict(ckpt_state["proposal_generator"], strict=True)
    model.base_model.roi_heads.load_state_dict(ckpt_state["roi_heads"], strict=True)


def save_4b_resume_checkpoint(
    out_dir: Path,
    ckpt_name: str,
    epoch: int,
    samples_seen_in_epoch: int,
    total_epochs: int,
    global_opt_step: int,
    total_opt_steps: int,
    model: Bilateral08fDetector,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[torch.amp.GradScaler],
    ema: TrainableSubsetEMA,
    best_val_froc: float,
    best_val_eval: Optional[Dict[str, Any]],
    best_val_epoch: Optional[float],
    best_gates: Optional[Dict[str, float]],
    history: List[Dict[str, Any]],
    status: str = "training",
    max_to_keep: int = 2,
    prune: bool = True,
) -> Path:
    """Sauvegarde atomique complète de l'état 4B (~200 Mo) + pointeur last_checkpoint + run_state.json."""
    out_dir = Path(out_dir)
    ckpt_path = out_dir / ckpt_name
    payload = {
        "schema": "bilateral_4b_ckpt_v2",
        "epoch": int(epoch),
        "samples_seen_in_epoch": int(samples_seen_in_epoch),
        "global_opt_step": int(global_opt_step),
        "model": extract_trainable_state_dict(model),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "ema": ema.state_dict(),
        "best_val_froc": float(best_val_froc),
        "best_val_eval": best_val_eval,
        "best_val_epoch": best_val_epoch,
        "best_gates": best_gates or {},
        "history": list(history),
        "rng_state": _capture_rng_state(),
    }
    _atomic_torch_save(payload, ckpt_path)
    _atomic_write_text(out_dir / "last_checkpoint", ckpt_name)
    _write_4b_run_state(
        out_dir=out_dir,
        status=status,
        epoch=epoch,
        samples_seen_in_epoch=samples_seen_in_epoch,
        total_epochs=total_epochs,
        global_opt_step=global_opt_step,
        total_opt_steps=total_opt_steps,
        last_ckpt=ckpt_name,
        best_val_froc=best_val_froc,
        best_val_epoch=best_val_epoch,
        best_gates=best_gates,
    )
    if prune:
        _prune_old_4b_checkpoints(out_dir, max_to_keep=max_to_keep, protected_names=(ckpt_name,))
    return ckpt_path


def restore_4b_crash_safe_state(
    out_dir: Path,
    model: Bilateral08fDetector,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[torch.amp.GradScaler],
    ema: TrainableSubsetEMA,
    total_epochs: int,
    n_train_samples: int,
    val_history_path: Path,
) -> Dict[str, Any]:
    """Restaure exactement l'état Brique 4B (intra-époque ou post-fin), avec fallback automatique anti-corruption."""
    out_dir = Path(out_dir)
    state_path = out_dir / "run_state.json"
    run_state: Dict[str, Any] = {}
    if state_path.is_file():
        try:
            run_state = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"⚠️ run_state.json illisible ({exc}) — reconstruction depuis les checkpoints.")

    disk_history: List[Dict[str, Any]] = []
    if Path(val_history_path).is_file():
        try:
            disk_history = json.loads(Path(val_history_path).read_text(encoding="utf-8"))
        except Exception:
            disk_history = []

    lc_name = ""
    lc_path = out_dir / "last_checkpoint"
    if lc_path.is_file():
        try:
            lc_name = os.path.basename(lc_path.read_text(encoding="utf-8").strip())
        except OSError:
            lc_name = ""

    final_ckpt = out_dir / "model_4b_final.pth"
    best_ckpt = out_dir / "model_4b_best.pth"
    already_completed = (
        (run_state.get("status") in ("train_completed", "eval_completed", "export_completed") and (final_ckpt.is_file() or best_ckpt.is_file()))
        or (lc_name == "model_4b_final.pth" and final_ckpt.is_file())
    )

    if already_completed:
        best_val_froc = float((run_state.get("best_state") or {}).get("froc_mean", -1.0))
        best_val_epoch = (run_state.get("best_state") or {}).get("epoch")
        best_gates = dict((run_state.get("best_state") or {}).get("gates") or {})
        best_val_eval: Optional[Dict[str, Any]] = None
        global_opt_step = int(run_state.get("global_opt_step", 0))
        history = list(disk_history)

        for meta_ck in (final_ckpt, best_ckpt):
            if not meta_ck.is_file():
                continue
            try:
                ck = torch.load(str(meta_ck), map_location="cpu", weights_only=False)
                if ck.get("best_val_eval") is not None and best_val_eval is None:
                    best_val_eval = ck["best_val_eval"]
                if ck.get("best_val_froc") is not None and float(ck["best_val_froc"]) > best_val_froc:
                    best_val_froc = float(ck["best_val_froc"])
                if ck.get("best_val_epoch") is not None and best_val_epoch is None:
                    best_val_epoch = ck["best_val_epoch"]
                if ck.get("gates") and not best_gates:
                    best_gates = dict(ck["gates"])
                if ck.get("history") and not history:
                    history = list(ck["history"])
                if ck.get("global_opt_step") is not None and global_opt_step == 0:
                    global_opt_step = int(ck["global_opt_step"])
            except Exception:
                pass

        return {
            "start_epoch": int(total_epochs),
            "start_samples_in_epoch": 0,
            "global_opt_step": global_opt_step,
            "best_val_froc": best_val_froc,
            "best_val_eval": best_val_eval,
            "best_val_epoch": best_val_epoch,
            "best_gates": best_gates,
            "history": history,
            "train_already_done": True,
            "status": str(run_state.get("status", "train_completed")),
            "resumed_from": lc_name or ("model_4b_final.pth" if final_ckpt.is_file() else "model_4b_best.pth"),
        }

    candidates = _collect_4b_resume_candidates(out_dir, run_state)
    for cand in candidates:
        try:
            ck = torch.load(str(cand), map_location="cpu", weights_only=False)
            if not isinstance(ck, dict) or not isinstance(ck.get("model"), dict):
                raise RuntimeError("Dictionnaire 'model' absent du checkpoint")
            for req_k in ("bilateral_adapter", "proposal_generator", "roi_heads"):
                if req_k not in ck["model"]:
                    raise RuntimeError(f"Sous-module '{req_k}' absent du checkpoint")

            load_trainable_state_dict(model, ck["model"])
            if ck.get("optimizer") is not None:
                optimizer.load_state_dict(ck["optimizer"])
            if scaler is not None and ck.get("scaler") is not None:
                scaler.load_state_dict(ck["scaler"])
            if ck.get("ema") is not None:
                ema.load_state_dict(ck["ema"])

            start_epoch = int(ck.get("epoch", 0))
            start_samples = int(ck.get("samples_seen_in_epoch", 0))
            if n_train_samples > 0 and start_samples >= n_train_samples:
                start_epoch += 1
                start_samples = 0

            global_opt_step = int(ck.get("global_opt_step", 0))
            best_val_froc = float(ck.get("best_val_froc", -1.0))
            best_val_eval = ck.get("best_val_eval")
            best_val_epoch = ck.get("best_val_epoch")
            best_gates = dict(ck.get("best_gates") or {})
            history = list(ck.get("history", []))
            if not history and disk_history:
                history = [r for r in disk_history if int(r.get("global_opt_step", 0)) <= global_opt_step]

            if ck.get("rng_state") is not None:
                _restore_rng_state(ck["rng_state"])

            train_done = start_epoch >= int(total_epochs)
            print(
                f"♻️ Reprise crash-safe exacte Brique 4B depuis {cand.name} : "
                f"ep={start_epoch}/{total_epochs} (sample {start_samples}/{n_train_samples}) | "
                f"step={global_opt_step} | EMA_updates={ema.updates} | "
                f"best Val FROC={best_val_froc*100:.2f}%"
            )
            return {
                "start_epoch": start_epoch,
                "start_samples_in_epoch": start_samples,
                "global_opt_step": global_opt_step,
                "best_val_froc": best_val_froc,
                "best_val_eval": best_val_eval,
                "best_val_epoch": best_val_epoch,
                "best_gates": best_gates,
                "history": history,
                "train_already_done": train_done,
                "status": "train_completed" if train_done else "training",
                "resumed_from": cand.name,
            }
        except Exception as exc:
            print(f"⚠️ Checkpoint 4B corrompu/incomplet ignoré ({cand.name} : {exc}) -> tentative sur le précédent…")

    return {
        "start_epoch": 0,
        "start_samples_in_epoch": 0,
        "global_opt_step": 0,
        "best_val_froc": -1.0,
        "best_val_eval": None,
        "best_val_epoch": None,
        "best_gates": {},
        "history": [],
        "train_already_done": False,
        "status": "fresh",
        "resumed_from": "",
    }


# ==============================================================================
# 3. ÉVALUATION & EXPORT CHAÎNÉ 4B -> 4A
# ==============================================================================
@torch.inference_mode()
def evaluate_bilateral_split(
    model: Bilateral08fDetector,
    records: Sequence[Dict[str, Any]],
    loader: DataLoader,
    amp_enabled: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
    locked_val_thresholds: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[int, Dict[str, Any]]]:
    model.eval()
    device = model.device
    preds_by_id: Dict[int, Dict[str, Any]] = {}

    for target_batch, contra_batch in tqdm(loader, desc="Eval 4B", leave=False):
        t_gpu = [{**x, "image": x["image"].to(device)} for x in target_batch]
        c_gpu = [{**x, "image": x["image"].to(device)} if x is not None else None for x in contra_batch]
        with torch.amp.autocast("cuda", enabled=amp_enabled and device.type == "cuda", dtype=amp_dtype):
            outs = model(t_gpu, c_gpu)
        for inp, out in zip(target_batch, outs):
            inst = out["instances"].to("cpu")
            if len(inst) > 0:
                boxes = inst.pred_boxes.tensor.float().numpy().astype(np.float32)
                scores = inst.scores.float().numpy().astype(np.float32)
            else:
                boxes = np.zeros((0, 4), dtype=np.float32)
                scores = np.zeros((0,), dtype=np.float32)
            preds_by_id[int(inp["image_id"])] = {"boxes": boxes, "scores": scores}

    empty_pred = {"boxes": np.zeros((0, 4), dtype=np.float32), "scores": np.zeros((0,), dtype=np.float32)}
    preds_all = [preds_by_id.get(int(r["image_id"]), empty_pred) for r in records]
    eval_res = evaluate_predictions_full(records, preds_all, locked_val_thresholds=locked_val_thresholds)
    return eval_res, preds_by_id


@torch.inference_mode()
def export_4a_features_from_4b(
    model: Bilateral08fDetector,
    exams_json_path: Path,
    search_dirs: Sequence[Path],
    output_pt_path: Path,
    split_name: str,
    min_size_test: int = 1024,
    max_size_test: int = 1536,
    top_k: int = 20,
    amp_enabled: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
    max_exams: Optional[int] = None,
) -> Dict[str, Any]:
    """Exporte le cache `.pt` Brique 4A directement depuis le détecteur `Bilateral08fDetector` (4B -> 4A)."""
    from detectron2.modeling.postprocessing import detector_postprocess

    model.eval()
    device = model.device
    data = json.loads(exams_json_path.read_text(encoding="utf-8"))
    exams = data.get("exams", [])
    if max_exams is not None:
        exams = exams[: int(max_exams)]

    box_in_feats = tuple(getattr(model.base_model.roi_heads, "box_in_features", ("p2", "p3", "p4", "p5")))
    cached_exams: List[Dict[str, Any]] = []
    n_sup_views = 0

    for ex in tqdm(exams, desc=f"Export 4A depuis 4B [{split_name}]"):
        views_meta = ex.get("views", {})
        raw_by_slot: Dict[str, Tuple[np.ndarray, Dict[str, Any], Dict[str, Any]]] = {}
        for slot in SLOTS_4V:
            vm = views_meta.get(slot)
            if vm is None:
                continue
            fp = resolve_image_path(vm["file_name"], search_dirs)
            if fp is None:
                continue
            raw_img = cv2.imread(str(fp), cv2.IMREAD_UNCHANGED)
            if raw_img is None:
                continue
            raw_by_slot[slot] = (raw_img, compute_breast_anatomy(raw_img), vm)

        per_slot_rt: Dict[str, Dict[str, Any]] = {}
        for slot, (raw_t, anat_t, vm) in raw_by_slot.items():
            orig_h_t, orig_w_t = int(anat_t["height"]), int(anat_t["width"])
            tensor_t, _, (nh_t, nw_t) = build_dual_16bit_tensor_from_raw(
                raw_t, min_size_test=min_size_test, max_size_test=max_size_test
            )
            sx_t, sy_t = float(nw_t) / max(float(orig_w_t), 1.0), float(nh_t) / max(float(orig_h_t), 1.0)
            t_inp = {
                "image": tensor_t.to(device),
                "height": orig_h_t,
                "width": orig_w_t,
                "tissue_bbox_resized": _scale_box(anat_t["tissue_bbox"], sx_t, sy_t),
            }

            c_slot = CONTRA_SLOT[slot]
            c_inp = None
            if c_slot in raw_by_slot:
                raw_c, anat_c, _ = raw_by_slot[c_slot]
                orig_h_c, orig_w_c = int(anat_c["height"]), int(anat_c["width"])
                tb_c = anat_c["tissue_bbox"]
                if anat_c["chest_side"] != anat_t["chest_side"]:
                    raw_c_use = np.fliplr(raw_c).copy()
                    tb_c = _flip_box_x(tb_c, float(orig_w_c))
                else:
                    raw_c_use = raw_c
                tensor_c, _, (nh_c, nw_c) = build_dual_16bit_tensor_from_raw(
                    raw_c_use, min_size_test=min_size_test, max_size_test=max_size_test
                )
                sx_c, sy_c = float(nw_c) / max(float(orig_w_c), 1.0), float(nh_c) / max(float(orig_h_c), 1.0)
                c_inp = {
                    "image": tensor_c.to(device),
                    "height": orig_h_c,
                    "width": orig_w_c,
                    "tissue_bbox_resized": _scale_box(tb_c, sx_c, sy_c),
                }

            with torch.amp.autocast("cuda", enabled=amp_enabled and device.type == "cuda", dtype=amp_dtype):
                res_rs, imgs_t, feats_adapted = model([t_inp], [c_inp], return_features=True)
                inst_rs = res_rs[0][:top_k]
                if len(inst_rs) > 0:
                    emb = pool_roi_embeddings_from_fpn(
                        model.base_model.roi_heads,
                        feats_adapted,
                        inst_rs.pred_boxes.tensor.float(),
                        box_in_features=box_in_feats,
                        flip_fpn_horz=False,
                    )
                    inst_orig = detector_postprocess(inst_rs, orig_h_t, orig_w_t)
                    boxes_orig = inst_orig.pred_boxes.tensor.detach().cpu().numpy().astype(np.float32)
                    scores = inst_orig.scores.detach().cpu().numpy().astype(np.float32)
                    emb_np = emb.detach().cpu().numpy().astype(np.float16)
                else:
                    boxes_orig = np.zeros((0, 4), dtype=np.float32)
                    scores = np.zeros((0,), dtype=np.float32)
                    emb_np = np.zeros((0, 1024), dtype=np.float16)

            logits = safe_logit(scores)
            geo = compute_candidate_geo_features(
                boxes_orig, logits, anat_t, vm.get("canonical_view", "CC" if "CC" in slot else "MLO")
            )
            per_slot_rt[slot] = {
                "meta": vm,
                "anat": anat_t,
                "boxes": boxes_orig,
                "scores": scores,
                "logits": logits,
                "geo": geo,
                "emb": emb_np,
                "fpn_features": {k: feats_adapted[k].detach() for k in box_in_feats},
                "orig_hw": (orig_h_t, orig_w_t),
                "resized_hw": (nh_t, nw_t),
                "padded_hw": (int(imgs_t.tensor.shape[-2]), int(imgs_t.tensor.shape[-1])),
            }

        saved_views: Dict[str, Optional[Dict[str, Any]]] = {}
        for slot in SLOTS_4V:
            rt = per_slot_rt.get(slot)
            if rt is None:
                saved_views[slot] = None
                continue
            vm = rt["meta"]
            anat = rt["anat"]
            k = len(rt["boxes"])
            supervise = bool(vm.get("supervise", False))

            entry: Dict[str, Any] = {
                "image_id": int(vm.get("image_id", -1)),
                "file_name": str(vm.get("file_name", "")),
                "supervise": supervise,
                "canonical_view": str(vm.get("canonical_view", "CC" if "CC" in slot else "MLO")),
                "side": str(vm.get("side", slot[0])),
                "tissueden": int(vm["tissueden_clean"]) if vm.get("tissueden_clean") is not None else 2,
                "manufacturer": str(vm.get("manufacturer") or "Unknown"),
                "chest_side": anat["chest_side"],
                "boxes": torch.from_numpy(rt["boxes"]),
                "scores": torch.from_numpy(rt["scores"]),
                "logits": torch.from_numpy(rt["logits"]),
                "geo": torch.from_numpy(rt["geo"]),
                "emb": torch.from_numpy(rt["emb"]),
            }

            if supervise:
                n_sup_views += 1
                c_slot = CONTRA_SLOT[slot]
                c_rt = per_slot_rt.get(c_slot)
                has_contra = c_rt is not None and k > 0
                if has_contra:
                    c_anat = c_rt["anat"]
                    boxes_c_native, _ = project_boxes_to_contralateral_grid(
                        rt["boxes"], anat, c_anat, shifts=GRID_3X3_SHIFTS
                    )
                    contra_max_logit = compute_contra_zone_max_logit(
                        boxes_c_native[:, 0, :], c_rt["boxes"], c_rt["logits"], c_anat
                    )
                    oh_c, ow_c = c_rt["orig_hw"]
                    nh_c, nw_c = c_rt["resized_hw"]
                    _, pad_w_c = c_rt["padded_hw"]
                    sx_c, sy_c = float(nw_c) / max(float(ow_c), 1.0), float(nh_c) / max(float(oh_c), 1.0)
                    need_flip = c_anat["chest_side"] != anat["chest_side"]
                    b_rs = boxes_c_native.reshape(-1, 4).copy()
                    b_rs[:, [0, 2]] *= sx_c
                    b_rs[:, [1, 3]] *= sy_c
                    if need_flip:
                        x1_f = np.clip(float(pad_w_c) - b_rs[:, 2], 0.0, float(pad_w_c - 2))
                        x2_f = np.clip(float(pad_w_c) - b_rs[:, 0], 1.0, float(pad_w_c))
                        b_rs[:, 0] = x1_f
                        b_rs[:, 2] = np.maximum(x2_f, x1_f + 2.0)
                    b_rs_t = torch.from_numpy(b_rs).to(device=device, dtype=torch.float32)
                    with torch.amp.autocast("cuda", enabled=amp_enabled and device.type == "cuda", dtype=amp_dtype):
                        c_emb_flat = pool_roi_embeddings_from_fpn(
                            model.base_model.roi_heads,
                            c_rt["fpn_features"],
                            b_rs_t,
                            box_in_features=box_in_feats,
                            flip_fpn_horz=need_flip,
                        )
                    contra_embs_grid = (
                        c_emb_flat.detach().cpu().numpy().astype(np.float16).reshape(k, len(GRID_3X3_SHIFTS), -1)
                    )
                else:
                    emb_dim = rt["emb"].shape[-1] if rt["emb"].ndim == 2 else 1024
                    contra_embs_grid = np.zeros((k, len(GRID_3X3_SHIFTS), emb_dim), dtype=np.float16)
                    contra_max_logit = np.full((k,), -4.5, dtype=np.float32)

                gt_boxes, gt_cancers, gt_subtypes, gt_massshapes = [], [], [], []
                for a in vm.get("annotations", []):
                    if a.get("iscrowd", 0) != 0:
                        continue
                    x, y, bw_a, bh_a = a["bbox"]
                    gt_boxes.append([float(x), float(y), float(x + bw_a), float(y + bh_a)])
                    gt_cancers.append(bool(a.get("is_cancer", False)))
                    gt_subtypes.append(str(a.get("subtype_orig") or a.get("lesion_subtype") or "Mass"))
                    gt_massshapes.append(str(a.get("massshape") or ""))

                entry.update(
                    {
                        "has_contra": bool(has_contra),
                        "contra_embs_grid": torch.from_numpy(contra_embs_grid),
                        "contra_max_logit": torch.from_numpy(contra_max_logit),
                        "gt_boxes": torch.tensor(gt_boxes, dtype=torch.float32).reshape(-1, 4),
                        "gt_cancers": gt_cancers,
                        "gt_subtypes": gt_subtypes,
                        "gt_massshapes": gt_massshapes,
                    }
                )
            saved_views[slot] = entry

        per_slot_rt.clear()
        cached_exams.append(
            {
                "exam_id": ex.get("exam_id", ""),
                "empi_anon": ex.get("empi_anon", ""),
                "acc_anon": ex.get("acc_anon", ""),
                "views": saved_views,
            }
        )

    payload = {
        "schema": "embed_4view_features_4a_from_4b_v1",
        "split": split_name,
        "top_k": int(top_k),
        "n_exams": len(cached_exams),
        "n_supervised_views": int(n_sup_views),
        "exams": cached_exams,
    }
    _atomic_torch_save(payload, Path(output_pt_path))
    return {k: v for k, v in payload.items() if k != "exams"}


# ==============================================================================
# 4. CLI & PIPELINE PRINCIPAL IDEMPOTENT (TRAIN -> EVAL -> EXPORT 4A)
# ==============================================================================
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Entraîne & évalue la Brique 4B (BilateralFPNAdapter) sur 08f (crash-safe).")
    p.add_argument("--run-dir", type=Path, required=True, help="Dossier du run 08f source (v2 ou v1).")
    p.add_argument("--work-mod-dir", type=Path, default=Path("/content/vitdet16_embed"))
    p.add_argument("--manifest-4v", type=Path, required=True, help="Chemin vers manifest_4view.json.")
    p.add_argument("--out-dir", type=Path, required=True, help="Dossier de sortie pour checkpoints & rapports 4B.")
    p.add_argument("--extra-img-dirs", nargs="*", default=[], help="Dossiers SSD prioritaires (/content/...).")
    p.add_argument("--ckpt-name", type=str, default="model_best.pth", help="Checkpoint 08f source.")
    p.add_argument("--warmup-epochs", type=int, default=1, help="Phase 1 : adaptateur bilatéral seul.")
    p.add_argument("--joint-epochs", type=int, default=5, help="Phase 2 : adaptateur + RPN + Cascade.")
    p.add_argument("--micro-batch-size", type=int, default=2)
    p.add_argument("--grad-accum-steps", type=int, default=8)
    p.add_argument("--lr-adapter", type=float, default=1.5e-4)
    p.add_argument("--lr-heads", type=float, default=4.0e-5)
    p.add_argument("--weight-decay", type=float, default=0.02)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--alpha-init", type=float, default=0.15)
    p.add_argument("--eval-every-epochs", type=float, default=0.5)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--nms-thresh", type=float, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-epoch0-check", action="store_true")
    p.add_argument("--max-train-samples", type=int, default=None, help="Limite optionnelle pour smoke-test.")
    p.add_argument("--max-eval-samples", type=int, default=None, help="Limite optionnelle pour smoke-test.")
    p.add_argument("--export-4a-dir", type=Path, default=None, help="Si fourni, exporte les features 4A depuis le best 4B.")
    # Options crash-safe & idempotence
    p.add_argument("--mode", choices=("auto", "train_only", "eval_only"), default="auto", help="Mode d'exécution.")
    p.add_argument("--eval-ckpt", type=str, default="model_4b_best.pth", help="Checkpoint 4B évalué en Phase B.")
    p.add_argument("--force-re-eval", action="store_true", help="Force l'évaluation Test Vierge et l'export 4A.")
    p.add_argument("--checkpoint-period", type=int, default=50, help="Sauvegarde atomique toutes les N steps optimiseur (~5-7 min).")
    p.add_argument("--ckpt-max-to-keep", type=int, default=2, help="Nombre de checkpoints roulants conservés (fallback anti-corruption).")
    p.add_argument("--cleanup-inter-ckpts", action="store_true", help="Supprime ckpt_4b_step_*.pth une fois model_4b_final.pth validé.")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    seed_everything(args.seed)

    out_dir = Path(args.out_dir)
    rep_dir = out_dir / "rapports"
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    summary_path = rep_dir / "nb08f_4b_test_summary.json"
    preds_path = rep_dir / "nb08f_4b_test_predictions.json"
    val_hist_path = rep_dir / "val_history_4b.json"
    best_ckpt_path = out_dir / "model_4b_best.pth"

    manifest = json.loads(args.manifest_4v.read_text(encoding="utf-8"))
    search_dirs = [Path(d) for d in args.extra_img_dirs] + [
        Path(d) for d in manifest.get("image_search_dirs", [])
    ]

    # 1. Chargement du détecteur 08f gelé + attachement BilateralFPNAdapter
    base_model, params = load_08f_detector(
        run_dir=args.run_dir,
        work_mod_dir=args.work_mod_dir,
        ckpt_name=args.ckpt_name,
        nms_thresh_override=args.nms_thresh,
    )
    device = base_model.device
    amp_enabled = bool(params.get("amp_enabled", True))
    amp_dtype = (
        torch.bfloat16
        if (params.get("amp_dtype") == "bf16" and torch.cuda.is_bf16_supported())
        else torch.float16
    )

    model = Bilateral08fDetector(base_model=base_model, fpn_channels=256, match_dim=64, alpha_init=args.alpha_init).to(device)
    n_adapt = sum(p.numel() for p in model.bilateral_adapter.parameters())
    n_heads = sum(p.numel() for p in model.base_model.proposal_generator.parameters()) + sum(
        p.numel() for p in model.base_model.roi_heads.parameters()
    )
    print(f"🧩 Brique 4B initialisée | BilateralFPNAdapter={n_adapt/1e6:.2f} M params | RPN+Cascade={n_heads/1e6:.2f} M params | Backbone DINOv2 GELÉ")

    # 2. Chargement des splits supervisés (1:1 exact avec 08a)
    train_recs = collect_supervised_bilateral_records(Path(manifest["splits"]["train"]["json_path"]))
    val_recs = collect_supervised_bilateral_records(Path(manifest["splits"]["val"]["json_path"]))
    test_recs = collect_supervised_bilateral_records(Path(manifest["splits"]["test"]["json_path"]))
    if args.max_train_samples:
        train_recs = train_recs[: args.max_train_samples]
    if args.max_eval_samples:
        val_recs = val_recs[: args.max_eval_samples]
        test_recs = test_recs[: args.max_eval_samples]

    print(
        f"📦 Vues supervisées : Train={len(train_recs)} ({sum(r['contra_file_name'] is not None for r in train_recs)} avec contra) | "
        f"Val={len(val_recs)} ({sum(r['contra_file_name'] is not None for r in val_recs)} avec contra) | "
        f"Test={len(test_recs)} ({sum(r['contra_file_name'] is not None for r in test_recs)} avec contra)"
    )

    min_sizes_tr = params.get("min_size_train", [768, 832, 896, 960, 1024])
    max_sz_tr = int(params.get("max_size_train", 1536))
    min_sz_te = int(params.get("min_size_test", 1024))
    max_sz_te = int(params.get("max_size_test", 1536))

    train_ds = BilateralMammogramDataset(
        train_recs, search_dirs, is_train=True, min_sizes=min_sizes_tr, max_size=max_sz_tr, flip_prob=0.5
    )
    val_ds = BilateralMammogramDataset(
        val_recs, search_dirs, is_train=False, min_sizes=(min_sz_te,), max_size=max_sz_te, flip_prob=0.0
    )
    test_ds = BilateralMammogramDataset(
        test_recs, search_dirs, is_train=False, min_sizes=(min_sz_te,), max_size=max_sz_te, flip_prob=0.0
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=bilateral_collate_fn,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=bilateral_collate_fn,
    )

    # 3. Optimiseur différentiel (adapter > heads), GradScaler, EMA & reprise crash-safe
    param_groups = [
        {"params": list(model.bilateral_adapter.parameters()), "lr": args.lr_adapter, "base_lr": args.lr_adapter, "name": "adapter"},
        {
            "params": list(model.base_model.proposal_generator.parameters()) + list(model.base_model.roi_heads.parameters()),
            "lr": args.lr_heads,
            "base_lr": args.lr_heads,
            "name": "heads",
        },
    ]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_enabled and device.type == "cuda" and amp_dtype == torch.float16))
    ema = TrainableSubsetEMA(model, decay=args.ema_decay)

    total_epochs = int(args.warmup_epochs) + int(args.joint_epochs)
    micro_batches_per_epoch = max(1, math.ceil(len(train_ds) / max(args.micro_batch_size, 1)))
    steps_per_epoch = max(1, math.ceil(micro_batches_per_epoch / max(args.grad_accum_steps, 1)))
    total_opt_steps = max(1, total_epochs * steps_per_epoch)
    warmup_opt_steps = max(1, int(args.warmup_epochs) * steps_per_epoch)
    eval_every_steps = max(1, int(round(args.eval_every_epochs * steps_per_epoch)))
    ckpt_period = max(1, int(args.checkpoint_period))

    restored = restore_4b_crash_safe_state(
        out_dir=out_dir,
        model=model,
        optimizer=optimizer,
        scaler=scaler,
        ema=ema,
        total_epochs=total_epochs,
        n_train_samples=len(train_ds),
        val_history_path=val_hist_path,
    )
    start_epoch = int(restored["start_epoch"])
    start_samples_in_epoch = int(restored["start_samples_in_epoch"])
    global_opt_step = int(restored["global_opt_step"])
    best_val_froc = float(restored["best_val_froc"])
    best_val_eval: Optional[Dict[str, Any]] = restored["best_val_eval"]
    best_val_epoch: Optional[float] = restored["best_val_epoch"]
    best_gates: Dict[str, float] = dict(restored["best_gates"])
    history: List[Dict[str, Any]] = list(restored["history"])
    train_already_done = bool(restored["train_already_done"])

    def _set_lr(step_idx: int, in_phase1: bool) -> None:
        if in_phase1:
            frac = min(1.0, float(step_idx + 1) / max(float(warmup_opt_steps) * 0.25, 1.0))
            for pg in optimizer.param_groups:
                pg["lr"] = pg["base_lr"] * (0.05 + 0.95 * frac) if pg["name"] == "adapter" else 0.0
        else:
            p2_step = max(0, step_idx - warmup_opt_steps)
            p2_total = max(1, total_opt_steps - warmup_opt_steps)
            cos_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p2_step / p2_total)))
            for pg in optimizer.param_groups:
                pg["lr"] = pg["base_lr"] * cos_mult

    # ==========================================================================
    # PHASE A — ENTRAÎNEMENT 2 PHASES CRASH-SAFE (REPRISE INTRA-ÉPOQUE EXACTE)
    # ==========================================================================
    if args.mode in ("auto", "train_only"):
        if train_already_done:
            print(f"✅ Entraînement Brique 4B déjà terminé ({total_epochs}/{total_epochs} ép.) — phase train sautée.")
        else:
            _stop_requested = {"flag": False}

            def _handle_sigterm(signum, frame):
                _stop_requested["flag"] = True
                print(f"\n⚠️ Signal {signum} reçu — sauvegarde atomique d'urgence prévue à la fin du step en cours…")

            try:
                signal.signal(signal.SIGTERM, _handle_sigterm)
            except Exception:
                pass

            # Vérification parité Époque 0 uniquement sur un vrai démarrage vierge
            if start_epoch == 0 and start_samples_in_epoch == 0 and global_opt_step == 0 and not args.skip_epoch0_check:
                ep0_eval, _ = evaluate_bilateral_split(model, val_recs, val_loader, amp_enabled=amp_enabled, amp_dtype=amp_dtype)
                best_val_froc = float(ep0_eval["clinical"]["froc_mean"])
                best_val_eval = ep0_eval
                best_val_epoch = 0.0
                best_gates = model.bilateral_adapter.gate_summary()
                _atomic_torch_save(
                    {
                        "model": extract_trainable_state_dict(model),
                        "epoch": 0.0,
                        "val_clinical": ep0_eval["clinical"],
                        "best_val_eval": ep0_eval,
                        "gates": best_gates,
                    },
                    best_ckpt_path,
                )
                print(
                    f"📌 [Époque 0 — Parité 08f Val] FROC={best_val_froc*100:.2f}% "
                    f"(0.5/1/2FP={ep0_eval['clinical']['sens_0.5fp']*100:.1f}/"
                    f"{ep0_eval['clinical']['sens_1.0fp']*100:.1f}/"
                    f"{ep0_eval['clinical']['sens_2.0fp']*100:.1f}%) | "
                    f"Can@1FP={ep0_eval['clinical']['cancer_sens_1.0fp']*100:.2f}% | "
                    f"AP50={ep0_eval['clinical']['ap50']*100:.2f}%"
                )

            from detectron2.utils.events import EventStorage

            print(
                f"🚀 Entraînement Brique 4B : ep {start_epoch}/{total_epochs} "
                f"(sample {start_samples_in_epoch}/{len(train_ds)}, step {global_opt_step}/{total_opt_steps}) | "
                f"ckpt atomique chaque {ckpt_period} steps (keep={args.ckpt_max_to_keep})"
            )

            with EventStorage(global_opt_step) as storage:
                for ep in range(start_epoch, total_epochs):
                    in_phase1 = ep < int(args.warmup_epochs)
                    model.set_heads_trainable(not in_phase1)
                    model.train()
                    optimizer.zero_grad(set_to_none=True)

                    ep_start_sample = start_samples_in_epoch if ep == start_epoch else 0
                    sampler = EpochResumableSampler(
                        n_samples=len(train_ds),
                        seed=args.seed,
                        epoch=ep,
                        start_index=ep_start_sample,
                    )
                    train_loader = DataLoader(
                        train_ds,
                        batch_size=args.micro_batch_size,
                        sampler=sampler,
                        num_workers=args.num_workers,
                        collate_fn=bilateral_collate_fn,
                        worker_init_fn=_worker_init_fn if args.num_workers > 0 else None,
                        drop_last=False,
                    )

                    t0_ep = time.time()
                    running_losses: List[float] = []
                    micro_count = 0
                    samples_seen_in_epoch = ep_start_sample
                    last_saved_step = global_opt_step

                    pbar = tqdm(
                        train_loader,
                        desc=f"4B {'P1-Warmup' if in_phase1 else 'P2-Joint'} ep {ep+1}/{total_epochs}",
                    )
                    for bi, (target_batch, contra_batch) in enumerate(pbar):
                        t_gpu = [{**x, "image": x["image"].to(device)} for x in target_batch]
                        c_gpu = [{**x, "image": x["image"].to(device)} if x is not None else None for x in contra_batch]
                        samples_seen_in_epoch += len(target_batch)

                        with torch.amp.autocast("cuda", enabled=amp_enabled and device.type == "cuda", dtype=amp_dtype):
                            loss_dict = model(t_gpu, c_gpu)
                            loss_total = sum(loss_dict.values())

                        if not torch.isfinite(loss_total):
                            optimizer.zero_grad(set_to_none=True)
                            micro_count = 0
                            continue

                        scaler.scale(loss_total / float(args.grad_accum_steps)).backward()
                        running_losses.append(float(loss_total.item()))
                        micro_count += 1

                        is_last = (bi + 1) == len(train_loader)
                        if micro_count >= args.grad_accum_steps or is_last:
                            _set_lr(global_opt_step, in_phase1=in_phase1)
                            scaler.unscale_(optimizer)
                            trainable_params = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
                            if trainable_params:
                                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                            scaler.step(optimizer)
                            scaler.update()
                            optimizer.zero_grad(set_to_none=True)
                            ema.update(model)
                            global_opt_step += 1
                            storage.step()
                            micro_count = 0

                            if global_opt_step % 10 == 0:
                                mem_mb = torch.cuda.max_memory_allocated() / (1024**2) if torch.cuda.is_available() else 0.0
                                pbar.set_postfix(
                                    loss=f"{np.mean(running_losses[-20:]):.3f}",
                                    lr=f"{optimizer.param_groups[0]['lr']:.1e}",
                                    mem=f"{mem_mb:.0f}M",
                                )

                            did_eval = False
                            if (global_opt_step % eval_every_steps == 0) or is_last:
                                did_eval = True
                                ep_float = round(ep + samples_seen_in_epoch / max(len(train_ds), 1), 2)
                                ema.apply_to(model)
                                val_eval, _ = evaluate_bilateral_split(
                                    model, val_recs, val_loader, amp_enabled=amp_enabled, amp_dtype=amp_dtype
                                )
                                gates = model.bilateral_adapter.gate_summary()
                                v_froc = float(val_eval["clinical"]["froc_mean"])
                                improved = v_froc > best_val_froc
                                if improved:
                                    best_val_froc = v_froc
                                    best_val_eval = val_eval
                                    best_val_epoch = ep_float
                                    best_gates = dict(gates)
                                    _atomic_torch_save(
                                        {
                                            "model": extract_trainable_state_dict(model),
                                            "epoch": ep_float,
                                            "global_opt_step": global_opt_step,
                                            "val_clinical": val_eval["clinical"],
                                            "best_val_eval": val_eval,
                                            "gates": gates,
                                        },
                                        best_ckpt_path,
                                    )
                                ema.restore(model)
                                model.train()

                                row = {
                                    "epoch": ep_float,
                                    "global_opt_step": int(global_opt_step),
                                    "phase": "P1" if in_phase1 else "P2",
                                    "train_loss": round(float(np.mean(running_losses[-50:])), 4),
                                    **val_eval["clinical"],
                                    **gates,
                                }
                                history.append(row)
                                _atomic_write_json(val_hist_path, history)
                                tag = "💾 BEST" if improved else "       "
                                print(
                                    f"{tag} [4B/{row['phase']} EMA Val @ ep {ep_float:.2f}] FROC={v_froc*100:.2f}% "
                                    f"({val_eval['clinical']['sens_0.5fp']*100:.1f}/"
                                    f"{val_eval['clinical']['sens_1.0fp']*100:.1f}/"
                                    f"{val_eval['clinical']['sens_2.0fp']*100:.1f}%) | "
                                    f"Can@1FP={val_eval['clinical']['cancer_sens_1.0fp']*100:.2f}% | "
                                    f"AP50={val_eval['clinical']['ap50']*100:.2f}% | "
                                    f"gates(p3/p4/p5)={gates['alpha_p3']:.3f}/{gates['alpha_p4']:.3f}/{gates['alpha_p5']:.3f}"
                                )

                            # Sauvegarde atomique roulante : toutes les checkpoint_period steps, après chaque éval, fin d'époque ou SIGTERM
                            should_save = (
                                (global_opt_step % ckpt_period == 0)
                                or did_eval
                                or is_last
                                or _stop_requested["flag"]
                            )
                            if should_save and global_opt_step != last_saved_step:
                                next_ep = (ep + 1) if is_last else ep
                                next_samp = 0 if is_last else samples_seen_in_epoch
                                cname = f"ckpt_4b_step_{global_opt_step:06d}.pth"
                                save_4b_resume_checkpoint(
                                    out_dir=out_dir,
                                    ckpt_name=cname,
                                    epoch=next_ep,
                                    samples_seen_in_epoch=next_samp,
                                    total_epochs=total_epochs,
                                    global_opt_step=global_opt_step,
                                    total_opt_steps=total_opt_steps,
                                    model=model,
                                    optimizer=optimizer,
                                    scaler=scaler,
                                    ema=ema,
                                    best_val_froc=best_val_froc,
                                    best_val_eval=best_val_eval,
                                    best_val_epoch=best_val_epoch,
                                    best_gates=best_gates,
                                    history=history,
                                    status="training",
                                    max_to_keep=args.ckpt_max_to_keep,
                                    prune=True,
                                )
                                last_saved_step = global_opt_step
                                print(
                                    f"🧷 Checkpoint atomique 4B sauvegardé : {cname} "
                                    f"(reprise exacte ep={next_ep}/{total_epochs}, sample={next_samp}/{len(train_ds)}, step={global_opt_step})"
                                )
                                if _stop_requested["flag"]:
                                    print(f"🛑 Arrêt propre après sauvegarde d'urgence @ step {global_opt_step}.")
                                    return

                    print(f"⏱️ Fin époque {ep+1}/{total_epochs} en {(time.time() - t0_ep)/60:.1f} min")

            # Sauvegarde finale atomique + verrouillage status="train_completed"
            save_4b_resume_checkpoint(
                out_dir=out_dir,
                ckpt_name="model_4b_final.pth",
                epoch=total_epochs,
                samples_seen_in_epoch=0,
                total_epochs=total_epochs,
                global_opt_step=global_opt_step,
                total_opt_steps=total_opt_steps,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                ema=ema,
                best_val_froc=best_val_froc,
                best_val_eval=best_val_eval,
                best_val_epoch=best_val_epoch,
                best_gates=best_gates,
                history=history,
                status="train_completed",
                max_to_keep=args.ckpt_max_to_keep,
                prune=False,
            )
            if args.cleanup_inter_ckpts:
                for fp_str in glob.glob(str(out_dir / "ckpt_4b_step_*.pth")):
                    try:
                        Path(fp_str).unlink()
                    except OSError:
                        pass
            print(f"✅ Entraînement Brique 4B terminé ({total_epochs}/{total_epochs} ép.) — model_4b_final.pth & run_state.json sauvegardés.")

    if args.mode == "train_only":
        return

    # ==========================================================================
    # PHASE B — ÉVALUATION BLIND TEST VIERGE (IDEMPOTENTE)
    # ==========================================================================
    eval_ckpt_path = out_dir / args.eval_ckpt
    if not eval_ckpt_path.is_file():
        eval_ckpt_path = best_ckpt_path
    if not eval_ckpt_path.is_file():
        eval_ckpt_path = out_dir / "model_4b_final.pth"
    assert eval_ckpt_path.is_file(), f"❌ Aucun checkpoint 4B trouvé pour évaluation dans {out_dir}"

    best_ck = torch.load(str(eval_ckpt_path), map_location="cpu", weights_only=False)
    load_trainable_state_dict(model, best_ck["model"])
    if best_val_eval is None and best_ck.get("best_val_eval") is not None:
        best_val_eval = best_ck["best_val_eval"]

    need_test_eval = args.force_re_eval or (args.mode == "eval_only") or (not (summary_path.is_file() and preds_path.is_file()))
    if need_test_eval:
        print(
            f"\n🏁 Évaluation blind Test Vierge avec {eval_ckpt_path.name} "
            f"(Val ep={best_ck.get('epoch')}, gates={best_ck.get('gates', best_gates)})"
        )
        if best_val_eval is None or "operating_thresholds" not in best_val_eval:
            print("📐 Recalcul des seuils verrouillés CLAIM (tau_Val) sur Val…")
            best_val_eval, _ = evaluate_bilateral_split(model, val_recs, val_loader, amp_enabled=amp_enabled, amp_dtype=amp_dtype)
            best_val_froc = float(best_val_eval["clinical"]["froc_mean"])

        locked_val_thr = best_val_eval["operating_thresholds"]
        test_eval, test_preds_by_id = evaluate_bilateral_split(
            model,
            test_recs,
            test_loader,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            locked_val_thresholds=locked_val_thr,
        )
        print(
            f"🏆 [Brique 4B Test Vierge] FROC={test_eval['clinical']['froc_mean']*100:.2f}% "
            f"(0.5/1/2FP={test_eval['clinical']['sens_0.5fp']*100:.1f}/"
            f"{test_eval['clinical']['sens_1.0fp']*100:.1f}/"
            f"{test_eval['clinical']['sens_2.0fp']*100:.1f}%) | "
            f"CanFROC={test_eval['clinical']['cancer_froc_mean']*100:.2f}% | "
            f"Can@1FP={test_eval['clinical']['cancer_sens_1.0fp']*100:.2f}% | "
            f"AP50={test_eval['clinical']['ap50']*100:.2f}% | AP25={test_eval['clinical']['ap25']*100:.2f}%"
        )

        gates_final = best_ck.get("gates") or model.bilateral_adapter.gate_summary()
        summary = {
            "source_08f_run_dir": str(args.run_dir),
            "eval_ckpt": eval_ckpt_path.name,
            "best_val_epoch": best_ck.get("epoch", best_val_epoch),
            "gates_learned": gates_final,
            "val_best_clinical": best_val_eval["clinical"] if best_val_eval else None,
            "test_clinical": test_eval["clinical"],
            "locked_test_eval": test_eval["locked_test_eval"],
        }
        _atomic_write_json(summary_path, summary)
        for audit_name, rows in test_eval["audits"].items():
            if rows:
                _atomic_write_csv(pd.DataFrame(rows), rep_dir / f"nb08f_4b_test_{audit_name}_audit.csv")
        if test_eval["locked_test_eval"]:
            _atomic_write_csv(pd.DataFrame(test_eval["locked_test_eval"]), rep_dir / "nb08f_4b_test_locked_val_eval.csv")
        _atomic_write_json(
            preds_path,
            {
                str(im_id): {
                    "boxes": np.round(p["boxes"], 2).tolist(),
                    "scores": np.round(p["scores"], 5).tolist(),
                }
                for im_id, p in test_preds_by_id.items()
            },
        )
        _write_4b_run_state(
            out_dir=out_dir,
            status="eval_completed",
            epoch=total_epochs,
            samples_seen_in_epoch=0,
            total_epochs=total_epochs,
            global_opt_step=global_opt_step,
            total_opt_steps=total_opt_steps,
            last_ckpt=eval_ckpt_path.name,
            best_val_froc=best_val_froc,
            best_val_epoch=best_ck.get("epoch", best_val_epoch),
            best_gates=gates_final,
        )
    else:
        existing_sum = json.loads(summary_path.read_text(encoding="utf-8"))
        print("✅ Évaluation Test Vierge 4B déjà présente (utiliser --force-re-eval ou --mode eval_only pour recalculer).")
        print("📌 Test Vierge 4B existant :", json.dumps(existing_sum.get("test_clinical", {}), indent=2))

    # ==========================================================================
    # PHASE C — EXPORT OPTIONNEL IDEMPOTENT 4B -> 4A (SAUTE LES SPLITS DÉJÀ PRÊTS)
    # ==========================================================================
    if args.export_4a_dir is not None:
        print(f"\n🔗 Chaînage 4B -> 4A : export des caches .pt vers {args.export_4a_dir}")
        for sp in ("val", "test", "train"):
            sp_json = Path(manifest["splits"][sp]["json_path"])
            out_pt = Path(args.export_4a_dir) / f"features_4view_{sp}.pt"
            if out_pt.is_file() and out_pt.stat().st_size > 0 and not args.force_re_eval:
                print(f"  ♻️ [{sp}] déjà extrait -> {out_pt} ({out_pt.stat().st_size / 1e6:.1f} Mo)")
                continue
            s_out = export_4a_features_from_4b(
                model=model,
                exams_json_path=sp_json,
                search_dirs=search_dirs,
                output_pt_path=out_pt,
                split_name=sp,
                min_size_test=min_sz_te,
                max_size_test=max_sz_te,
                top_k=20,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
            )
            print(f"  ✅ [{sp}] -> {out_pt} | {json.dumps(s_out)}")

        _write_4b_run_state(
            out_dir=out_dir,
            status="export_completed",
            epoch=total_epochs,
            samples_seen_in_epoch=0,
            total_epochs=total_epochs,
            global_opt_step=global_opt_step,
            total_opt_steps=total_opt_steps,
            last_ckpt=eval_ckpt_path.name,
            best_val_froc=best_val_froc,
            best_val_epoch=best_ck.get("epoch", best_val_epoch),
            best_gates=best_ck.get("gates", best_gates),
        )


if __name__ == "__main__":
    main()
