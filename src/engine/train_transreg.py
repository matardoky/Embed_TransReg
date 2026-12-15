"""Two-phase crash-safe training engine for TransReg 16-bit Multi-View detection."""

from __future__ import annotations

import contextlib
import json
import math
import os
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

from src.evaluation.clinical_froc import evaluate_multiview_predictions
from src.modeling.transreg_rcnn import build_phase_optimizer, freeze_for_phase1, unfreeze_for_phase2

try:
    _GradScaler = torch.amp.GradScaler  # PyTorch >= 2.3
    _autocast = torch.amp.autocast
    _AMP_NEW_API = True
except AttributeError:
    from torch.cuda.amp import GradScaler as _GradScaler, autocast as _autocast
    _AMP_NEW_API = False

try:
    from detectron2.utils.events import EventStorage as _D2EventStorage
except ImportError:
    _D2EventStorage = None


def _event_storage_ctx():
    return _D2EventStorage() if _D2EventStorage is not None else contextlib.nullcontext()


def _amp_autocast(enabled: bool):
    return _autocast("cuda", enabled=enabled) if _AMP_NEW_API else _autocast(enabled=enabled)


def predict_pairs(
    model: torch.nn.Module,
    dataloader: Any,
    compute_attn: bool = False,
    desc: str = "Eval",
) -> Dict[int, Dict[str, Any]]:
    """Run AMP inference_mode over a paired DataLoader and return predictions keyed by supervised image_id."""
    was_training = model.training
    model.eval()
    use_cuda_amp = bool(torch.cuda.is_available())
    preds_by_id: Dict[int, Dict[str, Any]] = {}
    with torch.inference_mode():
        for pair_batch in tqdm(dataloader, desc=desc, leave=False):
            with _amp_autocast(enabled=use_cuda_amp):
                outs = model.forward_pair(pair_batch, compute_attn=compute_attn)
            for out in outs:
                for slot in ("cc", "mlo"):
                    v = out.get(slot)
                    if v is None or not bool(v.get("supervise", True)):
                        continue
                    inst = v["instances"]
                    boxes = inst.pred_boxes.tensor.detach().cpu().numpy().astype(np.float32) if len(inst) > 0 else np.zeros((0, 4), dtype=np.float32)
                    scores = inst.scores.detach().cpu().numpy().astype(np.float32) if len(inst) > 0 else np.zeros((0,), dtype=np.float32)
                    classes = inst.pred_classes.detach().cpu().numpy().astype(np.int64) if len(inst) > 0 else np.zeros((0,), dtype=np.int64)
                    preds_by_id[int(v["image_id"])] = {
                        "boxes": boxes,
                        "scores": scores,
                        "classes": classes,
                    }
    if was_training:
        model.train()
    return preds_by_id


def _is_pair_monoview(pair: Dict[str, Any]) -> bool:
    """Return True if a pair record is explicitly single-view (missing CC or MLO)."""
    if "has_both_views" in pair:
        return not bool(pair["has_both_views"])
    if "cc" in pair or "mlo" in pair:
        return (pair.get("cc") is None) or (pair.get("mlo") is None)
    return False


def _is_monoview_only_batch(pair_batch: List[Dict[str, Any]]) -> bool:
    return bool(pair_batch) and all(_is_pair_monoview(p) for p in pair_batch)


def _build_phase_loader(train_loader: Any, phase: int) -> Tuple[Any, int, int]:
    """Build phase-appropriate loader: Phase 1 filters to paired CC<->MLO; Phase 2 trains 100% (paired + mono-view)."""
    if isinstance(train_loader, DataLoader) and hasattr(train_loader.dataset, "pairs"):
        pairs = train_loader.dataset.pairs
        n_total = len(pairs)
        if phase == 1:
            paired_idx = [i for i, pr in enumerate(pairs) if not _is_pair_monoview(pr)]
            if len(paired_idx) == 0:
                return [], 0, n_total
            if len(paired_idx) < n_total:
                sub_loader = DataLoader(
                    Subset(train_loader.dataset, paired_idx),
                    batch_size=train_loader.batch_size or 1,
                    shuffle=True,
                    num_workers=train_loader.num_workers,
                    collate_fn=train_loader.collate_fn,
                    worker_init_fn=train_loader.worker_init_fn,
                    pin_memory=train_loader.pin_memory,
                )
                return sub_loader, len(paired_idx), n_total
        return train_loader, n_total, n_total

    if isinstance(train_loader, list):
        n_total = len(train_loader)
        if phase == 1:
            paired_batches = [b for b in train_loader if not _is_monoview_only_batch(b)]
            return paired_batches, len(paired_batches), n_total
        return train_loader, n_total, n_total

    n_len = len(train_loader)
    return train_loader, n_len, n_len


class TransRegTrainer:
    """Two-phase trainer: Phase 1 frozen warmup + Phase 2 end-to-end differential fine-tuning."""

    def __init__(
        self,
        model: torch.nn.Module,
        cfg_dict: Dict[str, Any],
        run_dir: str | Path,
        val_loader: Optional[Any] = None,
        val_pairs: Optional[List[Dict[str, Any]]] = None,
    ):
        self.model = model
        self.cfg_dict = cfg_dict
        self.tcfg = cfg_dict["training"]
        self.run_dir = Path(run_dir)
        self.rep_dir = self.run_dir / "rapports"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.rep_dir.mkdir(parents=True, exist_ok=True)

        self.val_loader = val_loader
        self.val_pairs = val_pairs or []
        self.use_amp = bool(self.tcfg.get("amp", True) and torch.cuda.is_available())
        self.grad_accum = max(1, int(self.tcfg.get("grad_accum_steps", 4)))
        self.clip_norm = float(self.tcfg.get("clip_grad_norm", 1.0))

        self.best_val_froc = -1.0
        self.best_epoch = 0.0
        self.best_p1_froc = -1.0
        self.best_p1_epoch = 0.0
        self.val_history: List[Dict[str, Any]] = []

    def _atomic_save_ckpt(self, path: Path, payload: Dict[str, Any]) -> None:
        tmp = path.with_suffix(".tmp")
        torch.save(payload, str(tmp))
        os.replace(str(tmp), str(path))

    def _evaluate_val(self, epoch_tag: float, phase: int) -> Optional[Dict[str, Any]]:
        if self.val_loader is None or not self.val_pairs:
            return None
        preds_by_id = predict_pairs(self.model, self.val_loader, compute_attn=False)
        res = evaluate_multiview_predictions(
            pairs_gt=self.val_pairs,
            preds_by_image_id=preds_by_id,
            iou_froc=float(self.cfg_dict["evaluation"].get("iou_froc", 0.20)),
            iou_ap50=float(self.cfg_dict["evaluation"].get("iou_ap50", 0.50)),
            iou_ap25=float(self.cfg_dict["evaluation"].get("iou_ap25", 0.25)),
        )
        cm = res["clinical"]
        row = {"phase": phase, "half_epoch": round(epoch_tag, 2), **cm}
        self.val_history.append(row)
        (self.rep_dir / "val_history_half_epochs.json").write_text(
            json.dumps(self.val_history, indent=2), encoding="utf-8"
        )
        score = float(cm["froc_mean"])
        print(
            f"[TransReg Ph{phase} @ ep {epoch_tag:.2f}] FROC={score:.4f} "
            f"(0.5/1/2FP={cm['sens_0.5fp']:.3f}/{cm['sens_1.0fp']:.3f}/{cm['sens_2.0fp']:.3f}) | "
            f"Cancer@1FP={cm['cancer_sens_1.0fp']:.4f} | AP50={cm['ap50']:.4f}"
        )
        if phase == 1 and score > self.best_p1_froc:
            self.best_p1_froc = score
            self.best_p1_epoch = epoch_tag
            self._atomic_save_ckpt(
                self.run_dir / "model_best_phase1.pth",
                {"model": self.model.state_dict(), "best_p1_froc": score, "epoch": epoch_tag, "phase": 1},
            )
        if score > self.best_val_froc:
            self.best_val_froc = score
            self.best_epoch = epoch_tag
            self._atomic_save_ckpt(
                self.run_dir / "model_best.pth",
                {"model": self.model.state_dict(), "best_val_froc": score, "epoch": epoch_tag, "phase": phase},
            )
            (self.rep_dir / "val_best_operating_thresholds.json").write_text(
                json.dumps(res["operating_thresholds"], indent=2), encoding="utf-8"
            )
            (self.rep_dir / "transreg_val_best_summary.json").write_text(
                json.dumps(res["clinical"], indent=2), encoding="utf-8"
            )
        return res

    def _run_phase(
        self,
        train_loader: Any,
        phase: int,
        num_epochs: float,
        epoch_offset: float,
        resume_ckpt: Optional[Dict[str, Any]] = None,
    ) -> float:
        if num_epochs <= 0:
            return epoch_offset
        if phase == 1:
            info = freeze_for_phase1(self.model)
        else:
            info = unfreeze_for_phase2(self.model)

        active_loader, n_active, n_total = _build_phase_loader(train_loader, phase=phase)
        bs_pairs = getattr(active_loader, "batch_size", None) or 1
        mode_desc = "paired CC<->MLO warmup" if phase == 1 else "100% paired + mono-view end-to-end"
        print(
            f"=== Phase {phase}: trainable={info['trainable_params']:,}, frozen={info['frozen_params']:,} "
            f"| active_records={n_active:,}/{n_total:,} | bs={bs_pairs} pairs ({bs_pairs * self.grad_accum} pairs/step) ({mode_desc}) ==="
        )
        if n_active == 0 or len(active_loader) == 0:
            print(f"Phase {phase}: 0 active records available; skipping Phase {phase}.")
            return epoch_offset

        optimizer = build_phase_optimizer(self.model, phase=phase, cfg_dict=self.cfg_dict)
        steps_per_epoch = max(1, math.ceil(len(active_loader) / self.grad_accum))
        total_opt_steps = max(1, int(round(num_epochs * steps_per_epoch)))
        warmup_ratio = float(self.tcfg.get("warmup_ratio", 0.10))
        warmup_steps = int(round(warmup_ratio * total_opt_steps)) if total_opt_steps >= 4 else 0
        if warmup_steps >= 1 and warmup_steps < total_opt_steps:
            warm_sched = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_steps)
            cos_sched = CosineAnnealingLR(optimizer, T_max=max(1, total_opt_steps - warmup_steps), eta_min=1e-7)
            scheduler: Any = SequentialLR(optimizer, schedulers=[warm_sched, cos_sched], milestones=[warmup_steps])
        else:
            scheduler = CosineAnnealingLR(optimizer, T_max=total_opt_steps, eta_min=1e-7)
        scaler = _GradScaler("cuda", enabled=self.use_amp) if _AMP_NEW_API else _GradScaler(enabled=self.use_amp)

        opt_step = 0
        if resume_ckpt is not None and int(resume_ckpt.get("phase", -1)) == phase:
            opt_step = int(resume_ckpt.get("opt_step", 0))
            if "optimizer" in resume_ckpt:
                optimizer.load_state_dict(resume_ckpt["optimizer"])
            if "scheduler" in resume_ckpt:
                scheduler.load_state_dict(resume_ckpt["scheduler"])
            if "scaler" in resume_ckpt:
                scaler.load_state_dict(resume_ckpt["scaler"])
            if opt_step >= total_opt_steps:
                print(f"Phase {phase} already completed ({opt_step}/{total_opt_steps}); skipping.")
                return epoch_offset + float(num_epochs)

        eval_every_opt = max(1, int(round(float(self.tcfg.get("eval_every_epochs", 0.5)) * steps_per_epoch)))
        self.model.train()
        micro_idx = 0
        optimizer.zero_grad(set_to_none=True)
        step_losses: Dict[str, float] = {}
        loss_window: Any = deque(maxlen=25)
        t0 = time.time()

        with _event_storage_ctx():
            while opt_step < total_opt_steps:
                grad_batches_in_pass = 0
                for pair_batch in active_loader:
                    if phase == 1 and _is_monoview_only_batch(pair_batch):
                        continue
                    with _amp_autocast(enabled=self.use_amp):
                        loss_dict = self.model.forward_pair(pair_batch)
                        loss_total = sum(loss_dict.values()) / float(self.grad_accum)

                    if not torch.isfinite(loss_total):
                        raise RuntimeError(f"Non-finite loss detected in Phase {phase} opt_step={opt_step}: {loss_dict}")
                    if not loss_total.requires_grad:
                        continue

                    grad_batches_in_pass += 1
                    micro_idx += 1
                    for k, v in loss_dict.items():
                        step_losses[k] = step_losses.get(k, 0.0) + float(v.detach().cpu()) / float(self.grad_accum)
                    scaler.scale(loss_total).backward()
                    if micro_idx % self.grad_accum == 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in self.model.parameters() if p.requires_grad],
                            self.clip_norm,
                        )
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                        scheduler.step()
                        opt_step += 1
                        loss_window.append(step_losses)
                        step_losses = {}

                        cur_ep = epoch_offset + (opt_step / float(steps_per_epoch))
                        if opt_step % 25 == 0 or opt_step == total_opt_steps:
                            dt = time.time() - t0
                            all_keys = sorted({k for row in loss_window for k in row.keys()})
                            l_vals = {
                                k: round(sum(row.get(k, 0.0) for row in loss_window) / max(len(loss_window), 1), 4)
                                for k in all_keys
                            }
                            cur_lr = float(optimizer.param_groups[0]["lr"])
                            print(
                                f"[Ph{phase} step {opt_step}/{total_opt_steps} ep={cur_ep:.2f}] "
                                f"dt={dt:.1f}s lr={cur_lr:.2e} losses_avg25={l_vals}"
                            )

                        if (opt_step % eval_every_opt == 0) or (opt_step == total_opt_steps):
                            self._evaluate_val(cur_ep, phase=phase)
                            self.model.train()
                            self._atomic_save_ckpt(
                                self.run_dir / "last_checkpoint.pth",
                                {
                                    "model": self.model.state_dict(),
                                    "optimizer": optimizer.state_dict(),
                                    "scheduler": scheduler.state_dict(),
                                    "scaler": scaler.state_dict(),
                                    "phase": phase,
                                    "opt_step": opt_step,
                                    "cur_ep": cur_ep,
                                    "best_val_froc": self.best_val_froc,
                                    "best_epoch": self.best_epoch,
                                    "best_p1_froc": self.best_p1_froc,
                                    "best_p1_epoch": self.best_p1_epoch,
                                    "val_history": self.val_history,
                                },
                            )
                        if opt_step >= total_opt_steps:
                            break
                if grad_batches_in_pass == 0:
                    print(f"Phase {phase}: 0 batches produced trainable gradients; ending Phase {phase} early.")
                    break
        return epoch_offset + float(num_epochs)

    def fit(self, train_loader: Any) -> Dict[str, Any]:
        """Execute Epoch 0.0 sanity check + Phase 1 warmup + Phase 2 end-to-end training."""
        last_ckpt = self.run_dir / "last_checkpoint.pth"
        start_phase = 1
        resume_ckpt: Optional[Dict[str, Any]] = None
        if last_ckpt.is_file():
            resume_ckpt = torch.load(str(last_ckpt), map_location="cpu", weights_only=False)
            self.model.load_state_dict(resume_ckpt["model"], strict=True)
            self.best_val_froc = float(resume_ckpt.get("best_val_froc", -1.0))
            self.best_epoch = float(resume_ckpt.get("best_epoch", 0.0))
            self.best_p1_froc = float(resume_ckpt.get("best_p1_froc", -1.0))
            self.best_p1_epoch = float(resume_ckpt.get("best_p1_epoch", 0.0))
            self.val_history = list(resume_ckpt.get("val_history", []))
            start_phase = int(resume_ckpt.get("phase", 1))
            print(
                f"Resumed from {last_ckpt}: phase={start_phase}, opt_step={int(resume_ckpt.get('opt_step', 0))}, "
                f"best_val_froc={self.best_val_froc:.4f}"
            )
        elif bool(self.tcfg.get("run_epoch0_baseline_check", True)):
            print("Running Epoch 0.0 warm-start sanity evaluation on Val...")
            self._evaluate_val(0.0, phase=0)

        p1_ep = float(self.tcfg.get("phase1_epochs", 1.5))
        p2_ep = float(self.tcfg.get("phase2_epochs", 6.0))

        if start_phase <= 1:
            cur_offset = self._run_phase(
                train_loader=train_loader,
                phase=1,
                num_epochs=p1_ep,
                epoch_offset=0.0,
                resume_ckpt=resume_ckpt,
            )
            resume_ckpt = None
            # Reload best Phase-1 warmed checkpoint (NEVER reload phase==0 pre-warmup random Crossview!)
            best_p1 = self.run_dir / "model_best_phase1.pth"
            best_p = self.run_dir / "model_best.pth"
            if best_p1.is_file():
                b1_ck = torch.load(str(best_p1), map_location="cpu", weights_only=False)
                self.model.load_state_dict(b1_ck["model"], strict=True)
                print(
                    f"Reloaded model_best_phase1.pth (Phase-1 Val FROC={self.best_p1_froc:.4f} @ ep {self.best_p1_epoch:.2f}) before Phase 2."
                )
            elif best_p.is_file():
                b_ck = torch.load(str(best_p), map_location="cpu", weights_only=False)
                if int(b_ck.get("phase", 1)) >= 1:
                    self.model.load_state_dict(b_ck["model"], strict=True)
                    print(
                        f"Reloaded model_best.pth (Val FROC={self.best_val_froc:.4f} @ ep {self.best_epoch:.2f}) before Phase 2."
                    )
        else:
            cur_offset = p1_ep

        self._run_phase(
            train_loader=train_loader,
            phase=2,
            num_epochs=p2_ep,
            epoch_offset=cur_offset,
            resume_ckpt=resume_ckpt,
        )

        return {
            "best_val_froc": round(self.best_val_froc, 4),
            "best_epoch": round(self.best_epoch, 2),
            "best_ckpt": str(self.run_dir / "model_best.pth"),
            "val_history": self.val_history,
        }
