"""Two-phase crash-safe training engine for TransReg 16-bit Multi-View detection."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR

try:
    _GradScaler = torch.amp.GradScaler  # PyTorch >= 2.3
    _autocast = torch.amp.autocast
    _AMP_NEW_API = True
except AttributeError:
    from torch.cuda.amp import GradScaler as _GradScaler, autocast as _autocast
    _AMP_NEW_API = False

from src.evaluation.clinical_froc import evaluate_multiview_predictions
from src.modeling.transreg_rcnn import build_phase_optimizer, freeze_for_phase1, unfreeze_for_phase2


@torch.no_grad()
def predict_pairs(model: torch.nn.Module, dataloader: Any, compute_attn: bool = False) -> Dict[int, Dict[str, Any]]:
    """Run inference over a paired DataLoader and return predictions keyed by supervised image_id."""
    was_training = model.training
    model.eval()
    preds_by_id: Dict[int, Dict[str, Any]] = {}
    for pair_batch in dataloader:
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
        resume_step_in_phase: int = 0,
    ) -> float:
        if num_epochs <= 0:
            return epoch_offset
        if phase == 1:
            info = freeze_for_phase1(self.model)
        else:
            info = unfreeze_for_phase2(self.model)
        print(f"=== Phase {phase}: trainable={info['trainable_params']:,}, frozen={info['frozen_params']:,} ===")

        optimizer = build_phase_optimizer(self.model, phase=phase, cfg_dict=self.cfg_dict)
        steps_per_epoch = max(1, math.ceil(len(train_loader) / self.grad_accum))
        total_opt_steps = max(1, int(round(num_epochs * steps_per_epoch)))
        scheduler = CosineAnnealingLR(optimizer, T_max=total_opt_steps, eta_min=1e-7)
        scaler = _GradScaler("cuda", enabled=self.use_amp) if _AMP_NEW_API else _GradScaler(enabled=self.use_amp)

        eval_every_opt = max(1, int(round(float(self.tcfg.get("eval_every_epochs", 0.5)) * steps_per_epoch)))
        self.model.train()
        opt_step = 0
        micro_idx = 0
        optimizer.zero_grad(set_to_none=True)
        t0 = time.time()

        epoch_idx = 0
        while opt_step < total_opt_steps:
            epoch_idx += 1
            for pair_batch in train_loader:
                micro_idx += 1
                amp_ctx = _autocast("cuda", enabled=self.use_amp) if _AMP_NEW_API else _autocast(enabled=self.use_amp)
                with amp_ctx:
                    loss_dict = self.model.forward_pair(pair_batch)
                    loss_total = sum(loss_dict.values()) / float(self.grad_accum)

                if not torch.isfinite(loss_total):
                    raise RuntimeError(f"Non-finite loss detected in Phase {phase} opt_step={opt_step}: {loss_dict}")

                scaler.scale(loss_total).backward()
                if (micro_idx % self.grad_accum == 0) or (opt_step + 1 == total_opt_steps):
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

                    if opt_step <= resume_step_in_phase:
                        continue

                    cur_ep = epoch_offset + (opt_step / float(steps_per_epoch))
                    if opt_step % 25 == 0 or opt_step == total_opt_steps:
                        dt = time.time() - t0
                        l_vals = {k: round(float(v.detach().cpu()), 4) for k, v in loss_dict.items()}
                        print(f"[Ph{phase} step {opt_step}/{total_opt_steps} ep={cur_ep:.2f}] dt={dt:.1f}s losses={l_vals}")

                    if (opt_step % eval_every_opt == 0) or (opt_step == total_opt_steps):
                        self._evaluate_val(cur_ep, phase=phase)
                        self.model.train()
                        self._atomic_save_ckpt(
                            self.run_dir / "last_checkpoint.pth",
                            {
                                "model": self.model.state_dict(),
                                "phase": phase,
                                "opt_step": opt_step,
                                "cur_ep": cur_ep,
                                "best_val_froc": self.best_val_froc,
                                "val_history": self.val_history,
                            },
                        )
                    if opt_step >= total_opt_steps:
                        break
        return epoch_offset + float(num_epochs)

    def fit(self, train_loader: Any) -> Dict[str, Any]:
        """Execute Epoch 0.0 sanity check + Phase 1 warmup + Phase 2 end-to-end training."""
        last_ckpt = self.run_dir / "last_checkpoint.pth"
        start_phase = 1
        resume_step = 0
        if last_ckpt.is_file():
            ckpt = torch.load(str(last_ckpt), map_location="cpu", weights_only=False)
            self.model.load_state_dict(ckpt["model"], strict=True)
            self.best_val_froc = float(ckpt.get("best_val_froc", -1.0))
            self.val_history = list(ckpt.get("val_history", []))
            start_phase = int(ckpt.get("phase", 1))
            resume_step = int(ckpt.get("opt_step", 0))
            print(f"Resumed from {last_ckpt}: phase={start_phase}, opt_step={resume_step}, best_val_froc={self.best_val_froc:.4f}")
        elif bool(self.tcfg.get("run_epoch0_baseline_check", True)):
            print("Running Epoch 0.0 warm-start sanity evaluation on Val...")
            self._evaluate_val(0.0, phase=0)

        p1_ep = float(self.tcfg.get("phase1_epochs", 2.0))
        p2_ep = float(self.tcfg.get("phase2_epochs", 6.0))

        cur_offset = 0.0
        if start_phase <= 1:
            cur_offset = self._run_phase(
                train_loader=train_loader,
                phase=1,
                num_epochs=p1_ep,
                epoch_offset=0.0,
                resume_step_in_phase=resume_step if start_phase == 1 else 0,
            )
            resume_step = 0
        else:
            cur_offset = p1_ep

        self._run_phase(
            train_loader=train_loader,
            phase=2,
            num_epochs=p2_ep,
            epoch_offset=cur_offset,
            resume_step_in_phase=resume_step if start_phase == 2 else 0,
        )

        return {
            "best_val_froc": round(self.best_val_froc, 4),
            "best_epoch": round(self.best_epoch, 2),
            "best_ckpt": str(self.run_dir / "model_best.pth"),
            "val_history": self.val_history,
        }
