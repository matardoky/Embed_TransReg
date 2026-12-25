"""Audit multi-échelle FPN `P2..P6` strictement sur **`Val`** (pare-feu *Test Vierge* intact).

Mesure, sans modifier l'entraînement ni Detectron2 :
1. Distributions d'activations (`mean`, `std`, `p5/p50/p95`), norme L2 moyenne, canaux morts et
   **rang effectif (`erank`)** de `P2..P6` calculés **exclusivement dans le masque parenchyme**.
2. Similarité cosinus inter-niveaux (`P2↔P3 .. P5↔P6`), **SNR lésion/fond** (`A/B` vs `C/D`),
   ratio **`||SPM|| / ||DINOv2||`** (`P2..P4`) et portes apprises (`td_gate2..4`, `spm.g2..4`).
3. Normes de gradients **`||∂L_rpn/∂P_k||_2`** vs **`||∂L_roi/∂P_k||_2`** (+ `lat/ref/gates`)
   sur `grad_n_pairs` paires `Val` supervisées (sans `optimizer.step()` ni mise à jour EMA).
4. Répartition des boîtes **GT / TP / FP / FN** par niveau (`P2..P5`, règle canonique Detectron2),
   **Rappel RPN@0.20/0.50** par niveau (`P2..P6`), et **`Δlogit` `SymRoI-XAttn`** par niveau.
5. **Ablation causale `P_k = 0`** sur `Val` (`ΔFROC`, `ΔAP50`, `ΔSelect`, `ΔRPN@0.20`).
6. Exports JSON, CSV et planche synthétique `2 × 3` en **300 DPI**.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.data.build_4view_manifest import collect_ipsilateral_pairs
from src.evaluation.gallery_viewer import match_preds_to_gt_froc

FPN_LEVELS: Tuple[str, ...] = ("p2", "p3", "p4", "p5", "p6")
ROI_LEVELS: Tuple[str, ...] = ("p2", "p3", "p4", "p5")


def _box_iou_np(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    xx1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    yy1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    xx2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    yy2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    aa = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    ab = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    return (inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-6)).astype(np.float32)


def assign_boxes_to_fpn_levels(
    boxes_xyxy: np.ndarray,
    min_level: int = 2,
    max_level: int = 5,
    canonical_box_size: float = 224.0,
    canonical_level: int = 4,
) -> np.ndarray:
    """Assigne chaque boîte `[x1, y1, x2, y2]` à son niveau FPN canonique Detectron2 (`P_k`)."""
    ba = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4)
    if len(ba) == 0:
        return np.zeros((0,), dtype=np.int64)
    try:
        from detectron2.modeling.poolers import assign_boxes_to_levels
        from detectron2.structures import Boxes

        lvls = assign_boxes_to_levels(
            [Boxes(torch.from_numpy(ba))],
            min_level=int(min_level),
            max_level=int(max_level),
            canonical_box_size=int(round(canonical_box_size)),
            canonical_level=int(canonical_level),
        )
        # Detectron2 retourne des offsets à partir de min_level (0..max-min) -> +min_level
        return lvls.detach().cpu().numpy().astype(np.int64) + int(min_level)
    except Exception:
        w = np.maximum(0.0, ba[:, 2] - ba[:, 0])
        h = np.maximum(0.0, ba[:, 3] - ba[:, 1])
        sizes = np.sqrt(np.maximum(w * h, 1e-6))
        lvl = np.floor(float(canonical_level) + np.log2(sizes / float(canonical_box_size) + 1e-6))
        return np.clip(lvl, float(min_level), float(max_level)).astype(np.int64)


def _resize_mask_to_hw(mask_hw: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    m = cv2.resize(np.asarray(mask_hw, dtype=np.float32), (int(out_w), int(out_h)), interpolation=cv2.INTER_NEAREST)
    return m >= 0.5


def compute_effective_rank(tokens_nc: np.ndarray) -> float:
    """Rang effectif de Roy & Vetterli `erank = exp(-Σ p_i log p_i)` sur une matrice `(N, C)`."""
    mat = np.asarray(tokens_nc, dtype=np.float32)
    if mat.ndim != 2 or mat.shape[0] < 2 or mat.shape[1] < 1:
        return 0.0
    mat = mat - mat.mean(axis=0, keepdims=True)
    if float(np.linalg.norm(mat)) < 1e-8:
        return 0.0
    s = np.linalg.svd(mat, compute_uv=False).astype(np.float64)
    s_sum = float(s.sum())
    if s_sum <= 1e-12:
        return 0.0
    p = s / s_sum
    p = p[p > 1e-12]
    return float(np.exp(-np.sum(p * np.log(p))))


def compute_level_activation_stats(
    feat_chw: torch.Tensor,
    paren_mask_hw: np.ndarray,
    max_tokens: int = 128,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, Any]:
    """Statistiques d'activation & norme L2 d'une carte `(C, H, W)` **strictement dans le parenchyme**."""
    f = feat_chw.detach().float().cpu().numpy()
    if f.ndim == 4:
        f = f[0]
    c, h, w = f.shape
    mask = _resize_mask_to_hw(paren_mask_hw, h, w)
    if not np.any(mask):
        mask = np.ones((h, w), dtype=bool)
    tok = f[:, mask].T  # (N_fg, C)
    vals = tok.reshape(-1)
    l2 = np.linalg.norm(tok, axis=1)
    ch_std = tok.std(axis=0)

    if tok.shape[0] > max_tokens and max_tokens > 0:
        gen = rng if rng is not None else np.random.default_rng(0)
        sel = gen.choice(tok.shape[0], size=int(max_tokens), replace=False)
        sample_tok = tok[sel]
    else:
        sample_tok = tok

    return {
        "n_tokens": int(tok.shape[0]),
        "mean": float(vals.mean()),
        "std": float(vals.std()),
        "p5": float(np.percentile(vals, 5)),
        "p50": float(np.percentile(vals, 50)),
        "p95": float(np.percentile(vals, 95)),
        "mean_l2": float(l2.mean()),
        "pct_dead_channels": float(100.0 * (ch_std < 1e-4).mean()),
        "pct_near_zero": float(100.0 * (np.abs(vals) < 1e-3).mean()),
        "sample_tokens": sample_tok.astype(np.float32),
        "global_vec": tok.mean(axis=0).astype(np.float32),
    }


def compute_level_snr(
    feat_chw: torch.Tensor,
    paren_mask_hw: np.ndarray,
    gt_boxes_rs: np.ndarray,
    resized_hw: Tuple[int, int],
) -> Optional[float]:
    """Ratio `mean_L2(tokens GT) / mean_L2(tokens parenchyme sain)` (retourne `None` si pas de GT)."""
    gb = np.asarray(gt_boxes_rs, dtype=np.float32).reshape(-1, 4)
    if len(gb) == 0:
        return None
    f = feat_chw.detach().float().cpu().numpy()
    if f.ndim == 4:
        f = f[0]
    _, h, w = f.shape
    nh, nw = max(int(resized_hw[0]), 1), max(int(resized_hw[1]), 1)
    pm = _resize_mask_to_hw(paren_mask_hw, h, w)
    gt_m = np.zeros((h, w), dtype=bool)
    sx, sy = float(w) / float(nw), float(h) / float(nh)
    for x1, y1, x2, y2 in gb:
        ix1 = int(np.clip(math.floor(x1 * sx), 0, w - 1))
        ix2 = int(np.clip(math.ceil(x2 * sx), ix1 + 1, w))
        iy1 = int(np.clip(math.floor(y1 * sy), 0, h - 1))
        iy2 = int(np.clip(math.ceil(y2 * sy), iy1 + 1, h))
        gt_m[iy1:iy2, ix1:ix2] = True
    bg_m = pm & (~gt_m)
    if not np.any(gt_m) or not np.any(bg_m):
        return None
    l2_map = np.linalg.norm(f, axis=0)
    bg_val = float(l2_map[bg_m].mean())
    if bg_val <= 1e-8:
        return None
    return float(l2_map[gt_m].mean() / bg_val)


def _extract_gate_values(model: nn.Module) -> Dict[str, Any]:
    bb = getattr(getattr(model, "base_detector", None), "backbone", None)
    if bb is None:
        return {}
    out: Dict[str, Any] = {}
    for gname in ("td_gate2", "td_gate3", "td_gate4"):
        p = getattr(bb, gname, None)
        if torch.is_tensor(p):
            v = p.detach().float().abs()
            out[gname] = {"abs_mean": round(float(v.mean().item()), 4), "max": round(float(v.max().item()), 4)}
    spm = getattr(bb, "spm", None)
    if spm is not None:
        for gname in ("g2", "g3", "g4"):
            p = getattr(spm, gname, None)
            if torch.is_tensor(p):
                v = p.detach().float().abs()
                out[f"spm.{gname}"] = {"abs_mean": round(float(v.mean().item()), 4), "max": round(float(v.max().item()), 4)}
    return out


def measure_fpn_gradient_norms(
    model: nn.Module,
    grad_loader: Any,
    n_pairs: int = 16,
    amp_enabled: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
    levels: Sequence[str] = FPN_LEVELS,
) -> Dict[str, Any]:
    """Mesure `||∂L_rpn/∂P_k||_2` et `||∂L_roi/∂P_k||_2` sur `n_pairs` paires `Val` supervisées.

    N'appelle **jamais** `optimizer.step()` ni `ema.update()`, et restaure `model.eval()` dans `finally`.
    """
    from src.multiview_4v.train_sym_roi_xattn import _make_event_storage

    bb = getattr(getattr(model, "base_detector", None), "backbone", None)
    if bb is None:
        return {"n_pairs": 0, "levels": {}, "weight_grads": {}}

    was_training = bool(model.training)
    orig_fwd = bb.forward
    rpn_norms: Dict[str, List[float]] = {k: [] for k in levels}
    roi_norms: Dict[str, List[float]] = {k: [] for k in levels}
    weight_norms: Dict[str, List[float]] = {}
    phase_buf: Dict[str, List[float]] = {}

    def _wrapped_fwd(x: torch.Tensor):
        feats = orig_fwd(x)
        if isinstance(feats, dict):
            for k in levels:
                t = feats.get(k)
                if torch.is_tensor(t) and t.requires_grad:
                    def _mk_hook(lv: str):
                        def _hk(g: torch.Tensor):
                            phase_buf.setdefault(lv, []).append(float(g.detach().float().norm().item()))
                        return _hk
                    t.register_hook(_mk_hook(k))
        return feats

    n_used = 0
    model.train()
    bb.forward = _wrapped_fwd
    try:
        with _make_event_storage(0):
            for batch in grad_loader:
                if n_used >= int(n_pairs):
                    break
                model.zero_grad(set_to_none=True)
                phase_buf.clear()
                with torch.amp.autocast(
                    "cuda",
                    enabled=amp_enabled and model.device.type == "cuda",
                    dtype=amp_dtype,
                ):
                    out = model.forward_pair(batch["view_a"], batch["view_b"], return_attention=False)
                loss_dict = out[0] if isinstance(out, tuple) else out
                rpn_terms = [v for k, v in loss_dict.items() if "rpn" in str(k).lower() and torch.is_tensor(v) and v.requires_grad]
                roi_terms = [v for k, v in loss_dict.items() if "rpn" not in str(k).lower() and torch.is_tensor(v) and v.requires_grad]
                if not rpn_terms and not roi_terms:
                    continue

                if rpn_terms:
                    phase_buf.clear()
                    sum(rpn_terms).backward(retain_graph=bool(roi_terms))
                    for k in levels:
                        if phase_buf.get(k):
                            rpn_norms[k].append(float(np.mean(phase_buf[k])))
                    model.zero_grad(set_to_none=True)

                if roi_terms:
                    phase_buf.clear()
                    sum(roi_terms).backward()
                    for k in levels:
                        if phase_buf.get(k):
                            roi_norms[k].append(float(np.mean(phase_buf[k])))
                    for pname, p in bb.named_parameters():
                        if p.grad is None:
                            continue
                        if any(pname.startswith(pre) for pre in ("lat2", "lat3", "lat4", "lat5", "ref2", "ref3", "ref4", "ref5", "td_gate", "spm.g")):
                            key = pname.split(".")[0] if not pname.startswith("spm.") else ".".join(pname.split(".")[:2])
                            weight_norms.setdefault(key, []).append(float(p.grad.detach().float().norm().item()))
                    model.zero_grad(set_to_none=True)

                n_used += 1
    finally:
        bb.forward = orig_fwd
        model.zero_grad(set_to_none=True)
        model.train(was_training)

    lv_out: Dict[str, Any] = {}
    for k in levels:
        gr = float(np.mean(rpn_norms[k])) if rpn_norms[k] else 0.0
        go = float(np.mean(roi_norms[k])) if roi_norms[k] else 0.0
        lv_out[k] = {
            "grad_rpn_l2": round(gr, 5),
            "grad_roi_l2": round(go, 5),
            "grad_total_l2": round(gr + go, 5),
        }
    return {
        "n_pairs": n_used,
        "levels": lv_out,
        "weight_grads": {k: round(float(np.mean(v)), 5) for k, v in sorted(weight_norms.items())},
    }


def _select_stratified_pairs(pairs: Sequence[Dict[str, Any]], max_pairs: int) -> List[Dict[str, Any]]:
    if max_pairs <= 0 or len(pairs) <= max_pairs:
        return list(pairs)
    dense = [p for p in pairs if int((p.get("view_a") or {}).get("tissueden", 2)) in (3, 4)]
    nondense = [p for p in pairs if int((p.get("view_a") or {}).get("tissueden", 2)) not in (3, 4)]
    out: List[Dict[str, Any]] = []
    i = 0
    while len(out) < max_pairs and (i < len(dense) or i < len(nondense)):
        if i < len(dense):
            out.append(dense[i])
        if len(out) < max_pairs and i < len(nondense):
            out.append(nondense[i])
        i += 1
    return out


@torch.inference_mode()
def run_causal_level_ablation(
    model: nn.Module,
    pairs: Sequence[Dict[str, Any]],
    loader: Any,
    amp_enabled: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
    levels: Sequence[str] = FPN_LEVELS,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Met à zéro un niveau FPN `P_k` à la fois sur `Val` et mesure `ΔFROC`, `ΔAP50`, `ΔSelect`, `ΔRPN@0.20`."""
    from src.multiview_4v.train_sym_roi_xattn import (
        _collect_supervised_targets_from_pairs,
        evaluate_predictions_clinical,
    )

    bb = model.base_detector.backbone
    rpn = getattr(model.base_detector, "proposal_generator", None)
    tgts = _collect_supervised_targets_from_pairs(pairs)
    gt_by_id = {int(t["image_id"]): t for t in tgts}
    orig_fwd = bb.forward
    model.eval()

    def _eval_once(zero_level: Optional[str]) -> Dict[str, Any]:
        captured_props: List[np.ndarray] = []

        def _ablate_fwd(x: torch.Tensor):
            feats = orig_fwd(x)
            if zero_level is not None and isinstance(feats, dict) and zero_level in feats:
                feats = dict(feats)
                feats[zero_level] = torch.zeros_like(feats[zero_level])
            return feats

        def _rpn_hook(_mod, _inp, out):
            props = out[0] if isinstance(out, tuple) else out
            if props and hasattr(props[0], "proposal_boxes"):
                captured_props.append(props[0].proposal_boxes.tensor.detach().float().cpu().numpy())

        h_rpn = rpn.register_forward_hook(_rpn_hook) if rpn is not None else None
        bb.forward = _ablate_fwd
        preds_by_id: Dict[int, Dict[str, Any]] = {}
        rpn_hits, rpn_tot = 0, 0
        try:
            for batch in loader:
                captured_props.clear()
                with torch.amp.autocast(
                    "cuda",
                    enabled=amp_enabled and model.device.type == "cuda",
                    dtype=amp_dtype,
                ):
                    outs = model.forward_pair(batch["view_a"], batch["view_b"], return_attention=False)
                # Mappe les propositions RPN par ordre d'appel (view_a puis view_b si présente)
                views_ord = [batch["view_a"]] + ([batch["view_b"]] if batch.get("view_b") is not None else [])
                for vi, v in enumerate(views_ord):
                    iid = int(v["image_id"])
                    tg = gt_by_id.get(iid)
                    if tg is not None and len(tg["boxes"]) > 0 and vi < len(captured_props):
                        nh, nw = v["resized_hw"]
                        oh, ow = v["height"], v["width"]
                        gb_rs = np.asarray(tg["boxes"], dtype=np.float32).reshape(-1, 4) * np.array(
                            [nw / max(ow, 1.0), nh / max(oh, 1.0), nw / max(ow, 1.0), nh / max(oh, 1.0)],
                            dtype=np.float32,
                        )
                        if len(captured_props[vi]) > 0:
                            best_iou = _box_iou_np(gb_rs, captured_props[vi]).max(axis=1)
                            rpn_hits += int((best_iou >= 0.20).sum())
                        rpn_tot += int(len(gb_rs))
                for item in outs:
                    inst = item["instances"].to("cpu")
                    preds_by_id[int(item["image_id"])] = {
                        "boxes": inst.pred_boxes.tensor.float().numpy().astype(np.float32) if len(inst) > 0 else np.zeros((0, 4), dtype=np.float32),
                        "scores": inst.scores.float().numpy().astype(np.float32) if len(inst) > 0 else np.zeros((0,), dtype=np.float32),
                    }
        finally:
            bb.forward = orig_fwd
            if h_rpn is not None:
                h_rpn.remove()

        ev = evaluate_predictions_clinical(tgts, preds_by_id)["clinical"]
        ev["rpn_recall_020"] = round(float(rpn_hits / rpn_tot), 4) if rpn_tot > 0 else None
        return ev

    base_cl = _eval_once(None)
    rows: List[Dict[str, Any]] = []
    for lv in levels:
        cl_lv = _eval_once(lv)
        base_rpn = base_cl["rpn_recall_020"]
        cur_rpn = cl_lv["rpn_recall_020"]
        rows.append({
            "Level": lv.upper(),
            "FROC": cl_lv["froc_mean"],
            "dFROC": round(float(cl_lv["froc_mean"]) - float(base_cl["froc_mean"]), 4),
            "AP50": cl_lv["ap50"],
            "dAP50": round(float(cl_lv["ap50"]) - float(base_cl["ap50"]), 4),
            "Select": cl_lv["select_score"],
            "dSelect": round(float(cl_lv["select_score"]) - float(base_cl["select_score"]), 4),
            "RPN_Rec020": cur_rpn,
            "dRPN_Rec020": round(float(cur_rpn) - float(base_rpn), 4) if (cur_rpn is not None and base_rpn is not None) else None,
        })
        print(
            f"[FPN Ablation {lv.upper()}=0] ΔFROC={100*rows[-1]['dFROC']:+.2f} pt | "
            f"ΔAP50={100*rows[-1]['dAP50']:+.2f} pt | ΔSelect={100*rows[-1]['dSelect']:+.2f} pt",
            flush=True,
        )
    return base_cl, rows


def plot_fpn_audit_300dpi(audit_doc: Dict[str, Any], out_png: Path) -> str:
    """Génère la planche synthétique `2 × 3` en 300 DPI de l'audit multi-échelle FPN `P2..P6`."""
    import matplotlib.pyplot as plt

    lv_rows = audit_doc.get("levels_table", [])
    ab_rows = audit_doc.get("ablation_rows", [])
    if not lv_rows:
        return ""

    labels = [r["Level"] for r in lv_rows]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.0), dpi=130)

    # 1. Activations p5/p50/p95 + mean L2
    ax = axes[0, 0]
    ax.fill_between(x, [r["p5"] for r in lv_rows], [r["p95"] for r in lv_rows], alpha=0.25, color="#1e88e5", label="p5..p95")
    ax.plot(x, [r["p50"] for r in lv_rows], "o-", color="#1e88e5", label="p50")
    ax_r = ax.twinx()
    ax_r.plot(x, [r["mean_l2"] for r in lv_rows], "s--", color="#d81b60", label="mean L2")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("Activations (parenchyme) & Norme L2")
    ax.grid(alpha=0.25)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8)

    # 2. Normes de gradients RPN vs ROI
    ax = axes[0, 1]
    w_bar = 0.36
    ax.bar(x - w_bar / 2, [r.get("grad_rpn_l2", 0.0) for r in lv_rows], width=w_bar, label="||∂L_rpn/∂P_k||", color="#fb8c00")
    ax.bar(x + w_bar / 2, [r.get("grad_roi_l2", 0.0) for r in lv_rows], width=w_bar, label="||∂L_roi/∂P_k||", color="#3949ab")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("Normes des gradients par niveau")
    ax.grid(alpha=0.25, axis="y")
    ax.legend(fontsize=8)

    # 3. Répartition GT / TP / FP / FN + Rappel RPN
    ax = axes[0, 2]
    ax.bar(x - 0.27, [r.get("n_gt_roi", 0) for r in lv_rows], width=0.18, label="GT (RoI)", color="#546e7a")
    ax.bar(x - 0.09, [r.get("n_tp", 0) for r in lv_rows], width=0.18, label="TP", color="#43a047")
    ax.bar(x + 0.09, [r.get("n_fp", 0) for r in lv_rows], width=0.18, label="FP", color="#e53935")
    ax.bar(x + 0.27, [r.get("n_fn", 0) for r in lv_rows], width=0.18, label="FN", color="#fdd835")
    ax_r = ax.twinx()
    rpn_rec = [100.0 * r["rpn_recall_020"] if r.get("rpn_recall_020") is not None else np.nan for r in lv_rows]
    ax_r.plot(x, rpn_rec, "d--", color="#00897b", label="RPN@0.20 (%)")
    ax_r.set_ylim(0, 105)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("GT / TP / FP / FN & Rappel RPN")
    ax.grid(alpha=0.25, axis="y")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper right")

    # 4. Ablation causale P_k = 0
    ax = axes[1, 0]
    if ab_rows:
        xa = np.arange(len(ab_rows))
        la = [r["Level"] for r in ab_rows]
        ax.bar(xa - 0.18, [100.0 * r["dFROC"] for r in ab_rows], width=0.35, label="ΔFROC (pt)", color="#e53935")
        ax.bar(xa + 0.18, [100.0 * r["dAP50"] for r in ab_rows], width=0.35, label="ΔAP50 (pt)", color="#1e88e5")
        ax.axhline(0.0, color="black", lw=0.8)
        ax.set_xticks(xa)
        ax.set_xticklabels(la)
        ax.legend(fontsize=8)
    ax.set_title("Ablation causale P_k = 0 (Val)")
    ax.grid(alpha=0.25, axis="y")

    # 5. Rang effectif (erank) & SNR A/B vs C/D
    ax = axes[1, 1]
    ax.bar(x - 0.18, [r.get("erank", 0.0) for r in lv_rows], width=0.35, label="erank (/256)", color="#5e35b1")
    ax_r = ax.twinx()
    ax_r.plot(x, [r.get("snr_ab") if r.get("snr_ab") is not None else np.nan for r in lv_rows], "o-", color="#00acc1", label="SNR A/B")
    ax_r.plot(x, [r.get("snr_cd") if r.get("snr_cd") is not None else np.nan for r in lv_rows], "s--", color="#fb8c00", label="SNR C/D")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("Rang effectif & SNR GT/Fond")
    ax.grid(alpha=0.25, axis="y")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5)

    # 6. Ratio ||SPM|| / ||DINOv2|| & |Δlogit| SymRoI-XAttn
    ax = axes[1, 2]
    ax.bar(x - 0.18, [r.get("spm_over_dino") if r.get("spm_over_dino") is not None else 0.0 for r in lv_rows], width=0.35, label="||SPM||/||DINOv2||", color="#00897b")
    ax_r = ax.twinx()
    ax_r.plot(x, [r.get("xattn_abs_dlogit") if r.get("xattn_abs_dlogit") is not None else np.nan for r in lv_rows], "D--", color="#d81b60", label="|Δlogit| XAttn")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("Contribution SPM & SymRoI-XAttn")
    ax.grid(alpha=0.25, axis="y")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5)

    plt.suptitle(
        f"Audit Multi-Échelle FPN (P2..P6, Val uniquement) — {audit_doc.get('checkpoint', '?')} ({audit_doc.get('n_val_pairs', 0)} paires)",
        fontsize=11.5,
    )
    plt.tight_layout()
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return str(out_png)


def run_val_fpn_audit(cfg_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Point d'entrée CLI/Notebook — Audit FPN `P2..P6` **strictement sur `Val`** (0 accès Test Vierge)."""
    from torch.utils.data import DataLoader

    from src.multiview_4v.train_sym_roi_xattn import (
        IpsilateralPairDataset16Bit,
        _atomic_write_csv,
        _atomic_write_json,
        _collect_supervised_targets_from_pairs,
        _load_trainable_state_dict,
        _resolve_amp_dtype,
        build_siamese_detector,
        pair_collate_fn,
    )

    out_dir = Path(cfg_dict["out_dir"])
    rep_dir = out_dir / "rapports"
    fig_dir = out_dir / "figures_300dpi"
    rep_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    amp_enabled = bool(cfg_dict.get("amp_enabled", True)) and torch.cuda.is_available()
    amp_dtype = _resolve_amp_dtype(str(cfg_dict.get("amp_dtype", "bf16")))
    grad_n_pairs = int(cfg_dict.get("fpn_grad_pairs", 16))
    ablation_max_pairs = int(cfg_dict.get("fpn_ablation_max_pairs", 0))
    erode = float(cfg_dict.get("skin_erosion_frac", 0.03))
    nw = int(cfg_dict.get("num_workers", min(4, os.cpu_count() or 2)))

    # Sélection checkpoint & seuil opératoire verrouillé sur Val
    ckpt_name = str(cfg_dict.get("eval_ckpt_name", "model_best.pth"))
    score_thr = 0.25
    for lc_name in ("sym_roi_xattn_val_locked_config.json", "ec_cross_se_val_locked_config.json"):
        lc_p = rep_dir / lc_name
        if lc_p.is_file():
            lc = json.loads(lc_p.read_text(encoding="utf-8"))
            if lc.get("locked_checkpoint") and (out_dir / lc["locked_checkpoint"]).is_file():
                ckpt_name = str(lc["locked_checkpoint"])
            op = ((lc.get("operating_thresholds") or {}).get("operating_points") or {}).get("balanced_1.0fp")
            if op and op.get("score_threshold") is not None:
                score_thr = float(op["score_threshold"])
            break
    if not (out_dir / ckpt_name).is_file():
        ckpt_name = "model_final.pth"
    assert (out_dir / ckpt_name).is_file(), f"❌ Checkpoint introuvable dans {out_dir} ({ckpt_name})"

    search_dirs = [Path(d) for d in cfg_dict["image_search_dirs"]]
    val_pairs = collect_ipsilateral_pairs(cfg_dict["val_exams_json"])
    smoke_pairs = cfg_dict.get("smoke_test_pairs")
    if smoke_pairs:
        val_pairs = val_pairs[: max(4, int(smoke_pairs) // 2)]

    model, d2_cfg = build_siamese_detector(cfg_dict, use_grad_checkpoint_override=False)
    ck = torch.load(str(out_dir / ckpt_name), map_location="cpu", weights_only=False)
    _load_trainable_state_dict(model, ck["model"])
    model.eval()

    min_t = int(d2_cfg.INPUT.MIN_SIZE_TEST)
    max_t = int(d2_cfg.INPUT.MAX_SIZE_TEST)
    val_ds = IpsilateralPairDataset16Bit(val_pairs, search_dirs, is_train=False, min_sizes=(min_t,), max_size=max_t, skin_erosion_frac=erode)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=nw, collate_fn=pair_collate_fn)

    # 1. Passe Val Forward : hooks FPN + SPM/lat + RPN proposals
    bb = model.base_detector.backbone
    rpn = getattr(model.base_detector, "proposal_generator", None)
    captured_feats: List[Dict[str, torch.Tensor]] = []
    captured_props: List[np.ndarray] = []
    captured_spm: List[Tuple[torch.Tensor, ...]] = []
    captured_lat: Dict[str, List[torch.Tensor]] = {"p2": [], "p3": [], "p4": []}

    def _bb_hk(_m, _i, out):
        if isinstance(out, dict):
            captured_feats.append({k: v.detach() for k, v in out.items() if k in FPN_LEVELS})

    def _rpn_hk(_m, _i, out):
        props = out[0] if isinstance(out, tuple) else out
        if props and hasattr(props[0], "proposal_boxes"):
            captured_props.append(props[0].proposal_boxes.tensor.detach().float().cpu().numpy())

    hooks = [bb.register_forward_hook(_bb_hk)]
    if rpn is not None:
        hooks.append(rpn.register_forward_hook(_rpn_hk))
    if getattr(bb, "spm", None) is not None:
        hooks.append(bb.spm.register_forward_hook(lambda _m, _i, o: captured_spm.append(tuple(t.detach() for t in o))))
    for lv_nm, attr in (("p2", "lat2"), ("p3", "lat3"), ("p4", "lat4")):
        if getattr(bb, attr, None) is not None:
            hooks.append(getattr(bb, attr).register_forward_hook(lambda _m, _i, o, lv=lv_nm: captured_lat[lv].append(o.detach())))

    rng = np.random.default_rng(int(cfg_dict.get("seed", 42)))
    stat_acc: Dict[str, List[Dict[str, Any]]] = {k: [] for k in FPN_LEVELS}
    tok_acc: Dict[str, List[np.ndarray]] = {k: [] for k in FPN_LEVELS}
    gvec_acc: Dict[str, List[np.ndarray]] = {k: [] for k in FPN_LEVELS}
    snr_ab: Dict[str, List[float]] = {k: [] for k in FPN_LEVELS}
    snr_cd: Dict[str, List[float]] = {k: [] for k in FPN_LEVELS}
    spm_ratio: Dict[str, List[float]] = {"p2": [], "p3": [], "p4": []}
    gt_roi_cnt = {k: 0 for k in FPN_LEVELS}
    gt_rpn_cnt = {k: 0 for k in FPN_LEVELS}
    rpn_hit020 = {k: 0 for k in FPN_LEVELS}
    rpn_hit050 = {k: 0 for k in FPN_LEVELS}
    tp_cnt = {k: 0 for k in FPN_LEVELS}
    fp_cnt = {k: 0 for k in FPN_LEVELS}
    fn_cnt = {k: 0 for k in FPN_LEVELS}
    dlogit_by_lvl: Dict[str, List[float]] = {k: [] for k in FPN_LEVELS}

    tgts_val = _collect_supervised_targets_from_pairs(val_pairs)
    gt_by_id = {int(t["image_id"]): t for t in tgts_val}
    t0 = time.perf_counter()

    try:
        with torch.inference_mode():
            for idx, batch in enumerate(val_loader, start=1):
                captured_feats.clear()
                captured_props.clear()
                captured_spm.clear()
                for lv_nm in ("p2", "p3", "p4"):
                    captured_lat[lv_nm].clear()
                with torch.amp.autocast("cuda", enabled=amp_enabled and model.device.type == "cuda", dtype=amp_dtype):
                    outs = model.forward_pair(batch["view_a"], batch["view_b"], return_attention=True)

                outs_by_id = {int(o["image_id"]): o for o in outs}
                views_ord = [batch["view_a"]] + ([batch["view_b"]] if batch.get("view_b") is not None else [])
                # Déplie les tenseurs B=2 si backbone batché en 1 seul appel
                per_view_feats: List[Dict[str, torch.Tensor]] = []
                if len(captured_feats) == 1 and len(views_ord) == 2 and next(iter(captured_feats[0].values())).shape[0] == 2:
                    per_view_feats = [{k: v[vi:vi + 1] for k, v in captured_feats[0].items()} for vi in range(2)]
                else:
                    per_view_feats = captured_feats

                for vi, v in enumerate(views_ord):
                    iid = int(v["image_id"])
                    tg = gt_by_id.get(iid)
                    if tg is None or vi >= len(per_view_feats):
                        continue
                    oh, ow = int(v["height"]), int(v["width"])
                    nh, nw = int(v["resized_hw"][0]), int(v["resized_hw"][1])
                    sx, sy = float(nw) / max(ow, 1.0), float(nh) / max(oh, 1.0)
                    gb_orig = np.asarray(tg["boxes"], dtype=np.float32).reshape(-1, 4)
                    gb_rs = gb_orig * np.array([sx, sy, sx, sy], dtype=np.float32)
                    pm = v["anatomy"]["parenchyma_mask"]
                    is_dense = int(tg.get("tissueden", 2)) in (3, 4)

                    for lv in FPN_LEVELS:
                        if lv not in per_view_feats[vi]:
                            continue
                        st = compute_level_activation_stats(per_view_feats[vi][lv], pm, max_tokens=64, rng=rng)
                        stat_acc[lv].append({k: st[k] for k in ("mean", "std", "p5", "p50", "p95", "mean_l2", "pct_dead_channels", "pct_near_zero")})
                        if len(tok_acc[lv]) < 32:
                            tok_acc[lv].append(st["sample_tokens"])
                        gvec_acc[lv].append(st["global_vec"])
                        snr = compute_level_snr(per_view_feats[vi][lv], pm, gb_rs, (nh, nw))
                        if snr is not None:
                            (snr_cd if is_dense else snr_ab)[lv].append(snr)

                    # SPM / DINOv2 ratio (P2..P4) — gère le batch B=2 ET deux appels séparés
                    if captured_spm:
                        spm_idx = 0 if len(captured_spm) == 1 else min(vi, len(captured_spm) - 1)
                        spm_t = captured_spm[spm_idx]
                        bi = min(vi, spm_t[0].shape[0] - 1) if len(captured_spm) == 1 else 0
                        for li, lv_nm in enumerate(("p2", "p3", "p4")):
                            if captured_lat[lv_nm]:
                                l_idx = 0 if len(captured_lat[lv_nm]) == 1 else min(vi, len(captured_lat[lv_nm]) - 1)
                                lat_t = captured_lat[lv_nm][l_idx]
                                l_bi = min(vi, lat_t.shape[0] - 1) if len(captured_lat[lv_nm]) == 1 else 0
                                d_n = float(lat_t[l_bi].float().norm().item())
                                s_n = float(spm_t[li][bi].float().norm().item())
                                if d_n > 1e-8:
                                    spm_ratio[lv_nm].append(s_n / d_n)

                    # Assignation GT & Rappel RPN (P2..P6)
                    if len(gb_rs) > 0:
                        lv_rpn = assign_boxes_to_fpn_levels(gb_rs, min_level=2, max_level=6)
                        lv_roi = assign_boxes_to_fpn_levels(gb_rs, min_level=2, max_level=5)
                        for k_i in lv_roi:
                            gt_roi_cnt[f"p{int(k_i)}"] += 1
                        props_v = captured_props[vi] if vi < len(captured_props) else np.zeros((0, 4), dtype=np.float32)
                        ious = _box_iou_np(gb_rs, props_v).max(axis=1) if len(props_v) > 0 else np.zeros((len(gb_rs),), dtype=np.float32)
                        for k_i, biou in zip(lv_rpn, ious):
                            lk = f"p{int(k_i)}"
                            gt_rpn_cnt[lk] += 1
                            rpn_hit020[lk] += int(biou >= 0.20)
                            rpn_hit050[lk] += int(biou >= 0.50)

                    # Répartition TP / FP / FN & Δlogit SymRoI-XAttn par niveau (P2..P5)
                    item = outs_by_id.get(iid)
                    if item is not None:
                        inst = item["instances"].to("cpu")
                        pb = inst.pred_boxes.tensor.float().numpy() if len(inst) > 0 else np.zeros((0, 4), dtype=np.float32)
                        ps = inst.scores.float().numpy() if len(inst) > 0 else np.zeros((0,), dtype=np.float32)
                        mt = match_preds_to_gt_froc(pb, ps, gb_orig, tg.get("is_cancers", []), score_thresh=score_thr, iou_thr=0.20)
                        for pi in mt["tp_indices"]:
                            b_rs = mt["pred_boxes_kept"][pi:pi + 1] * np.array([sx, sy, sx, sy], dtype=np.float32)
                            tp_cnt[f"p{int(assign_boxes_to_fpn_levels(b_rs, 2, 5)[0])}"] += 1
                        for pi in mt["fp_indices"]:
                            b_rs = mt["pred_boxes_kept"][pi:pi + 1] * np.array([sx, sy, sx, sy], dtype=np.float32)
                            fp_cnt[f"p{int(assign_boxes_to_fpn_levels(b_rs, 2, 5)[0])}"] += 1
                        for gi, matched in enumerate(mt["matched_gt_mask"]):
                            if not matched:
                                fn_cnt[f"p{int(assign_boxes_to_fpn_levels(gb_rs[gi:gi + 1], 2, 5)[0])}"] += 1

                        xd = ((item.get("attention") or {}).get("xattn"))
                        if xd is not None and len(xd["roi_boxes_rs"]) > 0:
                            rlv = assign_boxes_to_fpn_levels(xd["roi_boxes_rs"].numpy(), min_level=2, max_level=5)
                            ds_np = np.abs(xd["delta_s"].numpy())
                            for k_i, dv in zip(rlv, ds_np):
                                dlogit_by_lvl[f"p{int(k_i)}"].append(float(dv))

                if idx % 100 == 0 or idx == len(val_pairs):
                    print(f"[FPN Audit Forward] {idx}/{len(val_pairs)} | {time.perf_counter() - t0:.1f}s", flush=True)
    finally:
        for h in hooks:
            h.remove()

    # Cosine similarity inter-niveaux
    inter_cos: Dict[str, Optional[float]] = {}
    for a, b in (("p2", "p3"), ("p3", "p4"), ("p4", "p5"), ("p5", "p6")):
        if gvec_acc[a] and gvec_acc[b]:
            va, vb = np.mean(gvec_acc[a], axis=0), np.mean(gvec_acc[b], axis=0)
            na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
            inter_cos[f"{a}_{b}"] = round(float(np.dot(va, vb) / (na * nb)), 4) if (na > 1e-8 and nb > 1e-8) else None
        else:
            inter_cos[f"{a}_{b}"] = None

    # 2. Sondage Gradients (RPN vs ROI) — gèle le backbone DINOv2 (LP) pour rester léger en VRAM (<8 Go)
    if hasattr(model, "configure_training_stage"):
        model.configure_training_stage(1)
    grad_pairs = _select_stratified_pairs([p for p in val_pairs if p.get("n_supervised", 0) > 0], grad_n_pairs)
    grad_ds = IpsilateralPairDataset16Bit(
        grad_pairs, search_dirs, is_train=True, min_sizes=(min_t,), max_size=max_t,
        flip_prob=0.0, vflip_cc_prob=0.0, rotate_prob=0.0, photometric_prob=0.0, skin_erosion_frac=erode,
    )
    grad_loader = DataLoader(grad_ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=pair_collate_fn)
    grad_info = measure_fpn_gradient_norms(model, grad_loader, n_pairs=len(grad_pairs), amp_enabled=amp_enabled, amp_dtype=amp_dtype)

    # 3. Ablation causale P_k = 0
    ab_pairs = _select_stratified_pairs(val_pairs, ablation_max_pairs) if ablation_max_pairs > 0 else val_pairs
    ab_ds = IpsilateralPairDataset16Bit(ab_pairs, search_dirs, is_train=False, min_sizes=(min_t,), max_size=max_t, skin_erosion_frac=erode)
    ab_loader = DataLoader(ab_ds, batch_size=1, shuffle=False, num_workers=nw, collate_fn=pair_collate_fn)
    base_ab_cl, ab_rows = run_causal_level_ablation(model, ab_pairs, ab_loader, amp_enabled=amp_enabled, amp_dtype=amp_dtype)

    levels_table: List[Dict[str, Any]] = []
    for lv in FPN_LEVELS:
        sa = stat_acc[lv]
        erank = compute_effective_rank(np.concatenate(tok_acc[lv], axis=0)) if tok_acc[lv] else 0.0
        gi = (grad_info.get("levels") or {}).get(lv, {})
        levels_table.append({
            "Level": lv.upper(),
            "mean": round(float(np.mean([r["mean"] for r in sa])), 4) if sa else 0.0,
            "std": round(float(np.mean([r["std"] for r in sa])), 4) if sa else 0.0,
            "p5": round(float(np.mean([r["p5"] for r in sa])), 4) if sa else 0.0,
            "p50": round(float(np.mean([r["p50"] for r in sa])), 4) if sa else 0.0,
            "p95": round(float(np.mean([r["p95"] for r in sa])), 4) if sa else 0.0,
            "mean_l2": round(float(np.mean([r["mean_l2"] for r in sa])), 4) if sa else 0.0,
            "pct_dead_ch": round(float(np.mean([r["pct_dead_channels"] for r in sa])), 2) if sa else 0.0,
            "erank": round(erank, 2),
            "snr_ab": round(float(np.mean(snr_ab[lv])), 3) if snr_ab[lv] else None,
            "snr_cd": round(float(np.mean(snr_cd[lv])), 3) if snr_cd[lv] else None,
            "spm_over_dino": round(float(np.mean(spm_ratio[lv])), 3) if lv in spm_ratio and spm_ratio[lv] else None,
            "grad_rpn_l2": gi.get("grad_rpn_l2", 0.0),
            "grad_roi_l2": gi.get("grad_roi_l2", 0.0),
            "n_gt_roi": int(gt_roi_cnt[lv]),
            "n_gt_rpn": int(gt_rpn_cnt[lv]),
            "rpn_recall_020": round(float(rpn_hit020[lv] / gt_rpn_cnt[lv]), 4) if gt_rpn_cnt[lv] > 0 else None,
            "rpn_recall_050": round(float(rpn_hit050[lv] / gt_rpn_cnt[lv]), 4) if gt_rpn_cnt[lv] > 0 else None,
            "n_tp": int(tp_cnt[lv]),
            "n_fp": int(fp_cnt[lv]),
            "n_fn": int(fn_cnt[lv]),
            "xattn_abs_dlogit": round(float(np.mean(dlogit_by_lvl[lv])), 4) if dlogit_by_lvl[lv] else None,
        })

    audit_doc = {
        "schema": "sym_roi_xattn_val_fpn_audit_v1",
        "checkpoint": ckpt_name,
        "score_thresh_used": round(score_thr, 4),
        "n_val_pairs": len(val_pairs),
        "n_grad_pairs": grad_info["n_pairs"],
        "n_ablation_pairs": len(ab_pairs),
        "base_ablation_clinical": base_ab_cl,
        "inter_level_cosine": inter_cos,
        "gates": _extract_gate_values(model),
        "weight_grads": grad_info["weight_grads"],
        "levels_table": levels_table,
        "ablation_rows": ab_rows,
    }
    _atomic_write_json(rep_dir / "sym_roi_xattn_val_fpn_audit.json", audit_doc)
    _atomic_write_csv(pd.DataFrame(levels_table), rep_dir / "sym_roi_xattn_val_fpn_levels.csv")
    _atomic_write_csv(pd.DataFrame(ab_rows), rep_dir / "sym_roi_xattn_val_fpn_ablation.csv")
    fig_path = plot_fpn_audit_300dpi(audit_doc, fig_dir / "fpn_audit_val_300dpi.png")
    print(f"✅ Audit FPN Val terminé → {rep_dir / 'sym_roi_xattn_val_fpn_audit.json'} | Figure : {fig_path}", flush=True)
    return audit_doc
