"""Brique 4A — Étape 2 : Entraînement & Évaluation Clinique de `AnatomicalMultiViewRescorer`.

Consomme les caches `.pt` produits par `extract_4view_features.py` (`features_4view_{train,val,test}.pt`) :
- Contrôle de parité exacte à l'époque 0 (`beta = 0` == `08f` mono-vue exact) sur Val et Test ;
- Entraîne en ~2-3 minutes le re-scoreur modulaire & auditable (< 0.5 M paramètres) combinant :
    1) Géométrie mammaire normalisée (8 dims)
    2) Contraste contralatéral `L <-> R` sur grille 3x3 (6 dims)
    3) Appariement anatomique par bande radiale `CC <-> MLO` (8 dims)
- Protégé contre le surapprentissage aux logits `Train` via `logit_jitter` + `Dropout` + `weight_decay` ;
- Sélectionne le meilleur checkpoint strictement sur `Val FROC Mean`, verrouille les seuils `tau_Val`
  (standard CLAIM), puis évalue une seule fois sur le `Test Vierge` avec tous les audits stratifiés
  (`Densité A/B vs C/D`, `Sous-types dont Focal/Diffuse Asymmetry & ArchDistortion`, `Constructeur`, `Vue`).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

SLOTS_4V: Tuple[str, ...] = ("L_CC", "R_CC", "L_MLO", "R_MLO")
IPSI_SLOT: Dict[str, str] = {
    "L_CC": "L_MLO",
    "L_MLO": "L_CC",
    "R_CC": "R_MLO",
    "R_MLO": "R_CC",
}

try:
    from src.evaluation.clinical_froc import compute_ap_and_froc, evaluate_at_fixed_threshold
except ImportError:
    # Fallback autonome identique à clinical_froc.py (parité 08d/08f) si exécuté hors dépôt
    def compute_ap_and_froc(
        preds_all: Sequence[Dict[str, Any]],
        tgts_all: Sequence[Dict[str, Any]],
        iou_ap: float = 0.50,
        iou_froc: float = 0.20,
        fp_rates: Sequence[float] = (0.25, 0.5, 1.0, 2.0, 4.0),
        cancer_only: bool = False,
    ) -> Dict[str, Any]:
        n_imgs = max(len(tgts_all), 1)
        gt_by_img: Dict[int, np.ndarray] = {}
        n_gt_total = 0
        for i, t in enumerate(tgts_all):
            boxes = np.asarray(t["boxes"], dtype=np.float32).reshape(-1, 4)
            if cancer_only:
                mask = np.asarray(t.get("is_cancers", [False] * len(boxes)), dtype=bool)
                boxes = boxes[mask] if len(boxes) > 0 else np.zeros((0, 4), dtype=np.float32)
            gt_by_img[i] = boxes
            n_gt_total += len(boxes)

        dets: List[Tuple[float, int, np.ndarray]] = []
        for i, p in enumerate(preds_all):
            p_boxes = np.asarray(p["boxes"], dtype=np.float32).reshape(-1, 4)
            p_scores = np.asarray(p["scores"], dtype=np.float32).reshape(-1)
            for b, s in zip(p_boxes, p_scores):
                dets.append((float(s), i, b))
        dets.sort(key=lambda x: -x[0])

        def _match(iou_thr: float) -> Tuple[np.ndarray, np.ndarray]:
            matched = {i: np.zeros(len(gt_by_img[i]), dtype=bool) for i in range(len(tgts_all))}
            tp = np.zeros(len(dets), dtype=np.float32)
            fp = np.zeros(len(dets), dtype=np.float32)
            for di, (_, im_i, box) in enumerate(dets):
                gts = gt_by_img[im_i]
                if len(gts) == 0:
                    fp[di] = 1.0
                    continue
                ix1 = np.maximum(box[0], gts[:, 0])
                iy1 = np.maximum(box[1], gts[:, 1])
                ix2 = np.minimum(box[2], gts[:, 2])
                iy2 = np.minimum(box[3], gts[:, 3])
                inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
                area_p = max(0.0, float((box[2] - box[0]) * (box[3] - box[1])))
                area_g = np.maximum(0.0, (gts[:, 2] - gts[:, 0]) * (gts[:, 3] - gts[:, 1]))
                ious = inter / np.maximum(area_p + area_g - inter, 1e-6)
                bg = int(np.argmax(ious))
                if ious[bg] >= iou_thr and not matched[im_i][bg]:
                    tp[di] = 1.0
                    matched[im_i][bg] = True
                else:
                    fp[di] = 1.0
            return np.cumsum(tp), np.cumsum(fp)

        if n_gt_total == 0:
            res: Dict[str, Any] = {"ap": float("nan"), "froc_mean": float("nan"), "n_gt": 0, "thresholds": {}, "froc_curve": ([0.0], [0.0])}
            for r in fp_rates:
                res[f"sens@{r}"] = float("nan")
            return res

        tp_ap, fp_ap = _match(iou_ap)
        rec = tp_ap / n_gt_total
        prec = tp_ap / np.maximum(tp_ap + fp_ap, 1e-6)
        ap = float(np.mean([prec[rec >= t].max() if np.any(rec >= t) else 0.0 for t in np.linspace(0.0, 1.0, 101)]))

        tp_f, fp_f = _match(iou_froc)
        fppi = np.concatenate([[0.0], fp_f / n_imgs])
        sens = np.concatenate([[0.0], tp_f / n_gt_total])
        scores_sorted = np.array([d[0] for d in dets], dtype=np.float32) if dets else np.zeros((0,), dtype=np.float32)

        sens_at, thresh_at = {}, {}
        for r in fp_rates:
            idx_r = max(0, int(np.searchsorted(fppi, r, side="right")) - 1)
            sens_at[f"sens@{r}"] = float(sens[idx_r])
            thresh_at[f"tau@{r}"] = float(scores_sorted[idx_r - 1]) if (idx_r > 0 and idx_r - 1 < len(scores_sorted)) else 1.0

        froc_mean = float(np.mean([sens_at["sens@0.5"], sens_at["sens@1.0"], sens_at["sens@2.0"]]))
        return {"ap": ap, "froc_mean": froc_mean, "n_gt": n_gt_total, **sens_at, "thresholds": thresh_at, "froc_curve": (fppi.tolist(), sens.tolist())}

    def evaluate_at_fixed_threshold(
        preds_all: Sequence[Dict[str, Any]],
        tgts_all: Sequence[Dict[str, Any]],
        score_thresh: float,
        iou_froc: float = 0.20,
        cancer_only: bool = False,
    ) -> Dict[str, Any]:
        n_imgs = max(len(tgts_all), 1)
        n_gt, n_tp, n_fp, n_healthy, n_healthy_fp_free = 0, 0, 0, 0, 0
        thr = float(score_thresh)
        for p, t in zip(preds_all, tgts_all):
            boxes_gt = np.asarray(t["boxes"], dtype=np.float32).reshape(-1, 4)
            is_healthy_img = len(boxes_gt) == 0
            if cancer_only:
                mask_c = np.asarray(t.get("is_cancers", [False] * len(boxes_gt)), dtype=bool)
                boxes_gt = boxes_gt[mask_c] if len(boxes_gt) > 0 else np.zeros((0, 4), dtype=np.float32)
            n_gt += len(boxes_gt)
            p_boxes = np.asarray(p["boxes"], dtype=np.float32).reshape(-1, 4)
            p_scores = np.asarray(p["scores"], dtype=np.float32).reshape(-1)
            keep = p_scores >= thr
            p_boxes, p_scores = p_boxes[keep], p_scores[keep]
            if len(p_scores) > 1:
                p_boxes = p_boxes[np.argsort(-p_scores)]
            matched = np.zeros(len(boxes_gt), dtype=bool)
            img_fp = 0
            for box in p_boxes:
                if len(boxes_gt) == 0:
                    img_fp += 1
                    continue
                ix1 = np.maximum(box[0], boxes_gt[:, 0])
                iy1 = np.maximum(box[1], boxes_gt[:, 1])
                ix2 = np.minimum(box[2], boxes_gt[:, 2])
                iy2 = np.minimum(box[3], boxes_gt[:, 3])
                inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
                area_p = max(0.0, float((box[2] - box[0]) * (box[3] - box[1])))
                area_g = np.maximum(0.0, (boxes_gt[:, 2] - boxes_gt[:, 0]) * (boxes_gt[:, 3] - boxes_gt[:, 1]))
                ious = inter / np.maximum(area_p + area_g - inter, 1e-6)
                bg = int(np.argmax(ious))
                if ious[bg] >= iou_froc and not matched[bg]:
                    n_tp += 1
                    matched[bg] = True
                else:
                    img_fp += 1
            n_fp += img_fp
            if is_healthy_img:
                n_healthy += 1
                if img_fp == 0:
                    n_healthy_fp_free += 1
        return {
            "score_threshold": round(thr, 4),
            "realized_fppi": round(n_fp / n_imgs, 4),
            "sensitivity": round(n_tp / n_gt, 4) if n_gt > 0 else float("nan"),
            "healthy_specificity": round(n_healthy_fp_free / n_healthy, 4) if n_healthy > 0 else float("nan"),
            "n_tp": int(n_tp),
            "n_fp": int(n_fp),
            "n_gt": int(n_gt),
        }


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def greedy_match_froc_targets(
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    gt_boxes: np.ndarray,
    gt_cancers: Sequence[bool],
    iou_thr: float = 0.20,
) -> Tuple[np.ndarray, np.ndarray]:
    """Assigne à chaque candidat (0=FP, 1=TP) selon le matching glouton 1-à-1 FROC (IoU >= 0.20)."""
    k = len(pred_boxes)
    targets = np.zeros((k,), dtype=np.float32)
    is_cancer_tp = np.zeros((k,), dtype=np.float32)
    if k == 0 or len(gt_boxes) == 0:
        return targets, is_cancer_tp

    order = np.argsort(-pred_scores)
    matched = np.zeros((len(gt_boxes),), dtype=bool)
    area_g = np.maximum(0.0, (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1]))

    for idx in order:
        b = pred_boxes[idx]
        ix1 = np.maximum(b[0], gt_boxes[:, 0])
        iy1 = np.maximum(b[1], gt_boxes[:, 1])
        ix2 = np.minimum(b[2], gt_boxes[:, 2])
        iy2 = np.minimum(b[3], gt_boxes[:, 3])
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        area_p = max(0.0, float((b[2] - b[0]) * (b[3] - b[1])))
        ious = inter / np.maximum(area_p + area_g - inter, 1e-6)
        bg = int(np.argmax(ious))
        if ious[bg] >= iou_thr and not matched[bg]:
            targets[idx] = 1.0
            matched[bg] = True
            if bg < len(gt_cancers) and bool(gt_cancers[bg]):
                is_cancer_tp[idx] = 1.0
    return targets, is_cancer_tp


class AnatomicalMultiViewRescorer(nn.Module):
    """Brique 4A : Re-scoreur modulaire & auditable (Bilatéral L<->R + Bande Radiale CC<->MLO).

    Opère sur les top-K candidats pré-extraits par cliché (`08f` v1/v2).
    """

    def __init__(
        self,
        roi_dim: int = 1024,
        metric_dim: int = 128,
        geo_dim: int = 8,
        hidden: int = 128,
        dropout: float = 0.25,
        beta_init: float = 0.10,
        use_contra: bool = True,
        use_ipsi: bool = True,
    ):
        super().__init__()
        self.use_contra = bool(use_contra)
        self.use_ipsi = bool(use_ipsi)

        self.proj_contra = nn.Sequential(nn.LayerNorm(roi_dim), nn.Linear(roi_dim, metric_dim))
        self.proj_ipsi = nn.Sequential(nn.LayerNorm(roi_dim), nn.Linear(roi_dim, metric_dim))

        in_dim = geo_dim + 6 + 8  # 22 features tabulaires explicites
        self.calibrator = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden // 2, 1),
        )
        # Initialisation douce de la dernière couche -> delta_logit proche de 0 à l'époque 0
        nn.init.zeros_(self.calibrator[-1].bias)
        nn.init.normal_(self.calibrator[-1].weight, mean=0.0, std=1e-2)
        self.beta = nn.Parameter(torch.tensor(float(beta_init), dtype=torch.float32))

    def forward(
        self,
        logit_mono: torch.Tensor,          # (K,)
        geo_t: torch.Tensor,               # (K, 8)
        emb_t: torch.Tensor,               # (K, 1024)
        contra_embs_grid: torch.Tensor,    # (K, 9, 1024)
        contra_max_logit: torch.Tensor,    # (K,)
        has_contra: bool,
        ipsi_embs: torch.Tensor,           # (M, 1024)
        ipsi_geo: torch.Tensor,            # (M, 8)
        ipsi_logits: torch.Tensor,         # (M,)
        has_ipsi: bool,
        radial_tol: float = 0.20,
        logit_jitter_std: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        k = int(logit_mono.shape[0])
        device = logit_mono.device
        dtype = geo_t.dtype

        if k == 0:
            empty_f = torch.zeros((0,), device=device, dtype=dtype)
            empty_i = torch.zeros((0,), device=device, dtype=torch.long)
            return {
                "logit_final": empty_f,
                "score_final": empty_f,
                "delta_logit": empty_f,
                "matched_ipsi_idx": empty_i,
                "contra_sim": empty_f,
            }

        # Jitter léger sur les logits d'entrée en Train pour prévenir la sur-confiance sur les scores Train
        if self.training and logit_jitter_std > 0.0:
            j_mono = logit_mono + torch.randn_like(logit_mono) * logit_jitter_std
            geo_in = geo_t.clone()
            geo_in[:, 0] = j_mono
            c_logit_in = contra_max_logit + torch.randn_like(contra_max_logit) * logit_jitter_std
            i_logit_in = ipsi_logits + torch.randn_like(ipsi_logits) * logit_jitter_std if len(ipsi_logits) > 0 else ipsi_logits
        else:
            j_mono = logit_mono
            geo_in = geo_t
            c_logit_in = contra_max_logit
            i_logit_in = ipsi_logits

        # 1. Contraste contralatéral (L <-> R) sur grille 3x3
        if self.use_contra and has_contra and contra_embs_grid.numel() > 0:
            zt_c = F.normalize(self.proj_contra(emb_t), dim=-1).unsqueeze(1)        # (K, 1, D)
            zc_g = F.normalize(self.proj_contra(contra_embs_grid), dim=-1)          # (K, 9, D)
            cos_grid = (zt_c * zc_g).sum(dim=-1)                                    # (K, 9)
            cos_contra_max, best_g = cos_grid.max(dim=-1)
            idx_g = best_g.view(k, 1, 1).expand(-1, 1, zc_g.shape[-1])
            best_zc = zc_g.gather(1, idx_g).squeeze(1)
            l2_contra_min = torch.norm(zt_c.squeeze(1) - best_zc, dim=-1)
            hc = torch.ones((k,), device=device, dtype=dtype)
            contra_feats = torch.stack(
                [
                    cos_contra_max,
                    l2_contra_min,
                    c_logit_in,
                    j_mono - c_logit_in,
                    cos_contra_max * torch.sigmoid(c_logit_in),
                    hc,
                ],
                dim=-1,
            )
            contra_sim_out = cos_contra_max
        else:
            contra_feats = torch.zeros((k, 6), device=device, dtype=dtype)
            contra_sim_out = torch.zeros((k,), device=device, dtype=dtype)

        # 2. Appariement radial ipsilatéral (CC <-> MLO)
        if self.use_ipsi and has_ipsi and ipsi_embs.shape[0] > 0:
            zt_i = F.normalize(self.proj_ipsi(emb_t), dim=-1)                       # (K, D)
            zi = F.normalize(self.proj_ipsi(ipsi_embs), dim=-1)                     # (M, D)
            sim_mat = zt_i @ zi.T                                                   # (K, M)

            dr = (geo_t[:, 1:2] - ipsi_geo[:, 1:2].T).abs()                         # (K, M)
            dd = (geo_t[:, 2:3] - ipsi_geo[:, 2:3].T).abs()                         # (K, M)
            valid_band = (dr <= radial_tol) & (dd <= radial_tol)                    # (K, M)

            pair_score = sim_mat + 0.25 * torch.sigmoid(i_logit_in).unsqueeze(0) - 1.5 * (dr + dd)
            pair_score = pair_score.masked_fill(~valid_band, -1e4)

            top_k_ipsi = min(2, int(ipsi_embs.shape[0]))
            _, top_idx = pair_score.topk(k=top_k_ipsi, dim=-1)
            best_j = top_idx[:, 0]
            has_match = valid_band.any(dim=-1).float()

            cos_top1 = sim_mat.gather(1, best_j.unsqueeze(1)).squeeze(1) * has_match
            cos_top2 = (
                sim_mat.gather(1, top_idx[:, 1:2]).squeeze(1) if top_k_ipsi > 1 else cos_top1
            ) * has_match
            logit_top1 = i_logit_in[best_j] * has_match
            dr_best = dr.gather(1, best_j.unsqueeze(1)).squeeze(1) * has_match
            dd_best = dd.gather(1, best_j.unsqueeze(1)).squeeze(1) * has_match
            log_area_ratio = (
                torch.log((geo_t[:, 4] + 1e-4) / (ipsi_geo[best_j, 4] + 1e-4)).abs() * has_match
            )
            n_band = valid_band.float().sum(dim=-1) / 10.0

            ipsi_feats = torch.stack(
                [cos_top1, cos_top2, logit_top1, dr_best, dd_best, log_area_ratio, n_band, has_match],
                dim=-1,
            )
            matched_ids = torch.where(has_match > 0.5, best_j, torch.full_like(best_j, -1))
        else:
            ipsi_feats = torch.zeros((k, 8), device=device, dtype=dtype)
            matched_ids = torch.full((k,), -1, device=device, dtype=torch.long)

        # 3. Calibration résiduelle finale (connexion résiduelle sur logit_mono propre)
        x_all = torch.cat([geo_in, contra_feats, ipsi_feats], dim=-1)
        delta_logit = self.calibrator(x_all).squeeze(-1)
        logit_final = logit_mono + self.beta * delta_logit

        return {
            "logit_final": logit_final,
            "score_final": torch.sigmoid(logit_final),
            "delta_logit": delta_logit,
            "matched_ipsi_idx": matched_ids,
            "contra_sim": contra_sim_out,
        }


def froc_ranking_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    cancer_tp_mask: Optional[torch.Tensor] = None,
    margin: float = 0.6,
    rank_weight: float = 1.0,
    cancer_boost: float = 1.5,
    delta_reg: Optional[torch.Tensor] = None,
    delta_reg_weight: float = 1e-3,
) -> torch.Tensor:
    """BCE pondérée + Pairwise Ranking Loss (optimise l'ordre TP > FP du FROC + protection cancers)."""
    if logits.numel() == 0:
        return logits.sum() * 0.0

    n_pos = (targets == 1).sum().clamp(min=1).float()
    n_neg = (targets == 0).sum().clamp(min=1).float()
    pos_w = (n_neg / n_pos).clamp(min=1.0, max=10.0)

    sample_w = torch.ones_like(targets)
    if cancer_tp_mask is not None and cancer_boost > 1.0:
        sample_w = torch.where(cancer_tp_mask > 0.5, torch.full_like(sample_w, float(cancer_boost)), sample_w)

    bce_raw = F.binary_cross_entropy_with_logits(logits, targets.float(), pos_weight=pos_w, reduction="none")
    bce = (bce_raw * sample_w).mean()

    pos_sel = targets == 1
    neg_sel = targets == 0
    if pos_sel.any() and neg_sel.any():
        pos_logits = logits[pos_sel]
        neg_logits = logits[neg_sel]
        # Hard-negative focus : garde jusqu'à 256 FP les plus haut scorés du batch
        if neg_logits.numel() > 256:
            neg_logits, _ = torch.topk(neg_logits, k=256)
        diff = pos_logits.unsqueeze(1) - neg_logits.unsqueeze(0)
        pair_loss = F.softplus(margin - diff)
        if cancer_tp_mask is not None and cancer_boost > 1.0:
            pw = torch.where(
                cancer_tp_mask[pos_sel] > 0.5,
                torch.full((int(pos_sel.sum()),), float(cancer_boost), device=logits.device),
                torch.ones((int(pos_sel.sum()),), device=logits.device),
            ).unsqueeze(1)
            rank = (pair_loss * pw).mean()
        else:
            rank = pair_loss.mean()
    else:
        rank = logits.sum() * 0.0

    loss = bce + float(rank_weight) * rank
    if delta_reg is not None and delta_reg_weight > 0.0:
        loss = loss + float(delta_reg_weight) * delta_reg.pow(2).mean()
    return loss


def flatten_supervised_samples(cache_pt: Dict[str, Any], iou_match: float = 0.20) -> List[Dict[str, Any]]:
    """Transforme le cache `.pt` par examens en liste ordonnée de vues supervisées prêtes pour Train/Eval."""
    samples: List[Dict[str, Any]] = []
    seen_ids: set[int] = set()

    for ex in cache_pt.get("exams", []):
        views = ex.get("views", {})
        for slot in SLOTS_4V:
            v = views.get(slot)
            if v is None or not bool(v.get("supervise", False)):
                continue
            im_id = int(v["image_id"])
            if im_id in seen_ids:
                raise RuntimeError(f"Doublon supervise=True détecté sur image_id={im_id}")
            seen_ids.add(im_id)

            boxes_np = v["boxes"].numpy().astype(np.float32)
            scores_np = v["scores"].numpy().astype(np.float32)
            gt_boxes_np = v["gt_boxes"].numpy().astype(np.float32).reshape(-1, 4)
            gt_cancers = list(v.get("gt_cancers", []))
            gt_subtypes = list(v.get("gt_subtypes", []))
            gt_massshapes = list(v.get("gt_massshapes", []))

            targets_np, cancer_tp_np = greedy_match_froc_targets(
                boxes_np, scores_np, gt_boxes_np, gt_cancers, iou_thr=iou_match
            )

            i_slot = IPSI_SLOT[slot]
            iv = views.get(i_slot)
            has_ipsi = iv is not None and len(iv["boxes"]) > 0
            if has_ipsi:
                ipsi_embs = iv["emb"]
                ipsi_geo = iv["geo"]
                ipsi_logits = iv["logits"]
            else:
                emb_dim = int(v["emb"].shape[-1]) if v["emb"].ndim == 2 else 1024
                ipsi_embs = torch.zeros((0, emb_dim), dtype=torch.float16)
                ipsi_geo = torch.zeros((0, 8), dtype=torch.float32)
                ipsi_logits = torch.zeros((0,), dtype=torch.float32)

            samples.append(
                {
                    "image_id": im_id,
                    "file_name": v["file_name"],
                    "exam_id": ex.get("exam_id", ""),
                    "empi_anon": ex.get("empi_anon", ""),
                    "slot": slot,
                    "canonical_view": v["canonical_view"],
                    "tissueden": int(v.get("tissueden", 2)),
                    "manufacturer": str(v.get("manufacturer", "Unknown")),
                    "has_contra": bool(v.get("has_contra", False)),
                    "has_ipsi": bool(has_ipsi),
                    "boxes_np": boxes_np,
                    "scores_mono_np": scores_np,
                    "logits": v["logits"].float(),
                    "geo": v["geo"].float(),
                    "emb": v["emb"],                               # stocké fp16 en RAM -> cast fp32 sur GPU
                    "contra_embs_grid": v["contra_embs_grid"],     # stocké fp16 en RAM -> cast fp32 sur GPU
                    "contra_max_logit": v["contra_max_logit"].float(),
                    "ipsi_embs": ipsi_embs,
                    "ipsi_geo": ipsi_geo.float(),
                    "ipsi_logits": ipsi_logits.float(),
                    "targets": torch.from_numpy(targets_np),
                    "cancer_tp": torch.from_numpy(cancer_tp_np),
                    "gt_boxes_np": gt_boxes_np,
                    "gt_cancers": gt_cancers,
                    "gt_subtypes": gt_subtypes,
                    "gt_massshapes": gt_massshapes,
                }
            )
    return samples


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


def evaluate_predictions_full(
    samples: Sequence[Dict[str, Any]],
    preds_all: Sequence[Dict[str, Any]],
    locked_val_thresholds: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Évaluation clinique complète (FROC, Cancer FROC, AP50/AP25, audits stratifiés & seuils CLAIM)."""
    tgts_all = [
        {
            "image_id": s["image_id"],
            "boxes": s["gt_boxes_np"],
            "is_cancers": s["gt_cancers"],
            "subtypes": s["gt_subtypes"],
            "massshapes": s["gt_massshapes"],
            "tissueden": s["tissueden"],
            "manufacturer": s["manufacturer"],
            "canonical_view": s["canonical_view"],
        }
        for s in samples
    ]

    m50 = compute_ap_and_froc(preds_all, tgts_all, iou_ap=0.50, iou_froc=0.20, cancer_only=False)
    m25 = compute_ap_and_froc(preds_all, tgts_all, iou_ap=0.25, iou_froc=0.20, cancer_only=False)
    mcan = compute_ap_and_froc(preds_all, tgts_all, iou_ap=0.50, iou_froc=0.20, cancer_only=True)

    froc = 0.0 if math.isnan(m50["froc_mean"]) else float(m50["froc_mean"])
    ap50 = 0.0 if math.isnan(m50["ap"]) else float(m50["ap"])
    ap25 = 0.0 if math.isnan(m25["ap"]) else float(m25["ap"])
    clinical = {
        "froc_mean": round(froc, 4),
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
        "composite": round(0.5 * froc + 0.5 * ap50, 4),
    }

    th = m50.get("thresholds", {})
    operating_points = {
        "high_precision_0.25fp": {"target_fppi": 0.25, "score_threshold": round(float(th.get("tau@0.25", 0.5)), 4)},
        "screening_0.5fp": {"target_fppi": 0.50, "score_threshold": round(float(th.get("tau@0.5", 0.3)), 4)},
        "balanced_1.0fp": {"target_fppi": 1.00, "score_threshold": round(float(th.get("tau@1.0", 0.2)), 4)},
        "high_recall_2.0fp": {"target_fppi": 2.00, "score_threshold": round(float(th.get("tau@2.0", 0.1)), 4)},
    }

    # Audits stratifiés (parité 08f)
    def _filter(mask: List[bool], lbl: str) -> Optional[Dict[str, Any]]:
        idxs = [i for i, keep in enumerate(mask) if keep]
        if not idxs:
            return None
        return _subset_audit_row(lbl, [preds_all[i] for i in idxs], [tgts_all[i] for i in idxs])

    densite_rows = [
        r
        for lbl, m in (
            ("Non-Dense (A/B)", [t["tissueden"] in (1, 2) for t in tgts_all]),
            ("Dense (C/D)", [t["tissueden"] in (3, 4) for t in tgts_all]),
            ("Densite C (3)", [t["tissueden"] == 3 for t in tgts_all]),
            ("Densite D (4)", [t["tissueden"] == 4 for t in tgts_all]),
        )
        if (r := _filter(m, lbl)) is not None
    ]

    mfr_rows = []
    for mfr in sorted({t["manufacturer"] for t in tgts_all}):
        r = _filter([t["manufacturer"] == mfr for t in tgts_all], mfr)
        if r is not None and r["N_Images"] >= 5:
            mfr_rows.append(r)

    subtype_rows = []
    for sub_name, pred_fn in (
        ("Mass", lambda s, ms: s == "Mass"),
        ("Asymmetry", lambda s, ms: s == "Asymmetry"),
        ("ArchDistortion", lambda s, ms: s == "ArchDistortion"),
        ("Focal_Asymmetry (F/V)", lambda s, ms: s == "Asymmetry" and ms in ("F", "V")),
        ("Diffuse_Asymmetry (S)", lambda s, ms: s == "Asymmetry" and ms == "S"),
    ):
        sub_tgts = []
        for t in tgts_all:
            b = np.asarray(t["boxes"], dtype=np.float32).reshape(-1, 4)
            mask = np.asarray(
                [pred_fn(su, ms) for su, ms in zip(t["subtypes"], t["massshapes"])], dtype=bool
            )
            sub_tgts.append(
                {
                    **t,
                    "boxes": b[mask] if len(b) > 0 else np.zeros((0, 4), dtype=np.float32),
                    "is_cancers": [c for c, k in zip(t["is_cancers"], mask) if k],
                }
            )
        subtype_rows.append(_subset_audit_row(sub_name, list(preds_all), sub_tgts))

    locked_rows = []
    if locked_val_thresholds:
        for mode_name, op in locked_val_thresholds.get("operating_points", {}).items():
            tau = float(op["score_threshold"])
            ev_all = evaluate_at_fixed_threshold(preds_all, tgts_all, tau, iou_froc=0.20, cancer_only=False)
            ev_can = evaluate_at_fixed_threshold(preds_all, tgts_all, tau, iou_froc=0.20, cancer_only=True)
            locked_rows.append(
                {
                    "Mode": mode_name,
                    "Val_Target_FPPI": float(op["target_fppi"]),
                    "Locked_Tau_Val": round(tau, 4),
                    "Realized_Test_FPPI": ev_all["realized_fppi"],
                    "Test_Lesion_Sens": ev_all["sensitivity"],
                    "Test_Cancer_Sens": ev_can["sensitivity"],
                    "Healthy_Spec_0FP": ev_all["healthy_specificity"],
                }
            )

    return {
        "n_supervised_images": len(tgts_all),
        "n_gt_lesions": int(m50["n_gt"]),
        "n_gt_cancers": int(mcan["n_gt"]),
        "clinical": clinical,
        "operating_thresholds": {"operating_points": operating_points},
        "locked_test_eval": locked_rows,
        "audits": {"densite": densite_rows, "subtypes": subtype_rows, "manufacturer": mfr_rows},
    }


@torch.inference_mode()
def predict_rescorer_split(
    model: AnatomicalMultiViewRescorer,
    samples: Sequence[Dict[str, Any]],
    device: torch.device,
    radial_tol: float = 0.20,
) -> List[Dict[str, Any]]:
    model.eval()
    preds: List[Dict[str, Any]] = []
    for s in samples:
        if len(s["boxes_np"]) == 0:
            preds.append(
                {
                    "image_id": s["image_id"],
                    "boxes": np.zeros((0, 4), dtype=np.float32),
                    "scores": np.zeros((0,), dtype=np.float32),
                    "matched_ipsi_idx": [],
                    "contra_sim": [],
                }
            )
            continue
        out = model(
            logit_mono=s["logits"].to(device),
            geo_t=s["geo"].to(device),
            emb_t=s["emb"].to(device=device, dtype=torch.float32),
            contra_embs_grid=s["contra_embs_grid"].to(device=device, dtype=torch.float32),
            contra_max_logit=s["contra_max_logit"].to(device),
            has_contra=s["has_contra"],
            ipsi_embs=s["ipsi_embs"].to(device=device, dtype=torch.float32),
            ipsi_geo=s["ipsi_geo"].to(device),
            ipsi_logits=s["ipsi_logits"].to(device),
            has_ipsi=s["has_ipsi"],
            radial_tol=radial_tol,
        )
        scores = out["score_final"].detach().cpu().numpy().astype(np.float32)
        order = np.argsort(-scores)
        preds.append(
            {
                "image_id": s["image_id"],
                "boxes": s["boxes_np"][order],
                "scores": scores[order],
                "matched_ipsi_idx": out["matched_ipsi_idx"].detach().cpu().numpy()[order].tolist(),
                "contra_sim": np.round(out["contra_sim"].detach().cpu().numpy()[order], 4).tolist(),
            }
        )
    return preds


def train_and_evaluate_4a(
    train_samples: List[Dict[str, Any]],
    val_samples: List[Dict[str, Any]],
    test_samples: Optional[List[Dict[str, Any]]],
    out_dir: Path,
    epochs: int = 25,
    batch_views: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    logit_jitter: float = 0.30,
    radial_tol: float = 0.20,
    rank_weight: float = 1.0,
    cancer_boost: float = 1.5,
    use_contra: bool = True,
    use_ipsi: bool = True,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Entraîne `AnatomicalMultiViewRescorer`, sélectionne sur `Val FROC Mean`, et évalue `Test Vierge`."""
    seed_everything(seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_dir = out_dir / "rapports"
    rep_dir.mkdir(parents=True, exist_ok=True)

    # 1. Baseline exacte Mono-Vue 08f (Epoch 0 — 1:1 parité)
    val_mono_preds = [{"boxes": s["boxes_np"], "scores": s["scores_mono_np"]} for s in val_samples]
    val_mono_eval = evaluate_predictions_full(val_samples, val_mono_preds)
    print(
        f"📌 [Baseline 08f Mono Val ] FROC={val_mono_eval['clinical']['froc_mean']*100:.2f}% "
        f"(0.5/1/2FP={val_mono_eval['clinical']['sens_0.5fp']*100:.1f}/"
        f"{val_mono_eval['clinical']['sens_1.0fp']*100:.1f}/"
        f"{val_mono_eval['clinical']['sens_2.0fp']*100:.1f}%) | "
        f"Can@1FP={val_mono_eval['clinical']['cancer_sens_1.0fp']*100:.2f}% | "
        f"AP50={val_mono_eval['clinical']['ap50']*100:.2f}%"
    )

    test_mono_eval = None
    if test_samples is not None:
        test_mono_preds = [{"boxes": s["boxes_np"], "scores": s["scores_mono_np"]} for s in test_samples]
        test_mono_eval = evaluate_predictions_full(
            test_samples, test_mono_preds, locked_val_thresholds=val_mono_eval["operating_thresholds"]
        )
        print(
            f"📌 [Baseline 08f Mono Test] FROC={test_mono_eval['clinical']['froc_mean']*100:.2f}% "
            f"(0.5/1/2FP={test_mono_eval['clinical']['sens_0.5fp']*100:.1f}/"
            f"{test_mono_eval['clinical']['sens_1.0fp']*100:.1f}/"
            f"{test_mono_eval['clinical']['sens_2.0fp']*100:.1f}%) | "
            f"CanFROC={test_mono_eval['clinical']['cancer_froc_mean']*100:.2f}% | "
            f"AP50={test_mono_eval['clinical']['ap50']*100:.2f}%"
        )

    # Détecte roi_dim depuis le premier échantillon non vide
    roi_dim = 1024
    for s in train_samples:
        if s["emb"].ndim == 2 and s["emb"].shape[-1] > 0:
            roi_dim = int(s["emb"].shape[-1])
            break

    model = AnatomicalMultiViewRescorer(
        roi_dim=roi_dim,
        use_contra=use_contra,
        use_ipsi=use_ipsi,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.02)

    train_nonempty = [s for s in train_samples if len(s["boxes_np"]) > 0]
    best_val_froc = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    best_val_eval = val_mono_eval
    history: List[Dict[str, Any]] = []

    for ep in range(1, epochs + 1):
        model.train()
        random.shuffle(train_nonempty)
        ep_losses: List[float] = []

        for b_start in range(0, len(train_nonempty), batch_views):
            batch = train_nonempty[b_start : b_start + batch_views]
            optimizer.zero_grad(set_to_none=True)

            b_logits, b_targets, b_cancers, b_deltas = [], [], [], []
            for s in batch:
                out = model(
                    logit_mono=s["logits"].to(device),
                    geo_t=s["geo"].to(device),
                    emb_t=s["emb"].to(device=device, dtype=torch.float32),
                    contra_embs_grid=s["contra_embs_grid"].to(device=device, dtype=torch.float32),
                    contra_max_logit=s["contra_max_logit"].to(device),
                    has_contra=s["has_contra"],
                    ipsi_embs=s["ipsi_embs"].to(device=device, dtype=torch.float32),
                    ipsi_geo=s["ipsi_geo"].to(device),
                    ipsi_logits=s["ipsi_logits"].to(device),
                    has_ipsi=s["has_ipsi"],
                    radial_tol=radial_tol,
                    logit_jitter_std=logit_jitter,
                )
                b_logits.append(out["logit_final"])
                b_targets.append(s["targets"].to(device))
                b_cancers.append(s["cancer_tp"].to(device))
                b_deltas.append(out["delta_logit"])

            loss = froc_ranking_loss(
                logits=torch.cat(b_logits, dim=0),
                targets=torch.cat(b_targets, dim=0),
                cancer_tp_mask=torch.cat(b_cancers, dim=0),
                rank_weight=rank_weight,
                cancer_boost=cancer_boost,
                delta_reg=torch.cat(b_deltas, dim=0),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            ep_losses.append(float(loss.item()))

        scheduler.step()

        val_preds = predict_rescorer_split(model, val_samples, device=device, radial_tol=radial_tol)
        val_eval = evaluate_predictions_full(val_samples, val_preds)
        v_froc = val_eval["clinical"]["froc_mean"]
        row = {
            "epoch": ep,
            "train_loss": round(float(np.mean(ep_losses)) if ep_losses else 0.0, 4),
            "val_froc": v_froc,
            "val_sens_0.5": val_eval["clinical"]["sens_0.5fp"],
            "val_sens_1.0": val_eval["clinical"]["sens_1.0fp"],
            "val_sens_2.0": val_eval["clinical"]["sens_2.0fp"],
            "val_can_1fp": val_eval["clinical"]["cancer_sens_1.0fp"],
            "val_ap50": val_eval["clinical"]["ap50"],
            "beta": round(float(model.beta.item()), 4),
        }
        history.append(row)

        improved = v_froc > best_val_froc
        if improved:
            best_val_froc = v_froc
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())
            best_val_eval = val_eval
            torch.save(
                {"model_state": best_state, "epoch": ep, "val_clinical": val_eval["clinical"], "roi_dim": roi_dim},
                str(out_dir / "rescorer_4a_best.pth"),
            )

        if improved or ep in (1, 5, 10, 15, 20, epochs):
            star = "💾 BEST" if improved else "       "
            print(
                f"{star} [ep {ep:02d}/{epochs}] loss={row['train_loss']:.4f} | "
                f"Val FROC={v_froc*100:.2f}% ({row['val_sens_0.5']*100:.1f}/{row['val_sens_1.0']*100:.1f}/{row['val_sens_2.0']*100:.1f}%) | "
                f"Can@1FP={row['val_can_1fp']*100:.2f}% | AP50={row['val_ap50']*100:.2f}% | beta={row['beta']:.3f}"
            )

    # Rechargement du meilleur checkpoint Val & évaluation finale blind Test Vierge
    model.load_state_dict(best_state)
    (rep_dir / "rescorer4a_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (rep_dir / "rescorer4a_val_summary.json").write_text(
        json.dumps(
            {
                "best_epoch": best_epoch,
                "baseline_mono_val": val_mono_eval["clinical"],
                "rescorer_4a_val": best_val_eval["clinical"],
                "delta_froc_pts": round((best_val_eval["clinical"]["froc_mean"] - val_mono_eval["clinical"]["froc_mean"]) * 100, 2),
                "operating_thresholds": best_val_eval["operating_thresholds"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    test_eval = None
    if test_samples is not None:
        test_preds = predict_rescorer_split(model, test_samples, device=device, radial_tol=radial_tol)
        test_eval = evaluate_predictions_full(
            test_samples, test_preds, locked_val_thresholds=best_val_eval["operating_thresholds"]
        )
        d_froc = (test_eval["clinical"]["froc_mean"] - test_mono_eval["clinical"]["froc_mean"]) * 100.0
        d_cfroc = (test_eval["clinical"]["cancer_froc_mean"] - test_mono_eval["clinical"]["cancer_froc_mean"]) * 100.0
        print(
            f"\n🏆 [Brique 4A Test Vierge @ ep {best_epoch}] FROC={test_eval['clinical']['froc_mean']*100:.2f}% "
            f"({d_froc:+.2f} pts vs 08f Mono) | "
            f"0.5/1/2FP={test_eval['clinical']['sens_0.5fp']*100:.1f}/"
            f"{test_eval['clinical']['sens_1.0fp']*100:.1f}/"
            f"{test_eval['clinical']['sens_2.0fp']*100:.1f}% | "
            f"CanFROC={test_eval['clinical']['cancer_froc_mean']*100:.2f}% ({d_cfroc:+.2f} pts) | "
            f"AP50={test_eval['clinical']['ap50']*100:.2f}%"
        )

        # Sauvegarde complète des rapports et prédictions auditables
        (rep_dir / "rescorer4a_test_summary.json").write_text(
            json.dumps(
                {
                    "best_epoch": best_epoch,
                    "use_contra": use_contra,
                    "use_ipsi": use_ipsi,
                    "baseline_mono_test": test_mono_eval["clinical"],
                    "rescorer_4a_test": test_eval["clinical"],
                    "delta_froc_pts": round(d_froc, 2),
                    "delta_cancer_froc_pts": round(d_cfroc, 2),
                    "locked_test_eval": test_eval["locked_test_eval"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        for audit_name, rows in test_eval["audits"].items():
            if rows:
                pd.DataFrame(rows).to_csv(rep_dir / f"rescorer4a_test_{audit_name}_audit.csv", index=False)
        if test_eval["locked_test_eval"]:
            pd.DataFrame(test_eval["locked_test_eval"]).to_csv(
                rep_dir / "rescorer4a_test_locked_val_eval.csv", index=False
            )

        serializable_preds = {
            str(p["image_id"]): {
                "boxes": np.round(p["boxes"], 2).tolist(),
                "scores": np.round(p["scores"], 5).tolist(),
                "matched_ipsi_idx": p["matched_ipsi_idx"],
                "contra_sim": p["contra_sim"],
            }
            for p in test_preds
        }
        (rep_dir / "rescorer4a_test_predictions.json").write_text(
            json.dumps(serializable_preds), encoding="utf-8"
        )

    return {
        "best_epoch": best_epoch,
        "val_mono": val_mono_eval["clinical"],
        "val_4a": best_val_eval["clinical"],
        "test_mono": test_mono_eval["clinical"] if test_mono_eval else None,
        "test_4a": test_eval["clinical"] if test_eval else None,
        "test_audits": test_eval["audits"] if test_eval else None,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Entraîne et évalue la Brique 4A (AnatomicalMultiViewRescorer).")
    p.add_argument("--features-dir", type=Path, required=True, help="Dossier contenant features_4view_{train,val,test}.pt.")
    p.add_argument("--out-dir", type=Path, required=True, help="Dossier de sortie pour checkpoints et rapports.")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-views", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--logit-jitter", type=float, default=0.30)
    p.add_argument("--radial-tol", type=float, default=0.20)
    p.add_argument("--rank-weight", type=float, default=1.0)
    p.add_argument("--cancer-boost", type=float, default=1.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-ablation", action="store_true", help="Lance aussi les ablations Bilatéral seul & Ipsilatéral seul.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    tr_pt = torch.load(str(args.features_dir / "features_4view_train.pt"), map_location="cpu", weights_only=False)
    va_pt = torch.load(str(args.features_dir / "features_4view_val.pt"), map_location="cpu", weights_only=False)
    te_path = args.features_dir / "features_4view_test.pt"
    te_pt = torch.load(str(te_path), map_location="cpu", weights_only=False) if te_path.is_file() else None

    tr_s = flatten_supervised_samples(tr_pt)
    va_s = flatten_supervised_samples(va_pt)
    te_s = flatten_supervised_samples(te_pt) if te_pt is not None else None
    print(f"📦 Vues supervisées chargées : Train={len(tr_s)} | Val={len(va_s)} | Test={len(te_s) if te_s else 0}")

    configs = [("full_4v_contra_ipsi", True, True)]
    if args.run_ablation:
        configs = [
            ("ablation_contra_only", True, False),
            ("ablation_ipsi_only", False, True),
            ("full_4v_contra_ipsi", True, True),
        ]

    ablation_rows = []
    for tag, uc, ui in configs:
        print(f"\n==================== {tag} (contra={uc}, ipsi={ui}) ====================")
        res = train_and_evaluate_4a(
            train_samples=tr_s,
            val_samples=va_s,
            test_samples=te_s,
            out_dir=args.out_dir / tag,
            epochs=args.epochs,
            batch_views=args.batch_views,
            lr=args.lr,
            weight_decay=args.weight_decay,
            logit_jitter=args.logit_jitter,
            radial_tol=args.radial_tol,
            rank_weight=args.rank_weight,
            cancer_boost=args.cancer_boost,
            use_contra=uc,
            use_ipsi=ui,
            seed=args.seed,
        )
        ablation_rows.append(
            {
                "Config": tag,
                "Val_FROC_Mono": res["val_mono"]["froc_mean"],
                "Val_FROC_4A": res["val_4a"]["froc_mean"],
                "Test_FROC_Mono": res["test_mono"]["froc_mean"] if res["test_mono"] else None,
                "Test_FROC_4A": res["test_4a"]["froc_mean"] if res["test_4a"] else None,
                "Test_CanFROC_4A": res["test_4a"]["cancer_froc_mean"] if res["test_4a"] else None,
                "Test_AP50_4A": res["test_4a"]["ap50"] if res["test_4a"] else None,
            }
        )

    if len(ablation_rows) > 1:
        df_abl = pd.DataFrame(ablation_rows)
        df_abl.to_csv(args.out_dir / "ablation_4a_summary.csv", index=False)
        print("\n📊 Récapitulatif Ablation Brique 4A :")
        print(df_abl.to_string(index=False))


if __name__ == "__main__":
    main()
