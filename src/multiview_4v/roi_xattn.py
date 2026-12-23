"""`RoI-XAttn` (`v4`) : cross-attention `RoI <-> RoI` façon TransReg avec a priori `d_PNL` souple.

- Les RoI cibles interrogent les propositions compagnes (les deux sens CC <-> MLO).
- Biais géométrique `- lambda * |Δd_PNL|` (lambda appris), sans seuil in-band / out-of-band.
- Jeton « aucune correspondance » : la RoI peut ignorer l'autre vue.
- **Aucune supervision d'appariement** : seules les pertes de détection entraînent le module.
- Correction du seul logit de classe, initialisée à zéro ; boîtes 100 % mono-vue.

Réutilise le câblage de `EpiRoICascadeROIHeads` (têtes indépendantes s2/s3, compagnon sans gradient).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.multiview_4v.epiroi_match import EpiRoIMatchCascadeBridge

ARCH_NAME = "roi_xattn_v4"


class RoIXAttnHead(nn.Module):
    """Une tête de cross-attention RoI pour un étage du Cascade."""

    # Lambda = lambda0 * exp(SCALE * gamma_d) : toujours positif, mobile aux LR usuels.
    LAMBDA_PARAM_SCALE = 3.0

    def __init__(self, in_dim: int = 512, proj_dim: int = 128, num_heads: int = 4, lambda_init: float = 8.0):
        super().__init__()
        if proj_dim % num_heads != 0:
            raise ValueError(f"proj_dim={proj_dim} doit être divisible par num_heads={num_heads}")
        self.num_heads = int(num_heads)
        self.head_dim = int(proj_dim) // int(num_heads)
        self.lambda_init = float(lambda_init)

        self.q_proj = nn.Linear(in_dim, proj_dim, bias=False)
        self.k_proj = nn.Linear(in_dim, proj_dim, bias=False)
        self.v_proj = nn.Linear(in_dim, proj_dim, bias=False)
        self.q_norm = nn.LayerNorm(proj_dim)
        self.k_norm = nn.LayerNorm(proj_dim)
        self.v_norm = nn.LayerNorm(proj_dim)
        self.null_key = nn.Parameter(torch.randn(self.num_heads, self.head_dim) * 0.02)
        self.gamma_d = nn.Parameter(torch.zeros(self.num_heads))  # nom « gamma » -> sans weight decay

        # [contexte, q * contexte, q * P(aucune), P(appariement), |Δd| attendu]
        self.zero_cls = nn.Linear(3 * proj_dim + 2, 1, bias=True)
        nn.init.zeros_(self.zero_cls.weight)
        nn.init.zeros_(self.zero_cls.bias)

    def distance_lambda(self) -> torch.Tensor:
        return self.lambda_init * torch.exp(self.LAMBDA_PARAM_SCALE * self.gamma_d.float())

    def forward(
        self,
        h_t: torch.Tensor,
        d_t: torch.Tensor,
        h_c: Optional[torch.Tensor],
        d_c: Optional[torch.Tensor],
        eval_alpha_scale: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        scale = 1.0 if self.training else float(1.0 if eval_alpha_scale is None else eval_alpha_scale)
        n_t = int(h_t.shape[0])
        if n_t == 0 or h_c is None or int(h_c.shape[0]) == 0 or d_c is None or scale == 0.0:
            return torch.zeros((n_t,), dtype=h_t.dtype, device=h_t.device), {"empty": True}

        n_c = int(h_c.shape[0])
        H, D = self.num_heads, self.head_dim
        # fp32 pour la stabilité en AMP
        q = self.q_norm(self.q_proj(h_t.float()))
        k = self.k_norm(self.k_proj(h_c.float())).view(n_c, H, D).transpose(0, 1)  # (H, N_c, D)
        v = self.v_norm(self.v_proj(h_c.float())).view(n_c, H, D).transpose(0, 1)
        qh = q.view(n_t, H, D).transpose(0, 1)                                     # (H, N_t, D)

        diff_d = (d_t.float().unsqueeze(1) - d_c.float().unsqueeze(0)).abs()       # (N_t, N_c)
        lam = self.distance_lambda().view(H, 1, 1)
        logits = torch.matmul(qh, k.transpose(1, 2)) / math.sqrt(D) - lam * diff_d.unsqueeze(0)
        null = (qh * self.null_key.float().unsqueeze(1)).sum(-1, keepdim=True) / math.sqrt(D)  # (H, N_t, 1)
        attn = torch.softmax(torch.cat([logits, null], dim=-1), dim=-1)
        attn_c = attn[..., :n_c]                                                   # (H, N_t, N_c)

        ctx = torch.matmul(attn_c, v).transpose(0, 1).reshape(n_t, H * D)
        attn_mean = attn_c.mean(0)                                                 # (N_t, N_c)
        p_match = attn_mean.sum(-1)
        exp_dd = (attn_mean * diff_d).sum(-1) / p_match.clamp_min(1e-6)

        feat = torch.cat(
            [ctx, q * ctx, q * (1.0 - p_match).unsqueeze(-1), p_match.unsqueeze(-1), exp_dd.unsqueeze(-1)], dim=-1
        )
        delta_logit = self.zero_cls(feat.to(self.zero_cls.weight.dtype)).squeeze(-1).float() * scale

        return delta_logit.to(h_t.dtype), {
            "empty": False,
            # Pas de contraste en v4 : les diagnostics « delta_s » évaluent la correction elle-même.
            "delta_s": delta_logit,
            "has_in": torch.ones_like(delta_logit, dtype=torch.bool),
            "delta_logit_abs_mean": float(delta_logit.detach().abs().mean().item()),
            "match_prob": p_match.detach(),
            "top_comp_idx": attn_mean.detach().argmax(dim=-1),
        }

    @staticmethod
    def pairwise_ranking_loss(*_args: Any, **_kwargs: Any) -> None:
        """Volontairement aucune perte auxiliaire : correspondance apprise implicitement."""
        return None


class RoIXAttnCascadeBridge(EpiRoIMatchCascadeBridge):
    """Conteneur des têtes `v4`, même interface que le pont `v3`."""

    def __init__(
        self,
        num_active_stages: int = 2,
        in_dim: int = 512,
        proj_dim: int = 128,
        num_heads: int = 4,
        lambda_init: float = 8.0,
    ):
        nn.Module.__init__(self)
        self.heads = nn.ModuleList(
            [RoIXAttnHead(in_dim, proj_dim, num_heads, lambda_init) for _ in range(max(1, int(num_active_stages)))]
        )
        self.eval_alpha_scale: float = 1.0

    def gate_summary(self) -> Dict[str, Any]:
        z = [float(h.zero_cls.weight.detach().float().norm().item()) for h in self.heads]
        p = [float(h.q_proj.weight.detach().float().norm().item()) for h in self.heads]
        lam = [float(h.distance_lambda().detach().mean().item()) for h in self.heads]
        return {
            "arch": ARCH_NAME,
            "w_norm_s2": round(z[0], 5),
            "w_norm_s3": round(z[1] if len(z) > 1 else z[0], 5),
            "w_norm_zero_cls": round(max(z), 5),
            "w_norm_proj": round(sum(p) / len(p), 5),
            "lambda_s2": round(lam[0], 3),
            "lambda_s3": round(lam[1] if len(lam) > 1 else lam[0], 3),
        }


def _best_iou(boxes: np.ndarray, gts: np.ndarray) -> np.ndarray:
    """IoU maximale de chaque boîte avec les boîtes GT."""
    if len(boxes) == 0 or len(gts) == 0:
        return np.zeros((len(boxes),), dtype=np.float32)
    lt = np.maximum(boxes[:, None, :2], gts[None, :, :2])
    rb = np.minimum(boxes[:, None, 2:], gts[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area_b = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)[:, None]
    area_g = np.prod(gts[:, 2:] - gts[:, :2], axis=1)[None, :]
    return (inter / np.maximum(area_b + area_g - inter, 1e-6)).max(axis=1)


def correspondence_hits(
    roi_boxes: np.ndarray,
    top_comp_idx: np.ndarray,
    comp_boxes: np.ndarray,
    gt_target: np.ndarray,
    gt_comp: np.ndarray,
    iou_thr: float = 0.20,
) -> Tuple[int, float, int]:
    """Pour les RoI sur la lésion cible : (succès du candidat n°1, succès attendus au hasard, nombre de RoI).

    À n'appliquer qu'aux paires non ambiguës (une seule lésion par vue). Les RoI dont aucun
    candidat compagnon ne couvre la lésion sont exclues (l'appariement y est impossible).
    """
    on_comp = _best_iou(comp_boxes, gt_comp) >= iou_thr
    on_tgt = _best_iou(roi_boxes, gt_target) >= iou_thr
    n = int(on_tgt.sum())
    if n == 0 or not on_comp.any():
        return 0, 0.0, 0
    hits = int(on_comp[top_comp_idx[on_tgt]].sum())
    return hits, float(on_comp.mean()) * n, n


def correspondence_hit_rate(cfg_dict: Dict[str, Any], checkpoint: str) -> Dict[str, float]:
    """Taux d'appariement correct sur **Val** (diagnostic uniquement, aucune perte). Ne lit jamais le test."""
    from src.multiview_4v.train_ec_cross_se import _load_trainable_state_dict
    from src.multiview_4v.val_diagnostics import _build_eval_model_and_loaders

    model, val_pairs, _, val_loader, _, _ = _build_eval_model_and_loaders(cfg_dict)
    ck = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    _load_trainable_state_dict(model, ck["model"])
    model.eval()

    hits, chance, total, n_pairs = 0, 0.0, 0, 0
    with torch.no_grad():
        for pair, batch in zip(val_pairs, val_loader):
            metas = {int(pair[s]["image_id"]): pair[s] for s in ("view_a", "view_b")}
            views = {int(batch[s]["image_id"]): batch[s] for s in ("view_a", "view_b") if batch[s] is not None}
            if len(views) != 2 or any(len(m.get("gt_boxes", [])) != 1 for m in metas.values()):
                continue

            def _gt_resized(iid: int) -> np.ndarray:
                v = views[iid]
                nh, nw = v["resized_hw"]
                g = np.asarray(metas[iid]["gt_boxes"], dtype=np.float32).reshape(-1, 4)
                sx, sy = nw / float(v["width"]), nh / float(v["height"])
                return g * np.array([sx, sy, sx, sy], dtype=np.float32)

            used = False
            for item in model.forward_pair(batch["view_a"], batch["view_b"], return_attention=True):
                diag = (item.get("attention") or {}).get("epiroi")
                if not diag or "top_comp_idx" not in diag:
                    continue
                iid = int(item["image_id"])
                other = next(i for i in views if i != iid)
                h, c, n = correspondence_hits(
                    diag["roi_boxes_rs"].numpy(), diag["top_comp_idx"].numpy(), diag["comp_boxes_rs"].numpy(),
                    _gt_resized(iid), _gt_resized(other),
                )
                hits, chance, total, used = hits + h, chance + c, total + n, used or n > 0
            n_pairs += int(used)

    res = {
        "hit_rate": hits / total if total else float("nan"),
        "chance_rate": chance / total if total else float("nan"),
        "n_rois": total,
        "n_pairs": n_pairs,
    }
    print(
        f"🔗 Appariement Val : {100 * res['hit_rate']:.1f}% (hasard {100 * res['chance_rate']:.1f}%) "
        f"sur {n_pairs} paires non ambiguës"
    )
    return res
