"""Brique 4B — Adaptateur Bilatéral Pré-RPN (`BilateralFPNAdapter`) sur détecteur `08f` (DINOv2-ViTDet Cascade).

Principe architectural :
1. Le backbone `08f` (`DINOv2 ViT-L/14 + LoRA + SPM + MultiScaleFPN`) est strictement gelé (`torch.no_grad()`).
2. La vue contralatérale (`L <-> R`, même incidence) est canonisée sur le même côté de paroi thoracique que
   la vue cible avant passage dans le backbone (parité directionnelle des filtres), puis ses cartes FPN
   (`p3, p4, p5`) sont alignées géométriquement sur l'enveloppe tissulaire de la vue cible par `grid_sample` GPU.
3. Un module `LocalToleranceBilateralDiff` (voisinage 3×3 dilaté, complexité O(9 H W C)) calcule sur chaque
   niveau (`p3`, `p4`, `p5`) :
   - l'attention cosinus locale (tolérance ~±32 px en résolution 1024 aux déformations de compression),
   - le contraste signé (`f_t - f_c_matched`), le contraste absolu (`|f_t - f_c_matched|`) et la similarité max,
   - une injection résiduelle masquée par le support mammaire contralatéral, avec `ZeroConv` finale et gate
     active (`alpha_init = 0.15`) -> **identité exacte à l'itération 0** ET **gradients non-nuls dès l'itération 0**
     (corrige le blocage de gradient observé sur `SPM g=0` en v1).
4. La carte d'asymétrie `p3` est propagée à `p2` par projection légère (zéro surcoût VRAM) et `p6` est
   recalculé par `max_pool2d(p5_out)`.
5. En l'absence de vue contralatérale (mastectomie / vue absente), le module effectue un bypass identité exact
   sans NaN.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _compute_affine_theta_tissue(
    tissue_bbox_t: Tuple[float, float, float, float],
    padded_hw_t: Tuple[int, int],
    tissue_bbox_c: Tuple[float, float, float, float],
    padded_hw_c: Tuple[int, int],
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Calcule la matrice affine 2×3 (`grid_sample`, `align_corners=False`) mappant le tissu cible -> tissu contra.

    Convention `grid_sample(align_corners=False)` :
      x_norm = (2 * (x + 0.5) / W) - 1  <=>  x = (x_norm + 1) * W / 2 - 0.5
    Pour tout pixel cible `(x_t, y_t)` :
      u = (x_t - tx1) / (tx2 - tx1)  ->  x_c = cx1 + u * (cx2 - cx1)
    Les coordonnées `tissue_bbox_*` sont exprimées dans l'espace redimensionné/paddé correspondant aux tenseurs FPN.
    """
    pad_h_t, pad_w_t = float(max(padded_hw_t[0], 1)), float(max(padded_hw_t[1], 1))
    pad_h_c, pad_w_c = float(max(padded_hw_c[0], 1)), float(max(padded_hw_c[1], 1))

    tx1, ty1, tx2, ty2 = [float(v) for v in tissue_bbox_t]
    cx1, cy1, cx2, cy2 = [float(v) for v in tissue_bbox_c]
    bw_t = max(tx2 - tx1, 16.0)
    bh_t = max(ty2 - ty1, 16.0)
    bw_c = max(cx2 - cx1, 16.0)
    bh_c = max(cy2 - cy1, 16.0)

    # x_c = sx * x_t + ox  avec  sx = bw_c / bw_t, ox = cx1 - sx * tx1
    sx = bw_c / bw_t
    ox = cx1 - sx * tx1
    sy = bh_c / bh_t
    oy = cy1 - sy * ty1

    # En coordonnées normalisées align_corners=False :
    # x_c_norm = [sx * (W_t / W_c)] * x_t_norm + [sx * (W_t - 1) + 2 * ox + 1] / W_c - 1
    a_xx = sx * (pad_w_t / pad_w_c)
    t_x = (sx * (pad_w_t - 1.0) + 2.0 * ox + 1.0) / pad_w_c - 1.0
    a_yy = sy * (pad_h_t / pad_h_c)
    t_y = (sy * (pad_h_t - 1.0) + 2.0 * oy + 1.0) / pad_h_c - 1.0

    theta = torch.tensor(
        [[a_xx, 0.0, t_x], [0.0, a_yy, t_y]],
        device=device,
        dtype=dtype,
    )
    return theta


def align_contralateral_fpn(
    feat_t: Dict[str, torch.Tensor],
    feat_c: Dict[str, torch.Tensor],
    tissue_bboxes_t: Sequence[Tuple[float, float, float, float]],
    padded_hw_t: Tuple[int, int],
    tissue_bboxes_c: Sequence[Tuple[float, float, float, float]],
    padded_hw_c: Tuple[int, int],
    valid_contra: Sequence[bool],
    levels: Sequence[str] = ("p3", "p4", "p5"),
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Aligne les cartes FPN contralatérales sur la géométrie tissulaire de la vue cible via `grid_sample`.

    Retourne :
    - `aligned_c`: dict `{lvl: (B, C, H_l, W_l)}`
    - `valid_masks_c`: dict `{lvl: (B, 1, H_l, W_l)}` indiquant le support valide du sein contralatéral
      (0 hors tissu / hors image / vue absente -> empêche les faux contrastes sur les bords).
    """
    bsz = int(feat_t[levels[0]].shape[0])
    device = feat_t[levels[0]].device
    dtype = feat_t[levels[0]].dtype

    thetas = torch.stack(
        [
            _compute_affine_theta_tissue(
                tissue_bboxes_t[i], padded_hw_t, tissue_bboxes_c[i], padded_hw_c, device=device, dtype=torch.float32
            )
            for i in range(bsz)
        ],
        dim=0,
    )  # (B, 2, 3)

    aligned_c: Dict[str, torch.Tensor] = {}
    valid_masks_c: Dict[str, torch.Tensor] = {}

    pad_h_c, pad_w_c = float(max(padded_hw_c[0], 1)), float(max(padded_hw_c[1], 1))
    valid_vec = torch.tensor([1.0 if v else 0.0 for v in valid_contra], device=device, dtype=torch.float32).view(
        bsz, 1, 1, 1
    )

    for lvl in levels:
        ft = feat_t[lvl]
        fc = feat_c[lvl]
        _, _, ht, wt = ft.shape
        _, _, hc, wc = fc.shape

        # Masque binaire strict du tissu contralatéral dans le tenseur fc (exclut le padding noir)
        src_mask = torch.zeros((bsz, 1, hc, wc), device=device, dtype=torch.float32)
        for i in range(bsz):
            if not valid_contra[i]:
                continue
            cx1, cy1, cx2, cy2 = tissue_bboxes_c[i]
            x1_i = max(0, int(math.floor(cx1 * wc / pad_w_c)))
            x2_i = min(wc, int(math.ceil(cx2 * wc / pad_w_c)))
            y1_i = max(0, int(math.floor(cy1 * hc / pad_h_c)))
            y2_i = min(hc, int(math.ceil(cy2 * hc / pad_h_c)))
            if x2_i > x1_i and y2_i > y1_i:
                src_mask[i, 0, y1_i:y2_i, x1_i:x2_i] = 1.0

        grid = F.affine_grid(thetas, size=(bsz, 1, ht, wt), align_corners=False)
        warped_fc = F.grid_sample(
            fc.float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )
        warped_mask = F.grid_sample(
            src_mask, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )
        warped_mask = (warped_mask > 0.25).float() * valid_vec

        aligned_c[lvl] = (warped_fc * warped_mask).to(dtype=dtype)
        valid_masks_c[lvl] = warped_mask.to(dtype=dtype)

    return aligned_c, valid_masks_c


class LocalToleranceBilateralDiff(nn.Module):
    """Comparaison bilatérale locale avec tolérance spatiale 3×3 dilatée (`O(9 H W C)`).

    Combine :
    - Attention cosinus locale sur voisinage 3×3 dilaté (compense les déformations de compression ±32 px) ;
    - Contraste signé (`f_t - f_c_matched`) + contraste absolu (`|f_t - f_c_matched|`) + carte de similarité max ;
    - Sortie `ZeroConv` + gate scalaire active (`alpha_init = 0.15`) garantissant :
      * identité stricte à l'itération 0 (`delta == 0` -> parité 0.00 % avec 08f mono-vue),
      * gradient non-nul dans `out_proj` dès l'itération 0 (et dans tout le bloc dès l'itération 1).
    """

    def __init__(
        self,
        channels: int = 256,
        match_dim: int = 64,
        dilation: int = 2,
        alpha_init: float = 0.15,
        temp_init: float = 10.0,
    ):
        super().__init__()
        self.channels = int(channels)
        self.match_dim = int(match_dim)
        self.dilation = int(dilation)

        self.q_proj = nn.Conv2d(channels, match_dim, kernel_size=1, bias=False)
        self.k_proj = nn.Conv2d(channels, match_dim, kernel_size=1, bias=False)
        self.log_temp = nn.Parameter(torch.tensor(math.log(float(temp_init)), dtype=torch.float32))

        gn_groups = 32 if channels % 32 == 0 else 16
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 2 + 1, channels, kernel_size=1, bias=False),
            nn.GroupNorm(gn_groups, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(gn_groups, channels),
            nn.GELU(),
        )
        # Zero-init uniquement sur la dernière projection -> identité exacte à step 0 + gradient immédiat
        self.out_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        self.alpha = nn.Parameter(torch.tensor(float(alpha_init), dtype=torch.float32))

    def forward(
        self,
        f_t: torch.Tensor,
        f_c: torch.Tensor,
        valid_mask_c: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Retourne `(f_out, delta)` de forme `(B, C, H, W)`."""
        bsz, ch, h, w = f_t.shape
        d = self.dilation

        # 1. Attention cosinus locale 3×3 dilatée (calculée en fp32 pour stabilité softmax)
        q = F.normalize(self.q_proj(f_t).float(), dim=1, eps=1e-6)  # (B, D, H, W)
        k = F.normalize(self.k_proj(f_c).float(), dim=1, eps=1e-6)  # (B, D, H, W)

        k_unf = F.unfold(k, kernel_size=3, dilation=d, padding=d).view(bsz, self.match_dim, 9, h, w)
        sim = (q.unsqueeze(2) * k_unf).sum(dim=1)  # (B, 9, H, W)

        # Masquage des voisins hors sein contralatéral (évite d'attirer l'attention vers du padding zéro)
        m_unf = F.unfold(valid_mask_c.float(), kernel_size=3, dilation=d, padding=d).view(bsz, 9, h, w)
        has_any_nbr = (m_unf.sum(dim=1, keepdim=True) > 0.5)
        sim_masked = torch.where(
            (m_unf > 0.5) | (~has_any_nbr),
            sim,
            torch.full_like(sim, -1e4),
        )
        temp = self.log_temp.float().clamp(min=0.0, max=math.log(30.0)).exp()
        attn = F.softmax(sim_masked * temp, dim=1)  # (B, 9, H, W)

        fc_unf = F.unfold(f_c.float(), kernel_size=3, dilation=d, padding=d).view(bsz, ch, 9, h, w)
        f_c_matched = (attn.unsqueeze(1) * fc_unf).sum(dim=2).to(dtype=f_t.dtype)  # (B, C, H, W)

        sim_max = torch.where(
            has_any_nbr,
            sim_masked.max(dim=1, keepdim=True).values,
            torch.zeros((bsz, 1, h, w), device=f_t.device, dtype=torch.float32),
        ).to(dtype=f_t.dtype)

        # 2. Contraste signé + absolu + similarité -> fusion résiduelle masquée
        diff_signed = f_t - f_c_matched
        diff_abs = diff_signed.abs()
        x_cat = torch.cat([diff_signed, diff_abs, sim_max], dim=1)

        h_feat = self.fuse(x_cat)
        # Support actif : uniquement là où au moins un voisin contralatéral valide existe
        active_mask = (valid_mask_c.float() * has_any_nbr.float()).to(dtype=f_t.dtype)
        delta = (self.alpha.to(dtype=f_t.dtype) * self.out_proj(h_feat)) * active_mask
        return f_t + delta, delta


class BilateralFPNAdapter(nn.Module):
    """Adaptateur bilatéral complet sur la pyramide FPN (`p2..p6`) avant le RPN de `08f`.

    - `p3` (`stride 8`, `dilation=4` -> ±32 px)
    - `p4` (`stride 16`, `dilation=2` -> ±32 px)
    - `p5` (`stride 32`, `dilation=1` -> ±32 px)
    - `p2` (`stride 4`) reçoit la projection légère sur-échantillonnée de `delta_p3` (zéro surcoût VRAM)
    - `p6` est recalculé par `max_pool2d(p5_out)` comme dans Detectron2 `LastLevelMaxPool`.
    """

    def __init__(
        self,
        channels: int = 256,
        match_dim: int = 64,
        alpha_init: float = 0.15,
    ):
        super().__init__()
        self.diff_p3 = LocalToleranceBilateralDiff(channels, match_dim=match_dim, dilation=4, alpha_init=alpha_init)
        self.diff_p4 = LocalToleranceBilateralDiff(channels, match_dim=match_dim, dilation=2, alpha_init=alpha_init)
        self.diff_p5 = LocalToleranceBilateralDiff(channels, match_dim=match_dim, dilation=1, alpha_init=alpha_init)

        # Propagation légère p3 -> p2 (zero-init pour identité exacte à step 0)
        self.p3_to_p2 = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.p3_to_p2.weight)
        nn.init.zeros_(self.p3_to_p2.bias)
        self.alpha_p2 = nn.Parameter(torch.tensor(float(alpha_init), dtype=torch.float32))

    def gate_summary(self) -> Dict[str, float]:
        return {
            "alpha_p2": round(float(self.alpha_p2.item()), 4),
            "alpha_p3": round(float(self.diff_p3.alpha.item()), 4),
            "alpha_p4": round(float(self.diff_p4.alpha.item()), 4),
            "alpha_p5": round(float(self.diff_p5.alpha.item()), 4),
            "w_norm_p3": round(float(self.diff_p3.out_proj.weight.detach().norm().item()), 4),
            "w_norm_p4": round(float(self.diff_p4.out_proj.weight.detach().norm().item()), 4),
            "w_norm_p5": round(float(self.diff_p5.out_proj.weight.detach().norm().item()), 4),
        }

    def forward(
        self,
        feat_t: Dict[str, torch.Tensor],
        feat_c: Optional[Dict[str, torch.Tensor]],
        tissue_bboxes_t: Sequence[Tuple[float, float, float, float]],
        padded_hw_t: Tuple[int, int],
        tissue_bboxes_c: Optional[Sequence[Tuple[float, float, float, float]]],
        padded_hw_c: Optional[Tuple[int, int]],
        valid_contra: Sequence[bool],
    ) -> Dict[str, torch.Tensor]:
        if feat_c is None or tissue_bboxes_c is None or padded_hw_c is None or not any(valid_contra):
            return feat_t

        aligned_c, valid_masks_c = align_contralateral_fpn(
            feat_t=feat_t,
            feat_c=feat_c,
            tissue_bboxes_t=tissue_bboxes_t,
            padded_hw_t=padded_hw_t,
            tissue_bboxes_c=tissue_bboxes_c,
            padded_hw_c=padded_hw_c,
            valid_contra=valid_contra,
            levels=("p3", "p4", "p5"),
        )

        p3_out, delta_p3 = self.diff_p3(feat_t["p3"], aligned_c["p3"], valid_masks_c["p3"])
        p4_out, _ = self.diff_p4(feat_t["p4"], aligned_c["p4"], valid_masks_c["p4"])
        p5_out, _ = self.diff_p5(feat_t["p5"], aligned_c["p5"], valid_masks_c["p5"])

        out: Dict[str, torch.Tensor] = dict(feat_t)
        out["p3"] = p3_out
        out["p4"] = p4_out
        out["p5"] = p5_out

        if "p2" in feat_t:
            up_delta = F.interpolate(
                delta_p3, size=feat_t["p2"].shape[-2:], mode="bilinear", align_corners=False
            )
            out["p2"] = feat_t["p2"] + self.alpha_p2.to(dtype=feat_t["p2"].dtype) * self.p3_to_p2(up_delta)

        if "p6" in feat_t:
            out["p6"] = F.max_pool2d(p5_out, kernel_size=1, stride=2, padding=0)

        return out


class Bilateral08fDetector(nn.Module):
    """Wrapper Detectron2 autour d'un détecteur `08f` (v1 ou v2) injectant la Brique 4B avant le RPN.

    - `base_model.backbone` (`DINOv2 + LoRA + SPM + MultiScaleFPN`) reste gelé sous `torch.no_grad()`.
    - Seuls `bilateral_adapter`, `base_model.proposal_generator` (RPN) et `base_model.roi_heads` (Cascade)
      sont entraînables (avec possibilité de geler RPN+Cascade en Phase 1 warm-up).
    """

    def __init__(
        self,
        base_model: nn.Module,
        fpn_channels: int = 256,
        match_dim: int = 64,
        alpha_init: float = 0.15,
    ):
        super().__init__()
        self.base_model = base_model
        self.bilateral_adapter = BilateralFPNAdapter(
            channels=fpn_channels, match_dim=match_dim, alpha_init=alpha_init
        )
        self.freeze_backbone()

    @property
    def device(self) -> torch.device:
        return next(self.bilateral_adapter.parameters()).device

    def freeze_backbone(self) -> None:
        for p in self.base_model.backbone.parameters():
            p.requires_grad = False
        self.base_model.backbone.eval()

    def set_heads_trainable(self, trainable: bool) -> None:
        """Permet une Phase 1 (adaptateur seul) puis Phase 2 (adaptateur + RPN + Cascade)."""
        for mod in (self.base_model.proposal_generator, self.base_model.roi_heads):
            for p in mod.parameters():
                p.requires_grad = bool(trainable)

    def train(self, mode: bool = True):
        super().train(mode)
        # Garde toujours le backbone gelé en eval() (DropPath désactivé, stats figées)
        self.base_model.backbone.eval()
        return self

    def _extract_frozen_fpn(self, batched_inputs: List[Dict[str, Any]]):
        with torch.no_grad():
            images = self.base_model.preprocess_image(batched_inputs)
            features = self.base_model.backbone(images.tensor)
        return images, features

    def compute_adapted_features(
        self,
        target_inputs: List[Dict[str, Any]],
        contra_inputs: Optional[List[Optional[Dict[str, Any]]]] = None,
    ) -> Tuple[Any, Dict[str, torch.Tensor]]:
        """Calcule les cartes FPN adaptées bilatéralement pour un micro-batch de vues cibles."""
        images_t, feat_t = self._extract_frozen_fpn(target_inputs)
        pad_hw_t = (int(images_t.tensor.shape[-2]), int(images_t.tensor.shape[-1]))
        t_bboxes = [inp["tissue_bbox_resized"] for inp in target_inputs]

        if not contra_inputs or not any(c is not None for c in contra_inputs):
            return images_t, feat_t

        valid_contra = [c is not None for c in contra_inputs]
        # Remplace les éventuels slots None dans un batch mixte par un tenseur factice (masqué par valid_contra=False)
        first_valid = next(c for c in contra_inputs if c is not None)
        packed_c = [c if c is not None else first_valid for c in contra_inputs]
        images_c, feat_c = self._extract_frozen_fpn(packed_c)
        pad_hw_c = (int(images_c.tensor.shape[-2]), int(images_c.tensor.shape[-1]))
        c_bboxes = [inp["tissue_bbox_resized"] for inp in packed_c]

        feat_adapted = self.bilateral_adapter(
            feat_t=feat_t,
            feat_c=feat_c,
            tissue_bboxes_t=t_bboxes,
            padded_hw_t=pad_hw_t,
            tissue_bboxes_c=c_bboxes,
            padded_hw_c=pad_hw_c,
            valid_contra=valid_contra,
        )
        return images_t, feat_adapted

    def forward(
        self,
        target_inputs: List[Dict[str, Any]],
        contra_inputs: Optional[List[Optional[Dict[str, Any]]]] = None,
        return_features: bool = False,
    ):
        images_t, features = self.compute_adapted_features(target_inputs, contra_inputs)

        if self.training:
            gt_instances = [x["instances"].to(self.device) for x in target_inputs]
            proposals, proposal_losses = self.base_model.proposal_generator(images_t, features, gt_instances)
            _, detector_losses = self.base_model.roi_heads(images_t, features, proposals, gt_instances)
            losses = {}
            losses.update(detector_losses)
            losses.update(proposal_losses)
            return losses

        proposals, _ = self.base_model.proposal_generator(images_t, features, None)
        results_resized, _ = self.base_model.roi_heads(images_t, features, proposals, None)
        if return_features:
            return results_resized, images_t, features

        from detectron2.modeling.postprocessing import detector_postprocess

        processed = []
        for res, inp, img_sz in zip(results_resized, target_inputs, images_t.image_sizes):
            h = int(inp.get("height", img_sz[0]))
            w = int(inp.get("width", img_sz[1]))
            processed.append({"instances": detector_postprocess(res, h, w)})
        return processed
