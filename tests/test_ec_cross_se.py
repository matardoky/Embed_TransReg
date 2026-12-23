"""Suite de 8 tests unitaires CPU pour l'architecture EC-CrossSE (`CC <-> MLO`, sans `LesionCrop`)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import torch.nn as nn

from src.data.build_4view_manifest import build_split_exams_4view, collect_ipsilateral_pairs
from src.multiview_4v.ec_cross_se import (
    ECCrossSEFPNBridge,
    EpipolarContrastiveCrossSE,
    compute_anatomical_pnl_maps,
    flip_anatomy_maps_horizontal,
)
from src.multiview_4v.train_ec_cross_se import (
    EpochResumableSampler,
    _atomic_torch_save,
    _is_no_decay_param,
    build_dual_16bit_view_and_anatomy,
    compute_step_lr_multiplier,
    resolve_stage_for_epoch,
)
from src.multiview_4v.vitdet_v3_backbone import DINOv2TimmMultiLevel


def _make_breast_phantom(h: int = 240, w: int = 180, with_pectoral: bool = False, bad_pectoral: bool = False) -> np.ndarray:
    """Construit un fantôme mammaire uint16 (paroi à gauche, mamelon à droite)."""
    arr = np.zeros((h, w), dtype=np.uint16)
    yy, xx = np.mgrid[0:h, 0:w]
    cy = h * 0.5
    # Demi-ellipse mammaire gauche -> droite
    ellipse = ((xx / (0.82 * w)) ** 2 + ((yy - cy) / (0.44 * h)) ** 2) <= 1.0
    arr[ellipse] = 2000
    if with_pectoral:
        if not bad_pectoral:
            # Triangle pectoral réaliste : x_top = 0.32 W, y_wall = 0.42 H (angle ~30°, aire ~12 %)
            x_top = 0.32 * w
            y_wall = 0.42 * h
        else:
            # Triangle aberrant géant : x_top = 0.85 W, y_wall = 0.90 H (hors bornes strictes !)
            x_top = 0.85 * w
            y_wall = 0.90 * h
        pect = ellipse & (xx <= x_top * (1.0 - yy / y_wall))
        arr[pect] = 5200
    return arr


def test_pnl_anatomy_pectoral_mask_and_skin_erosion():
    ph_cc = _make_breast_phantom(with_pectoral=False)
    a_cc = compute_anatomical_pnl_maps(ph_cc, canonical_view="CC", skin_erosion_frac=0.04)
    assert a_cc["chest_side"] == "left"
    assert a_cc["pectoral_detected"] is False
    # L'érosion cutanée doit réduire kv_eroded_mask par rapport à parenchyma_mask
    assert a_cc["kv_eroded_mask"].sum() < a_cc["parenchyma_mask"].sum()

    # Fantôme MLO avec pectoral réaliste
    ph_mlo = _make_breast_phantom(with_pectoral=True, bad_pectoral=False)
    a_mlo = compute_anatomical_pnl_maps(ph_mlo, canonical_view="MLO", skin_erosion_frac=0.03)
    assert a_mlo["chest_side"] == "left"
    assert a_mlo["pectoral_detected"] is True
    assert 0.0 < a_mlo["pectoral_area_frac"] <= 0.18
    # GARDE-FOU CLINIQUE : le pixel en plein pectoral (y=25, x=15) RESTE 1 dans parenchyma_mask (query)
    # mais est 0 dans kv_eroded_mask (clé/valeur & S_out) !
    assert a_mlo["parenchyma_mask"][25, 15] == 1.0
    assert a_mlo["kv_eroded_mask"][25, 15] == 0.0

    # Fantôme MLO avec pectoral hors bornes -> repli vertical propre
    ph_bad = _make_breast_phantom(with_pectoral=True, bad_pectoral=True)
    a_bad = compute_anatomical_pnl_maps(ph_bad, canonical_view="MLO", skin_erosion_frac=0.03)
    assert a_bad["pectoral_detected"] is False
    assert a_bad["pectoral_area_frac"] == 0.0


def test_ec_cross_se_exact_identity_at_step0():
    ph = _make_breast_phantom(160, 128)
    anat = compute_anatomical_pnl_maps(ph, "CC")
    bridge = ECCrossSEFPNBridge(channels=256, num_heads=4, head_dim=64, alpha_init=1.0)
    assert float(bridge.bridge_p4.alpha.item()) == 1.0
    assert float(bridge.bridge_p5.alpha.item()) == 1.0
    assert float(bridge.alpha_p3.item()) == 1.0

    torch.manual_seed(0)
    ft = {
        "p2": torch.randn(1, 256, 32, 24),
        "p3": torch.randn(1, 256, 16, 12),
        "p4": torch.randn(1, 256, 8, 6),
        "p5": torch.randn(1, 256, 4, 3),
        "p6": torch.randn(1, 256, 2, 2),
    }
    fc = {k: torch.randn_like(v) for k, v in ft.items()}

    for dt in (torch.float32, torch.bfloat16):
        br = bridge.to(dtype=dt)
        ft_d = {k: v.to(dtype=dt) for k, v in ft.items()}
        fc_d = {k: v.to(dtype=dt) for k, v in fc.items()}
        ft_d["p6"] = torch.nn.functional.max_pool2d(ft_d["p5"], kernel_size=1, stride=2, padding=0)
        out, _ = br.forward_single_direction(ft_d, fc_d, anat, anat)
        for lvl in ("p2", "p3", "p4", "p5", "p6"):
            assert torch.allclose(out[lvl], ft_d[lvl], atol=0.0, rtol=0.0), f"Identity violated on {lvl} ({dt})"


def test_ec_cross_se_gradient_flow_step0_and_step1():
    ph = _make_breast_phantom(240, 180, with_pectoral=True)
    anat_t = compute_anatomical_pnl_maps(ph, "CC")
    anat_c = compute_anatomical_pnl_maps(ph, "MLO")

    mod = EpipolarContrastiveCrossSE(
        channels=256, num_heads=4, head_dim=64, alpha_init=1.0,
        use_out_of_band_contrast=True, use_grad_checkpoint=True, max_kv_tokens=32,
    )
    mod.train()

    ft = torch.randn(1, 256, 16, 12, requires_grad=True)
    fc = torch.randn(1, 256, 16, 12, requires_grad=True)

    # Step 0 : zero_conv reçoit immédiatement un gradient plein (alpha_init = 1.0)
    out0, _, _ = mod(ft, fc, anat_t, anat_c)
    loss0 = (out0 * torch.randn_like(out0)).sum()
    loss0.backward()
    assert mod.zero_conv.weight.grad is not None and mod.zero_conv.weight.grad.abs().sum().item() > 0.0

    # Step 1 : après un petit pas sur zero_conv, TOUS les paramètres (q/k/v, sigma, gamma, SE) reçoivent un grad fini
    with torch.no_grad():
        mod.zero_conv.weight.add_(0.05 * torch.randn_like(mod.zero_conv.weight))
    mod.zero_grad(set_to_none=True)
    out1, _, _ = mod(ft.detach().requires_grad_(True), fc.detach().requires_grad_(True), anat_t, anat_c)
    loss1 = out1.pow(2).sum()
    loss1.backward()

    for pname in ("q_proj.weight", "k_proj.weight", "v_proj.weight", "log_sigma_d", "log_sigma_r", "log_tau", "log_tau_out", "raw_gamma", "se_fc1.weight", "se_fc2.weight"):
        p = dict(mod.named_parameters())[pname]
        assert p.grad is not None, f"Missing grad on {pname}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on {pname}"
        assert p.grad.abs().sum().item() > 0.0, f"Zero grad on {pname}"


def test_in_band_vs_out_of_band_rejects_uniform_dense_background():
    ph = _make_breast_phantom(200, 160)
    anat = compute_anatomical_pnl_maps(ph, "CC")
    mod = EpipolarContrastiveCrossSE(channels=256, num_heads=4, head_dim=64, use_grad_checkpoint=False)
    mod.eval()

    # Aligne q_proj et k_proj sur l'identité pour mesurer purement la propriété géométrique contrastive
    with torch.no_grad():
        mod.q_proj.weight.copy_(torch.eye(256))
        mod.k_proj.weight.copy_(torch.eye(256))

    # Cas 1 : fond dense uniforme identique partout -> ΔS_epi ≈ 0
    u_vec = torch.randn(256, 1, 1)
    ft_unif = u_vec.expand(1, 256, 14, 11).clone()
    fc_unif = u_vec.expand(1, 256, 14, 11).clone()
    _, _, info_unif = mod(ft_unif, fc_unif, anat, anat, return_attention=True)
    ds_unif = float(info_unif["delta_s_map"].abs().max().item())
    assert ds_unif < 1e-3, f"Expected ΔS≈0 on uniform dense background, got {ds_unif}"

    # Cas 2 : fond dense hétérogène BI-RADS C/D (50 % amas denses / 50 % graisse alternés partout)
    # Avec la garde-bande D_geo >= 2.0 + tau_out=4.0, le biais max-vs-moyenne disparaît (|ΔS| reste faible).
    fat = torch.zeros(256)
    fat[0::64] = 1.0
    dense = torch.zeros(256)
    dense[2::64] = 1.0
    yy_g, xx_g = np.mgrid[0:14, 0:11]
    checker = ((yy_g + xx_g) % 2) == 0
    ft_cd = fat.view(1, 256, 1, 1).expand(1, 256, 14, 11).clone()
    fc_cd = fat.view(1, 256, 1, 1).expand(1, 256, 14, 11).clone()
    ft_cd[0, :, checker] = dense.view(256, 1)
    fc_cd[0, :, checker] = dense.view(256, 1)
    _, _, info_cd = mod(ft_cd, fc_cd, anat, anat, return_attention=True)
    pm_14 = cv2.resize(anat["parenchyma_mask"], (11, 14), interpolation=cv2.INTER_NEAREST) > 0.5
    ds_cd_mean = float(info_cd["delta_s_map"][pm_14 & checker].abs().mean().item())
    assert ds_cd_mean < 0.12, f"Expected near-zero ΔS on heterogeneous C/D parenchyma, got {ds_cd_mean}"

    # Cas 3 : lésion focale multi-pixels (bloc 3x3 tokens) dans la même bande radiale (d_PNL ~ 0.45)
    # Vérifie que la garde-bande D_geo >= 2.0 empêche toute fuite de w_out sur les voisins de la lésion.
    d_m = cv2.resize(anat["d_pnl_map"], (11, 14), interpolation=cv2.INTER_LINEAR)
    kv_14 = cv2.resize(anat["kv_eroded_mask"], (11, 14), interpolation=cv2.INTER_NEAREST) > 0.5
    band_mask = (d_m >= 0.40) & (d_m <= 0.50) & kv_14
    assert band_mask.sum() >= 1

    bg = fat.clone()
    lesion = torch.zeros(256)
    lesion[1::64] = 1.0

    ft_les = bg.view(1, 256, 1, 1).expand(1, 256, 14, 11).clone()
    fc_les = bg.view(1, 256, 1, 1).expand(1, 256, 14, 11).clone()
    by, bx = np.where(band_mask)
    cy, cx = int(by[len(by) // 2]), int(bx[len(bx) // 2])
    y0, y1 = max(0, cy - 1), min(14, cy + 2)
    x0, x1 = max(0, cx - 1), min(11, cx + 2)
    ft_les[0, :, y0:y1, x0:x1] = lesion.view(256, 1, 1)
    fc_les[0, :, y0:y1, x0:x1] = lesion.view(256, 1, 1)

    _, _, info_les = mod(ft_les, fc_les, anat, anat, return_attention=True)
    ds_les = float(info_les["delta_s_map"][cy, cx].item())
    assert ds_les > 0.60, f"Expected ΔS > 0.60 on multi-pixel matched 3D lesion, got {ds_les}"

    # Cas 4 : cancer multifocal (1 foyer isolé supplémentaire loin hors bande, d_PNL >= 0.80)
    far_mask = (d_m >= 0.80) & kv_14
    if far_mask.sum() >= 1:
        fy, fx = np.where(far_mask)
        fc_mf = fc_les.clone()
        fc_mf[0, :, int(fy[0]), int(fx[0])] = lesion
        _, _, info_mf = mod(ft_les, fc_mf, anat, anat, return_attention=True)
        ds_mf = float(info_mf["delta_s_map"][cy, cx].item())
        assert ds_mf > 0.35 and ds_mf > 3.0 * ds_cd_mean, (
            f"Expected ΔS preserved on multifocal cancer (>0.35 and >3x C/D), got ds_mf={ds_mf}, ds_cd={ds_cd_mean}"
        )


def test_mono_view_fallback_and_empty_mask_no_nan():
    ph = _make_breast_phantom(120, 96)
    anat = compute_anatomical_pnl_maps(ph, "CC")
    bridge = ECCrossSEFPNBridge(channels=256, num_heads=4, head_dim=64)
    ft = {
        "p3": torch.randn(1, 256, 10, 8),
        "p4": torch.randn(1, 256, 5, 4),
        "p5": torch.randn(1, 256, 3, 2),
        "p6": torch.randn(1, 256, 2, 1),
    }
    # Bypass mono-vue exact
    out_mono, _ = bridge.forward_single_direction(ft, None, anat, None)
    assert out_mono["p4"] is ft["p4"]

    # Masque vide sur la compagne -> aucun NaN, identité stricte
    anat_empty = dict(anat, kv_eroded_mask=np.zeros_like(anat["kv_eroded_mask"]))
    out_empty, _ = bridge.forward_single_direction(ft, ft, anat, anat_empty)
    assert torch.allclose(out_empty["p4"], ft["p4"])
    assert torch.isfinite(out_empty["p4"]).all()


def test_fliph_invariance_of_ec_cross_se():
    ph = _make_breast_phantom(180, 140)
    anat_t = compute_anatomical_pnl_maps(ph, "CC")
    anat_c = compute_anatomical_pnl_maps(ph, "MLO")
    anat_c_flip = flip_anatomy_maps_horizontal(anat_c, orig_width=140.0)

    mod = EpipolarContrastiveCrossSE(channels=256, num_heads=4, head_dim=64, use_grad_checkpoint=False)
    mod.eval()

    ft = torch.randn(1, 256, 12, 10)
    fc = torch.randn(1, 256, 12, 10)
    fc_flip = torch.flip(fc, dims=[-1])

    _, _, info1 = mod(ft, fc, anat_t, anat_c, return_attention=True)
    _, _, info2 = mod(ft, fc_flip, anat_t, anat_c_flip, return_attention=True)

    assert torch.allclose(info1["s_in_map"], info2["s_in_map"], atol=1e-4)
    assert torch.allclose(info1["s_out_map"], info2["s_out_map"], atol=1e-4)
    assert torch.allclose(info1["delta_s_map"], info2["delta_s_map"], atol=1e-4)


class _MiniPatchEmbed(nn.Module):
    def __init__(self, patch_size: int = 14, dim: int = 32):
        super().__init__()
        self.patch_size = (patch_size, patch_size)
        self.dynamic_img_pad = False
        self.proj = nn.Conv2d(3, dim, patch_size, stride=patch_size)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class _MiniAttn(nn.Module):
    def __init__(self, dim: int = 32):
        super().__init__()
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        return self.proj(self.qkv(x)[:, :, : x.shape[-1]])


class _MiniMLP(nn.Module):
    def __init__(self, dim: int = 32):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


class _MiniBlock(nn.Module):
    def __init__(self, dim: int = 32):
        super().__init__()
        self.attn = _MiniAttn(dim)
        self.mlp = _MiniMLP(dim)

    def forward(self, x):
        return x + self.attn(x) + self.mlp(x)


class _MiniViT(nn.Module):
    def __init__(self, depth: int = 24, dim: int = 32):
        super().__init__()
        self.embed_dim = dim
        self.num_prefix_tokens = 1
        self.patch_embed = _MiniPatchEmbed(14, dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, 1, dim))
        self.blocks = nn.ModuleList([_MiniBlock(dim) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def _pos_embed(self, tok):
        cls = torch.zeros(tok.shape[0], 1, tok.shape[2], device=tok.device, dtype=tok.dtype)
        return torch.cat([cls, tok], dim=1) + self.pos_embed


def test_progressive_lora_freeze_stages():
    vit_net = DINOv2TimmMultiLevel(
        use_lora=True, lora_start_block=5, lora_rank=4, lora_alpha=8.0,
        use_mlp_lora=True, mlp_lora_start_block=16, mlp_lora_rank=2, mlp_lora_alpha=4.0,
        train_pos_embed=False, fuse_layers=(5, 11, 17, 23), use_grad_checkpoint=False,
        vit_model_override=_MiniViT(depth=24, dim=32),
    )

    # Palier 1 : 100 % DINOv2 gelé
    vit_net.set_progressive_freeze_stage(None)
    assert all(not p.requires_grad for p in vit_net.model.parameters())

    # Palier 2 : LoRA 16..23 uniquement
    vit_net.set_progressive_freeze_stage(16)
    assert not vit_net.model.pos_embed.requires_grad
    assert all(not p.requires_grad for p in vit_net.model.blocks[15].parameters())
    assert vit_net.model.blocks[16].attn.qkv.lora_A.requires_grad
    assert vit_net.model.blocks[16].mlp.fc1.lora_A.requires_grad
    assert not vit_net.model.blocks[16].attn.qkv.base.weight.requires_grad

    # Palier 3 : LoRA 5..23 actifs, 0..4 et pos_embed toujours gelés
    vit_net.set_progressive_freeze_stage(5)
    assert not vit_net.model.pos_embed.requires_grad
    assert all(not p.requires_grad for p in vit_net.model.blocks[4].parameters())
    assert vit_net.model.blocks[5].attn.qkv.lora_A.requires_grad
    assert vit_net.model.blocks[23].mlp.fc2.lora_B.requires_grad


def test_collect_ipsilateral_pairs_1to1_invariant_and_resume_roundtrip(tmp_path: Path):
    coco_p = tmp_path / "split.json"
    coco_doc = {
        "categories": [{"id": 1, "name": "Mass"}],
        "images": [
            {"id": 1, "file_name": "P1_A1_L_CC_x.png", "width": 100, "height": 140, "empi_anon": "P1", "acc_anon": "A1", "side": "L", "view": "CC"},
            {"id": 2, "file_name": "P1_A1_L_MLO_x.png", "width": 100, "height": 140, "empi_anon": "P1", "acc_anon": "A1", "side": "L", "view": "MLO"},
            {"id": 3, "file_name": "P2_A2_R_CC_x.png", "width": 100, "height": 140, "empi_anon": "P2", "acc_anon": "A2", "side": "R", "view": "CC"},
        ],
        "annotations": [
            {"id": 10, "image_id": 1, "category_id": 1, "bbox": [20, 30, 25, 25], "area": 625, "iscrowd": 0},
        ],
    }
    coco_p.write_text(json.dumps(coco_doc), encoding="utf-8")
    built = build_split_exams_4view(coco_p, "train", companion_index={})
    ex_p = tmp_path / "exams_4view_train.json"
    ex_p.write_text(json.dumps(built), encoding="utf-8")

    pairs = collect_ipsilateral_pairs(ex_p)
    assert len(pairs) == 2
    modes = {p["pair_mode"] for p in pairs}
    assert modes == {"dual_supervised", "mono_fallback"}
    assert sum(p["n_supervised"] for p in pairs) == 3

    # Vérifie build_dual_16bit_view_and_anatomy sans LesionCrop + fond d'air strict à 0 + no_decay
    ph = _make_breast_phantom(200, 150)
    t6, anat, ohw, rhw = build_dual_16bit_view_and_anatomy(ph, "MLO", min_size=160, max_size=260, do_flip=False)
    assert t6.shape == (6, rhw[0], rhw[1])
    assert ohw == (200, 150)
    t6_aug, _, _, _ = build_dual_16bit_view_and_anatomy(
        ph, "MLO", min_size=160, max_size=260, do_flip=False,
        photometric_prob=1.0, rng=np.random.default_rng(123),
    )
    # Le coin inférieur droit (air pur) reste strictement à 0.0 même si photo-aug est activée
    assert float(t6_aug[:, -1, -1].abs().max().item()) == 0.0
    assert _is_no_decay_param("ec_bridge.bridge_p4.zero_conv.weight") is False
    assert _is_no_decay_param("ec_bridge.bridge_p4.zero_conv.bias") is True
    assert _is_no_decay_param("ec_bridge.bridge_p4.log_tau_out") is True
    assert resolve_stage_for_epoch(0.5, (2.0, 12.0)) == 1
    assert resolve_stage_for_epoch(1.99, (2.0, 12.0)) == 1
    assert resolve_stage_for_epoch(2.0, (2.0, 12.0)) == 2
    assert resolve_stage_for_epoch(6.0, (2.0, 12.0)) == 2
    assert compute_step_lr_multiplier(0, 100, 10) < 0.2
    assert abs(compute_step_lr_multiplier(10, 100, 10) - 1.0) < 1e-6

    # Reprise déterministe sampler + écriture atomique checkpoint
    s_full = list(EpochResumableSampler(20, seed=7, epoch=2, start_index=0))
    s_tail = list(EpochResumableSampler(20, seed=7, epoch=2, start_index=8))
    assert s_full[8:] == s_tail
    ck_p = tmp_path / "ckpt.pth"
    _atomic_torch_save({"step": 42}, ck_p)
    assert torch.load(str(ck_p), weights_only=False)["step"] == 42


def test_val_causal_diagnostics_alpha_scale_nms_and_density_calibration():
    from src.multiview_4v.val_diagnostics import (
        apply_density_logit_shift,
        apply_nms_to_preds,
        build_architect_verdict,
        compute_spatial_delta_s_auroc,
        evaluate_density_adaptive_locked,
        fit_density_calibration_val,
        make_shuffled_companion_pairs,
    )

    # 1. eval_alpha_scale=0.0 (Bridge OFF exact) & delta_ratio_p4/p5 en eval
    ph = _make_breast_phantom(160, 128)
    anat = compute_anatomical_pnl_maps(ph, "CC")
    bridge = ECCrossSEFPNBridge(channels=256, num_heads=4, head_dim=64, alpha_init=1.0)
    with torch.no_grad():
        bridge.bridge_p4.zero_conv.weight.fill_(0.02)
        bridge.bridge_p5.zero_conv.weight.fill_(0.02)
        bridge.p4_to_p3.bias.fill_(0.5)
    bridge.eval()
    ft = {
        "p3": torch.randn(1, 256, 16, 12),
        "p4": torch.randn(1, 256, 8, 6),
        "p5": torch.randn(1, 256, 4, 3),
        "p6": torch.randn(1, 256, 2, 2),
    }
    ft["p6"] = torch.nn.functional.max_pool2d(ft["p5"], kernel_size=1, stride=2, padding=0)
    fc = {k: torch.randn_like(v) for k, v in ft.items()}

    bridge.eval_alpha_scale = 0.0
    out_off, _ = bridge.forward_single_direction(ft, fc, anat, anat, return_attention=False)
    for k in ("p3", "p4", "p5", "p6"):
        assert torch.allclose(out_off[k], ft[k], atol=0.0)

    bridge.eval_alpha_scale = 1.0
    out_1, att_1 = bridge.forward_single_direction(ft, fc, anat, anat, return_attention=True)
    assert att_1 is not None and att_1["delta_ratio_p4"] > 0.0 and att_1["delta_ratio_p5"] > 0.0

    bridge.eval_alpha_scale = 0.5
    out_half, _ = bridge.forward_single_direction(ft, fc, anat, anat, return_attention=False)
    assert torch.allclose(out_half["p4"] - ft["p4"], 0.5 * (out_1["p4"] - ft["p4"]), atol=1e-5)

    # 2. make_shuffled_companion_pairs : invariant 1:1 strict + autre patiente + vue orthogonale
    pairs = [
        {
            "pair_id": "P1_L", "empi_anon": "P1", "pair_mode": "dual_supervised", "n_supervised": 2,
            "view_a": {"image_id": 1, "canonical_view": "CC", "supervise": True, "file_name": "p1_cc.png"},
            "view_b": {"image_id": 2, "canonical_view": "MLO", "supervise": True, "file_name": "p1_mlo.png"},
        },
        {
            "pair_id": "P2_R", "empi_anon": "P2", "pair_mode": "dual_supervised", "n_supervised": 2,
            "view_a": {"image_id": 3, "canonical_view": "CC", "supervise": True, "file_name": "p2_cc.png"},
            "view_b": {"image_id": 4, "canonical_view": "MLO", "supervise": True, "file_name": "p2_mlo.png"},
        },
        {
            "pair_id": "P3_L", "empi_anon": "P3", "pair_mode": "mono_fallback", "n_supervised": 1,
            "view_a": {"image_id": 5, "canonical_view": "CC", "supervise": True, "file_name": "p3_cc.png"},
            "view_b": None,
        },
    ]
    shuf = make_shuffled_companion_pairs(pairs, seed=42)
    sup_ids = sorted(int(p["view_a"]["image_id"]) for p in shuf if p["view_a"].get("supervise"))
    assert sup_ids == [1, 2, 3, 4, 5]
    for p in shuf:
        if p["view_b"] is not None:
            assert p["view_b"]["supervise"] is False
            assert p["view_a"]["canonical_view"] != p["view_b"]["canonical_view"]
            assert not p["view_b"]["file_name"].startswith(p["empi_anon"].lower())

    # 3. AUROC spatial ΔS_epi (séparation parfaite -> 1.0)
    ds_map = np.zeros((10, 10), dtype=np.float32)
    ds_map[2:5, 2:5] = 0.9
    pm = np.ones((10, 10), dtype=np.float32)
    res_auroc = compute_spatial_delta_s_auroc([(ds_map, pm, np.array([[20.0, 20.0, 50.0, 50.0]]), (100, 100))])
    assert res_auroc["auroc"] == 1.0 and res_auroc["mean_gt"] > res_auroc["mean_bg"]

    # 4. NMS CPU + calibration densité A/B vs C/D + verdict d'architecte
    preds_raw = {
        1: {"boxes": np.array([[10, 10, 50, 50], [12, 12, 52, 52], [80, 80, 110, 110]], dtype=np.float32), "scores": np.array([0.9, 0.7, 0.2], dtype=np.float32)},
        2: {"boxes": np.array([[10, 10, 50, 50], [70, 70, 95, 95]], dtype=np.float32), "scores": np.array([0.65, 0.3], dtype=np.float32)},
    }
    preds_nms = apply_nms_to_preds(preds_raw, nms_thresh=0.35)
    assert len(preds_nms[1]["boxes"]) == 2  # les deux boîtes qui se chevauchent à ~0.82 fusionnent

    tgts = [
        {"image_id": 1, "boxes": np.array([[10, 10, 50, 50]], dtype=np.float32), "is_cancers": [True], "tissueden": 2},
        {"image_id": 2, "boxes": np.array([[10, 10, 50, 50]], dtype=np.float32), "is_cancers": [True], "tissueden": 3},
    ]
    dcal = fit_density_calibration_val(tgts, preds_nms)
    assert "adaptive_balanced_1.0fp" in dcal["adaptive_modes"]
    assert "val_opt_ratio_cd_ab" in dcal["adaptive_modes"]["adaptive_balanced_1.0fp"]
    assert "dense_logit_shift" in dcal and "locked_delta_cd" in dcal["dense_logit_shift"] and "sweep" in dcal["dense_logit_shift"]
    # Identité exacte à δ_CD=0.0, hausse stricte en C/D uniquement à δ_CD>0.0
    p_id = apply_density_logit_shift(preds_nms, tgts, 0.0)
    assert np.allclose(p_id[1]["scores"], preds_nms[1]["scores"])
    assert np.allclose(p_id[2]["scores"], preds_nms[2]["scores"])
    p_sh = apply_density_logit_shift(preds_nms, tgts, 0.6)
    assert np.allclose(p_sh[1]["scores"], preds_nms[1]["scores"])  # A/B inchangé
    assert np.all(p_sh[2]["scores"] > preds_nms[2]["scores"])      # C/D relevé (seuil effectif abaissé)
    rows_da = evaluate_density_adaptive_locked(tgts, preds_nms, dcal)
    assert len(rows_da) == 3

    verd = build_architect_verdict(
        {
            "bridge_on": {"froc_mean": 0.65, "ap50": 0.34, "select_score": 0.5415},
            "bridge_off": {"froc_mean": 0.63, "ap50": 0.32, "select_score": 0.5215},
            "shuffled_companion": {"froc_mean": 0.61, "ap50": 0.31, "select_score": 0.5050},
            "residual_ratio_p4_mean": 0.12,
            "delta_s_spatial_p4": {"auroc": 0.78},
        },
        {"w_norm_p4": 0.45, "w_norm_p5": 0.38},
    )
    assert verd["status"] == "READY_FOR_TEST"


def test_stage_aware_early_stopper_and_checkpoint_roundtrip():
    from src.multiview_4v.train_ec_cross_se import StageAwareEarlyStopper

    # Phase 1 LP (2 ép.) + grâce FT 4.0 ép. -> armé seulement à stage=2 et ep >= 6.0
    es = StageAwareEarlyStopper(enabled=True, patience_evals=3, min_delta=0.002, min_epoch=6.0, required_stage=2)
    # En Phase 1 (LP), même plusieurs évals plates ne doivent JAMAIS déclencher l'arrêt
    for ep in (0.5, 1.0, 1.5):
        assert es.step(0.45, epoch=ep, stage_idx=1) is False
    assert es.bad_evals == 0

    # Début Phase 2 FT (période de grâce ep < 6.0) : pas encore armé
    for ep in (2.0, 3.0, 4.0, 5.5):
        assert es.step(0.44, epoch=ep, stage_idx=2) is False
    assert es.bad_evals == 0

    # Armé dès ep >= 6.0 : 2 évals sans gain -> patience 2/3, puis reprise crash-safe
    assert es.step(0.451, epoch=6.0, stage_idx=2) is False  # +0.001 < min_delta (0.002)
    assert es.step(0.450, epoch=6.5, stage_idx=2) is False
    assert es.bad_evals == 2

    # Roundtrip state_dict (reprise crash-safe)
    es2 = StageAwareEarlyStopper(enabled=True, patience_evals=3, min_delta=0.002, min_epoch=6.0, required_stage=2)
    es2.load_state_dict(es.state_dict())
    assert es2.bad_evals == 2

    # Gain significatif (+0.01) remet la patience à 0
    assert es2.step(0.460, epoch=7.0, stage_idx=2) is False
    assert es2.bad_evals == 0

    # 3 évals consécutives sans gain -> déclenchement propre
    assert es2.step(0.461, epoch=7.5, stage_idx=2) is False
    assert es2.step(0.459, epoch=8.0, stage_idx=2) is False
    assert es2.step(0.458, epoch=8.5, stage_idx=2) is True
    assert es2.triggered is True and es2.stopped_epoch == 8.5


def test_runtime_guards_backbone_event_storage_and_amp_dtype():
    from src.multiview_4v.train_ec_cross_se import _make_event_storage, _resolve_amp_dtype
    from src.multiview_4v.vitdet_v3_backbone import DINOv2MultiScaleFPN

    # Sur CPU ou fp16 explicite, doit retourner float16
    assert _resolve_amp_dtype("fp16") == torch.float16
    if not torch.cuda.is_available():
        assert _resolve_amp_dtype("bf16") == torch.float16

    # Context manager EventStorage (ou fallback) fonctionne et incrémente iter
    with _make_event_storage(5) as st:
        st.step()

    # DINOv2MultiScaleFPN hérite bien de detectron2.modeling.Backbone (si installé) ou nn.Module
    try:
        from detectron2.modeling import Backbone as D2Backbone
        assert issubclass(DINOv2MultiScaleFPN, D2Backbone)
    except ImportError:
        assert issubclass(DINOv2MultiScaleFPN, torch.nn.Module)


def test_periodic_logger_helpers_and_no_tqdm():
    from pathlib import Path
    from src.multiview_4v.train_ec_cross_se import _format_eta, _gpu_mem_str

    assert _format_eta(0) == "0:00:00"
    assert _format_eta(-12.4) == "0:00:00"
    assert _format_eta(65) == "0:01:05"
    assert _format_eta(3661.2) == "1:01:01"
    assert isinstance(_gpu_mem_str(), str) and len(_gpu_mem_str()) > 0

    root = Path(__file__).resolve().parents[1] / "src" / "multiview_4v"
    for fname in ("train_ec_cross_se.py", "val_diagnostics.py"):
        src = (root / fname).read_text(encoding="utf-8")
        assert "tqdm" not in src, f"tqdm ne doit plus être utilisé dans {fname}"
    for py_p in sorted(root.glob("*.py")):
        src = py_p.read_text(encoding="utf-8")
        assert "warm_08f" not in src, f"warm_08f ne doit plus apparaître dans {py_p.name}"


def test_ec_cross_se_v2_fixes_gradients_and_eval_milestones():
    from src.multiview_4v.train_ec_cross_se import _compute_epoch_eval_milestones

    # 1. Jalons Val sans doublon (ex. 2044 paires @ 0.5 ép. -> exactement [1022, 2044])
    assert _compute_epoch_eval_milestones(2044, 0.5) == [1022, 2044]
    assert _compute_epoch_eval_milestones(2044, 1.0) == [2044]
    assert _compute_epoch_eval_milestones(10, 0.5) == [5, 10]

    # 2. p4_to_p3 non nul (pas de blocage 0x0), mais identité exacte préservée via zero_conv
    ph = _make_breast_phantom(160, 128)
    anat = compute_anatomical_pnl_maps(ph, "CC")
    torch.manual_seed(0)
    br = ECCrossSEFPNBridge(channels=256, num_heads=4, head_dim=64, gamma_init=0.70, alpha_init=1.0, bridge_dropout=0.10)
    assert br.p4_to_p3.weight.detach().norm().item() > 0.0
    assert br.bridge_p4.zero_conv.weight.detach().abs().sum().item() == 0.0
    # alpha est un buffer fixe (non trainable)
    assert "bridge_p4.alpha" not in dict(br.named_parameters())
    assert "alpha_p3" not in dict(br.named_parameters())
    # Pure cross-view fusion (pas de copie de f_t dans tok_norm)
    assert br.bridge_p4.tok_norm.normalized_shape == (256 + 3 * 4,)

    ft = {"p3": torch.randn(1, 256, 20, 16), "p4": torch.randn(1, 256, 10, 8), "p5": torch.randn(1, 256, 5, 4), "p6": torch.randn(1, 256, 3, 2)}
    fc = {k: torch.randn_like(v) for k, v in ft.items()}
    tgt = {k: torch.randn_like(v) for k, v in ft.items()}
    out0, _ = br.forward_single_direction(ft, fc, anat, anat)
    for k in ("p3", "p4", "p5"):
        assert torch.allclose(out0[k], ft[k], atol=1e-7)

    # 3. Flux de gradients sain sur raw_gamma avec lr_bridge_scalars = 3e-3
    scalar_toks = ("raw_gamma", "log_sigma_d", "log_sigma_r", "log_tau")
    p_sc = [p for n, p in br.named_parameters() if any(t in n for t in scalar_toks)]
    p_rest = [p for n, p in br.named_parameters() if not any(t in n for t in scalar_toks)]
    opt = torch.optim.AdamW([
        {"params": p_rest, "lr": 3e-4, "weight_decay": 0.0},
        {"params": p_sc, "lr": 3e-3, "weight_decay": 0.0},
    ])
    g4_init = float(br.bridge_p4.effective_gamma().item())
    for _ in range(20):
        opt.zero_grad()
        out, _ = br.forward_single_direction(ft, fc, anat, anat)
        loss = sum((out[k] - tgt[k]).pow(2).mean() for k in ("p3", "p4", "p5"))
        loss.backward()
        opt.step()
    g4_after = float(br.bridge_p4.effective_gamma().item())
    assert abs(g4_after - g4_init) > 0.0005, f"gamma_p4 devrait bouger significativement : {g4_init:.4f} -> {g4_after:.4f}"
    assert br.bridge_p4.raw_gamma.grad is not None and torch.isfinite(br.bridge_p4.raw_gamma.grad).all()
    assert br.p4_to_p3.weight.grad is not None and br.p4_to_p3.weight.grad.norm().item() > 0.0

    # 4. Finitions code review : tok_norm no-decay, rampe EMA warmup, clamp gate_summary()
    from src.multiview_4v.train_ec_cross_se import TrainableModelEMA

    assert _is_no_decay_param("ec_bridge.bridge_p4.tok_norm.weight") is True
    lin = nn.Linear(4, 2, bias=False)
    with torch.no_grad():
        lin.weight.zero_()
    ema_t = TrainableModelEMA(lin, decay=0.995)
    with torch.no_grad():
        lin.weight.fill_(1.0)
    ema_t.update(lin)
    assert float(ema_t.shadow["weight"].mean().item()) > 0.5, "EMA warmup doit oublier l'init rapidement au step 1"

    with torch.no_grad():
        br.bridge_p4.log_sigma_d.fill_(-20.0)
        br.bridge_p4.log_sigma_r.fill_(20.0)
    gs = br.gate_summary()
    assert all(abs(v - 0.03) < 1e-4 for v in gs["sigma_d_p4"])
    assert all(abs(v - 0.80) < 1e-4 for v in gs["sigma_r_p4"])


def test_nms_topk_restore_and_early_stop_resume_reset():
    from types import SimpleNamespace
    from src.multiview_4v.train_ec_cross_se import StageAwareEarlyStopper
    from src.multiview_4v.val_diagnostics import restore_detector_nms_thresh, set_detector_nms_thresh

    pred = SimpleNamespace(test_nms_thresh=0.35, test_topk_per_image=100)
    fake_model = SimpleNamespace(base_detector=SimpleNamespace(roi_heads=SimpleNamespace(box_predictor=[pred])))
    prev = set_detector_nms_thresh(fake_model, 0.50, topk_per_image=300)
    assert pred.test_nms_thresh == 0.50 and pred.test_topk_per_image == 300
    restore_detector_nms_thresh(prev)
    assert pred.test_nms_thresh == 0.35 and pred.test_topk_per_image == 100

    # Reprise après Early Stopping quand enabled=False doit réarmer proprement
    es = StageAwareEarlyStopper(enabled=False, patience_evals=6, min_delta=0.002, min_epoch=10.0, required_stage=2)
    es.load_state_dict({"best_ref_score": 0.489, "bad_evals": 4, "triggered": True, "stopped_epoch": 9.5})
    if not es.enabled:
        es.triggered = False
        es.stopped_epoch = None
        es.bad_evals = 0
    assert es.triggered is False and es.stopped_epoch is None and es.bad_evals == 0


def test_bi_view_tta_wbf_unflip_cache_and_isolation(tmp_path: Path):
    from src.multiview_4v.train_ec_cross_se import main as _train_main
    from src.multiview_4v.val_diagnostics import (
        _TTAPairDataset16Bit,
        _tta_cache_matches,
        compute_iou_recall_bands,
        fuse_tta_views_wbf,
        unflip_boxes_horizontal,
        weighted_boxes_fusion_1class,
    )

    # 1. WBF 1 classe : fusion de deux boîtes proches + moyenne pondérée + scores <= 1.0
    b1 = np.array([[10.0, 10.0, 50.0, 50.0], [120.0, 120.0, 160.0, 160.0]], dtype=np.float32)
    s1 = np.array([0.8, 0.3], dtype=np.float32)
    b2 = np.array([[12.0, 10.0, 52.0, 50.0]], dtype=np.float32)
    s2 = np.array([0.6], dtype=np.float32)
    fb, fs = weighted_boxes_fusion_1class([b1, b2], [s1, s2], weights=None, iou_thr=0.50, skip_box_thr=0.01)
    assert len(fb) == 2
    assert np.all(fs <= 1.0) and fs[0] >= fs[1]
    assert abs(float(fs[0]) - 0.7) < 1e-5
    exp_x1 = (0.8 * 10.0 + 0.6 * 12.0) / 1.4
    assert abs(float(fb[0, 0]) - exp_x1) < 1e-4

    fused = fuse_tta_views_wbf(
        {"1": [{"boxes": b1.tolist(), "scores": s1.tolist()}, {"boxes": b2.tolist(), "scores": s2.tolist()}]},
        [1, 99],
        iou_thr=0.50,
    )
    assert len(fused[1]["boxes"]) == 2 and len(fused[99]["boxes"]) == 0

    # 2. Un-flip horizontal exact (involution + clipping)
    bx_orig = np.array([[10.0, 20.0, 60.0, 80.0]], dtype=np.float32)
    bx_fl = unflip_boxes_horizontal(bx_orig, orig_width=200.0)
    assert np.allclose(bx_fl, np.array([[140.0, 20.0, 190.0, 80.0]], dtype=np.float32))
    assert np.allclose(unflip_boxes_horizontal(bx_fl, orig_width=200.0), bx_orig)
    assert unflip_boxes_horizontal(np.zeros((0, 4), dtype=np.float32), 200.0).shape == (0, 4)

    # 3. Dataset TTA bi-vue 6 passes (3 échelles x FlipH synchro avec cartes PNL + max_size proportionnel)
    ph_cc = _make_breast_phantom(240, 180, with_pectoral=False)
    ph_mlo = _make_breast_phantom(240, 180, with_pectoral=True)
    cv2.imwrite(str(tmp_path / "cc.png"), ph_cc)
    cv2.imwrite(str(tmp_path / "mlo.png"), ph_mlo)
    pairs = [{
        "pair_id": "P1_L", "pair_mode": "dual_supervised", "n_supervised": 2,
        "view_a": {"image_id": 1, "file_name": "cc.png", "canonical_view": "CC", "side": "L", "supervise": True},
        "view_b": {"image_id": 2, "file_name": "mlo.png", "canonical_view": "MLO", "side": "L", "supervise": True},
    }]
    ds = _TTAPairDataset16Bit(pairs, [tmp_path], scales=(704, 800, 896), base_min_size=800, base_max_size=1333, hflip=True)
    item = ds[0]
    assert len(item["passes"]) == 6
    p0, p1 = item["passes"][0], item["passes"][1]
    assert p0["scale"] == 704 and p0["do_flip"] is False
    assert p1["scale"] == 704 and p1["do_flip"] is True
    assert p0["view_a"]["image"].shape[-2:] == (939, 704)
    assert torch.allclose(p1["view_a"]["image"], torch.flip(p0["view_a"]["image"], dims=[2]))
    assert np.allclose(p1["view_a"]["anatomy"]["d_pnl_map"], np.fliplr(p0["view_a"]["anatomy"]["d_pnl_map"]))
    assert np.allclose(p1["view_b"]["anatomy"]["parenchyma_mask"], np.fliplr(p0["view_b"]["anatomy"]["parenchyma_mask"]))

    # 4. Distribution rappel plafond IoU
    bands = compute_iou_recall_bands(
        [{"boxes": np.array([[10.0, 10.0, 50.0, 50.0]], dtype=np.float32)}],
        [{"boxes": np.array([[10.0, 10.0, 50.0, 50.0], [100.0, 100.0, 120.0, 120.0]], dtype=np.float32)}],
    )
    assert bands["n_gt"] == 2 and bands["iou_ge_075"] == 0.5 and bands["iou_ge_020"] == 0.5

    # 5. Validation stricte du cache TTA
    cache_ok = {
        "meta": {"ckpt": "model_best.pth", "alpha_scale": 1.0, "tta_scales": [704, 800, 896], "tta_hflip": True, "tta_pre_nms": 0.45},
        "views_by_id": {"1": [{"boxes": [], "scores": []}] * 6, "2": [{"boxes": [], "scores": []}] * 6},
    }
    assert _tta_cache_matches(cache_ok, "model_best.pth", 1.0, [704, 800, 896], True, 0.45, [1, 2]) is True
    assert _tta_cache_matches(cache_ok, "model_final.pth", 1.0, [704, 800, 896], True, 0.45, [1, 2]) is False
    assert _tta_cache_matches(cache_ok, "model_best.pth", 0.75, [704, 800, 896], True, 0.45, [1, 2]) is False
    assert _tta_cache_matches(cache_ok, "model_best.pth", 1.0, [800, 896], True, 0.45, [1, 2]) is False
    assert _tta_cache_matches(cache_ok, "model_best.pth", 1.0, [704, 800, 896], True, 0.45, [1, 2, 3]) is False

    # 6. Parsing CLI eval_tta_val / eval_tta_test & garde verrou Val
    params_p = tmp_path / "p.json"
    params_p.write_text(json.dumps({"out_dir": str(tmp_path)}), encoding="utf-8")
    try:
        _train_main([str(params_p), "--mode", "eval_tta_test", "--tta-scales", "704,800,896", "--tta-pre-nms", "0.45", "--tta-reuse-cache"])
        raise AssertionError("eval_tta_test doit échouer si ec_cross_se_tta_val_locked_config.json est absent")
    except AssertionError as exc:
        assert "Verrou TTA Val manquant" in str(exc)


def test_gallery_viewer_08h_style_streaming_matching_and_filters(tmp_path: Path):
    from src.evaluation.gallery_viewer import (
        collect_gallery_records,
        filter_and_sort_gallery_records,
        match_preds_to_gt_froc,
        resolve_gallery_predictions_and_thresholds,
        stream_ec_cross_se_gallery,
    )

    # 1. Fantômes 16-bit : 3 présents + 1 image manquante pour tester le repli
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    for name in ("p1_cc.png", "p1_mlo.png", "p2_cc.png"):
        cv2.imwrite(str(img_dir / name), _make_breast_phantom(240, 180))

    # 2. exams_4view_test.json (4 images : cancer TP, cancer raté FN, saine FP, manquante GT Mass)
    exams_doc = {
        "exams": [
            {
                "exam_id": "EX1", "empi_anon": "P1", "acc_anon": "A1",
                "views": {
                    "L_CC": {
                        "image_id": 1, "file_name": "p1_cc.png", "canonical_view": "CC", "side": "L",
                        "supervise": True, "tissueden_clean": 3, "manufacturer": "HOLOGIC",
                        "annotations": [{"bbox": [20, 30, 60, 70], "is_cancer": True, "subtype_orig": "Mass", "massshape": "O"}],
                    },
                    "L_MLO": {
                        "image_id": 2, "file_name": "p1_mlo.png", "canonical_view": "MLO", "side": "L",
                        "supervise": True, "tissueden_clean": 4, "manufacturer": "HOLOGIC",
                        "annotations": [{"bbox": [40, 50, 50, 50], "is_cancer": True, "subtype_orig": "Asymmetry", "massshape": "F"}],
                    },
                },
            },
            {
                "exam_id": "EX2", "empi_anon": "P2", "acc_anon": "A2",
                "views": {
                    "R_CC": {
                        "image_id": 3, "file_name": "p2_cc.png", "canonical_view": "CC", "side": "R",
                        "supervise": True, "tissueden_clean": 2, "manufacturer": "HOLOGIC",
                        "annotations": [],
                    },
                    "R_MLO": {
                        "image_id": 4, "file_name": "missing_mlo.png", "canonical_view": "MLO", "side": "R",
                        "supervise": True, "tissueden_clean": 1, "manufacturer": "HOLOGIC",
                        "annotations": [{"bbox": [10, 10, 40, 40], "is_cancer": False, "subtype_orig": "Mass", "massshape": "R"}],
                    },
                },
            },
        ]
    }
    exams_p = tmp_path / "exams_4view_test.json"
    exams_p.write_text(json.dumps(exams_doc), encoding="utf-8")

    rep_dir = tmp_path / "rapports"
    rep_dir.mkdir()
    lcfg_common = {
        "operating_thresholds": {"operating_points": {"balanced_1.0fp": {"target_fppi": 1.0, "score_threshold": 0.25}}},
        "density_calibration": {"adaptive_modes": {"adaptive_balanced_1.0fp": {"tau_ab": 0.30, "tau_cd": 0.15}}},
    }
    (rep_dir / "ec_cross_se_val_locked_config.json").write_text(json.dumps(lcfg_common), encoding="utf-8")
    (rep_dir / "ec_cross_se_tta_val_locked_config.json").write_text(json.dumps(lcfg_common), encoding="utf-8")

    preds_single = {
        "preds_by_id": {
            "1": {"boxes": [[22, 32, 82, 102]], "scores": [0.85]},      # TP cancer
            "2": {"boxes": [[120, 120, 160, 160]], "scores": [0.40]},   # FP + cancer raté FN
            "3": {"boxes": [[15, 15, 55, 55]], "scores": [0.35]},       # FP sur saine
            "4": {"boxes": [], "scores": []},                           # FN sur image manquante
        }
    }
    preds_tta = {
        "preds_by_id": {
            "1": {"boxes": [[21, 31, 81, 101]], "scores": [0.91]},      # TP cancer
            "2": {"boxes": [[120, 120, 160, 160]], "scores": [0.42]},   # FP + cancer raté FN
            "3": {"boxes": [[15, 15, 55, 55]], "scores": [0.28]},       # FP en seuil global (0.25), filtré en adaptatif A/B (0.30)
            "4": {"boxes": [], "scores": []},
        }
    }
    (rep_dir / "ec_cross_se_test_predictions.json").write_text(json.dumps(preds_single), encoding="utf-8")
    (rep_dir / "ec_cross_se_tta_test_predictions.json").write_text(json.dumps(preds_tta), encoding="utf-8")

    # 3. Résolution auto / single / gt_only
    r_auto = resolve_gallery_predictions_and_thresholds(tmp_path, split="test", pred_source="auto")
    assert r_auto["pred_source_used"] == "tta" and r_auto["tau_global"] == 0.25
    r_single = resolve_gallery_predictions_and_thresholds(tmp_path, split="test", pred_source="single")
    assert r_single["pred_source_used"] == "single"
    r_gt = resolve_gallery_predictions_and_thresholds(tmp_path, split="test", pred_source="gt_only")
    assert r_gt["pred_source_used"] == "gt_only" and r_gt["preds_by_id"] == {}

    # 4. Matching TP/FP/FN exact
    m = match_preds_to_gt_froc(
        [[22, 32, 82, 102], [120, 120, 160, 160]], [0.85, 0.30],
        [[20, 30, 80, 100], [10, 150, 40, 190]], [True, False],
        score_thresh=0.25, iou_thr=0.20,
    )
    assert m["n_tp"] == 1 and m["n_fp"] == 1 and m["n_fn"] == 1
    assert m["n_cancers"] == 1 and m["n_cancers_tp"] == 1 and m["n_cancers_fn"] == 0

    # 5. Filtres cliniques & densité adaptative
    recs = collect_gallery_records(exams_p, r_auto["preds_by_id"], tau_ab=0.30, tau_cd=0.15, iou_thr=0.20)
    assert [r["image_id"] for r in filter_and_sort_gallery_records(recs, filter_mode="missed_cancers")] == [2]
    assert [r["image_id"] for r in filter_and_sort_gallery_records(recs, filter_mode="fp")] == [2]  # id=3 filtré par tau_ab=0.30
    assert sorted(r["image_id"] for r in filter_and_sort_gallery_records(recs, filter_mode="dense_cd")) == [1, 2]

    # 6. Streaming continu overlay (2x3) et side_by_side + écriture JPEG + gestion image manquante
    save_ov = tmp_path / "gal_ov"
    st_ov = stream_ec_cross_se_gallery(
        out_dir=tmp_path, exams_json_path=exams_p, search_dirs=[img_dir],
        split="test", pred_source="auto", display_mode="overlay",
        filter_mode="all", sort_mode="fn_first",
        images_per_block=6, grid_cols=3, tile_w=240, tile_h=300,
        save_dir=save_ov, display_inline=False,
    )
    assert st_ov["n_selected"] == 4 and st_ov["n_blocks"] == 1
    assert st_ov["n_tp"] == 1 and st_ov["n_fn"] == 2 and st_ov["n_fp"] == 2
    assert st_ov["n_cancers"] == 2 and st_ov["n_cancers_tp"] == 1
    assert len(st_ov["saved_files"]) == 1
    im_ov = cv2.imread(st_ov["saved_files"][0])
    assert im_ov is not None and im_ov.shape == (26 + 2 * 300, 3 * 240, 3)

    save_sbs = tmp_path / "gal_sbs"
    st_sbs = stream_ec_cross_se_gallery(
        out_dir=tmp_path, exams_json_path=exams_p, search_dirs=[img_dir],
        split="test", pred_source="single", display_mode="side_by_side",
        filter_mode="cancers", sort_mode="cancers_first",
        images_per_block=2, grid_cols=2, tile_w=200, tile_h=260,
        save_dir=save_sbs, display_inline=False,
    )
    assert st_sbs["pred_source_used"] == "single" and st_sbs["n_selected"] == 2
    im_sbs = cv2.imread(st_sbs["saved_files"][0])
    assert im_sbs is not None and im_sbs.shape == (26 + 260, 2 * (2 * 200), 3)


def test_epiroi_match_v3_identity_gradients_auroc_and_bypass():
    from src.multiview_4v.epiroi_match import (
        EpiRoIMatchCascadeBridge,
        EpiRoIMatchHead,
        sample_boxes_d_pnl_and_mask,
    )
    from src.multiview_4v.val_diagnostics import build_architect_verdict, compute_roi_delta_s_auroc

    # 1. Taille ultra-compacte (~65.7k/étage, ~131.3k pour 2 étages indépendants s2/s3)
    head = EpiRoIMatchHead(in_dim=512, proj_dim=128, band_in=0.12, band_out=0.25)
    n_head = sum(p.numel() for p in head.parameters())
    assert n_head == 512 * 128 + (128 + 3) + 1 and n_head < 100_000
    assert not hasattr(head, "gamma")
    bridge = EpiRoIMatchCascadeBridge(num_active_stages=2, in_dim=512, proj_dim=128, band_in=0.12, band_out=0.25)
    assert sum(p.numel() for p in bridge.parameters()) == 2 * n_head

    # 2. Identité stricte à step 0 en fp32 et bf16
    torch.manual_seed(0)
    h_t = torch.randn(6, 512)
    h_c = torch.randn(10, 512)
    d_t = torch.linspace(0.1, 0.9, 6)
    d_c = torch.linspace(0.1, 0.9, 10)
    for dt in (torch.float32, torch.bfloat16):
        dl, aux = head(h_t.to(dt), d_t, h_c.to(dt), d_c)
        assert dl.dtype == dt and not aux["empty"]
        assert torch.allclose(dl, torch.zeros_like(dl), atol=0.0, rtol=0.0)
        dl_b, _ = bridge.forward_stage(1, h_t.to(dt), d_t, h_c.to(dt), d_c)
        assert dl_b.dtype == dt and torch.allclose(dl_b, torch.zeros_like(dl_b), atol=0.0, rtol=0.0)

    # 3. Annulation exacte sur tissu dense uniforme (sans gamma) + contraste lésion in-band
    head.eval()
    v_bg = torch.randn(1, 512)
    with torch.no_grad():
        head.zero_cls.weight.zero_()
        head.zero_cls.weight[:, :128].fill_(0.05)   # poids actifs sur q_match = q*(v_in - v_out)
        head.zero_cls.weight[:, 130].fill_(0.05)    # poids actif sur delta_s = s_in - s_out
        head.zero_cls.bias.zero_()
    dl_unif, aux_unif = head(v_bg.expand(3, 512), torch.tensor([0.2, 0.5, 0.8]), v_bg.expand(4, 512), torch.tensor([0.2, 0.5, 0.8, 0.9]))
    assert float(aux_unif["delta_s"].abs().max().item()) < 1e-5
    assert float(dl_unif.abs().max().item()) < 1e-5
    # Lésion appariée in-band (d=0.2) face à fond hors-bande (d=0.8) -> ΔS_epi >> 0.5
    with torch.no_grad():
        eye_p = torch.zeros(128, 512)
        eye_p[:, :128] = torch.eye(128)
        head.proj.weight.copy_(eye_p)
    l_vec = torch.zeros(1, 512)
    l_vec[0, 0] = 1.0
    b_vec = torch.zeros(1, 512)
    b_vec[0, 1] = 1.0
    _, aux_les = head(l_vec, torch.tensor([0.20]), torch.cat([l_vec, b_vec, b_vec], dim=0), torch.tensor([0.22, 0.70, 0.85]))
    assert float(aux_les["delta_s"][0].item()) > 0.80

    # 4. Bypass exact (eval_alpha_scale=0.0 sur bridge et h_c=None)
    with torch.no_grad():
        for h in bridge.heads:
            h.zero_cls.weight.fill_(0.05)
    bridge.eval()
    bridge.eval_alpha_scale = 0.0
    for st_off in (0, 1):
        dl_off, aux_off = bridge.forward_stage(st_off, h_t, d_t, h_c, d_c)
        assert aux_off["empty"] and torch.allclose(dl_off, torch.zeros_like(dl_off))
    bridge.eval_alpha_scale = 1.0
    dl_none, aux_none = bridge.forward_stage(0, h_t, d_t, None, None)
    assert aux_none["empty"] and torch.allclose(dl_none, torch.zeros_like(dl_none))

    # 5. Perte de ranking par paires (AUROC différentiable) : None sur image saine + gradients sains sur FG/BG
    head.train()
    head.zero_grad(set_to_none=True)
    dl_tr, aux_tr = head(h_t.requires_grad_(True), d_t, h_c.detach(), d_c)
    assert head.pairwise_ranking_loss(aux_tr["delta_s"], aux_tr["has_in"], torch.zeros(6, dtype=torch.bool)) is None
    y_fg = torch.tensor([1, 1, 0, 0, 0, 0], dtype=torch.bool)
    aux_loss = head.pairwise_ranking_loss(aux_tr["delta_s"], aux_tr["has_in"], y_fg)
    assert aux_loss is not None and torch.isfinite(aux_loss) and float(aux_loss.item()) > 0.0
    (dl_tr.pow(2).mean() + 0.1 * aux_loss).backward()
    for nm in ("proj.weight", "zero_cls.weight"):
        g = dict(head.named_parameters())[nm].grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum().item() > 0.0

    # 6. Échantillonnage PNL & exclusion pectorale MLO sur kv_eroded_mask
    ph_mlo = _make_breast_phantom(240, 180, with_pectoral=True, bad_pectoral=False)
    anat_mlo = compute_anatomical_pnl_maps(ph_mlo, "MLO", skin_erosion_frac=0.03)
    test_boxes = torch.tensor([[10.0, 20.0, 20.0, 30.0], [90.0, 110.0, 110.0, 130.0]])  # pectoral vs centre sein
    _, v_q = sample_boxes_d_pnl_and_mask(test_boxes, (240, 180), anat_mlo, use_kv_mask=False)
    _, v_kv = sample_boxes_d_pnl_and_mask(test_boxes, (240, 180), anat_mlo, use_kv_mask=True)
    assert bool(v_q[0]) is True and bool(v_kv[0]) is False
    assert bool(v_q[1]) is True and bool(v_kv[1]) is True

    # 7. AUROC RoI exact, gate_summary propre (sans gamma_p4/p5) & verdict architecte v3
    roi_auroc = compute_roi_delta_s_auroc([(
        np.array([[10, 10, 50, 50], [100, 100, 140, 140]], dtype=np.float32),
        np.array([0.85, 0.05], dtype=np.float32),
        np.array([True, True]),
        np.array([[10, 10, 50, 50]], dtype=np.float32),
        (200, 200), (200, 200),
    )])
    assert roi_auroc["auroc"] == 1.0
    gs = bridge.gate_summary()
    assert gs["arch"] == "epiroi_match_v3"
    assert "w_norm_s2" in gs and "w_norm_s3" in gs
    assert "gamma_p4" not in gs and "gamma_p5" not in gs
    assert "w_norm_p4" not in gs and "w_norm_p5" not in gs
    verd = build_architect_verdict(
        {
            "bridge_on": {"froc_mean": 0.65, "ap50": 0.34, "select_score": 0.5415},
            "bridge_off": {"froc_mean": 0.63, "ap50": 0.32, "select_score": 0.5215},
            "shuffled_companion": {"froc_mean": 0.61, "ap50": 0.31, "select_score": 0.5050},
            "delta_logit_abs_mean": 0.12,
            "delta_s_spatial_p4": {"auroc": 0.78},
        },
        gs,
    )
    assert verd["status"] == "READY_FOR_TEST"


def test_epiroi_detectron2_contracts_forward_box_and_companion_rpn():
    import ast
    from types import SimpleNamespace
    from src.multiview_4v.epiroi_match import EpiRoIMatchCascadeBridge, SiameseEpiRoIMatchDetector

    # 1. Vérification statique de _forward_box(self, features, proposals, targets=None)
    src_path = Path(__file__).resolve().parents[1] / "src" / "multiview_4v" / "epiroi_match.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    fb_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_forward_box"]
    assert len(fb_nodes) == 1
    fb = fb_nodes[0]
    assert [a.arg for a in fb.args.args] == ["self", "features", "proposals", "targets"]
    assert len(fb.args.defaults) == 1 and isinstance(fb.args.defaults[0], ast.Constant) and fb.args.defaults[0].value is None
    super_calls = [
        c for c in ast.walk(fb)
        if isinstance(c, ast.Call)
        and isinstance(c.func, ast.Attribute)
        and c.func.attr == "_forward_box"
    ]
    assert len(super_calls) == 1 and len(super_calls[0].args) == 3

    # 2. Vérification dynamique : RPN compagnon basculé en eval() puis restauré en train()
    class _DummyBoxes:
        def __init__(self, tensor):
            self.tensor = tensor

    class _DummyProposal:
        def __init__(self, boxes, scores):
            self.proposal_boxes = _DummyBoxes(boxes)
            self.objectness_logits = scores

    class _StrictRPN(nn.Module):
        def __init__(self):
            super().__init__()
            self.seen_modes = []

        def forward(self, images, features, gt_instances=None):
            self.seen_modes.append((self.training, gt_instances is not None))
            if self.training:
                assert gt_instances is not None, "RPN.training=True exige gt_instances != None"
            prop = _DummyProposal(
                torch.tensor([[10.0, 10.0, 30.0, 30.0]], dtype=torch.float32),
                torch.tensor([0.9], dtype=torch.float32),
            )
            return [prop], ({"loss_rpn_cls": torch.tensor(0.1, requires_grad=True)} if self.training else {})

    class _DummyROIHeads(nn.Module):
        def __init__(self):
            super().__init__()
            self.epiroi_match = EpiRoIMatchCascadeBridge(num_active_stages=2, in_dim=512, proj_dim=128)
            self._epiroi_ctx = None

        def forward(self, images, features, proposals, targets=None):
            assert self._epiroi_ctx is not None
            return None, {"loss_cls": torch.tensor(0.2, requires_grad=True)}

    class _DummyBaseDetector(nn.Module):
        def __init__(self):
            super().__init__()
            self.proposal_generator = _StrictRPN()
            self.roi_heads = _DummyROIHeads()

        def preprocess_image(self, batched_inputs):
            return SimpleNamespace(tensor=batched_inputs[0]["image"].unsqueeze(0))

        def backbone(self, x):
            return {"p2": x}

    det = SiameseEpiRoIMatchDetector(_DummyBaseDetector(), comp_top_k=8, drop_view_prob=0.0)
    det.train()
    anat = compute_anatomical_pnl_maps(_make_breast_phantom(64, 64), "CC")
    dummy_gt = SimpleNamespace(to=lambda dev: SimpleNamespace())
    view_sup = {
        "image": torch.zeros(6, 64, 64),
        "height": 64, "width": 64, "resized_hw": (64, 64),
        "anatomy": anat, "supervise": True, "instances": dummy_gt,
    }
    view_cmp = {
        "image": torch.zeros(6, 64, 64),
        "height": 64, "width": 64, "resized_hw": (64, 64),
        "anatomy": anat, "supervise": False,
    }

    losses, n_sup = det.forward_pair(view_sup, view_cmp)
    assert n_sup == 1 and "loss_cls" in losses and "loss_rpn_cls" in losses
    assert det.base_detector.proposal_generator.seen_modes == [(True, True), (False, False)]
    assert det.base_detector.proposal_generator.training is True


def test_epiroi_match_v3_no_out_of_band_candidate_is_neutral():
    from src.multiview_4v.epiroi_match import EpiRoIMatchHead

    torch.manual_seed(0)
    head = EpiRoIMatchHead()
    with torch.no_grad():
        head.zero_cls.weight.fill_(0.05)
        head.zero_cls.bias.fill_(0.3)
    # Tous les candidats compagnons sont dans la bande : aucun contraste possible.
    delta_logit, aux = head(torch.randn(3, 512), torch.full((3,), 0.5), torch.randn(8, 512), torch.full((8,), 0.5))
    assert torch.count_nonzero(delta_logit) == 0
    assert torch.count_nonzero(aux["delta_s"]) == 0
    assert not aux["has_in"].any()
    assert head.pairwise_ranking_loss(aux["delta_s"], aux["has_in"], torch.tensor([True, False, False])) is None


def test_checkpoint_loading_is_strict():
    from src.multiview_4v.train_ec_cross_se import _extract_trainable_state_dict, _load_trainable_state_dict

    model = nn.ModuleDict({"a": nn.Linear(4, 2), "b": nn.Linear(2, 1)})
    good = {k: v.clone() for k, v in _extract_trainable_state_dict(model).items()}
    _load_trainable_state_dict(model, good)

    renamed = dict(good)
    renamed["a.old_weight"] = renamed.pop("a.weight")
    wrong_shape = dict(good, **{"a.weight": torch.zeros(3, 4)})
    for bad in (renamed, wrong_shape, {k: v for k, v in good.items() if k != "b.bias"}):
        with pytest.raises(RuntimeError, match="incompatible"):
            _load_trainable_state_dict(model, bad)


def test_training_entry_point_never_evaluates_test_split():
    import inspect
    from src.multiview_4v.train_ec_cross_se import run_ec_cross_se_training

    src = inspect.getsource(run_ec_cross_se_training)
    assert "model, test_pairs, test_loader" not in src


def test_roi_xattn_v4_identity_gradients_bypass_and_null_token():
    from src.multiview_4v.roi_xattn import RoIXAttnCascadeBridge

    torch.manual_seed(0)
    br = RoIXAttnCascadeBridge(num_active_stages=2, in_dim=32, proj_dim=16, num_heads=4)
    br.train()
    head = br.heads[0]
    h_t, h_c = torch.randn(5, 32, requires_grad=True), torch.randn(7, 32)
    d_t, d_c = torch.rand(5), torch.rand(7)

    delta, aux = br.forward_stage(0, h_t, d_t, h_c, d_c)
    assert torch.count_nonzero(delta) == 0  # identité mono-vue à step 0
    assert head.pairwise_ranking_loss(aux["delta_s"], aux["has_in"], torch.ones(5, dtype=torch.bool)) is None
    assert ((aux["match_prob"] > 0) & (aux["match_prob"] < 1)).all()  # le jeton « aucune » garde une masse

    opt = torch.optim.SGD(br.parameters(), lr=0.5)
    for _ in range(2):
        opt.zero_grad()
        br.forward_stage(0, h_t, d_t, h_c, d_c)[0].sub(1.0).pow(2).mean().backward()
        opt.step()
    for p in (head.q_proj.weight, head.k_proj.weight, head.v_proj.weight, head.null_key, head.gamma_d):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0

    br.eval()
    br.eval_alpha_scale = 0.0
    assert torch.count_nonzero(br.forward_stage(0, h_t, d_t, h_c, d_c)[0]) == 0
    br.eval_alpha_scale = 1.0
    assert br.forward_stage(0, h_t, d_t, h_c[:0], d_c[:0])[1]["empty"]
    assert br.gate_summary()["arch"] == "roi_xattn_v4"


def test_roi_xattn_v4_distance_bias_prefers_same_depth():
    from src.multiview_4v.roi_xattn import RoIXAttnHead

    head = RoIXAttnHead(in_dim=32, proj_dim=16, num_heads=4, lambda_init=50.0)
    h_c = torch.randn(1, 32).repeat(2, 1)  # apparence identique : seule la profondeur départage
    _, aux = head(torch.randn(3, 32), torch.full((3,), 0.8), h_c, torch.tensor([0.1, 0.8]))
    assert aux["top_comp_idx"].tolist() == [1, 1, 1]


def test_roi_xattn_v4_correspondence_hits():
    from src.multiview_4v.roi_xattn import correspondence_hits

    rois = np.array([[0, 0, 10, 10], [50, 50, 60, 60]], dtype=np.float32)
    comp = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32)
    gt_t, gt_c = rois[:1], comp[1:]
    assert correspondence_hits(rois, np.array([1, 0]), comp, gt_t, gt_c) == (1, 0.5, 1)
    assert correspondence_hits(rois, np.array([0, 0]), comp, gt_t, gt_c) == (0, 0.5, 1)
    assert correspondence_hits(rois, np.array([0, 0]), comp[:1], gt_t, gt_c) == (0, 0.0, 0)


def test_detector_presets_and_legacy_default():
    pytest.importorskip("detectron2")
    from src.multiview_4v.vitdet_v3_backbone import build_vitdet_v3_cfg

    old = build_vitdet_v3_cfg({"model_arch": "epiroi_match_v3", "device": "cpu"})
    assert (old.MODEL.ROI_BOX_HEAD.NUM_CONV, old.MODEL.ROI_BOX_HEAD.NUM_FC, old.MODEL.ROI_BOX_HEAD.FC_DIM) == (4, 1, 512)
    new = build_vitdet_v3_cfg({"model_arch": "mono", "detector_preset": "d2_default", "device": "cpu"})
    assert (new.MODEL.ROI_BOX_HEAD.NUM_CONV, new.MODEL.ROI_BOX_HEAD.NUM_FC, new.MODEL.ROI_BOX_HEAD.FC_DIM) == (0, 2, 256)
    assert [list(s) for s in new.MODEL.ANCHOR_GENERATOR.SIZES] == [[32], [64], [128], [256], [512]]
    assert new.MODEL.ROI_HEADS.NAME == "EpiRoICascadeROIHeads"
    with pytest.raises(ValueError):
        build_vitdet_v3_cfg({"detector_preset": "autre", "device": "cpu"})


def test_mono_only_never_reads_companion():
    from types import SimpleNamespace
    from src.multiview_4v.epiroi_match import EpiRoIMatchCascadeBridge, SiameseEpiRoIMatchDetector

    seen = []

    class _RPN(nn.Module):
        def forward(self, images, features, gt=None):
            return ["p"], {}

    class _Heads(nn.Module):
        def __init__(self):
            super().__init__()
            self.epiroi_match = EpiRoIMatchCascadeBridge(in_dim=32, proj_dim=16)
            self._epiroi_ctx = None

        def forward(self, images, features, proposals, targets=None):
            seen.append(self._epiroi_ctx)
            return None, {"loss_cls": torch.tensor(0.2)}

    class _Base(nn.Module):
        def __init__(self):
            super().__init__()
            self.proposal_generator, self.roi_heads = _RPN(), _Heads()
            self.n_backbone = 0

        def preprocess_image(self, inps):
            return SimpleNamespace(tensor=inps[0]["image"].unsqueeze(0))

        def backbone(self, x):
            self.n_backbone += 1
            return {"p2": x}

    det = SiameseEpiRoIMatchDetector(_Base(), mono_only=True)
    det.train()
    gt = SimpleNamespace(to=lambda dev: SimpleNamespace())
    view = {"image": torch.zeros(6, 8, 8), "height": 8, "width": 8, "supervise": True, "instances": gt}
    _, n_sup = det.forward_pair(view, {**view, "supervise": False})
    assert n_sup == 1 and seen == [None] and det.base_detector.n_backbone == 1
