"""Suite de tests unitaires CPU pour l'architecture bi-vue `SymRoI-XAttn` (`CC <-> MLO`)."""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
import torch.nn as nn

from src.data.build_4view_manifest import build_split_exams_4view, collect_ipsilateral_pairs
from src.multiview_4v.anatomy_pnl import compute_anatomical_pnl_maps, flip_anatomy_maps_horizontal
from src.multiview_4v.roi_xattn import (
    ARCH_NAME,
    RoIXAttnCascadeBridge,
    RoIXAttnHead,
    SiameseRoIXAttnDetector,
    correspondence_hit_rate_on_model,
    correspondence_hits,
)
from src.multiview_4v.train_sym_roi_xattn import (
    EpochResumableSampler,
    StageAwareEarlyStopper,
    TrainableModelEMA,
    _atomic_torch_save,
    _compute_epoch_eval_milestones,
    _extract_trainable_state_dict,
    _format_eta,
    _gpu_mem_str,
    _is_no_decay_param,
    _load_trainable_state_dict,
    _make_event_storage,
    _resolve_amp_dtype,
    build_dual_16bit_view_and_anatomy,
    compute_step_lr_multiplier,
    resolve_stage_for_epoch,
    run_sym_roi_xattn_training,
)
from src.multiview_4v.vitdet_v3_backbone import DINOv2MultiScaleFPN, DINOv2TimmMultiLevel


def _make_breast_phantom(h: int = 240, w: int = 180, with_pectoral: bool = False, bad_pectoral: bool = False) -> np.ndarray:
    """Construit un fantôme mammaire uint16 (paroi à gauche, mamelon à droite)."""
    arr = np.zeros((h, w), dtype=np.uint16)
    yy, xx = np.mgrid[0:h, 0:w]
    ellipse = ((xx / (0.82 * w)) ** 2 + ((yy - h * 0.5) / (0.44 * h)) ** 2) <= 1.0
    arr[ellipse] = 2000
    if with_pectoral:
        x_top, y_wall = (0.85 * w, 0.90 * h) if bad_pectoral else (0.32 * w, 0.42 * h)
        arr[ellipse & (xx <= x_top * (1.0 - yy / y_wall))] = 5200
    return arr


class _MiniPatchEmbed(nn.Module):
    def __init__(self, patch: int = 14, dim: int = 32):
        super().__init__()
        self.patch_size = (patch, patch)
        self.proj = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)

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


def test_pnl_anatomy_pectoral_mask_skin_erosion_and_fliph():
    ph_cc = _make_breast_phantom(with_pectoral=False)
    a_cc = compute_anatomical_pnl_maps(ph_cc, canonical_view="CC", skin_erosion_frac=0.04)
    assert a_cc["chest_side"] == "left" and a_cc["pectoral_detected"] is False
    assert a_cc["kv_eroded_mask"].sum() < a_cc["parenchyma_mask"].sum()

    a_fl = flip_anatomy_maps_horizontal(a_cc, orig_width=180.0)
    assert a_fl["chest_side"] == "right"
    assert np.allclose(a_fl["d_pnl_map"], np.fliplr(a_cc["d_pnl_map"]))

    ph_mlo = _make_breast_phantom(with_pectoral=True, bad_pectoral=False)
    a_mlo = compute_anatomical_pnl_maps(ph_mlo, canonical_view="MLO", skin_erosion_frac=0.03)
    assert a_mlo["pectoral_detected"] is True and 0.0 < a_mlo["pectoral_area_frac"] <= 0.18
    assert a_mlo["parenchyma_mask"][25, 15] == 1.0 and a_mlo["kv_eroded_mask"][25, 15] == 0.0

    ph_bad = _make_breast_phantom(with_pectoral=True, bad_pectoral=True)
    a_bad = compute_anatomical_pnl_maps(ph_bad, canonical_view="MLO", skin_erosion_frac=0.03)
    assert a_bad["pectoral_detected"] is False

    # Cas réaliste MLO étroit avec grand pectoral (~23 %) et mamelon inférieur : doit détecter le pectoral et viser la pointe basse
    h_n, w_n = 320, 140
    ph_narrow = np.zeros((h_n, w_n), dtype=np.uint16)
    yy_n, xx_n = np.mgrid[0:h_n, 0:w_n]
    body = ((xx_n / (0.85 * w_n)) ** 2 + ((yy_n - 0.56 * h_n) / (0.42 * h_n)) ** 2) <= 1.0
    nip_bump = ((xx_n - 0.85 * w_n) ** 2 + (yy_n - 0.68 * h_n) ** 2) <= (12.0 ** 2)
    x_top_n, y_wall_n = 0.58 * w_n, 0.62 * h_n
    pect_tri = xx_n <= x_top_n * (1.0 - yy_n / y_wall_n)
    ph_narrow[body | nip_bump | pect_tri] = 2000
    ph_narrow[pect_tri] = 5400
    a_narrow = compute_anatomical_pnl_maps(ph_narrow, canonical_view="MLO", skin_erosion_frac=0.03)
    assert a_narrow["pectoral_detected"] is True and 0.18 < a_narrow["pectoral_area_frac"] <= 0.30
    assert a_narrow["nipple_xy"][1] > 0.60 * h_n and a_narrow["nipple_xy"][0] > 0.78 * w_n and a_bad["pectoral_area_frac"] == 0.0


def test_progressive_lora_freeze_stages():
    vit_net = DINOv2TimmMultiLevel(
        use_lora=True, lora_start_block=5, lora_rank=4, lora_alpha=8.0,
        use_mlp_lora=True, mlp_lora_start_block=16, mlp_lora_rank=2, mlp_lora_alpha=4.0,
        train_pos_embed=False, fuse_layers=(5, 11, 17, 23), use_grad_checkpoint=False,
        vit_model_override=_MiniViT(depth=24, dim=32),
    )
    vit_net.set_progressive_freeze_stage(None)
    assert all(not p.requires_grad for p in vit_net.model.parameters())

    vit_net.set_progressive_freeze_stage(16)
    assert not vit_net.model.pos_embed.requires_grad
    assert all(not p.requires_grad for p in vit_net.model.blocks[15].parameters())
    assert vit_net.model.blocks[16].attn.qkv.lora_A.requires_grad
    assert vit_net.model.blocks[16].mlp.fc1.lora_A.requires_grad
    assert not vit_net.model.blocks[16].attn.qkv.base.weight.requires_grad

    vit_net.set_progressive_freeze_stage(5)
    assert all(not p.requires_grad for p in vit_net.model.blocks[4].parameters())
    assert vit_net.model.blocks[5].attn.qkv.lora_A.requires_grad
    assert vit_net.model.blocks[23].mlp.fc2.lora_B.requires_grad


def test_sym_roi_xattn_identity_gradients_no_monoview_leak_and_null_token():
    torch.manual_seed(0)
    br = RoIXAttnCascadeBridge(num_active_stages=2, in_dim=32, proj_dim=16, num_heads=4)
    br.train()
    head = br.heads[0]
    h_t, h_c = torch.randn(5, 32, requires_grad=True), torch.randn(16, 32)
    d_t, d_c = torch.rand(5), torch.rand(16)
    r_t, r_c = torch.rand(5), torch.rand(16)

    # 1. Identité exacte à step 0 + masse équilibrée du jeton null grâce à null_bias
    delta, aux = br.forward_stage(0, h_t, d_t, r_t, h_c, d_c, r_c)
    assert torch.count_nonzero(delta) == 0
    assert ((aux["match_prob"] > 0.05) & (aux["match_prob"] < 0.95)).all()

    # 2. Flux de gradients complet dès step 2 (qk_proj, v_proj, null_key, null_bias, gamma_d, gamma_r)
    opt = torch.optim.SGD(br.parameters(), lr=0.5)
    for _ in range(2):
        opt.zero_grad()
        br.forward_stage(0, h_t, d_t, r_t, h_c, d_c, r_c)[0].sub(1.0).pow(2).mean().backward()
        opt.step()
    for p in (head.qk_proj.weight, head.v_proj.weight, head.null_key, head.null_bias, head.gamma_d, head.gamma_r):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0

    # 3. Zéro fuite mono-vue : quand null_bias >> logits (p_match -> 0), la sortie est constante quelle que soit h_t
    head.eval()
    with torch.no_grad():
        head.zero_cls.weight.normal_(0.0, 0.5)
        head.zero_cls.bias.fill_(0.2)
        head.null_bias.fill_(50.0)
        d1, _ = head(torch.randn(4, 32), torch.rand(4), torch.rand(4), h_c, d_c, r_c)
        d2, _ = head(torch.randn(4, 32) * 10.0, torch.rand(4), torch.rand(4), h_c, d_c, r_c)
    assert torch.allclose(d1, d2, atol=1e-5)

    # 4. Bypass eval_alpha_scale = 0.0 & compagnon vide & gate_summary
    br.eval()
    br.eval_alpha_scale = 0.0
    assert torch.count_nonzero(br.forward_stage(0, h_t, d_t, r_t, h_c, d_c, r_c)[0]) == 0
    br.eval_alpha_scale = 1.0
    assert br.forward_stage(0, h_t, d_t, r_t, h_c[:0], d_c[:0], r_c[:0])[1]["empty"]
    gs = br.gate_summary()
    assert gs["arch"] == ARCH_NAME and "lambda_d_s2" in gs and "lambda_r_s2" in gs and "null_bias_s2" in gs

    # 5. no_decay couvre gamma_d, gamma_r, null_key, null_bias et .ln/.gn (pas align_proj/qk_proj)
    assert _is_no_decay_param("base_detector.roi_heads.roi_xattn.heads.0.gamma_d") is True
    assert _is_no_decay_param("base_detector.roi_heads.roi_xattn.heads.0.gamma_r") is True
    assert _is_no_decay_param("base_detector.roi_heads.roi_xattn.heads.0.null_key") is True
    assert _is_no_decay_param("base_detector.roi_heads.roi_xattn.heads.0.null_bias") is True
    assert _is_no_decay_param("base_detector.roi_heads.box_head.0.fc1.ln.weight") is True
    assert _is_no_decay_param("base_detector.roi_heads.roi_xattn.heads.0.qk_proj.weight") is False
    assert _is_no_decay_param("base_detector.align_proj.weight") is False


def test_sym_roi_xattn_distance_bias_and_correspondence_hits():
    # Préfère la même profondeur d_PNL à r_nipple égal
    head = RoIXAttnHead(in_dim=32, proj_dim=16, num_heads=4, lambda_d_init=50.0, lambda_r_init=50.0)
    h_c = torch.randn(1, 32).repeat(2, 1)
    _, aux_d = head(torch.randn(3, 32), torch.full((3,), 0.8), torch.full((3,), 0.5), h_c, torch.tensor([0.1, 0.8]), torch.tensor([0.5, 0.5]))
    assert aux_d["top_comp_idx"].tolist() == [1, 1, 1]
    # Préfère le même rayon r_nipple à d_PNL égal
    _, aux_r = head(torch.randn(3, 32), torch.full((3,), 0.5), torch.full((3,), 0.2), h_c, torch.tensor([0.5, 0.5]), torch.tensor([0.9, 0.2]))
    assert aux_r["top_comp_idx"].tolist() == [1, 1, 1]

    rois = np.array([[0, 0, 10, 10], [50, 50, 60, 60]], dtype=np.float32)
    comp = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32)
    gt_t, gt_c = rois[:1], comp[1:]
    assert correspondence_hits(rois, np.array([1, 0]), comp, gt_t, gt_c) == (1, 0.5, 1)
    assert correspondence_hits(rois, np.array([0, 0]), comp, gt_t, gt_c) == (0, 0.5, 1)
    assert correspondence_hits(rois, np.array([0, 0]), comp[:1], gt_t, gt_c) == (0, 0.0, 0)

    # correspondence_hit_rate_on_model doit ignorer proprement les paires mono_fallback (view_b=None)
    class _FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1))

        @property
        def device(self):
            return self.p.device

        def forward_pair(self, va, vb, return_attention=False):
            return [{
                "image_id": va["image_id"],
                "attention": {
                    "xattn": {
                        "roi_boxes_rs": torch.tensor([[0.0, 0.0, 10.0, 10.0]]),
                        "top_comp_idx": torch.tensor([1]),
                        "comp_boxes_rs": torch.tensor([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]]),
                        "match_prob": torch.tensor([0.7]),
                    }
                },
            }]

    pairs = [
        {"view_a": {"image_id": 1, "gt_boxes": [[0, 0, 10, 10]]}, "view_b": None},
        {"view_a": {"image_id": 2, "gt_boxes": [[0, 0, 10, 10]]}, "view_b": {"image_id": 3, "gt_boxes": [[20, 20, 30, 30]]}},
    ]
    batches = [
        {"view_a": {"image_id": 1, "height": 100, "width": 100, "resized_hw": (100, 100)}, "view_b": None},
        {
            "view_a": {"image_id": 2, "height": 100, "width": 100, "resized_hw": (100, 100)},
            "view_b": {"image_id": 3, "height": 100, "width": 100, "resized_hw": (100, 100)},
        },
    ]
    res = correspondence_hit_rate_on_model(_FakeModel(), pairs, batches, amp_enabled=False)
    assert res["n_pairs"] == 1 and res["hit_rate"] == 1.0 and res["chance_rate"] == 0.5


def test_detectron2_contracts_forward_box_and_companion_rpn():
    src_path = Path(__file__).resolve().parents[1] / "src" / "multiview_4v" / "roi_xattn.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    fb_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_forward_box"]
    assert len(fb_nodes) == 1
    fb = fb_nodes[0]
    assert [a.arg for a in fb.args.args] == ["self", "features", "proposals", "targets"]
    assert len(fb.args.defaults) == 1 and isinstance(fb.args.defaults[0], ast.Constant) and fb.args.defaults[0].value is None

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
                assert gt_instances is not None
            prop = _DummyProposal(torch.tensor([[10.0, 10.0, 30.0, 30.0]]), torch.tensor([0.9]))
            return [prop], ({"loss_rpn_cls": torch.tensor(0.1, requires_grad=True)} if self.training else {})

    class _DummyROIHeads(nn.Module):
        def __init__(self):
            super().__init__()
            self.roi_xattn = RoIXAttnCascadeBridge(num_active_stages=2, in_dim=256, proj_dim=128)
            self._xattn_ctx = None

        def forward(self, images, features, proposals, targets=None):
            assert self._xattn_ctx is not None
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

    det = SiameseRoIXAttnDetector(_DummyBaseDetector(), comp_top_k=8)
    det.train()
    anat = compute_anatomical_pnl_maps(_make_breast_phantom(64, 64), "CC")
    dummy_gt = SimpleNamespace(to=lambda dev: SimpleNamespace())
    view_sup = {"image": torch.zeros(6, 64, 64), "height": 64, "width": 64, "resized_hw": (64, 64), "anatomy": anat, "supervise": True, "instances": dummy_gt}
    view_cmp = {"image": torch.zeros(6, 64, 64), "height": 64, "width": 64, "resized_hw": (64, 64), "anatomy": anat, "supervise": False}

    losses, n_sup = det.forward_pair(view_sup, view_cmp)
    assert n_sup == 1 and "loss_cls" in losses and "loss_rpn_cls" in losses
    assert det.base_detector.proposal_generator.seen_modes == [(True, True), (False, False)]
    assert det.base_detector.proposal_generator.training is True


def test_collect_ipsilateral_pairs_1to1_invariant_and_resume_roundtrip(tmp_path: Path):
    coco_p = tmp_path / "split.json"
    coco_doc = {
        "categories": [{"id": 1, "name": "Mass"}],
        "images": [
            {"id": 1, "file_name": "P1_A1_L_CC_x.png", "width": 100, "height": 140, "empi_anon": "P1", "acc_anon": "A1", "side": "L", "view": "CC"},
            {"id": 2, "file_name": "P1_A1_L_MLO_x.png", "width": 100, "height": 140, "empi_anon": "P1", "acc_anon": "A1", "side": "L", "view": "MLO"},
            {"id": 3, "file_name": "P2_A2_R_CC_x.png", "width": 100, "height": 140, "empi_anon": "P2", "acc_anon": "A2", "side": "R", "view": "CC"},
        ],
        "annotations": [{"id": 10, "image_id": 1, "category_id": 1, "bbox": [20, 30, 25, 25], "area": 625, "iscrowd": 0}],
    }
    coco_p.write_text(json.dumps(coco_doc), encoding="utf-8")
    built = build_split_exams_4view(coco_p, "train", companion_index={})
    ex_p = tmp_path / "exams_4view_train.json"
    ex_p.write_text(json.dumps(built), encoding="utf-8")

    pairs = collect_ipsilateral_pairs(ex_p)
    assert len(pairs) == 2 and {p["pair_mode"] for p in pairs} == {"dual_supervised", "mono_fallback"}
    assert sum(p["n_supervised"] for p in pairs) == 3

    ph = _make_breast_phantom(200, 150)
    t6, _, ohw, rhw = build_dual_16bit_view_and_anatomy(ph, "MLO", min_size=160, max_size=260, do_flip=False)
    assert t6.shape == (6, rhw[0], rhw[1]) and ohw == (200, 150)
    t6_aug, _, _, _ = build_dual_16bit_view_and_anatomy(ph, "MLO", min_size=160, max_size=260, do_flip=False, photometric_prob=1.0, rng=np.random.default_rng(123))
    assert float(t6_aug[:, -1, -1].abs().max().item()) == 0.0

    assert resolve_stage_for_epoch(1.99, (2.0, 12.0)) == 1 and resolve_stage_for_epoch(2.0, (2.0, 12.0)) == 2
    assert compute_step_lr_multiplier(0, 100, 10) < 0.2 and abs(compute_step_lr_multiplier(10, 100, 10) - 1.0) < 1e-6
    assert _compute_epoch_eval_milestones(2044, 0.5) == [1022, 2044]

    s_full = list(EpochResumableSampler(20, seed=7, epoch=2, start_index=0))
    assert s_full[8:] == list(EpochResumableSampler(20, seed=7, epoch=2, start_index=8))
    ck_p = tmp_path / "ckpt.pth"
    _atomic_torch_save({"step": 42}, ck_p)
    assert torch.load(str(ck_p), weights_only=False)["step"] == 42


def test_val_causal_diagnostics_nms_density_calibration_and_verdict():
    from src.multiview_4v.val_diagnostics import (
        apply_density_logit_shift,
        apply_nms_to_preds,
        build_architect_verdict,
        compute_roi_delta_s_auroc,
        evaluate_density_adaptive_locked,
        fit_density_calibration_val,
        make_shuffled_companion_pairs,
        restore_detector_nms_thresh,
        set_detector_nms_thresh,
    )

    pairs = [
        {"pair_id": "P1_L", "empi_anon": "P1", "pair_mode": "dual_supervised", "n_supervised": 2,
         "view_a": {"image_id": 1, "canonical_view": "CC", "supervise": True, "file_name": "p1_cc.png"},
         "view_b": {"image_id": 2, "canonical_view": "MLO", "supervise": True, "file_name": "p1_mlo.png"}},
        {"pair_id": "P2_R", "empi_anon": "P2", "pair_mode": "dual_supervised", "n_supervised": 2,
         "view_a": {"image_id": 3, "canonical_view": "CC", "supervise": True, "file_name": "p2_cc.png"},
         "view_b": {"image_id": 4, "canonical_view": "MLO", "supervise": True, "file_name": "p2_mlo.png"}},
        {"pair_id": "P3_L", "empi_anon": "P3", "pair_mode": "mono_fallback", "n_supervised": 1,
         "view_a": {"image_id": 5, "canonical_view": "CC", "supervise": True, "file_name": "p3_cc.png"}, "view_b": None},
    ]
    shuf = make_shuffled_companion_pairs(pairs, seed=42)
    assert sorted(int(p["view_a"]["image_id"]) for p in shuf if p["view_a"].get("supervise")) == [1, 2, 3, 4, 5]
    for p in shuf:
        if p["view_b"] is not None:
            assert p["view_b"]["supervise"] is False
            assert p["view_a"]["canonical_view"] != p["view_b"]["canonical_view"]

    roi_auroc = compute_roi_delta_s_auroc([(
        np.array([[20.0, 20.0, 50.0, 50.0], [70.0, 70.0, 90.0, 90.0]], dtype=np.float32),
        np.array([0.8, -0.4], dtype=np.float32),
        np.array([True, True]),
        np.array([[20.0, 20.0, 50.0, 50.0]], dtype=np.float32),
        (100, 100),
        (100, 100),
    )])
    assert roi_auroc["auroc"] == 1.0

    preds_raw = {
        1: {"boxes": np.array([[10, 10, 50, 50], [12, 12, 52, 52], [80, 80, 110, 110]], dtype=np.float32), "scores": np.array([0.9, 0.7, 0.2], dtype=np.float32)},
        2: {"boxes": np.array([[10, 10, 50, 50], [70, 70, 95, 95]], dtype=np.float32), "scores": np.array([0.65, 0.3], dtype=np.float32)},
    }
    preds_nms = apply_nms_to_preds(preds_raw, nms_thresh=0.35)
    assert len(preds_nms[1]["boxes"]) == 2

    tgts = [
        {"image_id": 1, "boxes": np.array([[10, 10, 50, 50]], dtype=np.float32), "is_cancers": [True], "tissueden": 2},
        {"image_id": 2, "boxes": np.array([[10, 10, 50, 50]], dtype=np.float32), "is_cancers": [True], "tissueden": 3},
    ]
    dcal = fit_density_calibration_val(tgts, preds_nms)
    assert "adaptive_balanced_1.0fp" in dcal["adaptive_modes"] and "dense_logit_shift" in dcal
    p_sh = apply_density_logit_shift(preds_nms, tgts, 0.6)
    assert np.allclose(p_sh[1]["scores"], preds_nms[1]["scores"]) and np.all(p_sh[2]["scores"] > preds_nms[2]["scores"])
    assert len(evaluate_density_adaptive_locked(tgts, preds_nms, dcal)) == 3

    pred = SimpleNamespace(test_nms_thresh=0.35, test_topk_per_image=100)
    fake_model = SimpleNamespace(base_detector=SimpleNamespace(roi_heads=SimpleNamespace(box_predictor=[pred])))
    prev = set_detector_nms_thresh(fake_model, 0.50, topk_per_image=300)
    assert pred.test_nms_thresh == 0.50 and pred.test_topk_per_image == 300
    restore_detector_nms_thresh(prev)
    assert pred.test_nms_thresh == 0.35 and pred.test_topk_per_image == 100

    verd = build_architect_verdict(
        {
            "bridge_on": {"froc_mean": 0.65, "ap50": 0.34, "select_score": 0.5415},
            "bridge_off": {"froc_mean": 0.63, "ap50": 0.32, "select_score": 0.5215},
            "shuffled_companion": {"froc_mean": 0.61, "ap50": 0.31, "select_score": 0.5050},
            "delta_logit_abs_mean": 0.15,
            "delta_s_spatial_p4": {"auroc": 0.78},
            "correspondence_val": {"hit_rate": 0.62, "chance_rate": 0.12, "mean_match_prob": 0.54},
        },
        {"arch": ARCH_NAME, "w_norm_zero_cls": 0.25},
    )
    assert verd["status"] == "READY_FOR_TEST"


def test_stage_aware_early_stopper_ema_and_runtime_guards():
    es = StageAwareEarlyStopper(enabled=True, patience_evals=3, min_delta=0.002, min_epoch=6.0, required_stage=2)
    for ep in (0.5, 1.0, 1.5):
        assert es.step(0.45, epoch=ep, stage_idx=1) is False
    for ep in (2.0, 4.0, 5.5):
        assert es.step(0.44, epoch=ep, stage_idx=2) is False
    assert es.step(0.451, epoch=6.0, stage_idx=2) is False
    assert es.step(0.450, epoch=6.5, stage_idx=2) is False
    es2 = StageAwareEarlyStopper(enabled=True, patience_evals=3, min_delta=0.002, min_epoch=6.0, required_stage=2)
    es2.load_state_dict(es.state_dict())
    assert es2.step(0.460, epoch=7.0, stage_idx=2) is False and es2.bad_evals == 0
    assert es2.step(0.461, epoch=7.5, stage_idx=2) is False
    assert es2.step(0.459, epoch=8.0, stage_idx=2) is False
    assert es2.step(0.458, epoch=8.5, stage_idx=2) is True

    lin = nn.Linear(4, 2, bias=False)
    with torch.no_grad():
        lin.weight.zero_()
    ema = TrainableModelEMA(lin, decay=0.995)
    with torch.no_grad():
        lin.weight.fill_(1.0)
    ema.update(lin)
    assert float(ema.shadow["weight"].mean().item()) > 0.5

    assert _resolve_amp_dtype("fp16") == torch.float16
    assert _format_eta(3661.2) == "1:01:01" and len(_gpu_mem_str()) > 0
    with _make_event_storage(5) as st:
        st.step()
    assert issubclass(DINOv2MultiScaleFPN, nn.Module)

    root = Path(__file__).resolve().parents[1] / "src" / "multiview_4v"
    for py_p in sorted(root.glob("*.py")):
        src = py_p.read_text(encoding="utf-8")
        assert "tqdm" not in src and "warm_08f" not in src


def test_checkpoint_loading_strict_and_test_firewall():
    model = nn.ModuleDict({"a": nn.Linear(4, 2), "b": nn.Linear(2, 1)})
    good = {k: v.clone() for k, v in _extract_trainable_state_dict(model).items()}
    _load_trainable_state_dict(model, good)

    renamed = dict(good)
    renamed["a.old_weight"] = renamed.pop("a.weight")
    wrong_shape = dict(good, **{"a.weight": torch.zeros(3, 4)})
    for bad in (renamed, wrong_shape, {k: v for k, v in good.items() if k != "b.bias"}):
        with pytest.raises(RuntimeError, match="incompatible"):
            _load_trainable_state_dict(model, bad)

    src = inspect.getsource(run_sym_roi_xattn_training)
    assert "test_loader" not in src and "test_exams_json" not in src


def test_bi_view_tta_wbf_unflip_cache_and_isolation(tmp_path: Path):
    from src.multiview_4v.train_sym_roi_xattn import main as _train_main
    from src.multiview_4v.val_diagnostics import (
        _TTAPairDataset16Bit,
        _tta_cache_matches,
        compute_iou_recall_bands,
        fuse_tta_views_wbf,
        unflip_boxes_horizontal,
        weighted_boxes_fusion_1class,
    )

    b1 = np.array([[10.0, 10.0, 50.0, 50.0], [120.0, 120.0, 160.0, 160.0]], dtype=np.float32)
    s1 = np.array([0.8, 0.3], dtype=np.float32)
    b2 = np.array([[12.0, 10.0, 52.0, 50.0]], dtype=np.float32)
    s2 = np.array([0.6], dtype=np.float32)
    fb, fs = weighted_boxes_fusion_1class([b1, b2], [s1, s2], weights=None, iou_thr=0.50, skip_box_thr=0.01)
    assert len(fb) == 2 and abs(float(fs[0]) - 0.7) < 1e-5

    fused = fuse_tta_views_wbf({"1": [{"boxes": b1.tolist(), "scores": s1.tolist()}, {"boxes": b2.tolist(), "scores": s2.tolist()}]}, [1, 99], iou_thr=0.50)
    assert len(fused[1]["boxes"]) == 2 and len(fused[99]["boxes"]) == 0

    bx_orig = np.array([[10.0, 20.0, 60.0, 80.0]], dtype=np.float32)
    bx_fl = unflip_boxes_horizontal(bx_orig, orig_width=200.0)
    assert np.allclose(unflip_boxes_horizontal(bx_fl, orig_width=200.0), bx_orig)

    cv2.imwrite(str(tmp_path / "cc.png"), _make_breast_phantom(240, 180, with_pectoral=False))
    cv2.imwrite(str(tmp_path / "mlo.png"), _make_breast_phantom(240, 180, with_pectoral=True))
    pairs = [{
        "pair_id": "P1_L", "pair_mode": "dual_supervised", "n_supervised": 2,
        "view_a": {"image_id": 1, "file_name": "cc.png", "canonical_view": "CC", "side": "L", "supervise": True},
        "view_b": {"image_id": 2, "file_name": "mlo.png", "canonical_view": "MLO", "side": "L", "supervise": True},
    }]
    ds = _TTAPairDataset16Bit(pairs, [tmp_path], scales=(704, 800, 896), base_min_size=800, base_max_size=1333, hflip=True)
    item = ds[0]
    assert len(item["passes"]) == 6
    p0, p1 = item["passes"][0], item["passes"][1]
    assert torch.allclose(p1["view_a"]["image"], torch.flip(p0["view_a"]["image"], dims=[2]))
    assert np.allclose(p1["view_a"]["anatomy"]["d_pnl_map"], np.fliplr(p0["view_a"]["anatomy"]["d_pnl_map"]))

    bands = compute_iou_recall_bands(
        [{"boxes": np.array([[10.0, 10.0, 50.0, 50.0]], dtype=np.float32)}],
        [{"boxes": np.array([[10.0, 10.0, 50.0, 50.0], [100.0, 100.0, 120.0, 120.0]], dtype=np.float32)}],
    )
    assert bands["n_gt"] == 2 and bands["iou_ge_075"] == 0.5

    cache_ok = {
        "meta": {"ckpt": "model_best.pth", "alpha_scale": 1.0, "tta_scales": [704, 800, 896], "tta_hflip": True, "tta_pre_nms": 0.45},
        "views_by_id": {"1": [{"boxes": [], "scores": []}] * 6, "2": [{"boxes": [], "scores": []}] * 6},
    }
    assert _tta_cache_matches(cache_ok, "model_best.pth", 1.0, [704, 800, 896], True, 0.45, [1, 2]) is True
    assert _tta_cache_matches(cache_ok, "model_final.pth", 1.0, [704, 800, 896], True, 0.45, [1, 2]) is False

    params_p = tmp_path / "p.json"
    params_p.write_text(json.dumps({"out_dir": str(tmp_path)}), encoding="utf-8")
    with pytest.raises(AssertionError, match="Verrou TTA Val manquant"):
        _train_main([str(params_p), "--mode", "eval_tta_test", "--tta-scales", "704,800,896"])


def test_gallery_viewer_08h_style_streaming_matching_and_filters(tmp_path: Path):
    from src.evaluation.gallery_viewer import (
        collect_gallery_records,
        filter_and_sort_gallery_records,
        match_preds_to_gt_froc,
        resolve_gallery_predictions_and_thresholds,
        stream_multiview_gallery,
    )

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    for name in ("p1_cc.png", "p1_mlo.png", "p2_cc.png"):
        cv2.imwrite(str(img_dir / name), _make_breast_phantom(240, 180))

    exams_doc = {
        "exams": [
            {
                "exam_id": "EX1", "empi_anon": "P1", "acc_anon": "A1",
                "views": {
                    "L_CC": {"image_id": 1, "file_name": "p1_cc.png", "canonical_view": "CC", "side": "L", "supervise": True, "tissueden_clean": 3, "manufacturer": "HOLOGIC",
                             "annotations": [{"bbox": [20, 30, 60, 70], "is_cancer": True, "subtype_orig": "Mass", "massshape": "O"}]},
                    "L_MLO": {"image_id": 2, "file_name": "p1_mlo.png", "canonical_view": "MLO", "side": "L", "supervise": True, "tissueden_clean": 4, "manufacturer": "HOLOGIC",
                              "annotations": [{"bbox": [40, 50, 50, 50], "is_cancer": True, "subtype_orig": "Asymmetry", "massshape": "F"}]},
                },
            },
            {
                "exam_id": "EX2", "empi_anon": "P2", "acc_anon": "A2",
                "views": {
                    "R_CC": {"image_id": 3, "file_name": "p2_cc.png", "canonical_view": "CC", "side": "R", "supervise": True, "tissueden_clean": 2, "manufacturer": "HOLOGIC", "annotations": []},
                    "R_MLO": {"image_id": 4, "file_name": "missing_mlo.png", "canonical_view": "MLO", "side": "R", "supervise": True, "tissueden_clean": 1, "manufacturer": "HOLOGIC",
                              "annotations": [{"bbox": [10, 10, 40, 40], "is_cancer": False, "subtype_orig": "Mass", "massshape": "R"}]},
                },
            },
        ]
    }
    exams_p = tmp_path / "exams_4view_test.json"
    exams_p.write_text(json.dumps(exams_doc), encoding="utf-8")

    rep_dir = tmp_path / "rapports"
    rep_dir.mkdir()
    lcfg = {
        "operating_thresholds": {"operating_points": {"balanced_1.0fp": {"target_fppi": 1.0, "score_threshold": 0.25}}},
        "density_calibration": {"adaptive_modes": {"adaptive_balanced_1.0fp": {"tau_ab": 0.30, "tau_cd": 0.15}}},
    }
    (rep_dir / "sym_roi_xattn_val_locked_config.json").write_text(json.dumps(lcfg), encoding="utf-8")
    (rep_dir / "sym_roi_xattn_tta_val_locked_config.json").write_text(json.dumps(lcfg), encoding="utf-8")
    (rep_dir / "sym_roi_xattn_test_predictions.json").write_text(json.dumps({"preds_by_id": {"1": {"boxes": [[22, 32, 82, 102]], "scores": [0.85]}, "2": {"boxes": [[120, 120, 160, 160]], "scores": [0.40]}, "3": {"boxes": [[15, 15, 55, 55]], "scores": [0.35]}, "4": {"boxes": [], "scores": []}}}), encoding="utf-8")
    (rep_dir / "sym_roi_xattn_tta_test_predictions.json").write_text(json.dumps({"preds_by_id": {"1": {"boxes": [[21, 31, 81, 101]], "scores": [0.91]}, "2": {"boxes": [[120, 120, 160, 160]], "scores": [0.42]}, "3": {"boxes": [[15, 15, 55, 55]], "scores": [0.28]}, "4": {"boxes": [], "scores": []}}}), encoding="utf-8")

    r_auto = resolve_gallery_predictions_and_thresholds(tmp_path, split="test", pred_source="auto")
    assert r_auto["pred_source_used"] == "tta" and r_auto["tau_global"] == 0.25
    assert match_preds_to_gt_froc([[22, 32, 82, 102], [120, 120, 160, 160]], [0.85, 0.30], [[20, 30, 80, 100], [10, 150, 40, 190]], [True, False], score_thresh=0.25, iou_thr=0.20)["n_tp"] == 1

    recs = collect_gallery_records(exams_p, r_auto["preds_by_id"], tau_ab=0.30, tau_cd=0.15, iou_thr=0.20)
    assert [r["image_id"] for r in filter_and_sort_gallery_records(recs, filter_mode="missed_cancers")] == [2]
    assert sorted(r["image_id"] for r in filter_and_sort_gallery_records(recs, filter_mode="dense_cd")) == [1, 2]

    save_ov = tmp_path / "gal_ov"
    st_ov = stream_multiview_gallery(
        out_dir=tmp_path, exams_json_path=exams_p, search_dirs=[img_dir],
        split="test", pred_source="auto", display_mode="overlay",
        filter_mode="all", sort_mode="fn_first", images_per_block=6, grid_cols=3,
        tile_w=240, tile_h=300, save_dir=save_ov, display_inline=False,
    )
    assert st_ov["n_selected"] == 4 and st_ov["n_tp"] == 1 and len(st_ov["saved_files"]) == 1


def test_detector_presets_and_notebook05_independence():
    from src.multiview_4v.vitdet_v3_backbone import resolve_detector_preset

    assert resolve_detector_preset("vitdet_4conv_fc512") == (4, 512)
    assert resolve_detector_preset("vitdet_4conv_fc256") == (4, 256)
    assert resolve_detector_preset("mamm_cascade") == (2, 256)
    assert resolve_detector_preset("08f_v3") == (4, 512)
    with pytest.raises(ValueError):
        resolve_detector_preset("inconnu")

    # Notebook 05 doit être 100 % indépendant de 08f v3 et utiliser vitdet_4conv_fc512 par défaut
    nb05_text = (
        Path(__file__).resolve().parents[1] / "notebooks" / "05_train_eval_sym_roi_xattn.ipynb"
    ).read_text(encoding="utf-8")
    assert "08f" not in nb05_text.lower()
    assert 'DETECTOR_PRESET                = \\"vitdet_4conv_fc512\\"' in nb05_text


def test_detector_presets_detectron2_cfg():
    pytest.importorskip("detectron2")
    from src.multiview_4v.vitdet_v3_backbone import build_vitdet_v3_cfg

    default_cfg = build_vitdet_v3_cfg({"device": "cpu"})
    assert (default_cfg.MODEL.ROI_BOX_HEAD.NUM_CONV, default_cfg.MODEL.ROI_BOX_HEAD.NUM_FC, default_cfg.MODEL.ROI_BOX_HEAD.FC_DIM, default_cfg.MODEL.ROI_BOX_HEAD.NORM) == (4, 1, 512, "LN")
    assert [list(s) for s in default_cfg.MODEL.ANCHOR_GENERATOR.SIZES] == [[24, 32], [48, 64], [96, 128], [192, 256], [384, 512]]
    assert default_cfg.MODEL.ROI_HEADS.NAME == "RoIXAttnCascadeROIHeads"

    ablat_cfg = build_vitdet_v3_cfg({"detector_preset": "vitdet_4conv_fc256", "device": "cpu"})
    assert (ablat_cfg.MODEL.ROI_BOX_HEAD.NUM_CONV, ablat_cfg.MODEL.ROI_BOX_HEAD.NUM_FC, ablat_cfg.MODEL.ROI_BOX_HEAD.FC_DIM, ablat_cfg.MODEL.ROI_BOX_HEAD.NORM) == (4, 1, 256, "LN")

    slim_cfg = build_vitdet_v3_cfg({"detector_preset": "mamm_cascade", "device": "cpu"})
    assert (slim_cfg.MODEL.ROI_BOX_HEAD.NUM_CONV, slim_cfg.MODEL.ROI_BOX_HEAD.NUM_FC, slim_cfg.MODEL.ROI_BOX_HEAD.FC_DIM, slim_cfg.MODEL.ROI_BOX_HEAD.NORM) == (2, 1, 256, "LN")
    with pytest.raises(ValueError):
        build_vitdet_v3_cfg({"detector_preset": "inconnu", "device": "cpu"})


def test_16bit_augmentations_vflip_cc_rotation_spm_photo_and_pnl_jitter(tmp_path: Path):
    from src.evaluation.preflight_visual import visualize_random_augmentations
    from src.multiview_4v.anatomy_pnl import flip_anatomy_maps_vertical

    ph_cc = _make_breast_phantom(240, 180, with_pectoral=False)
    ph_mlo = _make_breast_phantom(240, 180, with_pectoral=True)
    gt_box = np.array([[60.0, 40.0, 100.0, 80.0]], dtype=np.float32)

    # 1. FlipV direct sur cartes anatomiques + garde stricte FlipV interdit sur MLO
    an_cc = compute_anatomical_pnl_maps(ph_cc, "CC")
    an_vf = flip_anatomy_maps_vertical(an_cc, orig_height=240.0)
    assert np.allclose(an_vf["d_pnl_map"], np.flipud(an_cc["d_pnl_map"]))
    assert abs(an_vf["nipple_xy"][1] - (240.0 - an_cc["nipple_xy"][1])) < 1e-4

    t_mlo_base, _, _, _ = build_dual_16bit_view_and_anatomy(ph_mlo, "MLO", min_size=160, max_size=260, do_vflip=False)
    t_mlo_vf, _, _, _, meta_mlo = build_dual_16bit_view_and_anatomy(
        ph_mlo, "MLO", min_size=160, max_size=260, do_vflip=True, return_aug_meta=True
    )
    assert meta_mlo["do_vflip"] is False and torch.equal(t_mlo_base, t_mlo_vf)

    t_cc_vf, _, _, _, meta_cc = build_dual_16bit_view_and_anatomy(
        ph_cc, "CC", min_size=160, max_size=260, do_vflip=True, gt_boxes_xyxy=gt_box, return_aug_meta=True
    )
    assert meta_cc["do_vflip"] is True
    assert np.allclose(meta_cc["gt_boxes_orig_aug"], np.array([[60.0, 160.0, 100.0, 200.0]], dtype=np.float32))
    assert float(t_cc_vf[[0, 1, 2, 4, 5], 0, 0].abs().max().item()) == 0.0

    # 2. Rotation en float32 : conserve (d_PNL, r_nipple) au centre de la boîte GT et air = 0
    _, an_orig, _, _ = build_dual_16bit_view_and_anatomy(ph_cc, "CC", min_size=160, max_size=260, rotate_deg=0.0)
    t_rot, an_rot, ohw, _, meta_rot = build_dual_16bit_view_and_anatomy(
        ph_cc, "CC", min_size=160, max_size=260, rotate_deg=8.0, gt_boxes_xyxy=gt_box, return_aug_meta=True
    )
    assert meta_rot["rotate_deg"] == 8.0 and meta_rot["gt_boxes_orig_aug"].shape == (1, 4)
    sh, sw = an_orig["d_pnl_map"].shape[:2]
    bx0, bx1 = gt_box[0], meta_rot["gt_boxes_orig_aug"][0]
    d_orig = float(an_orig["d_pnl_map"][int(round(0.5 * (bx0[1] + bx0[3]) * sh / ohw[0])), int(round(0.5 * (bx0[0] + bx0[2]) * sw / ohw[1]))])
    d_rot = float(an_rot["d_pnl_map"][int(round(0.5 * (bx1[1] + bx1[3]) * sh / ohw[0])), int(round(0.5 * (bx1[0] + bx1[2]) * sw / ohw[1]))])
    assert abs(d_orig - d_rot) < 0.05
    assert float(t_rot[:, 0, 0].abs().max().item()) == 0.0

    # 3. Photométrie spm_only : ch0..2 (DINOv2) strictement inchangés, ch3..5 modifiés, air = 0
    t_clean, _, _, _ = build_dual_16bit_view_and_anatomy(ph_cc, "CC", min_size=160, max_size=260, photometric_prob=0.0)
    t_spm, _, _, _, meta_spm = build_dual_16bit_view_and_anatomy(
        ph_cc, "CC", min_size=160, max_size=260, photometric_prob=1.0, photometric_target="spm_only",
        rng=np.random.default_rng(7), return_aug_meta=True,
    )
    assert meta_spm["photometric"]["applied"] is True and meta_spm["photometric"]["target"] == "spm_only"
    assert torch.equal(t_clean[:3], t_spm[:3])
    assert not torch.allclose(t_clean[3:], t_spm[3:])
    assert float(t_spm[:, -1, -1].abs().max().item()) == 0.0

    # 4. pnl_jitter_std : actif en train, rigoureusement nul en eval
    head = RoIXAttnHead(in_dim=16, proj_dim=16, num_heads=4, pnl_jitter_std=0.05)
    nn.init.normal_(head.zero_cls.weight, std=0.2)
    h_t, h_c = torch.randn(4, 16), torch.randn(5, 16)
    d_t, r_t = torch.linspace(0.2, 0.8, 4), torch.linspace(0.3, 0.9, 4)
    d_c, r_c = torch.linspace(0.1, 0.9, 5), torch.linspace(0.2, 0.8, 5)
    head.train()
    torch.manual_seed(1)
    y1, _ = head(h_t, d_t, r_t, h_c, d_c, r_c)
    torch.manual_seed(2)
    y2, _ = head(h_t, d_t, r_t, h_c, d_c, r_c)
    assert not torch.allclose(y1, y2)
    head.eval()
    e1, _ = head(h_t, d_t, r_t, h_c, d_c, r_c)
    e2, _ = head(h_t, d_t, r_t, h_c, d_c, r_c)
    assert torch.equal(e1, e2)

    # 5. Prévisualisation aléatoire pré-entraînement (headless, génère le PNG, tirage renouvelé)
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    exams_views = {}
    for idx, (view, fn, pect) in enumerate([
        ("L_CC", "p1_cc.png", False), ("L_MLO", "p1_mlo.png", True),
        ("R_CC", "p2_cc.png", False), ("R_MLO", "p2_mlo.png", True),
        ("L_CC", "p3_cc.png", False), ("L_MLO", "p3_mlo.png", True),
    ], start=1):
        cv2.imwrite(str(img_dir / fn), _make_breast_phantom(240, 180, with_pectoral=pect))
        exams_views[f"{view}_{idx}"] = {
            "image_id": idx, "file_name": fn, "canonical_view": "MLO" if "MLO" in view else "CC",
            "side": view[0], "supervise": True, "tissueden_clean": 3,
            "annotations": [{"bbox": [60, 40, 40, 40], "is_cancer": (idx == 1)}],
        }
    exams_doc = {"exams": [
        {"exam_id": f"E{i}", "empi_anon": f"P{i}", "acc_anon": f"A{i}", "views": {
            f"{sd}_CC": exams_views[f"{sd}_CC_{2*i-1}"], f"{sd}_MLO": exams_views[f"{sd}_MLO_{2*i}"]
        }} for i, sd in enumerate(["L", "R", "L"], start=1)
    ]}
    exams_p = tmp_path / "exams_train.json"
    exams_p.write_text(json.dumps(exams_doc), encoding="utf-8")

    vis1 = visualize_random_augmentations(
        exams_json_path=exams_p, image_search_dirs=[img_dir], out_dir=tmp_path,
        n_samples=4, force_apply=True, seed=None, display_inline=False,
    )
    vis2 = visualize_random_augmentations(
        exams_json_path=exams_p, image_search_dirs=[img_dir], out_dir=tmp_path,
        n_samples=4, force_apply=True, seed=None, display_inline=False,
    )
    assert vis1["n_shown"] == 4 and Path(vis1["saved_path"]).is_file()
    assert vis1["seed_used"] != vis2["seed_used"]
    assert all(r["air_leak_max"] == 0.0 for r in vis1["records"])
    assert all(not r["do_vflip"] for r in vis1["records"] if r["canonical_view"] == "MLO")


def test_staggered_multihead_priors_and_smooth_l1_radial_penalty():
    # 1. Étagement exact des 4 têtes par défaut : λ_d = [8.0, 5.0, 3.5, 2.0], λ_r = [4.5, 3.0, 1.5, 0.5]
    head = RoIXAttnHead(in_dim=32, proj_dim=16, num_heads=4, lambda_d_init=5.0, lambda_r_init=3.0)
    assert torch.allclose(head.distance_lambda_d(), torch.tensor([8.0, 5.0, 3.5, 2.0]), atol=1e-4)
    assert torch.allclose(head.distance_lambda_r(), torch.tensor([4.5, 3.0, 1.5, 0.5]), atol=1e-4)

    # Généralisation log-espacée pour num_heads != 4 et option head_stagger=False
    head_2h = RoIXAttnHead(in_dim=32, proj_dim=16, num_heads=2, lambda_d_init=5.0, lambda_r_init=3.0)
    assert torch.allclose(head_2h.distance_lambda_d(), torch.tensor([8.0, 2.0]), atol=1e-4)
    assert torch.allclose(head_2h.distance_lambda_r(), torch.tensor([4.5, 0.5]), atol=1e-4)

    head_flat = RoIXAttnHead(
        in_dim=32, proj_dim=16, num_heads=4, lambda_d_init=5.0, lambda_r_init=3.0, head_stagger=False
    )
    assert torch.allclose(head_flat.distance_lambda_d(), torch.full((4,), 5.0))
    assert torch.allclose(head_flat.distance_lambda_r(), torch.full((4,), 3.0))

    # 2. Smooth-L1 (β=0.15) adoucit fortement la parallaxe périphérique modérée (|Δr|=0.08) tout en rejetant à longue portée
    dr_small = torch.tensor([0.08])
    dr_large = torch.tensor([0.70])
    pen_small = head.radial_distance_penalty(dr_small)
    pen_large = head.radial_distance_penalty(dr_large)
    assert torch.allclose(pen_small, (dr_small ** 2) / (2.0 * 0.15), atol=1e-6)
    assert float(pen_small.item()) < 0.30 * float(dr_small.item())
    assert torch.allclose(pen_large, dr_large - 0.5 * 0.15, atol=1e-6)

    head_l1 = RoIXAttnHead(in_dim=32, proj_dim=16, num_heads=4, r_smooth_beta=0.0)
    assert torch.equal(head_l1.radial_distance_penalty(dr_small), dr_small)

    # 3. AdamW step 0 (quand zero_cls == 0 -> grad gamma == 0) préserve exactement l'étagement grâce à wd=0.0
    br = RoIXAttnCascadeBridge(num_active_stages=2, in_dim=32, proj_dim=16, num_heads=4)
    gs0 = br.gate_summary()
    assert gs0["lambda_d_heads_s2"] == [8.0, 5.0, 3.5, 2.0]
    assert gs0["lambda_r_heads_s2"] == [4.5, 3.0, 1.5, 0.5]
    params_no_wd = [p for n, p in br.named_parameters() if _is_no_decay_param(n)]
    params_wd = [p for n, p in br.named_parameters() if not _is_no_decay_param(n)]
    opt = torch.optim.AdamW(
        [{"params": params_no_wd, "lr": 3e-4, "weight_decay": 0.0}, {"params": params_wd, "lr": 3e-4, "weight_decay": 0.05}]
    )
    h_t = torch.randn(4, 32, requires_grad=True)
    h_c = torch.randn(8, 32)
    d_t, r_t = torch.rand(4), torch.rand(4)
    d_c, r_c = torch.rand(8), torch.rand(8)
    opt.zero_grad()
    br.forward_stage(0, h_t, d_t, r_t, h_c, d_c, r_c)[0].sub(1.0).pow(2).mean().backward()
    opt.step()
    assert torch.allclose(br.heads[0].distance_lambda_d(), torch.tensor([8.0, 5.0, 3.5, 2.0]), atol=1e-5)
    assert torch.allclose(br.heads[0].distance_lambda_r(), torch.tensor([4.5, 3.0, 1.5, 0.5]), atol=1e-5)


def test_s1_companion_pool_refinement_scoring_kv_mask_and_nms():
    """Vérifie que `_extract_comp_ctx` construit le pool compagnon via `s1` (boîtes régressées + score fg + NMS)."""
    ph_mlo = _make_breast_phantom(240, 180, with_pectoral=True, bad_pectoral=False)
    anat_mlo = compute_anatomical_pnl_maps(ph_mlo, canonical_view="MLO", skin_erosion_frac=0.03)
    anat_cc = compute_anatomical_pnl_maps(_make_breast_phantom(240, 180, with_pectoral=False), canonical_view="CC")

    # 4 propositions RPN compagnes :
    # - #0 & #1 : fort score RPN, toutes deux régressées par s1 vers la MÊME boîte [70, 110, 110, 150] -> dédupliquées par NMS(0.55)
    # - #2 : fort score RPN dans le parenchyme, mais régressée par s1 DANS le muscle pectoral [5, 10, 25, 40] -> exclue par kv_eroded_mask
    # - #3 : FAIBLE score RPN (-2.0), mais fort score foreground s1 (+4.0) sur une 2e lésion [80, 150, 115, 185] -> sauvée dans top_k=2 !
    rpn_boxes = torch.tensor([
        [66.0, 106.0, 106.0, 146.0],
        [72.0, 112.0, 112.0, 152.0],
        [50.0, 60.0, 80.0, 90.0],
        [78.0, 148.0, 113.0, 183.0],
    ], dtype=torch.float32)
    rpn_obj = torch.tensor([5.0, 4.5, 4.0, -2.0], dtype=torch.float32)

    target_s1_boxes = torch.tensor([
        [70.0, 110.0, 110.0, 150.0],
        [71.0, 111.0, 111.0, 151.0],  # IoU > 0.90 avec #0 -> supprimée par NMS 0.55
        [5.0, 10.0, 25.0, 40.0],      # centre (15, 25) dans le triangle pectoral MLO -> kv_eroded_mask == 0
        [80.0, 150.0, 115.0, 185.0],  # 2e lésion distincte sauvée par s1 !
    ], dtype=torch.float32)
    # Logits s1 (fg, bg) : marges fg = [+3.0, +2.5, +5.0 (mais dans pectoral!), +4.0]
    s1_cls_logits = torch.tensor([
        [2.0, -1.0],
        [1.5, -1.0],
        [3.0, -2.0],
        [2.5, -1.5],
    ], dtype=torch.float32)

    class _MockPooler(nn.Module):
        def forward(self, feat_list, box_lists):
            n = len(box_lists[0])
            return torch.arange(n, dtype=torch.float32).unsqueeze(1)

    class _MockBoxHead0(nn.Module):
        def forward(self, x):
            return x

    class _MockB2B:
        def apply_deltas(self, deltas, boxes):
            return deltas

    class _MockPredictor0(nn.Module):
        def __init__(self):
            super().__init__()
            self.box2box_transform = _MockB2B()

        def forward(self, h):
            idx = h.squeeze(1).long()
            return s1_cls_logits[idx], target_s1_boxes[idx]

    class _MockCascadeROIHeads(nn.Module):
        def __init__(self):
            super().__init__()
            self.box_in_features = ["p2"]
            self.box_pooler = _MockPooler()
            self.box_head = nn.ModuleList([_MockBoxHead0()])
            self.box_predictor = nn.ModuleList([_MockPredictor0()])
            self.roi_xattn = RoIXAttnCascadeBridge(num_active_stages=2, in_dim=16, proj_dim=16)

    class _MockBaseDet(nn.Module):
        def __init__(self):
            super().__init__()
            self.roi_heads = _MockCascadeROIHeads()

    det = SiameseRoIXAttnDetector(_MockBaseDet(), comp_top_k=2, comp_s1_max_proposals=1000, comp_nms_thresh=0.55)
    prop = SimpleNamespace(proposal_boxes=SimpleNamespace(tensor=rpn_boxes), objectness_logits=rpn_obj)
    comp_view = {"resized_hw": (240, 180), "anatomy": anat_mlo}
    tgt_view = {"resized_hw": (240, 180), "anatomy": anat_cc}

    ctx = det._extract_comp_ctx([prop], {"p2": torch.zeros(1, 8, 60, 45)}, comp_view, tgt_view)
    # #2 exclu (pectoral), #1 supprimé par NMS vs #0, #3 classé n°1 (fg=+4.0) devant #0 (fg=+3.0) !
    expected_boxes = torch.stack([target_s1_boxes[3], target_s1_boxes[0]], dim=0)
    assert torch.allclose(ctx["comp_boxes"], expected_boxes)

    # Vérifie que (d_c, r_c) sont bien échantillonnés aux centres régressés par s1 (et non RPN)
    from src.multiview_4v.roi_xattn import sample_boxes_anatomy
    d_exp, r_exp, valid_exp = sample_boxes_anatomy(expected_boxes, (240, 180), anat_mlo, use_kv_mask=True)
    assert bool(valid_exp.all().item()) is True
    assert torch.allclose(ctx["comp_d_pnl"], d_exp)
    assert torch.allclose(ctx["comp_r_nipple"], r_exp)

    # Bypass rapide en eval lorsque eval_alpha_scale == 0.0 (Bridge OFF)
    det.eval()
    det.bridge.eval_alpha_scale = 0.0
    ctx_off = det._extract_comp_ctx([prop], {"p2": torch.zeros(1, 8, 60, 45)}, comp_view, tgt_view)
    assert int(ctx_off["comp_boxes"].shape[0]) == 0


def test_ipsilateral_pair_dataset_synchronous_fliph_preserves_laterality(tmp_path: Path):
    from src.multiview_4v.train_sym_roi_xattn import IpsilateralPairDataset16Bit

    cv2.imwrite(str(tmp_path / "l_cc.png"), _make_breast_phantom(200, 150, with_pectoral=False))
    cv2.imwrite(str(tmp_path / "l_mlo.png"), _make_breast_phantom(200, 150, with_pectoral=True))
    pair = {
        "pair_id": "P1_L",
        "pair_mode": "dual_supervised",
        "n_supervised": 2,
        "view_a": {"image_id": 1, "file_name": "l_cc.png", "canonical_view": "CC", "side": "L", "supervise": False},
        "view_b": {"image_id": 2, "file_name": "l_mlo.png", "canonical_view": "MLO", "side": "L", "supervise": False},
    }
    ds = IpsilateralPairDataset16Bit([pair], [tmp_path], is_train=True, min_sizes=(160,), max_size=260, flip_prob=0.5, seed=11)
    sides_seen = set()
    for _ in range(24):
        sample = ds[0]
        side_a = sample["view_a"]["anatomy"]["chest_side"]
        side_b = sample["view_b"]["anatomy"]["chest_side"]
        assert side_a == side_b, f"FlipH désynchronisé sur paire ipsilatérale : CC={side_a} vs MLO={side_b}"
        sides_seen.add(side_a)
    assert sides_seen == {"left", "right"}


def test_audit_fixes_frozen_droppath_ellipse_rotation_per_param_ema_dropview_and_shuffled_side():
    from src.multiview_4v.anatomy_pnl import rotate_view_and_anatomy
    from src.multiview_4v.val_diagnostics import make_shuffled_companion_pairs

    # 1. DropPath / mode .eval() forcé sur les blocs figés de DINOv2 (100 % en LP, 0..4 en FT) même après model.train()
    vit_net = DINOv2TimmMultiLevel(
        use_lora=True, lora_start_block=5, lora_rank=4, lora_alpha=8.0,
        use_mlp_lora=True, mlp_lora_start_block=16, mlp_lora_rank=2, mlp_lora_alpha=4.0,
        train_pos_embed=False, fuse_layers=(5, 11, 17, 23), use_grad_checkpoint=False,
        vit_model_override=_MiniViT(depth=24, dim=32),
    )
    vit_net.set_progressive_freeze_stage(None)
    vit_net.train()
    assert vit_net.training is True
    assert vit_net.model.training is False and all(not b.training for b in vit_net.model.blocks)

    vit_net.set_progressive_freeze_stage(5)
    vit_net.train()
    assert all(not vit_net.model.blocks[i].training for i in range(5))
    assert all(vit_net.model.blocks[i].training for i in range(5, 24))

    # 2. Rotation par ellipse inscrite : 0 % d'inflation d'aire sur boîte carrée (40x40) tournée de 8°
    ph = _make_breast_phantom(240, 180).astype(np.float32)
    anat = compute_anatomical_pnl_maps(ph, "CC")
    sq_box = np.array([[60.0, 90.0, 100.0, 130.0]], dtype=np.float32)  # 40 x 40 loin des bords
    _, _, rot_sq = rotate_view_and_anatomy((ph,), anat, angle_deg=8.0, gt_boxes_xyxy=sq_box)
    w_rot = float(rot_sq[0, 2] - rot_sq[0, 0])
    h_rot = float(rot_sq[0, 3] - rot_sq[0, 1])
    assert abs(w_rot - 40.0) < 1e-3 and abs(h_rot - 40.0) < 1e-3

    # 3. Rampe EMA par paramètre actif : pas d'inertie résiduelle au dégel d'un paramètre en Phase 2
    mod = nn.ModuleDict({"head": nn.Linear(4, 2, bias=False), "lora_B": nn.Linear(4, 2, bias=False)})
    with torch.no_grad():
        mod["head"].weight.fill_(1.0)
        mod["lora_B"].weight.zero_()
    mod["lora_B"].weight.requires_grad = False
    ema = TrainableModelEMA(mod, decay=0.995)
    for _ in range(300):
        ema.update(mod)
    assert ema.param_updates["lora_B.weight"] == 0
    # Dégel Phase 2 FT : lora_B passe à 1.0 -> la rampe démarre à u=1 (pas u=301 !)
    mod["lora_B"].weight.requires_grad = True
    with torch.no_grad():
        mod["lora_B"].weight.fill_(1.0)
    ema.update(mod)
    assert ema.param_updates["lora_B.weight"] == 1
    assert float(ema.shadow["lora_B.weight"].mean().item()) > 0.75

    # 4. Drop-View actif uniquement en Phase 2 (FT) + backbone en .eval() pendant la vue compagne no_grad
    class _TrackBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.seen_training = []

        def forward(self, x):
            self.seen_training.append(bool(self.training))
            return {"p2": x}

    class _TrackRPN(nn.Module):
        def forward(self, images, features, gt_instances=None):
            prop = SimpleNamespace(proposal_boxes=SimpleNamespace(tensor=torch.tensor([[10.0, 10.0, 30.0, 30.0]])), objectness_logits=torch.tensor([0.9]))
            return [prop], ({"loss_rpn_cls": torch.tensor(0.1, requires_grad=True)} if self.training else {})

    class _TrackROIHeads(nn.Module):
        def __init__(self):
            super().__init__()
            self.roi_xattn = RoIXAttnCascadeBridge(num_active_stages=2, in_dim=16, proj_dim=16)
            self._xattn_ctx = None
            self.seen_ctx = []

        def forward(self, images, features, proposals, targets=None):
            self.seen_ctx.append(self._xattn_ctx is not None)
            return None, {"loss_cls": torch.tensor(0.2, requires_grad=True)}

    class _TrackBase(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = _TrackBackbone()
            self.proposal_generator = _TrackRPN()
            self.roi_heads = _TrackROIHeads()

        def preprocess_image(self, batched_inputs):
            return SimpleNamespace(tensor=batched_inputs[0]["image"].unsqueeze(0))

    det = SiameseRoIXAttnDetector(_TrackBase(), comp_top_k=8, companion_drop_prob=1.0)
    det.train()
    dummy_gt = SimpleNamespace(to=lambda dev: SimpleNamespace())
    v_sup = {"image": torch.zeros(6, 64, 64), "height": 64, "width": 64, "resized_hw": (64, 64), "anatomy": anat, "supervise": True, "instances": dummy_gt}
    v_cmp = {"image": torch.zeros(6, 64, 64), "height": 64, "width": 64, "resized_hw": (64, 64), "anatomy": anat, "supervise": False}

    # Phase 1 (current_stage_idx == 1) : Drop-View inactif même à prob=1.0, et vue compagne évaluée avec backbone.eval()
    det.current_stage_idx = 1
    det.forward_pair(v_sup, v_cmp)
    assert det.base_detector.roi_heads.seen_ctx == [True]
    assert det.base_detector.backbone.seen_training == [True, False]
    assert det.base_detector.backbone.training is True

    # Phase 2 (current_stage_idx == 2) : Drop-View actif (ctx == None)
    det.current_stage_idx = 2
    det.forward_pair(v_sup, v_cmp)
    assert det.base_detector.roi_heads.seen_ctx == [True, False]

    # 5. Shuffled Companion apparie en priorité la même latéralité (L avec L, R avec R) d'une autre patiente
    pairs_lr = [
        {"pair_id": "P1_L", "empi_anon": "P1", "side": "L", "pair_mode": "dual_supervised", "n_supervised": 2,
         "view_a": {"image_id": 1, "canonical_view": "CC", "side": "L", "supervise": True, "file_name": "1.png"},
         "view_b": {"image_id": 2, "canonical_view": "MLO", "side": "L", "supervise": True, "file_name": "2.png"}},
        {"pair_id": "P1_R", "empi_anon": "P1", "side": "R", "pair_mode": "dual_supervised", "n_supervised": 2,
         "view_a": {"image_id": 3, "canonical_view": "CC", "side": "R", "supervise": True, "file_name": "3.png"},
         "view_b": {"image_id": 4, "canonical_view": "MLO", "side": "R", "supervise": True, "file_name": "4.png"}},
        {"pair_id": "P2_L", "empi_anon": "P2", "side": "L", "pair_mode": "dual_supervised", "n_supervised": 2,
         "view_a": {"image_id": 5, "canonical_view": "CC", "side": "L", "supervise": True, "file_name": "5.png"},
         "view_b": {"image_id": 6, "canonical_view": "MLO", "side": "L", "supervise": True, "file_name": "6.png"}},
        {"pair_id": "P2_R", "empi_anon": "P2", "side": "R", "pair_mode": "dual_supervised", "n_supervised": 2,
         "view_a": {"image_id": 7, "canonical_view": "CC", "side": "R", "supervise": True, "file_name": "7.png"},
         "view_b": {"image_id": 8, "canonical_view": "MLO", "side": "R", "supervise": True, "file_name": "8.png"}},
    ]
    shuf_lr = make_shuffled_companion_pairs(pairs_lr, seed=42)
    assert len(shuf_lr) == 8
    for item in shuf_lr:
        assert item["view_a"]["side"] == item["view_b"]["side"]
        assert item["view_a"]["canonical_view"] != item["view_b"]["canonical_view"]
