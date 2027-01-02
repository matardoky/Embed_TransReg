"""Entraîneur crash-safe (`B = 1` examen + accumulation stratifiée) et évaluateur pour `Run 0 / Run 1 / Run 2`.

Bonnes pratiques intégrées :
- **Accumulation stratifiée exacte (`accum_steps = 12`)** : chaque fenêtre d'accumulation avant
  `optimizer.step()` contient exactement la même balance `pos / healthy / hard_neg` (zéro variance de gradient).
- **Optimiseur `AdamW` différentiel** (`lr_head`, `lr_spm`, `lr_lora`, `no_decay` sur normes/biais/gates)
  + Warmup linéaire + Cosine Annealing + Gradient Clipping (`max_norm=1.0`).
- **EMA sur poids entraînables** (`TrainableEMA`) + **Early Stopping** (sélection `model_best.pth` sur `Val AUROC_exam`).
- **Warm-start `Run 1 -> Run 2`** + dégel progressif LoRA (`lora_unfreeze_epoch`).
- **Reprise atomique crash-safe** (`last_checkpoint.pth`, `model_best.pth`, `train_history.jsonl`).
- **Évaluation complète** : métriques JSON, matrices de confusion, courbes 300 DPI, heatmaps TP/FN/FP,
  export du Model Bundle signé SHA-256, et verrou `run_sealed_test=False` par défaut (CLAIM).
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Sampler

from src.asymmetry.bilateral_model import (
    BilateralAsymmetryLoss,
    BilateralAsymmetryNet,
    BilateralModelConfig,
    count_parameters_breakdown,
)
from src.asymmetry.inference import export_model_bundle
from src.asymmetry.metrics import (
    evaluate_predictions_comprehensive,
    plot_bilateral_heatmaps_300dpi,
    plot_confusion_matrices_300dpi,
    plot_roc_pr_calibration_300dpi,
    plot_score_distributions_300dpi,
    plot_training_curves_300dpi,
)
from src.asymmetry.preprocessing import BilateralExamDataset16Bit


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{path}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(str(tmp), str(path))


def _atomic_torch_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{path}.tmp.{os.getpid()}")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(str(tmp), str(path))


def _append_jsonl(path: Path, rec: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(dict(rec), ensure_ascii=False) + "\n")
        f.flush()


@dataclass
class TrainConfig:
    """Hyperparamètres figés d'un run d'asymétrie bilatérale."""

    run_name: str = "run1_anat_mm_ms"
    seed: int = 42
    epochs: int = 10
    warmup_epochs: float = 1.0
    accum_steps: int = 12
    pos_per_window: int = 3
    healthy_per_window: int = 6
    hard_per_window: int = 3

    lr_head: float = 2e-4
    lr_spm: float = 1e-4
    lr_lora: float = 2e-5
    weight_decay: float = 1e-2
    grad_clip_norm: float = 1.0
    ema_decay: float = 0.995
    use_ema: bool = True
    early_stop_patience: int = 8
    use_bf16: bool = True

    # Perte composite
    lambda_side: float = 0.75
    lambda_rank: float = 0.50
    rank_margin: float = 1.0
    pos_weight_exam: float = 1.5
    pos_weight_side: float = 2.0
    label_smoothing: float = 0.02

    # Warm-start & dégel progressif LoRA (Run 2)
    init_from_ckpt: str = ""
    lora_unfreeze_epoch: int = 1  # Phase 1 LP sur époque 0 si pas de warm-start, ou dégel immédiat si 0
    num_workers: int = 0
    prefetch_factor: int = 2
    log_every_windows: int = 10
    n_boot_ci: int = 1000
    n_vis_heatmaps: int = 6

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class StratifiedAccumulationSampler(Sampler[int]):
    """Génère des fenêtres d'accumulation strictement équilibrées `(pos, healthy, hard_neg)`."""

    def __init__(
        self,
        cohort_df: pd.DataFrame,
        pos_per_window: int = 3,
        healthy_per_window: int = 6,
        hard_per_window: int = 3,
        seed: int = 42,
    ):
        self.seed = int(seed)
        self.epoch = 0
        self.pos_idx = np.where(cohort_df["y_exam"].to_numpy() == 1)[0].tolist()
        self.healthy_idx = np.where(cohort_df["cohort_role"].astype(str).to_numpy() == "neg_healthy_1yr")[0].tolist()
        self.hard_idx = np.where(
            cohort_df["cohort_role"].astype(str).isin(["neg_false_recall", "neg_benign_biopsy"]).to_numpy()
        )[0].tolist()

        # Repli propre si un sous-groupe est absent (ex. mini-dataset de test unitaire)
        all_neg = np.where(cohort_df["y_exam"].to_numpy() == 0)[0].tolist()
        if not self.healthy_idx:
            self.healthy_idx = list(all_neg)
        if not self.hard_idx:
            self.hard_idx = list(all_neg)

        self.k_pos = max(1, int(pos_per_window)) if self.pos_idx else 0
        self.k_healthy = max(0, int(healthy_per_window)) if self.healthy_idx else 0
        self.k_hard = max(0, int(hard_per_window)) if self.hard_idx else 0
        self.window_size = max(1, self.k_pos + self.k_healthy + self.k_hard)

        # Nombre de fenêtres couvrant ~1 passe complète de la classe négative (ou au moins 1 fenêtre)
        n_neg_tot = max(len(all_neg), 1)
        neg_per_win = max(self.k_healthy + self.k_hard, 1)
        self.num_windows = max(1, int(math.ceil(n_neg_tot / float(neg_per_win))))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _draw_cycle(self, pool: List[int], need: int, rng: np.random.Generator) -> List[int]:
        if need <= 0 or not pool:
            return []
        out: List[int] = []
        while len(out) < need:
            perm = list(pool)
            rng.shuffle(perm)
            out.extend(perm)
        return out[:need]

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng(self.seed + 10007 * self.epoch)
        pos_stream = self._draw_cycle(self.pos_idx, self.num_windows * self.k_pos, rng)
        h_stream = self._draw_cycle(self.healthy_idx, self.num_windows * self.k_healthy, rng)
        hd_stream = self._draw_cycle(self.hard_idx, self.num_windows * self.k_hard, rng)

        indices: List[int] = []
        for w in range(self.num_windows):
            win = (
                pos_stream[w * self.k_pos : (w + 1) * self.k_pos]
                + h_stream[w * self.k_healthy : (w + 1) * self.k_healthy]
                + hd_stream[w * self.k_hard : (w + 1) * self.k_hard]
            )
            rng.shuffle(win)
            indices.extend(win)
        return iter(indices)

    def __len__(self) -> int:
        return self.num_windows * self.window_size


class TrainableEMA:
    """EMA léger uniquement sur les paramètres entraînables (avec swap propre pour Val)."""

    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.decay = float(decay)
        self.shadow: Dict[str, torch.Tensor] = {}
        self._backup: Dict[str, torch.Tensor] = {}
        self.sync_from(model)

    @torch.no_grad()
    def sync_from(self, model: nn.Module) -> None:
        for name, p in model.named_parameters():
            if p.requires_grad:
                self.shadow[name] = p.detach().float().clone()

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            cur = p.detach().float()
            if name not in self.shadow:
                self.shadow[name] = cur.clone()
            else:
                self.shadow[name].mul_(self.decay).add_(cur, alpha=1.0 - self.decay)

    @torch.no_grad()
    def apply_to(self, model: nn.Module) -> None:
        self._backup = {}
        for name, p in model.named_parameters():
            if name in self.shadow:
                self._backup[name] = p.detach().clone()
                p.data.copy_(self.shadow[name].to(dtype=p.dtype, device=p.device))

    @torch.no_grad()
    def restore(self, model: nn.Module) -> None:
        for name, p in model.named_parameters():
            if name in self._backup:
                p.data.copy_(self._backup[name].to(dtype=p.dtype, device=p.device))
        self._backup = {}


def build_optimizer_and_scheduler(
    model: BilateralAsymmetryNet,
    train_cfg: TrainConfig,
    steps_per_epoch: int,
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    """Construit AdamW différentiel (`head`, `lite_spm`, `lora`) + `no_decay` + Cosine Warmup."""
    no_decay_tokens = (
        "bias",
        "norm",
        "ln",
        "gn",
        "gate",
        "lambda",
        "alpha_3d",
        "beta",
        "level_weights",
        "scale_logits",
        "null_",
    )
    buckets: Dict[Tuple[str, bool], List[nn.Parameter]] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("backbone.model."):
            grp = "lora"
        elif name.startswith("lite_spm."):
            grp = "spm"
        else:
            grp = "head"
        is_nd = (p.ndim <= 1) or any(tok in name.lower() for tok in no_decay_tokens)
        buckets.setdefault((grp, is_nd), []).append(p)

    lr_map = {"head": train_cfg.lr_head, "spm": train_cfg.lr_spm, "lora": train_cfg.lr_lora}
    param_groups = []
    for (grp, is_nd), params in buckets.items():
        if params:
            param_groups.append(
                {
                    "params": params,
                    "lr": float(lr_map[grp]),
                    "weight_decay": 0.0 if is_nd else float(train_cfg.weight_decay),
                    "group_name": f"{grp}_{'nd' if is_nd else 'wd'}",
                }
            )

    optimizer = torch.optim.AdamW(param_groups)
    total_steps = max(1, int(train_cfg.epochs) * max(1, int(steps_per_epoch)))
    warmup_steps = max(1, int(round(float(train_cfg.warmup_epochs) * max(1, int(steps_per_epoch)))))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    return optimizer, scheduler


def _get_group_lr(optimizer: torch.optim.Optimizer, prefix: str) -> Optional[float]:
    for grp in optimizer.param_groups:
        if str(grp.get("group_name", "")).startswith(prefix):
            return float(grp["lr"])
    return None


def _move_views_to_device(views: Mapping[str, Mapping[str, Any]], device: torch.device) -> Dict[str, Dict[str, torch.Tensor]]:
    out: Dict[str, Dict[str, torch.Tensor]] = {}
    for vkey, vd in views.items():
        out[vkey] = {
            k: v.to(device, non_blocking=True)
            for k, v in vd.items()
            if isinstance(v, torch.Tensor)
        }
    return out


def _extract_trainable_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Sauvegarde uniquement les poids hors backbone gelé (checkpoints légers ~2-5 Mo !)."""
    sd = {}
    for name, tensor in model.state_dict().items():
        if name.startswith("backbone.model.") and (
            "lora_A" not in name and "lora_B" not in name and not name.startswith("backbone.model.norm.")
        ):
            continue
        sd[name] = tensor.detach().cpu()
    return sd


def _build_exam_loader(
    dataset: BilateralExamDataset16Bit,
    sampler: Optional[Sampler[int]],
    num_workers: int = 0,
    prefetch_factor: int = 2,
    pin_memory: bool = False,
) -> DataLoader:
    """DataLoader `batch_size=None` avec `persistent_workers=False` (propagation garantie de `set_epoch`)."""
    nw = max(0, int(num_workers))
    kwargs: Dict[str, Any] = {
        "batch_size": None,
        "sampler": sampler,
        "shuffle": False,
        "num_workers": nw,
        "pin_memory": bool(pin_memory),
        "persistent_workers": False,
    }
    if nw > 0:
        kwargs["prefetch_factor"] = max(1, int(prefetch_factor))
    return DataLoader(dataset, **kwargs)


@torch.no_grad()
def evaluate_dataset(
    model: BilateralAsymmetryNet,
    dataset: BilateralExamDataset16Bit,
    criterion: BilateralAsymmetryLoss,
    device: torch.device,
    use_bf16: bool = True,
    collect_vis_count: int = 0,
    num_workers: int = 0,
    prefetch_factor: int = 2,
) -> Tuple[pd.DataFrame, float, List[Dict[str, Any]]]:
    """Évalue un split 4-vues complet (et collecte optionnellement des heatmaps pour visualisation)."""
    model.eval()
    rows: List[Dict[str, Any]] = []
    losses: List[float] = []
    vis_pool: List[Dict[str, Any]] = []
    amp_enabled = bool(use_bf16 and device.type == "cuda")
    loader = _build_exam_loader(
        dataset,
        sampler=None,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        pin_memory=(device.type == "cuda"),
    )

    for sample in loader:
        views_dev = _move_views_to_device(sample["views"], device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            out = model(views_dev, return_heatmaps=(collect_vis_count > 0))
            loss_dict = criterion(out, sample["y_exam"], sample["y_left"], sample["y_right"])
        losses.append(float(loss_dict["loss"].item()))

        rec = {
            "acc_anon": sample["acc_anon"],
            "empi_anon": sample["empi_anon"],
            "split": sample["split"],
            "cohort_role": sample["cohort_role"],
            "manufacturer": sample["manufacturer"],
            "tissueden_clean": sample["tissueden_clean"],
            "age_at_study": sample["age_at_study"],
            "histology": sample["histology"],
            "primary_morphology": sample["primary_morphology"],
            "y_exam": int(sample["y_exam"]),
            "y_left": int(sample["y_left"]),
            "y_right": int(sample["y_right"]),
            "logit_exam": float(out["logit_exam"].float().item()),
            "logit_left": float(out["logit_left"].float().item()),
            "logit_right": float(out["logit_right"].float().item()),
            "logit_L_CC": float(out["logit_L_CC"].float().item()),
            "logit_R_CC": float(out["logit_R_CC"].float().item()),
            "logit_L_MLO": float(out["logit_L_MLO"].float().item()),
            "logit_R_MLO": float(out["logit_R_MLO"].float().item()),
            "d_peak_L_CC_dm": float(out["d_peak_L_CC_dm"].float().item()),
            "d_peak_R_CC_dm": float(out["d_peak_R_CC_dm"].float().item()),
            "d_peak_L_MLO_dm": float(out["d_peak_L_MLO_dm"].float().item()),
            "d_peak_R_MLO_dm": float(out["d_peak_R_MLO_dm"].float().item()),
            "p_null_L_CC": float(out["p_null_L_CC"].float().item()),
            "p_null_R_CC": float(out["p_null_R_CC"].float().item()),
            "p_null_L_MLO": float(out["p_null_L_MLO"].float().item()),
            "p_null_R_MLO": float(out["p_null_R_MLO"].float().item()),
            "conc_bonus_L": float(out["conc_bonus_L"].float().item()),
            "conc_bonus_R": float(out["conc_bonus_R"].float().item()),
            "delta_dpnl_L_dm": float(out["delta_dpnl_L_dm"].float().item()),
            "delta_dpnl_R_dm": float(out["delta_dpnl_R_dm"].float().item()),
        }
        rows.append(rec)

        if collect_vis_count > 0 and "heatmaps" in out:
            # Garder en mémoire légère uniquement les images normalisées [0, 1] + heatmaps CPU
            imgs_vis = {}
            hms_vis = {}
            mks_vis = {}
            for vk in ("L_CC", "R_CC", "L_MLO", "R_MLO"):
                # Reconstruire ch0 en [0, 1] pour l'affichage
                c0 = sample["views"][vk]["image_6ch"][0].numpy()
                c0_u = np.clip((c0 * 67.575 + 71.4) / 255.0, 0.0, 1.0)
                imgs_vis[vk] = c0_u
                hms_vis[vk] = out["heatmaps"][vk].detach().float().cpu().numpy()
                mks_vis[vk] = sample["views"][vk]["kv_eroded_mask"].numpy()
            vis_pool.append({"rec": rec, "images": imgs_vis, "heatmaps": hms_vis, "masks": mks_vis})

    pred_df = pd.DataFrame(rows)
    mean_loss = float(np.mean(losses)) if losses else 0.0

    # Sélectionner des cas TP, FN et FP informatifs (hors cancers d'intervalle) pour la planche qualitative
    vis_selected: List[Dict[str, Any]] = []
    if collect_vis_count > 0 and vis_pool:
        main_pool = [x for x in vis_pool if str(x["rec"].get("cohort_role", "")) != "interval_stress_test"]
        pos_items = sorted([x for x in main_pool if x["rec"]["y_exam"] == 1], key=lambda x: x["rec"]["logit_exam"], reverse=True)
        neg_items = sorted([x for x in main_pool if x["rec"]["y_exam"] == 0], key=lambda x: x["rec"]["logit_exam"], reverse=True)
        n_tp = min(max(1, collect_vis_count // 2), len(pos_items))
        n_fn = min(max(1, collect_vis_count // 4), max(0, len(pos_items) - n_tp))
        n_fp = min(max(1, collect_vis_count - n_tp - n_fn), len(neg_items))
        for item in pos_items[:n_tp]:
            side_lbl = "L" if item["rec"]["y_left"] else "R"
            vis_selected.append({**item, "tag": f"TP-{side_lbl}", "subtitle": f"sL={item['rec']['logit_left']:.2f} sR={item['rec']['logit_right']:.2f}"})
        for item in pos_items[-n_fn:] if n_fn > 0 else []:
            side_lbl = "L" if item["rec"]["y_left"] else "R"
            vis_selected.append({**item, "tag": f"FN-{side_lbl}", "subtitle": f"sL={item['rec']['logit_left']:.2f} sR={item['rec']['logit_right']:.2f}"})
        for item in neg_items[:n_fp]:
            vis_selected.append({**item, "tag": "FP", "subtitle": f"{item['rec']['cohort_role']} s={item['rec']['logit_exam']:.2f}"})

    return pred_df, mean_loss, vis_selected[:collect_vis_count]


def train_and_evaluate_run(
    model_cfg: BilateralModelConfig,
    train_cfg: TrainConfig,
    train_dataset: BilateralExamDataset16Bit,
    val_dataset: BilateralExamDataset16Bit,
    out_dir: str | Path,
    test_dataset: Optional[BilateralExamDataset16Bit] = None,
    run_sealed_test: bool = False,
    device: Optional[torch.device] = None,
    vit_model_override: Optional[nn.Module] = None,
) -> Dict[str, Any]:
    """Exécute un run complet (entraînement crash-safe, éval Val, planches 300 DPI, bundle déploiement)."""
    seed_everything(train_cfg.seed)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = BilateralAsymmetryNet(model_cfg, vit_model_override=vit_model_override).to(dev)

    # Warm-start optionnel (ex. Run 2 initialisé depuis Run 1)
    if train_cfg.init_from_ckpt and Path(train_cfg.init_from_ckpt).is_file():
        ck = torch.load(train_cfg.init_from_ckpt, map_location="cpu", weights_only=False)
        sd_in = ck.get("trainable_state_dict") or ck.get("model_state_dict") or ck
        missing, unexpected = model.load_state_dict(sd_in, strict=False)
        print(f"🔁 Warm-start chargé depuis {train_cfg.init_from_ckpt} (missing={len(missing)}, unexpected={len(unexpected)})")

    criterion = BilateralAsymmetryLoss(
        lambda_side=train_cfg.lambda_side,
        lambda_rank=train_cfg.lambda_rank if model_cfg.use_anatomy_bias else 0.0,
        rank_margin=train_cfg.rank_margin,
        pos_weight_exam=train_cfg.pos_weight_exam,
        pos_weight_side=train_cfg.pos_weight_side,
        label_smoothing=train_cfg.label_smoothing,
    )

    sampler = StratifiedAccumulationSampler(
        train_dataset.df,
        pos_per_window=train_cfg.pos_per_window,
        healthy_per_window=train_cfg.healthy_per_window,
        hard_per_window=train_cfg.hard_per_window,
        seed=train_cfg.seed,
    )
    accum_steps = sampler.window_size
    steps_per_epoch = sampler.num_windows

    # Activer LoRA dans l'optimiseur si configuré (puis contrôler via set_lora_trainable)
    if model_cfg.use_lora:
        model.set_lora_trainable(True)
    optimizer, scheduler = build_optimizer_and_scheduler(model, train_cfg, steps_per_epoch=steps_per_epoch)
    ema = TrainableEMA(model, decay=train_cfg.ema_decay) if train_cfg.use_ema else None

    param_stats = count_parameters_breakdown(model)
    print(f"🧩 [{train_cfg.run_name}] Params entraînables : {param_stats}")

    # Reprise automatique crash-safe si last_checkpoint.pth existe
    last_ckpt_path = out_path / "last_checkpoint.pth"
    best_ckpt_path = out_path / "model_best.pth"
    hist_jsonl_path = out_path / "train_history.jsonl"

    start_epoch = 0
    best_auroc = -1.0
    best_epoch = -1
    no_improve_epochs = 0
    history: List[Dict[str, Any]] = []

    if last_ckpt_path.is_file():
        ck = torch.load(last_ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["trainable_state_dict"], strict=False)
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        scheduler.load_state_dict(ck["scheduler_state_dict"])
        if ema is not None and ck.get("ema_shadow"):
            ema.shadow = {k: v.to(dev) for k, v in ck["ema_shadow"].items()}
        start_epoch = int(ck["epoch"]) + 1
        best_auroc = float(ck.get("best_auroc", -1.0))
        best_epoch = int(ck.get("best_epoch", -1))
        no_improve_epochs = int(ck.get("no_improve_epochs", 0))
        history = list(ck.get("history", []))
        print(f"♻️ Reprise crash-safe @ époque {start_epoch}/{train_cfg.epochs} (best_auroc={best_auroc:.4f})")

    amp_enabled = bool(train_cfg.use_bf16 and dev.type == "cuda")

    for epoch in range(start_epoch, int(train_cfg.epochs)):
        t0 = time.time()
        # Contrôle LP -> FT LoRA pour Run 2
        if model_cfg.use_lora:
            lora_active = epoch >= int(train_cfg.lora_unfreeze_epoch)
            model.set_lora_trainable(lora_active)

        train_dataset.set_epoch(epoch)
        sampler.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)

        train_loader = _build_exam_loader(
            train_dataset,
            sampler=sampler,
            num_workers=train_cfg.num_workers,
            prefetch_factor=train_cfg.prefetch_factor,
            pin_memory=(dev.type == "cuda"),
        )
        ep_losses: List[float] = []
        ep_losses_exam: List[float] = []
        ep_losses_side: List[float] = []
        ep_losses_rank: List[float] = []
        grad_norms: List[float] = []
        win_count = 0

        for step_i, sample in enumerate(train_loader, start=1):
            views_dev = _move_views_to_device(sample["views"], dev)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                out = model(views_dev, return_heatmaps=False)
                loss_dict = criterion(out, sample["y_exam"], sample["y_left"], sample["y_right"])
                loss_scaled = loss_dict["loss"] / float(accum_steps)

            loss_scaled.backward()
            ep_losses.append(float(loss_dict["loss"].detach().item()))
            ep_losses_exam.append(float(loss_dict["loss_exam"].item()))
            ep_losses_side.append(float(loss_dict["loss_side"].item()))
            ep_losses_rank.append(float(loss_dict["loss_rank"].item()))

            if (step_i % accum_steps == 0) or (step_i == len(sampler)):
                trainable_params = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
                gn = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=float(train_cfg.grad_clip_norm))) if trainable_params else 0.0
                grad_norms.append(gn)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update(model)
                win_count += 1
                if train_cfg.log_every_windows > 0 and (
                    win_count % int(train_cfg.log_every_windows) == 0 or win_count == steps_per_epoch
                ):
                    avg_recent = float(np.mean(ep_losses[-min(len(ep_losses), accum_steps * 5) :]))
                    lr_h_cur = _get_group_lr(optimizer, "head_")
                    lr_show = lr_h_cur if lr_h_cur is not None else float(optimizer.param_groups[0]["lr"])
                    print(
                        f"  [ep {epoch+1:02d} | win {win_count:03d}/{steps_per_epoch:03d}] "
                        f"loss_recent={avg_recent:.4f} | gn={gn:.2f} | lr_head={lr_show:.2e}"
                    )

        # Évaluation Val (sous poids EMA si actif)
        if ema is not None:
            ema.apply_to(model)
        val_pred_df, val_loss, _ = evaluate_dataset(
            model,
            val_dataset,
            criterion,
            dev,
            use_bf16=train_cfg.use_bf16,
            collect_vis_count=0,
            num_workers=train_cfg.num_workers,
            prefetch_factor=train_cfg.prefetch_factor,
        )
        val_metrics_ep, _ = evaluate_predictions_comprehensive(
            val_pred_df, n_boot=min(200, train_cfg.n_boot_ci), seed=train_cfg.seed
        )
        cur_auroc = float(val_metrics_ep["exam_global"]["auroc"] or 0.0)
        cur_hard = val_metrics_ep["exam_vs_hard_neg"]["auroc"]
        cur_auprc = val_metrics_ep["exam_global"]["auprc"]
        cur_lat = val_metrics_ep["lateralization"]["lateralization_accuracy"]

        is_best = cur_auroc > best_auroc
        if is_best:
            best_auroc = cur_auroc
            best_epoch = epoch
            no_improve_epochs = 0
            _atomic_torch_save(
                {
                    "epoch": epoch,
                    "best_auroc": best_auroc,
                    "model_config": model_cfg.to_dict(),
                    "train_config": train_cfg.to_dict(),
                    "trainable_state_dict": _extract_trainable_state_dict(model),
                },
                best_ckpt_path,
            )
        else:
            no_improve_epochs += 1

        if ema is not None:
            ema.restore(model)

        tel = model.get_internal_telemetry()
        lr_head_cur = _get_group_lr(optimizer, "head_")
        lr_lora_cur = _get_group_lr(optimizer, "lora_")

        rec_ep = {
            "epoch": epoch + 1,
            "train_loss": round(float(np.mean(ep_losses)) if ep_losses else 0.0, 5),
            "train_loss_exam": round(float(np.mean(ep_losses_exam)) if ep_losses_exam else 0.0, 5),
            "train_loss_side": round(float(np.mean(ep_losses_side)) if ep_losses_side else 0.0, 5),
            "train_loss_rank": round(float(np.mean(ep_losses_rank)) if ep_losses_rank else 0.0, 5),
            "val_loss": round(float(val_loss), 5),
            "val_auroc": round(cur_auroc, 4),
            "val_auroc_hard_neg": round(float(cur_hard), 4) if cur_hard is not None else None,
            "val_auprc": round(float(cur_auprc), 4) if cur_auprc is not None else None,
            "val_lat_acc": round(float(cur_lat), 4) if cur_lat is not None else None,
            "grad_norm_max": round(float(max(grad_norms)) if grad_norms else 0.0, 4),
            "lr_head": lr_head_cur if lr_head_cur is not None else float(optimizer.param_groups[0]["lr"]),
            "lr_lora": lr_lora_cur,
            **tel,
            "elapsed_s": round(float(time.time() - t0), 1),
            "is_best": bool(is_best),
        }
        history.append(rec_ep)
        _append_jsonl(hist_jsonl_path, rec_ep)
        sw_s = (
            f"w28/56={tel['scale_weights'][0]:.2f}/{tel['scale_weights'][1]:.2f}"
            if tel.get("scale_weights")
            else "s28"
        )
        print(
            f"[ep {epoch+1:02d}/{train_cfg.epochs}] train_loss={rec_ep['train_loss']:.4f} "
            f"(ex={rec_ep['train_loss_exam']:.3f}/sd={rec_ep['train_loss_side']:.3f}/rk={rec_ep['train_loss_rank']:.3f}) | "
            f"val_loss={rec_ep['val_loss']:.4f} | AUROC={rec_ep['val_auroc']:.4f} | "
            f"vsHard={rec_ep['val_auroc_hard_neg']} | AUPRC={rec_ep['val_auprc']} | "
            f"LatAcc={rec_ep['val_lat_acc']} | b3d={tel['bonus_3d']} | spm={tel['spm_gate_abs_mean']} | "
            f"{sw_s} | gn_max={rec_ep['grad_norm_max']:.2f} ({rec_ep['elapsed_s']:.0f}s)"
            + (" 🏆" if is_best else "")
        )

        # Checkpoint crash-safe fin d'époque
        _atomic_torch_save(
            {
                "epoch": epoch,
                "best_auroc": best_auroc,
                "best_epoch": best_epoch,
                "no_improve_epochs": no_improve_epochs,
                "history": history,
                "model_config": model_cfg.to_dict(),
                "train_config": train_cfg.to_dict(),
                "trainable_state_dict": _extract_trainable_state_dict(model),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "ema_shadow": {k: v.cpu() for k, v in ema.shadow.items()} if ema is not None else None,
            },
            last_ckpt_path,
        )

        if no_improve_epochs >= int(train_cfg.early_stop_patience):
            print(f"⏹ Early Stopping déclenché après {no_improve_epochs} époques sans gain (best ep={best_epoch+1}).")
            break

    # ==========================================================================
    # ÉVALUATION FINALE COMPLÈTE SUR LE MEILLEUR CHECKPOINT + PLANCHES + BUNDLE
    # ==========================================================================
    if best_ckpt_path.is_file():
        best_ck = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(best_ck["trainable_state_dict"], strict=False)

    val_pred_best, _, vis_samples = evaluate_dataset(
        model,
        val_dataset,
        criterion,
        dev,
        use_bf16=train_cfg.use_bf16,
        collect_vis_count=train_cfg.n_vis_heatmaps,
        num_workers=train_cfg.num_workers,
        prefetch_factor=train_cfg.prefetch_factor,
    )
    val_metrics, val_calib_df = evaluate_predictions_comprehensive(
        val_pred_best, n_boot=train_cfg.n_boot_ci, seed=train_cfg.seed
    )
    val_metrics["run_name"] = train_cfg.run_name
    val_metrics["best_epoch"] = best_epoch + 1
    val_metrics["parameters"] = param_stats

    _atomic_write_json(out_path / "val_metrics.json", val_metrics)
    val_calib_df.to_parquet(out_path / "val_predictions.parquet", index=False)

    # Génération des planches 300 DPI
    plot_training_curves_300dpi(history, out_path / "training_curves_300dpi.png", title_prefix=f"{train_cfg.run_name} — Courbes d'entraînement")
    plot_roc_pr_calibration_300dpi(val_calib_df, val_metrics, out_path / "roc_pr_calibration_300dpi.png", title_prefix=f"{train_cfg.run_name} (Val)")
    plot_confusion_matrices_300dpi(val_metrics, out_path / "confusion_matrices_300dpi.png", title_prefix=f"{train_cfg.run_name} — Matrices de Confusion (Val)")
    plot_score_distributions_300dpi(val_calib_df, val_metrics, out_path / "score_distributions_300dpi.png", title_prefix=f"{train_cfg.run_name} — Distribution des scores (Val)")
    if vis_samples:
        plot_bilateral_heatmaps_300dpi(
            vis_samples,
            out_path / "heatmaps_val_qualitative.png",
            title_prefix=f"{train_cfg.run_name} — Cartes de chaleur & Contours L↔R (Val)",
            temperature=float(val_metrics["calibration"]["temperature"]),
            contour_thresholds=(0.50, 0.75),
            contour_mode="prob",
        )

    # Export du Model Bundle de déploiement (signé SHA-256)
    bundle_dir = export_model_bundle(
        model=model,
        model_cfg=model_cfg,
        calibration_doc={
            "temperature": val_metrics["calibration"]["temperature"],
            "thresholds": val_metrics["thresholds"],
            "calibrated_on_split": "val",
            "val_auroc": val_metrics["exam_global"]["auroc"],
        },
        bundle_dir=out_path / "deployment_bundle",
        extra_metadata={"run_name": train_cfg.run_name, "best_epoch": best_epoch + 1, "parameters": param_stats},
    )

    result_out: Dict[str, Any] = {
        "run_name": train_cfg.run_name,
        "best_epoch": best_epoch + 1,
        "val_metrics": val_metrics,
        "bundle_dir": str(bundle_dir),
    }

    # Évaluation Test Vierge SCELLÉ uniquement si explicitement autorisé (température & seuils figés sur Val)
    if run_sealed_test and test_dataset is not None:
        test_pred_df, _, test_vis = evaluate_dataset(
            model,
            test_dataset,
            criterion,
            dev,
            use_bf16=train_cfg.use_bf16,
            collect_vis_count=train_cfg.n_vis_heatmaps,
            num_workers=train_cfg.num_workers,
            prefetch_factor=train_cfg.prefetch_factor,
        )
        test_metrics, test_calib_df = evaluate_predictions_comprehensive(
            test_pred_df,
            temperature=val_metrics["calibration"]["temperature"],
            fixed_thresholds=val_metrics["thresholds"],
            n_boot=train_cfg.n_boot_ci,
            seed=train_cfg.seed,
        )
        _atomic_write_json(out_path / "test_sealed_metrics.json", test_metrics)
        test_calib_df.to_parquet(out_path / "test_sealed_predictions.parquet", index=False)
        plot_roc_pr_calibration_300dpi(test_calib_df, test_metrics, out_path / "test_roc_pr_calibration_300dpi.png", title_prefix=f"{train_cfg.run_name} (Test Scellé)")
        plot_confusion_matrices_300dpi(test_metrics, out_path / "test_confusion_matrices_300dpi.png", title_prefix=f"{train_cfg.run_name} — Matrices de Confusion (Test Scellé)")
        if test_vis:
            plot_bilateral_heatmaps_300dpi(test_vis, out_path / "test_heatmaps_qualitative.png", title_prefix=f"{train_cfg.run_name} — Heatmaps L↔R (Test Scellé)")
        result_out["test_sealed_metrics"] = test_metrics

    return result_out
