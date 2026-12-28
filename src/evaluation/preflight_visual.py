"""Helpers de visualisation pré-vol (Étape 3.5) et courbes post-entraînement 300 DPI (Étape 5).

Sort le boilerplate matplotlib du Notebook 05 pour le garder court, lisible et centré sur Detectron2.
"""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import cv2
import numpy as np


def run_preflight_visual_check(
    manifest_doc: Dict[str, Any],
    image_search_dirs: Sequence[Union[str, Path]],
    out_dir: Union[str, Path],
    n_pairs: int = 6,
    audit_n_val: int = 100,
    min_size_test: int = 800,
    max_size_test: int = 1333,
    skin_erosion_frac: float = 0.03,
    band_in: float = 0.12,
    band_out: float = 0.25,
    pixel_spacing_cache: Optional[Union[str, Path, Dict[str, float]]] = None,
    pnl_norm_mode: str = "pnl",
    mm_scale_ref: float = 100.0,
) -> Dict[str, Any]:
    """Audit géométrique + planches visuelles `PNL` / bande épipolaire / `FlipH` avant entraînement."""
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    from src.data.build_4view_manifest import collect_ipsilateral_pairs
    from src.data.extract_pixel_spacing import load_pixel_spacing_cache
    from src.multiview_4v.anatomy_pnl import compute_anatomical_pnl_maps
    from src.multiview_4v.train_sym_roi_xattn import (
        _compute_resize_hw,
        _resolve_image_path,
        build_dual_16bit_view_and_anatomy,
    )

    if isinstance(pixel_spacing_cache, dict):
        ps_cache: Dict[str, float] = {str(k): float(v) for k, v in pixel_spacing_cache.items()}
    else:
        ps_cache = load_pixel_spacing_cache(pixel_spacing_cache)
    eff_mode = str(pnl_norm_mode or "pnl").lower()
    eff_mm_ref = float(mm_scale_ref)

    def _anat_for(raw_arr, vm):
        return compute_anatomical_pnl_maps(
            raw_arr,
            canonical_view=vm.get("canonical_view", "CC"),
            skin_erosion_frac=skin_erosion_frac,
            pixel_spacing_mm=ps_cache.get(str(vm.get("file_name", ""))),
            pnl_norm_mode=eff_mode,
            mm_scale_ref=eff_mm_ref,
        )

    preflight_dir = Path(out_dir) / "preflight_check"
    preflight_dir.mkdir(parents=True, exist_ok=True)
    search_dirs_pf = [Path(d) for d in image_search_dirs]
    val_pairs_pf = collect_ipsilateral_pairs(manifest_doc["splits"]["val"]["json_path"])
    train_pairs_pf = collect_ipsilateral_pairs(manifest_doc["splits"]["train"]["json_path"])

    def _load_raw16(vmeta):
        if vmeta is None:
            return None
        fp = _resolve_image_path(vmeta["file_name"], search_dirs_pf)
        if fp is None:
            return None
        raw = cv2.imread(str(fp), cv2.IMREAD_UNCHANGED)
        if raw is None:
            return None
        return raw[:, :, 0] if raw.ndim == 3 else raw

    def _vis_norm(img_2d):
        lo, hi = np.percentile(img_2d, (1.0, 99.0))
        return np.clip((img_2d.astype(np.float32) - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)

    def _draw_anatomy_panel(ax, raw_2d, vmeta, anat):
        oh, ow = raw_2d.shape[:2]
        sh, sw = anat["d_pnl_map"].shape[:2]
        vis = _vis_norm(cv2.resize(raw_2d, (sw, sh), interpolation=cv2.INTER_AREA))
        ax.imshow(vis, cmap="gray", origin="upper")
        d_masked = np.where(anat["parenchyma_mask"] > 0.5, anat["d_pnl_map"], np.nan)
        cs = ax.contour(d_masked, levels=[0.25, 0.50, 0.75], colors=["#00e5ff", "#ffd600", "#ff6d00"], linewidths=1.0, alpha=0.85)
        ax.clabel(cs, inline=True, fontsize=7, fmt="d=%.2f")
        excl = (anat["parenchyma_mask"] > 0.5) & (anat["kv_eroded_mask"] <= 0.5)
        if np.any(excl):
            ov = np.zeros((sh, sw, 4), dtype=np.float32)
            ov[excl] = [0.0, 0.85, 1.0, 0.25]
            ax.imshow(ov, origin="upper")
        if anat.get("pectoral_detected") and anat.get("pectoral_line_norm") is not None:
            x_tn, y_wn = anat["pectoral_line_norm"]
            pts = (
                np.array([[0.0, 0.0], [x_tn * sw, 0.0], [0.0, y_wn * sh]])
                if anat["chest_side"] == "left"
                else np.array([[sw - 1.0, 0.0], [(1.0 - x_tn) * sw, 0.0], [sw - 1.0, y_wn * sh]])
            )
            ax.add_patch(patches.Polygon(pts, closed=True, facecolor=(1.0, 0.85, 0.0, 0.22), edgecolor="yellow", linewidth=1.3, linestyle="--"))
        nx, ny = anat["nipple_xy"]
        ax.plot(nx * (sw / max(ow, 1)), ny * (sh / max(oh, 1)), marker="*", color="red", markersize=11, markeredgecolor="white", markeredgewidth=0.6)
        sx, sy = sw / max(float(ow), 1.0), sh / max(float(oh), 1.0)
        for bi, bx in enumerate(vmeta.get("gt_boxes", [])):
            x1, y1, x2, y2 = [float(v) for v in bx]
            is_c = bool((vmeta.get("gt_cancers") or [False] * (bi + 1))[bi]) if bi < len(vmeta.get("gt_cancers") or []) else False
            ax.add_patch(patches.Rectangle((x1 * sx, y1 * sy), (x2 - x1) * sx, (y2 - y1) * sy, linewidth=1.8, edgecolor="#ff1744" if is_c else "#00e676", facecolor="none"))
        sup_tag = "SUP" if vmeta.get("supervise") else "CTX"
        pect_tag = f"pect={100 * anat['pectoral_area_frac']:.1f}%" if anat.get("pectoral_detected") else "pect=non"
        ax.set_title(f"{vmeta.get('side', '?')}_{vmeta.get('canonical_view', '?')} [{sup_tag}] | den={vmeta.get('tissueden', '?')} | {pect_tag} | GT={len(vmeta.get('gt_boxes', []))}", fontsize=8.5)
        ax.axis("off")

    selected_pairs: List[Dict[str, Any]] = []
    seen_pids = set()

    def _pick(cond, pool):
        for p in pool:
            if p["pair_id"] in seen_pids or p["view_b"] is None:
                continue
            if cond(p):
                selected_pairs.append(p)
                seen_pids.add(p["pair_id"])
                return True
        return False

    for den_set, side in (((1, 2), "L"), ((1, 2), "R"), ((3, 4), "L"), ((3, 4), "R")):
        _pick(lambda p, ds=den_set, sd=side: p["pair_mode"] == "dual_supervised" and p["view_a"].get("tissueden", 2) in ds and p["side"] == sd and len(p["view_a"].get("gt_boxes", [])) > 0 and len(p["view_b"].get("gt_boxes", [])) > 0, val_pairs_pf)
    _pick(lambda p: p["pair_mode"] == "single_with_companion" and len(p["view_a"].get("gt_boxes", [])) > 0, val_pairs_pf + train_pairs_pf)
    while len(selected_pairs) < int(n_pairs):
        if not _pick(lambda p: p["pair_mode"] == "dual_supervised" and len(p["view_a"].get("gt_boxes", [])) > 0, val_pairs_pf + train_pairs_pf):
            break

    print(f"🔎 [Pré-vol 1/3] Anatomie PNL / Mamelon / Pectoral / Érosion {100 * skin_erosion_frac:.0f}% sur {len(selected_pairs)} paires :")
    if selected_pairs:
        fig, axes = plt.subplots(len(selected_pairs), 2, figsize=(10.5, 4.2 * len(selected_pairs)), dpi=130)
        if len(selected_pairs) == 1:
            axes = np.asarray([axes])
        for r_idx, pair in enumerate(selected_pairs):
            for c_idx, vkey in enumerate(("view_a", "view_b")):
                vm = pair[vkey]
                raw = _load_raw16(vm)
                if raw is None:
                    axes[r_idx, c_idx].set_title(f"{vm['file_name']} (introuvable)")
                    axes[r_idx, c_idx].axis("off")
                    continue
                anat = _anat_for(raw, vm)
                _draw_anatomy_panel(axes[r_idx, c_idx], raw, vm, anat)
        plt.suptitle("Pré-Vol 1 — PNL (cyan/jaune/orange), Mamelon (★), Pectoral MLO (jaune), Exclu K/V (cyan), GT (vert/rouge)", fontsize=10, y=1.002)
        plt.tight_layout()
        fig.savefig(preflight_dir / "preflight_1_anatomy_pairs.png", dpi=180, bbox_inches="tight")
        plt.show()
        plt.close(fig)

    # Planche 2 : Bande épipolaire |Δd_PNL| <= band_in vs garde-bande >= band_out
    bi_pairs = [p for p in selected_pairs if p["view_b"] is not None and p["view_a"].get("gt_boxes") and p["view_b"].get("gt_boxes")][:3]
    if bi_pairs:
        print(f"\n🔎 [Pré-vol 2/3] Bandes épipolaires In-Band (≤{band_in:.2f}) / Out-of-Band (≥{band_out:.2f}) sur {len(bi_pairs)} paires :")
        fig, axes = plt.subplots(len(bi_pairs), 2, figsize=(11.5, 4.4 * len(bi_pairs)), dpi=130)
        if len(bi_pairs) == 1:
            axes = np.asarray([axes])
        for r_idx, pair in enumerate(bi_pairs):
            va, vb = pair["view_a"], pair["view_b"]
            raw_a, raw_b = _load_raw16(va), _load_raw16(vb)
            if raw_a is None or raw_b is None:
                continue
            an_a = _anat_for(raw_a, va)
            an_b = _anat_for(raw_b, vb)
            oha, owa = raw_a.shape[:2]
            sha, swa = an_a["d_pnl_map"].shape[:2]
            ohb, owb = raw_b.shape[:2]
            shb, swb = an_b["d_pnl_map"].shape[:2]
            x1a, y1a, x2a, y2a = [float(v) for v in va["gt_boxes"][0]]
            cxa = int(np.clip(round(0.5 * (x1a + x2a) * swa / max(owa, 1)), 0, swa - 1))
            cya = int(np.clip(round(0.5 * (y1a + y2a) * sha / max(oha, 1)), 0, sha - 1))
            d_q = float(an_a["d_pnl_map"][cya, cxa])
            diff_b = np.abs(an_b["d_pnl_map"] - d_q)
            kv_b = an_b["kv_eroded_mask"] > 0.5
            in_ov = np.where(kv_b & (diff_b <= float(band_in)), 1.0, np.nan)
            out_ov = np.where(kv_b & (diff_b >= float(band_out)), 1.0, np.nan)

            axes[r_idx, 0].imshow(_vis_norm(cv2.resize(raw_a, (swa, sha), interpolation=cv2.INTER_AREA)), cmap="gray")
            axes[r_idx, 0].add_patch(patches.Rectangle((x1a * swa / owa, y1a * sha / oha), (x2a - x1a) * swa / owa, (y2a - y1a) * sha / oha, lw=2, ec="#00e676", fc="none"))
            axes[r_idx, 0].plot(cxa, cya, "+", color="yellow", markersize=12, markeredgewidth=2)
            axes[r_idx, 0].set_title(f"Query {va['side']}_{va['canonical_view']} | d_PNL={d_q:.2f}", fontsize=9)
            axes[r_idx, 0].axis("off")

            axes[r_idx, 1].imshow(_vis_norm(cv2.resize(raw_b, (swb, shb), interpolation=cv2.INTER_AREA)), cmap="gray")
            axes[r_idx, 1].imshow(in_ov, cmap="autumn", alpha=0.35, vmin=0.0, vmax=1.0)
            axes[r_idx, 1].imshow(out_ov, cmap="cool", alpha=0.18, vmin=0.0, vmax=1.0)
            for bx in vb["gt_boxes"]:
                bx1, by1, bx2, by2 = [float(v) for v in bx]
                axes[r_idx, 1].add_patch(patches.Rectangle((bx1 * swb / owb, by1 * shb / ohb), (bx2 - bx1) * swb / owb, (by2 - by1) * shb / ohb, lw=2, ec="#00e676", fc="none"))
            axes[r_idx, 1].set_title(f"Compagne {vb['side']}_{vb['canonical_view']} | Rouge=In-Band | Bleu=Out-of-Band", fontsize=8.5)
            axes[r_idx, 1].axis("off")
        plt.tight_layout()
        fig.savefig(preflight_dir / "preflight_2_epipolar_bands.png", dpi=180, bbox_inches="tight")
        plt.show()
        plt.close(fig)

    # Planche 3 : Mini-audit quantitatif sur Val (incluant conformité clinique ACR/IARC |PNL_MLO - PNL_CC| <= 10 mm)
    n_audit = min(int(audit_n_val), len(val_pairs_pf))
    pect_flags, pect_fracs, dd_list, dr_list, dd_mm_list, pnl_diff_mm_list = [], [], [], [], [], []
    for pair in val_pairs_pf[:n_audit]:
        va, vb = pair["view_a"], pair["view_b"]
        raw_a = _load_raw16(va)
        if raw_a is None:
            continue
        an_a = _anat_for(raw_a, va)
        if va.get("canonical_view") == "MLO":
            pect_flags.append(bool(an_a["pectoral_detected"]))
            if an_a["pectoral_detected"]:
                pect_fracs.append(float(an_a["pectoral_area_frac"]))
        if vb is not None:
            raw_b = _load_raw16(vb)
            if raw_b is not None:
                an_b = _anat_for(raw_b, vb)
                if vb.get("canonical_view") == "MLO":
                    pect_flags.append(bool(an_b["pectoral_detected"]))
                    if an_b["pectoral_detected"]:
                        pect_fracs.append(float(an_b["pectoral_area_frac"]))
                if an_a.get("l_pnl_mm") is not None and an_b.get("l_pnl_mm") is not None:
                    pnl_diff_mm_list.append(abs(float(an_a["l_pnl_mm"]) - float(an_b["l_pnl_mm"])))
                if va.get("gt_boxes") and vb.get("gt_boxes"):
                    oha, owa = raw_a.shape[:2]
                    sha, swa = an_a["d_pnl_map"].shape[:2]
                    ohb, owb = raw_b.shape[:2]
                    shb, swb = an_b["d_pnl_map"].shape[:2]
                    both_mm = (an_a.get("pnl_norm_mode") == "mm") and (an_b.get("pnl_norm_mode") == "mm")
                    pts_a = [
                        (
                            float(an_a["d_pnl_map"][int(np.clip(round(0.5 * (bx[1] + bx[3]) * sha / max(oha, 1)), 0, sha - 1)), int(np.clip(round(0.5 * (bx[0] + bx[2]) * swa / max(owa, 1)), 0, swa - 1))]),
                            float(an_a["r_nipple_map"][int(np.clip(round(0.5 * (bx[1] + bx[3]) * sha / max(oha, 1)), 0, sha - 1)), int(np.clip(round(0.5 * (bx[0] + bx[2]) * swa / max(owa, 1)), 0, swa - 1))]),
                        )
                        for bx in va["gt_boxes"]
                    ]
                    pts_b = [
                        (
                            float(an_b["d_pnl_map"][int(np.clip(round(0.5 * (bx[1] + bx[3]) * shb / max(ohb, 1)), 0, shb - 1)), int(np.clip(round(0.5 * (bx[0] + bx[2]) * swb / max(owb, 1)), 0, swb - 1))]),
                            float(an_b["r_nipple_map"][int(np.clip(round(0.5 * (bx[1] + bx[3]) * shb / max(ohb, 1)), 0, shb - 1)), int(np.clip(round(0.5 * (bx[0] + bx[2]) * swb / max(owb, 1)), 0, swb - 1))]),
                        )
                        for bx in vb["gt_boxes"]
                    ]
                    for da, ra in pts_a:
                        best_d, best_r = min(((abs(da - db), abs(ra - rb)) for db, rb in pts_b), key=lambda z: z[0] + z[1])
                        dd_list.append(best_d)
                        dr_list.append(best_r)
                        if both_mm:
                            dd_mm_list.append(best_d * eff_mm_ref)

    stats = {
        "n_audit": n_audit,
        "pectoral_rate": (sum(pect_flags) / len(pect_flags)) if pect_flags else 0.0,
        "pectoral_mean_frac": float(np.mean(pect_fracs)) if pect_fracs else 0.0,
        "median_abs_dd": float(np.median(dd_list)) if dd_list else None,
        "p75_abs_dd": float(np.percentile(dd_list, 75)) if dd_list else None,
        "n_pnl_mm_pairs": len(pnl_diff_mm_list),
        "acr_10mm_rate": float(np.mean(np.asarray(pnl_diff_mm_list) <= 10.0)) if pnl_diff_mm_list else None,
        "median_abs_dpnl_mm": float(np.median(pnl_diff_mm_list)) if pnl_diff_mm_list else None,
        "p75_abs_dpnl_mm": float(np.percentile(pnl_diff_mm_list, 75)) if pnl_diff_mm_list else None,
        "median_abs_dd_mm": float(np.median(dd_mm_list)) if dd_mm_list else None,
        "p75_abs_dd_mm": float(np.percentile(dd_mm_list, 75)) if dd_mm_list else None,
    }
    parts = [f"pectoral={100 * stats['pectoral_rate']:.1f}% (aire moy={100 * stats['pectoral_mean_frac']:.1f}%)"]
    if dd_list:
        parts.append(f"|Δd_PNL| méd={stats['median_abs_dd']:.3f}, p75={stats['p75_abs_dd']:.3f}")
    if dd_mm_list:
        parts.append(f"|Δd_PNL|(mm) méd={stats['median_abs_dd_mm']:.1f}mm, p75={stats['p75_abs_dd_mm']:.1f}mm")
    if pnl_diff_mm_list:
        parts.append(f"ACR |PNL_MLO-PNL_CC|≤10mm={100 * stats['acr_10mm_rate']:.1f}% (méd={stats['median_abs_dpnl_mm']:.1f}mm, p75={stats['p75_abs_dpnl_mm']:.1f}mm, n={len(pnl_diff_mm_list)})")
    print(f"\n🔎 [Pré-vol 3/3] Audit géométrique ({n_audit} paires Val) : " + " | ".join(parts))
    print(f"💾 Figures sauvegardées dans : {preflight_dir}")
    return stats


def plot_training_curves_300dpi(
    out_dir: Union[str, Path],
    base_dir: Optional[Union[str, Path]] = None,
    show_table: bool = True,
) -> Dict[str, Any]:
    """Trace les courbes 300 DPI post-entraînement (`FROC/AP50/Select`, poids cross-vue, `Can@1FP`) + comparatif."""
    import matplotlib.pyplot as plt
    import pandas as pd

    out_p = Path(out_dir)
    rep_dir = out_p / "rapports"
    fig_dir = out_p / "figures_300dpi"
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved_fig = fig_dir / "training_curves_300dpi.png"

    hist_path = rep_dir / "sym_roi_xattn_val_history.json"
    if not hist_path.is_file():
        hist_path = rep_dir / "ec_cross_se_val_history.json"
    hist: List[Dict[str, Any]] = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.is_file() else []
    if hist:
        eps = [r["epoch"] for r in hist]
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), dpi=150)

        axes[0].plot(eps, [100 * r["froc_mean"] for r in hist], "o-", label="FROC Mean")
        axes[0].plot(eps, [100 * r["ap50"] for r in hist], "s-", label="AP50")
        axes[0].plot(eps, [100 * r["select_score"] for r in hist], "^--", label="Select (0.65/0.35)")
        axes[0].set_title("Validation Clinique")
        axes[0].set_xlabel("Époque")
        axes[0].set_ylabel("%")
        axes[0].grid(alpha=0.3)
        axes[0].legend()

        axes[1].plot(eps, [r["gates"].get("w_norm_s2", 0.0) for r in hist], "o-", label="||W_zero_s2||")
        axes[1].plot(eps, [r["gates"].get("w_norm_s3", 0.0) for r in hist], "s-", label="||W_zero_s3||")
        ax1_r = axes[1].twinx()
        ax1_r.plot(eps, [r["gates"].get("lambda_d_s2", r["gates"].get("lambda_s2", 8.0)) for r in hist], "--", color="#fb8c00", label="λd_s2")
        ax1_r.plot(eps, [r["gates"].get("lambda_d_s3", r["gates"].get("lambda_s3", 8.0)) for r in hist], ":", color="#d81b60", label="λd_s3")
        if any("lambda_r_s2" in r["gates"] for r in hist):
            ax1_r.plot(eps, [r["gates"].get("lambda_r_s2", 3.0) for r in hist], "-.", color="#00897b", label="λr_s2")
            ax1_r.plot(eps, [r["gates"].get("lambda_r_s3", 3.0) for r in hist], linestyle=(0, (3, 1, 1, 1)), color="#5e35b1", label="λr_s3")
        ax1_r.set_ylabel("λ (d_PNL & r_nipple)")
        axes[1].set_title("Dynamique SymRoI-XAttn (~134k params, s2/s3)")
        axes[1].set_xlabel("Époque")
        axes[1].grid(alpha=0.3)
        h1, l1 = axes[1].get_legend_handles_labels()
        h2, l2 = ax1_r.get_legend_handles_labels()
        axes[1].legend(h1 + h2, l1 + l2, fontsize=8)

        axes[2].plot(eps, [100 * r.get("cancer_sens_1.0fp", 0.0) for r in hist], "d-", color="#d81b60", label="Can@1FP")
        axes[2].plot(eps, [100 * r.get("cancer_froc_mean", 0.0) for r in hist], "o--", color="#fb8c00", label="CanFROC")
        axes[2].plot(eps, [100 * r.get("ap25", 0.0) for r in hist], "s:", color="#3949ab", label="AP25")
        if any("ap75" in r for r in hist):
            axes[2].plot(eps, [100 * r.get("ap75", 0.0) for r in hist], "^-.", color="#00897b", label="AP75")
        axes[2].set_title("Sensibilité Cancer & Localisation AP25/AP75")
        axes[2].set_xlabel("Époque")
        axes[2].set_ylabel("%")
        axes[2].grid(alpha=0.3)
        axes[2].legend(fontsize=8)

        plt.tight_layout()
        plt.savefig(saved_fig, dpi=300)
        plt.show()
        plt.close(fig)

    # Planche 2 (v2 diagnostics) : télémétrie par étage Cascade + 4 têtes SymRoI-XAttn + grad_norm
    saved_diag_fig = fig_dir / "cascade_diagnostics_300dpi.png"
    diag_path = rep_dir / "train_metrics.jsonl"
    diag_rows: List[Dict[str, Any]] = []
    if diag_path.is_file():
        for ln in diag_path.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if ln:
                try:
                    diag_rows.append(json.loads(ln))
                except json.JSONDecodeError:
                    continue
    # Déduplique par step en gardant la dernière écriture (propre après reprise crash-safe Colab)
    if diag_rows and all("step" in r for r in diag_rows):
        by_step = {int(r["step"]): r for r in diag_rows}
        diag_rows = [by_step[s] for s in sorted(by_step)]
    if diag_rows:
        d_eps = [float(r.get("epoch", idx)) for idx, r in enumerate(diag_rows)]
        fig, axes = plt.subplots(1, 3, figsize=(17, 4.6), dpi=150)

        # Panneau 1 : Pertes box_reg vs cls par étage + part box_reg (%)
        for s_idx, col in ((0, "#1e88e5"), (1, "#fb8c00"), (2, "#d81b60")):
            bk = f"loss_box_reg_stage{s_idx}"
            ck = f"loss_cls_stage{s_idx}"
            if any(bk in r.get("loss_terms", {}) for r in diag_rows):
                axes[0].plot(d_eps, [r.get("loss_terms", {}).get(bk, np.nan) for r in diag_rows], "-", color=col, alpha=0.9, label=f"box_s{s_idx}")
            if any(ck in r.get("loss_terms", {}) for r in diag_rows):
                axes[0].plot(d_eps, [r.get("loss_terms", {}).get(ck, np.nan) for r in diag_rows], "--", color=col, alpha=0.75, label=f"cls_s{s_idx}")
        ax0_r = axes[0].twinx()
        shares = [100.0 * r["box_reg_share"] if r.get("box_reg_share") is not None else np.nan for r in diag_rows]
        if any(np.isfinite(v) for v in shares):
            ax0_r.plot(d_eps, shares, ":", color="#424242", lw=1.4, label="box_share %")
            ax0_r.set_ylabel("Part box_reg (%)")
        axes[0].set_title("Pertes Cascade par étage (box vs cls)")
        axes[0].set_xlabel("Époque")
        axes[0].set_ylabel("Loss / vue")
        axes[0].grid(alpha=0.3)
        h1, l1 = axes[0].get_legend_handles_labels()
        h2, l2 = ax0_r.get_legend_handles_labels()
        if h1 or h2:
            axes[0].legend(h1 + h2, l1 + l2, fontsize=7, ncol=2)

        # Panneau 2 : Santé des 3 étages (num_fg_samples & fg_cls_accuracy)
        fg_specs = (
            ("roi_head/num_fg_samples", "stage0/fast_rcnn/fg_cls_accuracy", "s0", "#1e88e5"),
            ("stage1/roi_head/num_fg_samples", "stage1/fast_rcnn/fg_cls_accuracy", "s1", "#fb8c00"),
            ("stage2/roi_head/num_fg_samples", "stage2/fast_rcnn/fg_cls_accuracy", "s2", "#d81b60"),
        )
        ax1_r = axes[1].twinx()
        for k_fg, k_acc, lbl, col in fg_specs:
            if any(k_fg in r.get("d2", {}) for r in diag_rows):
                axes[1].plot(d_eps, [r.get("d2", {}).get(k_fg, np.nan) for r in diag_rows], "-", color=col, label=f"fg_{lbl}")
            if any(k_acc in r.get("d2", {}) for r in diag_rows):
                ax1_r.plot(d_eps, [100.0 * r.get("d2", {}).get(k_acc, np.nan) if k_acc in r.get("d2", {}) else np.nan for r in diag_rows], "--", color=col, alpha=0.75, label=f"acc_{lbl}%")
        axes[1].set_title("Santé Cascade (num_fg & fg_cls_acc)")
        axes[1].set_xlabel("Époque")
        axes[1].set_ylabel("num_fg_samples (méd20)")
        ax1_r.set_ylabel("fg_cls_accuracy (%)")
        axes[1].grid(alpha=0.3)
        h1, l1 = axes[1].get_legend_handles_labels()
        h2, l2 = ax1_r.get_legend_handles_labels()
        if h1 or h2:
            axes[1].legend(h1 + h2, l1 + l2, fontsize=7, ncol=2)

        # Panneau 3 : 4 têtes λd (s2), null_bias_s2/s3 & grad_norm (log)
        head_cols = ("#1e88e5", "#43a047", "#fb8c00", "#8e24aa")
        if any("lambda_d_heads_s2" in r.get("gates", {}) for r in diag_rows):
            n_h = max(len(r.get("gates", {}).get("lambda_d_heads_s2", [])) for r in diag_rows)
            for hi in range(n_h):
                vals = [
                    r.get("gates", {}).get("lambda_d_heads_s2", [np.nan] * (hi + 1))[hi]
                    if len(r.get("gates", {}).get("lambda_d_heads_s2", [])) > hi else np.nan
                    for r in diag_rows
                ]
                axes[2].plot(d_eps, vals, "-", color=head_cols[hi % len(head_cols)], alpha=0.9, label=f"λd_s2_h{hi}")
        if any("null_bias_s2" in r.get("gates", {}) for r in diag_rows):
            axes[2].plot(d_eps, [r.get("gates", {}).get("null_bias_s2", np.nan) for r in diag_rows], ":", color="#00897b", label="null_s2")
        if any("null_bias_s3" in r.get("gates", {}) for r in diag_rows):
            axes[2].plot(d_eps, [r.get("gates", {}).get("null_bias_s3", np.nan) for r in diag_rows], "-.", color="#d81b60", label="null_s3")
        ax2_r = axes[2].twinx()
        gnorms = [
            float(r["grad_norm_max"] if r.get("grad_norm_max") is not None else r.get("grad_norm", np.nan))
            if (r.get("grad_norm_max") is not None or r.get("grad_norm") is not None)
            else np.nan
            for r in diag_rows
        ]
        gnorms = [v if (np.isfinite(v) and v > 0.0) else np.nan for v in gnorms]
        if any(np.isfinite(v) for v in gnorms):
            ax2_r.plot(d_eps, gnorms, "-", color="#424242", alpha=0.45, lw=1.0, label="grad_norm")
            ax2_r.set_yscale("log")
            ax2_r.set_ylabel("grad_norm pré-clip (log)")
        axes[2].set_title("Têtes SymRoI-XAttn (s2), null_bias & grad_norm")
        axes[2].set_xlabel("Époque")
        axes[2].set_ylabel("λd / null_bias")
        axes[2].grid(alpha=0.3)
        h1, l1 = axes[2].get_legend_handles_labels()
        h2, l2 = ax2_r.get_legend_handles_labels()
        if h1 or h2:
            axes[2].legend(h1 + h2, l1 + l2, fontsize=7, ncol=2)

        plt.tight_layout()
        plt.savefig(saved_diag_fig, dpi=300)
        plt.show()
        plt.close(fig)

    rows = []
    if base_dir is not None:
        base_p = Path(base_dir)
        for pat, lbl in (
            ("outputs/08f_detection_dinov2_vitdet_16bit/train_val_test/*/rapports/nb08f_test_summary.json", "08f v3 Single"),
            ("outputs/08f_detection_dinov2_vitdet_16bit/train_val_test/*/rapports/nb08f_tta_test_summary.json", "08f v3 6x TTA"),
        ):
            hits = sorted(glob.glob(str(base_p / pat)), key=os.path.getmtime, reverse=True)
            if hits:
                c0 = json.loads(Path(hits[0]).read_text(encoding="utf-8")).get("clinical", {})
                rows.append({"Modèle": lbl, "FROC": c0.get("froc_mean"), "AP50": c0.get("ap50"), "AP25": c0.get("ap25"), "Select": c0.get("select_score"), "Can@1FP": c0.get("cancer_sens_1.0fp"), "CanFROC": c0.get("cancer_froc_mean")})
    for names, lbl in (
        (("sym_roi_xattn_test_summary.json", "ec_cross_se_test_summary.json"), f"{out_p.name} Single"),
        (("sym_roi_xattn_tta_test_summary.json", "ec_cross_se_tta_test_summary.json"), f"{out_p.name} 6x TTA"),
    ):
        fp = next((rep_dir / nm for nm in names if (rep_dir / nm).is_file()), None)
        if fp is not None:
            cl = json.loads(fp.read_text(encoding="utf-8")).get("test_clinical", {})
            rows.append({"Modèle": lbl, "FROC": cl.get("froc_mean"), "AP50": cl.get("ap50"), "AP25": cl.get("ap25"), "Select": cl.get("select_score"), "Can@1FP": cl.get("cancer_sens_1.0fp"), "CanFROC": cl.get("cancer_froc_mean")})

    if show_table and rows:
        try:
            from IPython.display import display
            display(pd.DataFrame(rows))
        except ImportError:
            print(pd.DataFrame(rows).to_string(index=False))
    return {
        "saved_fig": str(saved_fig) if hist else "",
        "saved_diag_fig": str(saved_diag_fig) if diag_rows else "",
        "n_evals": len(hist),
        "n_diag_steps": len(diag_rows),
        "comparison_rows": rows,
    }


def visualize_random_augmentations(
    exams_json_path: Union[str, Path],
    image_search_dirs: Sequence[Union[str, Path]],
    out_dir: Optional[Union[str, Path]] = None,
    n_samples: int = 4,
    flip_prob: float = 0.5,
    use_vertical_flip_cc: bool = True,
    vflip_cc_prob: float = 0.5,
    rotate_prob: float = 0.5,
    max_rotate_deg: float = 8.0,
    photometric_prob: float = 0.35,
    photometric_target: str = "spm_only",
    pnl_jitter_std: float = 0.03,
    skin_erosion_frac: float = 0.03,
    min_size: int = 640,
    max_size: int = 1024,
    force_apply: bool = False,
    view_balance: bool = True,
    seed: Optional[int] = None,
    save_latest: bool = True,
    display_inline: bool = True,
) -> Dict[str, Any]:
    """Prévisualise un lot aléatoire d'images d'entraînement **renouvelé à chaque exécution** (`seed=None`).

    Affiche une grille `4 colonnes × N lignes` pour vérifier visuellement avant l'entraînement :
    1. Cliché original (`ch0 Glob16`) + boîtes GT + contours `d_PNL` + mamelon `★` + masque exclu K/V.
    2. Vue augmentée `DINOv2` (`ch0 Glob16`) + boîtes GT et contours `PNL` synchronisés.
    3. Vue augmentée `SPM v3` (`ch3 CLAHE16`) après jitter photométrique doux.
    4. Différence photométrique `|Aug − Orig|` (vérifie `air == 0.0` et isolation `spm_only`) + jitter `(d_PNL, r_nipple)`.
    """
    from datetime import datetime

    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    from src.data.build_4view_manifest import collect_ipsilateral_pairs
    from src.multiview_4v.train_sym_roi_xattn import (
        _resolve_image_path,
        build_dual_16bit_view_and_anatomy,
    )

    if seed is None:
        seed_used = int.from_bytes(os.urandom(4), "little")
    else:
        seed_used = int(seed)
    rng = np.random.default_rng(seed_used)
    draw_ts = datetime.now().strftime("%H:%M:%S")

    search_dirs_p = [Path(d) for d in image_search_dirs]
    pairs = collect_ipsilateral_pairs(exams_json_path)
    candidates: List[Dict[str, Any]] = []
    for p in pairs:
        for vk in ("view_a", "view_b"):
            vm = p.get(vk)
            if isinstance(vm, dict) and vm.get("supervise", False) and vm.get("gt_boxes"):
                candidates.append(vm)
    if not candidates:
        for p in pairs:
            vm = p.get("view_a")
            if isinstance(vm, dict):
                candidates.append(vm)
    if not candidates:
        raise ValueError(f"Aucune image candidate trouvée dans {exams_json_path}")

    n_req = max(1, int(n_samples))
    chosen: List[Dict[str, Any]] = []
    if view_balance:
        cc_pool = [v for v in candidates if "MLO" not in str(v.get("canonical_view", "")).upper()]
        mlo_pool = [v for v in candidates if "MLO" in str(v.get("canonical_view", "")).upper()]
        rng.shuffle(cc_pool)
        rng.shuffle(mlo_pool)
        n_cc = min(len(cc_pool), n_req // 2 + (n_req % 2))
        n_mlo = min(len(mlo_pool), n_req - n_cc)
        chosen = cc_pool[:n_cc] + mlo_pool[:n_mlo]
        if len(chosen) < n_req:
            seen_ids = {int(v["image_id"]) for v in chosen}
            rest = [v for v in candidates if int(v["image_id"]) not in seen_ids]
            rng.shuffle(rest)
            chosen.extend(rest[: n_req - len(chosen)])
        rng.shuffle(chosen)
    else:
        idxs = rng.choice(len(candidates), size=min(n_req, len(candidates)), replace=False)
        chosen = [candidates[int(i)] for i in idxs]

    def _draw_geo_overlay(ax, img_2d: np.ndarray, anat: Dict[str, Any], boxes: Optional[np.ndarray], cancers: Sequence[bool], orig_hw: Tuple[int, int]):
        nh, nw = img_2d.shape[:2]
        oh, ow = max(int(orig_hw[0]), 1), max(int(orig_hw[1]), 1)
        ax.imshow(np.clip(img_2d / 255.0, 0.0, 1.0), cmap="gray", vmin=0.0, vmax=1.0, origin="upper")
        sh, sw = anat["d_pnl_map"].shape[:2]
        d_res = cv2.resize(anat["d_pnl_map"], (nw, nh), interpolation=cv2.INTER_LINEAR)
        m_res = cv2.resize(anat["parenchyma_mask"], (nw, nh), interpolation=cv2.INTER_NEAREST)
        kv_res = cv2.resize(anat["kv_eroded_mask"], (nw, nh), interpolation=cv2.INTER_NEAREST)
        d_masked = np.where(m_res > 0.5, d_res, np.nan)
        try:
            ax.contour(d_masked, levels=[0.25, 0.50, 0.75], colors=["#00e5ff", "#ffd600", "#ff6d00"], linewidths=0.85, alpha=0.85)
        except Exception:
            pass
        excl = (m_res > 0.5) & (kv_res <= 0.5)
        if np.any(excl):
            ov = np.zeros((nh, nw, 4), dtype=np.float32)
            ov[excl] = [0.0, 0.85, 1.0, 0.22]
            ax.imshow(ov, origin="upper")
        nx, ny = anat.get("nipple_xy", (0.0, 0.0))
        ax.plot(nx * (nw / float(ow)), ny * (nh / float(oh)), marker="*", color="red", markersize=9, markeredgecolor="white", markeredgewidth=0.5)
        if boxes is not None and len(boxes) > 0:
            sx, sy = float(nw) / float(ow), float(nh) / float(oh)
            for bi, bx in enumerate(boxes):
                x1, y1, x2, y2 = [float(v) for v in bx]
                is_c = bool(cancers[bi]) if bi < len(cancers) else False
                ax.add_patch(patches.Rectangle(
                    (x1 * sx, y1 * sy), (x2 - x1) * sx, (y2 - y1) * sy,
                    linewidth=1.5, edgecolor="#ff1744" if is_c else "#00e676", facecolor="none",
                ))
        ax.axis("off")

    records: List[Dict[str, Any]] = []
    fig, axes = plt.subplots(len(chosen), 4, figsize=(15.0, 3.8 * len(chosen)), dpi=120)
    if len(chosen) == 1:
        axes = np.asarray([axes])

    eff_vflip_p = float(vflip_cc_prob) if use_vertical_flip_cc else 0.0
    for r_idx, vm in enumerate(chosen):
        fp = _resolve_image_path(vm["file_name"], search_dirs_p)
        if fp is None:
            for c_idx in range(4):
                axes[r_idx, c_idx].set_title(f"{vm['file_name']} (introuvable)", fontsize=8)
                axes[r_idx, c_idx].axis("off")
            continue
        raw = cv2.imread(str(fp), cv2.IMREAD_UNCHANGED)
        if raw is None:
            continue
        cview = "MLO" if "MLO" in str(vm.get("canonical_view", "CC")).upper() else "CC"
        gt_raw = np.asarray(vm.get("gt_boxes", []), dtype=np.float32).reshape(-1, 4)
        cancers = list(vm.get("gt_cancers", []))

        do_flip = bool(rng.random() < (1.0 if force_apply else float(flip_prob)))
        do_vflip = bool(cview == "CC" and use_vertical_flip_cc and (force_apply or float(rng.random()) < eff_vflip_p))
        if float(max_rotate_deg) > 0.0 and (force_apply or float(rng.random()) < float(rotate_prob)):
            rot_deg = float(rng.uniform(-float(max_rotate_deg), float(max_rotate_deg)))
            if force_apply and abs(rot_deg) < 2.0:
                rot_deg = 2.0 if rot_deg >= 0 else -2.0
        else:
            rot_deg = 0.0
        eff_photo_p = 1.0 if (force_apply and float(photometric_prob) > 0.0) else float(photometric_prob)

        # Référence originale (même encodage 16-bit sans augmentation)
        ten_orig, anat_orig, ohw, _ = build_dual_16bit_view_and_anatomy(
            raw_img=raw, canonical_view=cview, min_size=min_size, max_size=max_size,
            do_flip=False, do_vflip=False, rotate_deg=0.0, photometric_prob=0.0,
            skin_erosion_frac=skin_erosion_frac, gt_boxes_xyxy=gt_raw,
        )
        # Même géométrie SANS photométrie (pour isoler exactement |Δ photométrique|)
        ten_geo, anat_aug, _, _, meta_geo = build_dual_16bit_view_and_anatomy(
            raw_img=raw, canonical_view=cview, min_size=min_size, max_size=max_size,
            do_flip=do_flip, do_vflip=do_vflip, rotate_deg=rot_deg, photometric_prob=0.0,
            skin_erosion_frac=skin_erosion_frac, gt_boxes_xyxy=gt_raw, return_aug_meta=True,
        )
        # Avec photométrie appliquée
        ten_aug, _, _, _, meta_aug = build_dual_16bit_view_and_anatomy(
            raw_img=raw, canonical_view=cview, min_size=min_size, max_size=max_size,
            do_flip=do_flip, do_vflip=do_vflip, rotate_deg=rot_deg,
            photometric_prob=eff_photo_p, photometric_target=photometric_target,
            rng=rng, skin_erosion_frac=skin_erosion_frac, gt_boxes_xyxy=gt_raw, return_aug_meta=True,
        )

        # Échantillonnage (d_PNL, r_nipple) sur le centre de la 1re boîte GT + aperçu du jitter d'entraînement
        pnl_txt = "PNL: n/a"
        if len(gt_raw) > 0 and meta_aug["gt_boxes_orig_aug"] is not None and len(meta_aug["gt_boxes_orig_aug"]) > 0:
            sh, sw = anat_aug["d_pnl_map"].shape[:2]
            bx = meta_aug["gt_boxes_orig_aug"][0]
            ix = int(np.clip(round(0.5 * (bx[0] + bx[2]) * sw / max(ohw[1], 1)), 0, sw - 1))
            iy = int(np.clip(round(0.5 * (bx[1] + bx[3]) * sh / max(ohw[0], 1)), 0, sh - 1))
            d0 = float(anat_aug["d_pnl_map"][iy, ix])
            r0 = float(anat_aug["r_nipple_map"][iy, ix])
            if float(pnl_jitter_std) > 0.0:
                dd = float(rng.normal(0.0, float(pnl_jitter_std)))
                dr = float(rng.normal(0.0, float(pnl_jitter_std)))
                d1 = float(np.clip(d0 + dd, 0.0, 1.3))
                r1 = float(np.clip(r0 + dr, 0.0, 1.6))
                pnl_txt = f"d={d0:.2f}→{d1:.2f} ({dd:+.2f}) | r={r0:.2f}→{r1:.2f} ({dr:+.2f})"
            else:
                pnl_txt = f"d={d0:.2f} | r={r0:.2f} (jitter OFF)"

        ph = meta_aug["photometric"]
        ph_ch = 3 if str(photometric_target).lower() == "spm_only" else 0
        diff_map = np.abs(ten_aug[ph_ch].numpy() - ten_geo[ph_ch].numpy())
        air_mask = ten_geo[0].numpy() <= 6.375
        if ph.get("applied"):
            air_leak = float(np.abs(ten_aug[ph_ch].numpy())[air_mask].max()) if np.any(air_mask) else 0.0
        else:
            air_leak = float(diff_map[air_mask].max()) if np.any(air_mask) else 0.0
        ph_tag = (
            f"Photo({ph['target']}): g={ph['gain']:.2f} b={ph['bias']:+.1f} γ={ph['gamma']:.2f} σ={ph['noise_sigma']:.1f}"
            if ph.get("applied") else "Photo: non"
        )
        geo_tag = f"H={'✓' if do_flip else '✗'} V={'✓' if do_vflip else '✗'} rot={rot_deg:+.1f}°"
        row_hdr = f"{vm.get('side', '?')}_{cview} (den={vm.get('tissueden', '?')}) | {geo_tag}"

        _draw_geo_overlay(axes[r_idx, 0], ten_orig[0].numpy(), anat_orig, gt_raw, cancers, ohw)
        axes[r_idx, 0].set_title(f"Orig ch0 (uint16→f32)\n{vm.get('side', '?')}_{cview} | {Path(vm['file_name']).name[:22]}", fontsize=8)

        _draw_geo_overlay(axes[r_idx, 1], ten_aug[0].numpy(), anat_aug, meta_aug["gt_boxes_orig_aug"], cancers, ohw)
        axes[r_idx, 1].set_title(f"Aug ch0 (DINOv2)\n{geo_tag}", fontsize=8)

        axes[r_idx, 2].imshow(np.clip(ten_aug[3].numpy() / 255.0, 0.0, 1.0), cmap="gray", vmin=0.0, vmax=1.0, origin="upper")
        axes[r_idx, 2].set_title(f"Aug ch3 (CLAHE16 SPM)\n{ph_tag}", fontsize=7.6)
        axes[r_idx, 2].axis("off")

        im = axes[r_idx, 3].imshow(diff_map, cmap="inferno", vmin=0.0, vmax=max(20.0, float(diff_map.max()) + 1e-3), origin="upper")
        axes[r_idx, 3].set_title(f"|Δ ch{ph_ch}| max={diff_map.max():.1f} (air={air_leak:.2f})\n{pnl_txt}", fontsize=7.6)
        axes[r_idx, 3].axis("off")
        plt.colorbar(im, ax=axes[r_idx, 3], fraction=0.042, pad=0.02)

        records.append({
            "file_name": str(vm["file_name"]),
            "canonical_view": cview,
            "do_flip": do_flip,
            "do_vflip": do_vflip,
            "rotate_deg": round(rot_deg, 3),
            "photometric": ph,
            "air_leak_max": round(air_leak, 5),
            "hdr": row_hdr,
        })

    plt.suptitle(
        f"Aperçu aléatoire des augmentations 16-bit (tirage {draw_ts} | seed={seed_used} | force={force_apply}) — Relancez la cellule pour de nouvelles images",
        fontsize=10.5, y=1.005,
    )
    plt.tight_layout()
    saved_path = ""
    if save_latest and out_dir is not None:
        pf_dir = Path(out_dir) / "preflight_check"
        pf_dir.mkdir(parents=True, exist_ok=True)
        out_png = pf_dir / "augmentation_preview_latest.png"
        fig.savefig(out_png, dpi=150, bbox_inches="tight")
        saved_path = str(out_png)
    if display_inline:
        plt.show()
    plt.close(fig)

    print(f"🎲 Tirage aléatoire {draw_ts} (seed={seed_used}) : {len(records)} images affichées ({' | '.join(r['canonical_view'] for r in records)})")
    return {"seed_used": seed_used, "n_shown": len(records), "saved_path": saved_path, "records": records}
