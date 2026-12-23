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
) -> Dict[str, Any]:
    """Audit géométrique + planches visuelles `PNL` / bande épipolaire / `FlipH` avant entraînement."""
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    from src.data.build_4view_manifest import collect_ipsilateral_pairs
    from src.multiview_4v.anatomy_pnl import compute_anatomical_pnl_maps
    from src.multiview_4v.train_sym_roi_xattn import (
        _compute_resize_hw,
        _resolve_image_path,
        build_dual_16bit_view_and_anatomy,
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
                anat = compute_anatomical_pnl_maps(raw, canonical_view=vm.get("canonical_view", "CC"), skin_erosion_frac=skin_erosion_frac)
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
            an_a = compute_anatomical_pnl_maps(raw_a, canonical_view=va.get("canonical_view", "CC"), skin_erosion_frac=skin_erosion_frac)
            an_b = compute_anatomical_pnl_maps(raw_b, canonical_view=vb.get("canonical_view", "MLO"), skin_erosion_frac=skin_erosion_frac)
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

    # Planche 3 : Mini-audit quantitatif sur Val
    n_audit = min(int(audit_n_val), len(val_pairs_pf))
    pect_flags, pect_fracs, dd_list, dr_list = [], [], [], []
    for pair in val_pairs_pf[:n_audit]:
        va, vb = pair["view_a"], pair["view_b"]
        raw_a = _load_raw16(va)
        if raw_a is None:
            continue
        an_a = compute_anatomical_pnl_maps(raw_a, canonical_view=va.get("canonical_view", "CC"), skin_erosion_frac=skin_erosion_frac)
        if va.get("canonical_view") == "MLO":
            pect_flags.append(bool(an_a["pectoral_detected"]))
            if an_a["pectoral_detected"]:
                pect_fracs.append(float(an_a["pectoral_area_frac"]))
        if vb is not None:
            raw_b = _load_raw16(vb)
            if raw_b is not None:
                an_b = compute_anatomical_pnl_maps(raw_b, canonical_view=vb.get("canonical_view", "MLO"), skin_erosion_frac=skin_erosion_frac)
                if vb.get("canonical_view") == "MLO":
                    pect_flags.append(bool(an_b["pectoral_detected"]))
                    if an_b["pectoral_detected"]:
                        pect_fracs.append(float(an_b["pectoral_area_frac"]))
                if va.get("gt_boxes") and vb.get("gt_boxes"):
                    oha, owa = raw_a.shape[:2]
                    sha, swa = an_a["d_pnl_map"].shape[:2]
                    ohb, owb = raw_b.shape[:2]
                    shb, swb = an_b["d_pnl_map"].shape[:2]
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

    stats = {
        "n_audit": n_audit,
        "pectoral_rate": (sum(pect_flags) / len(pect_flags)) if pect_flags else 0.0,
        "pectoral_mean_frac": float(np.mean(pect_fracs)) if pect_fracs else 0.0,
        "median_abs_dd": float(np.median(dd_list)) if dd_list else None,
        "p75_abs_dd": float(np.percentile(dd_list, 75)) if dd_list else None,
    }
    print(f"\n🔎 [Pré-vol 3/3] Audit géométrique ({n_audit} paires Val) : pectoral={100 * stats['pectoral_rate']:.1f}% (aire moy={100 * stats['pectoral_mean_frac']:.1f}%) | |Δd_PNL| méd={stats['median_abs_dd']:.3f}, p75={stats['p75_abs_dd']:.3f}" if dd_list else f"\n🔎 [Pré-vol 3/3] Audit géométrique ({n_audit} paires Val) : pectoral={100 * stats['pectoral_rate']:.1f}%")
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
            ax1_r.plot(eps, [r["gates"].get("lambda_r_s3", 3.0) for r in hist], (0, (3, 1, 1, 1)), color="#5e35b1", label="λr_s3")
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
        axes[2].set_title("Sensibilité Cancer & Localisation AP25")
        axes[2].set_xlabel("Époque")
        axes[2].set_ylabel("%")
        axes[2].grid(alpha=0.3)
        axes[2].legend(fontsize=8)

        plt.tight_layout()
        plt.savefig(saved_fig, dpi=300)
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
    return {"saved_fig": str(saved_fig) if hist else "", "n_evals": len(hist), "comparison_rows": rows}
