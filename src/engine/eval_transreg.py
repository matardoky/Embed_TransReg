"""Blind Test Vierge evaluation, paper leaderboard comparison, and attention extraction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from src.engine.train_transreg import predict_pairs
from src.evaluation.clinical_froc import evaluate_multiview_predictions


def evaluate_split(
    model: torch.nn.Module,
    dataloader: Any,
    pairs_list: List[Dict[str, Any]],
    output_dir: str | Path,
    split_tag: str = "test",
    locked_thresholds_json: Optional[str | Path] = None,
    iou_froc: float = 0.20,
    iou_ap50: float = 0.50,
    iou_ap25: float = 0.25,
) -> Dict[str, Any]:
    """Run full clinical FROC + stratified audits on Val or blind Test Vierge."""
    out_path = Path(output_dir)
    rep_dir = out_path / "rapports"
    rep_dir.mkdir(parents=True, exist_ok=True)

    preds_by_id = predict_pairs(model, dataloader, compute_attn=False)
    res = evaluate_multiview_predictions(
        pairs_gt=pairs_list,
        preds_by_image_id=preds_by_id,
        iou_froc=iou_froc,
        iou_ap50=iou_ap50,
        iou_ap25=iou_ap25,
        locked_thresholds_json=locked_thresholds_json,
    )

    summary_payload = {
        "split": split_tag,
        "n_supervised_images": res["n_supervised_images"],
        "n_gt_lesions": res["n_gt_lesions"],
        "n_gt_cancers": res["n_gt_cancers"],
        "clinical": res["clinical"],
        "locked_test_eval": res["locked_test_eval"],
    }
    (rep_dir / f"transreg_{split_tag}_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    (rep_dir / f"transreg_{split_tag}_froc.json").write_text(
        json.dumps(
            {
                "metrics": res["clinical"],
                "froc_all_curve": res["froc_all_curve"],
                "froc_can_curve": res["froc_can_curve"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (rep_dir / f"transreg_{split_tag}_operating_thresholds.json").write_text(
        json.dumps(res["operating_thresholds"], indent=2), encoding="utf-8"
    )

    # Stratified CSV exports
    for audit_name, rows in res["audits"].items():
        if rows:
            pd.DataFrame(rows).to_csv(rep_dir / f"transreg_{split_tag}_{audit_name}_audit.csv", index=False)

    if res["locked_test_eval"]:
        pd.DataFrame(res["locked_test_eval"]).to_csv(rep_dir / f"transreg_{split_tag}_locked_eval.csv", index=False)

    serializable_preds = {
        str(k): {
            "boxes": np.asarray(v["boxes"]).tolist(),
            "scores": np.asarray(v["scores"]).tolist(),
            "classes": np.asarray(v["classes"]).tolist(),
        }
        for k, v in preds_by_id.items()
    }
    (rep_dir / f"transreg_{split_tag}_predictions.json").write_text(
        json.dumps(serializable_preds), encoding="utf-8"
    )
    return summary_payload


def build_paper_comparison_table(
    transreg_test_summary: Dict[str, Any],
    out_csv_path: str | Path,
    drive_base_dir: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Build unified paper comparison table (08d Mono vs 08e TTA+WBF vs 08c Detrex vs TransReg 16-bit)."""
    rows: List[Dict[str, Any]] = [
        {
            "Modele": "08d Faster R-CNN R101-FPN (Mono-Vue 16-bit)",
            "Vues": "Mono (CC / MLO)",
            "FROC_Mean": 0.5869,
            "Sens_0.5FP": 0.4730,
            "Sens_1.0FP": 0.5877,
            "Sens_2.0FP": 0.7001,
            "AP50": 0.2888,
            "AP25": 0.4405,
            "Cancer_FROC": 0.4551,
            "Composite": 0.4379,
        },
        {
            "Modele": "08e Faster R-CNN R101-FPN + TTA+WBF (Mono-Vue 16-bit)",
            "Vues": "Mono (CC / MLO, 6x TTA)",
            "FROC_Mean": 0.5998,
            "Sens_0.5FP": None,
            "Sens_1.0FP": 0.6064,
            "Sens_2.0FP": None,
            "AP50": 0.2825,
            "AP25": None,
            "Cancer_FROC": None,
            "Composite": None,
        },
    ]

    if drive_base_dir:
        base = Path(drive_base_dir)
        # Try loading live 08c summary if finished on Drive
        cand_08c = list(base.glob("outputs/08c_detection_detrex_16bit/**/nb08c_test_summary.json"))
        if cand_08c:
            try:
                s08c = json.loads(sorted(cand_08c)[-1].read_text(encoding="utf-8")).get("clinical", {})
                rows.append(
                    {
                        "Modele": "08c Detrex DETR-R101 (Mono-Vue 16-bit)",
                        "Vues": "Mono (CC / MLO)",
                        "FROC_Mean": s08c.get("froc_mean"),
                        "Sens_0.5FP": s08c.get("sens_0.5fp"),
                        "Sens_1.0FP": s08c.get("sens_1.0fp"),
                        "Sens_2.0FP": s08c.get("sens_2.0fp"),
                        "AP50": s08c.get("ap50"),
                        "AP25": s08c.get("ap25"),
                        "Cancer_FROC": s08c.get("cancer_froc_mean"),
                        "Composite": s08c.get("composite"),
                    }
                )
            except Exception:
                pass

    tc = transreg_test_summary.get("clinical", {})
    rows.append(
        {
            "Modele": "TransReg 16-bit R101-FPN (Warm-Start 08d)",
            "Vues": "Multi-Vues (CC <-> MLO)",
            "FROC_Mean": tc.get("froc_mean"),
            "Sens_0.5FP": tc.get("sens_0.5fp"),
            "Sens_1.0FP": tc.get("sens_1.0fp"),
            "Sens_2.0FP": tc.get("sens_2.0fp"),
            "AP50": tc.get("ap50"),
            "AP25": tc.get("ap25"),
            "Cancer_FROC": tc.get("cancer_froc_mean"),
            "Composite": tc.get("composite"),
        }
    )

    df = pd.DataFrame(rows)
    out_p = Path(out_csv_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_p, index=False)
    return df


@torch.no_grad()
def extract_crossview_attention_samples(
    model: torch.nn.Module,
    dataloader: Any,
    max_samples: int = 24,
    score_thresh: float = 0.25,
) -> List[Dict[str, Any]]:
    """Extract paired predictions + cross-attention weights for auto-registration visualization."""
    model.eval()
    samples: List[Dict[str, Any]] = []
    for pair_batch in dataloader:
        outs = model.forward_pair(pair_batch, compute_attn=True)
        for pair_in, out in zip(pair_batch, outs):
            if not out.get("has_both_views"):
                continue
            cc_v = out.get("cc")
            mlo_v = out.get("mlo")
            if cc_v is None or mlo_v is None:
                continue
            sc_cc = cc_v["instances"].scores.detach().cpu().numpy() if len(cc_v["instances"]) > 0 else np.zeros((0,))
            sc_mlo = mlo_v["instances"].scores.detach().cpu().numpy() if len(mlo_v["instances"]) > 0 else np.zeros((0,))
            if (len(sc_cc) == 0 or sc_cc.max() < score_thresh) and (len(sc_mlo) == 0 or sc_mlo.max() < score_thresh):
                continue

            attn = out.get("attn", {})
            samples.append(
                {
                    "pair_id": out.get("pair_id"),
                    "cc_file": pair_in["cc"]["file_name"],
                    "mlo_file": pair_in["mlo"]["file_name"],
                    "cc_supervise": bool(pair_in["cc"].get("supervise", True)),
                    "mlo_supervise": bool(pair_in["mlo"].get("supervise", True)),
                    "cc_pred_boxes": cc_v["instances"].pred_boxes.tensor.detach().cpu().numpy(),
                    "cc_pred_scores": sc_cc,
                    "mlo_pred_boxes": mlo_v["instances"].pred_boxes.tensor.detach().cpu().numpy(),
                    "mlo_pred_scores": sc_mlo,
                    "attn_cc_to_mlo": attn["attn_cc_to_mlo"].squeeze(0).detach().cpu().numpy()
                    if attn.get("attn_cc_to_mlo") is not None
                    else None,
                    "attn_mlo_to_cc": attn["attn_mlo_to_cc"].squeeze(0).detach().cpu().numpy()
                    if attn.get("attn_mlo_to_cc") is not None
                    else None,
                    "prop_boxes_cc": attn.get("proposal_boxes_cc").numpy() if attn.get("proposal_boxes_cc") is not None else None,
                    "prop_boxes_mlo": attn.get("proposal_boxes_mlo").numpy() if attn.get("proposal_boxes_mlo") is not None else None,
                    "size_cc": out.get("size_cc"),
                    "size_mlo": out.get("size_mlo"),
                    "orig_cc": out.get("orig_cc"),
                    "orig_mlo": out.get("orig_mlo"),
                }
            )
            if len(samples) >= max_samples:
                return samples
    return samples
