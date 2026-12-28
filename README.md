# Embed_TransReg — Détection Bi-Vue Ipsilatérale `SymRoI-XAttn` (`CC ↔ MLO`)

[![Tests CPU](https://github.com/matardoky/Embed_TransReg/actions/workflows/tests.yml/badge.svg)](https://github.com/matardoky/Embed_TransReg/actions/workflows/tests.yml)

Dépôt de détection mammographique **100 % bi-vue ipsilatérale (`CC ↔ MLO`)** sur **EMBED `1class_focal` (`NB 08b`)**, bâti sur **Detectron2 natif** (`DINOv2 ViT-L/14 + LoRA + SPM v3 + FPN p2..p6 + Cascade R-CNN ×3`) sans `LesionCrop`, sans altération radiométrique 16-bit et sans contraste bilatéral `L ↔ R`.

---

## Architecture Canonique : `SymRoI-XAttn`

```text
Image CC  (16-bit 6ch) ──┐                                              ┌──► RPN ──► Cascade s1 ──► s2 (+SymRoI-XAttn) ──► s3 (+SymRoI-XAttn) ──► Détections CC
                         ├──► [ Backbone partagé : DINOv2 + LoRA ] ─────┤                             ▲                    ▲
                         │      + SPM v3 + FPN (p2..p6, batch B=2)      │                     [ SymRoI-XAttn (~134k params) ]
Image MLO (16-bit 6ch) ──┘                                              └──► RPN ──► Cascade s1 ──► s2 (+SymRoI-XAttn) ──► s3 (+SymRoI-XAttn) ──► Détections MLO
```

* **Backbone & FPN partagés** ([vitdet_v3_backbone.py](src/multiview_4v/vitdet_v3_backbone.py)) : `DINOv2 ViT-L/14 (NB 04)` + LoRA hybride (`attn 5..23` + `MLP 16..23`) + `SPM v3` (canaux `CLAHE16 / Dense16 / Glob16`) + `MultiScaleFPN (p2..p6)`, évalué en batch `B=2` (entraînement & inférence).
* **Tête Detectron2 `vitdet_4conv_fc512`** *(défaut recommandé)* : `FastRCNNConvFCHead` canonique ViTDet (`4 conv 3×3 + 1 FC 512 + LN`, `26,4M` params, champ réceptif complet sur le RoI `7×7`) avec ancres mammographiques `[[24,32], [48,64], [96,128], [192,256], [384,512]]` et résolution `800×1333` (`[704, 800, 896]` en `6× TTA-WBF` ; options d'ablation `vitdet_4conv_fc256` `16,7M` et `mamm_cascade` `13,2M` via `DETECTOR_PRESET`).
* **Module `SymRoI-XAttn` (~264k params pour `FC=512`, ~134k pour `FC=256`)** ([roi_xattn.py](src/multiview_4v/roi_xattn.py)) :
  * Injecté uniquement dans les étages **`s2` et `s3`** du `CascadeROIHeads` natif (correction résiduelle `Δlogit` sur le score foreground ; boîtes 100 % natives `smooth_l1`).
  * **Pool compagnon `top-64` raffiné par `s1`** : propositions RPN (`≤ 1000`) régressées et scorées par l'étage `s1` (`z_fg − z_bg`), filtrées par `kv_eroded_mask` aux centres `s1` et dédupliquées par NMS (`0.55`) avant troncature `top-64` (alignement exact des distributions spatiales dans `qk_proj`).
  * **Projection `qk_proj` symétrique partagée** (`CC ↔ MLO`) + **a priori géométrique multi-échelles par tête** `−λ_{d,h}·|Δd_PNL| − λ_{r,h}·φ_β(|Δr_nipple|)` (`λ_d = [8.0, 5.0, 3.5, 2.0]`, `λ_r = [4.5, 3.0, 1.5, 0.5]`, Smooth-$L_1$ `β = 0.15` absorbant la parallaxe périphérique de `r_nipple`, hors *weight decay*).
  * **Jeton `null` calibré** (`null_key + null_bias = log(8)`) et **zéro fuite mono-vue** (`zero_cls([ctx, q ⊙ ctx, p_match, E[|Δd|], E[|Δr|]])` initialisé à zéro).
  * Calcul forcé en **`fp32`** sous AMP (`bf16` sur L4 / `fp16` sur T4).
* **Géométrie `PNL` à la volée** ([anatomy_pnl.py](src/multiview_4v/anatomy_pnl.py)) : calcul CPU `< 3 ms` de `d_PNL` (distance orthogonale au mamelon normalisée par $L_{\text{PNL}}$) et `r_nipple`, exclusion sécurisée du pectoral `MLO` (`[12°, 55°]`, `≤ 18 %`) + érosion cutanée `3 %` uniquement sur les clés/valeurs compagnes (`kv_eroded_mask`).
* **Entraînement crash-safe & protocole CLAIM** ([train_sym_roi_xattn.py](src/multiview_4v/train_sym_roi_xattn.py), [val_diagnostics.py](src/multiview_4v/val_diagnostics.py)) :
  * Protocole **LP-FT 2 phases** (`3` ép. `LP` DINOv2 gelé en `.eval()` sans `DropPath` → `12` ép. `FT` LoRA 5..23 + MLP 16..23 + `Drop-View 5 %`), accumulation exacte à `16` vues supervisées/step, `EMA 0.995` à rampe par paramètre actif, rotation GT par ellipse inscrite (`0 %` d'inflation d'aire), reprise intra-époque atomique + `SIGTERM`.
  * **Pare-feu Test Vierge strict** : `train_only` → `val_calibrate` (test causal `ON / OFF / Shuffled` à latéralité appariée, taux d'appariement `CC ↔ MLO`, `AUROC(Δlogit)`, sweeps `alpha_scale` & `NMS`, calibration densité `A/B vs C/D`, Platt, `FROC Mean @ {0.5, 1.0, 2.0}` FPPI) → `eval_test_locked` / `eval_tta_test`.

---

## Démarrage Rapide

```bash
# 1. Exécuter la suite de tests unitaires CPU (sans GPU ni Detectron2 requis)
pytest -v

# 2. Entraînement / Calibration / Test via CLI
python -m src.multiview_4v.train_sym_roi_xattn path/to/sym_roi_xattn_params.json --mode train_only
python -m src.multiview_4v.train_sym_roi_xattn path/to/sym_roi_xattn_params.json --mode val_calibrate
python -m src.multiview_4v.train_sym_roi_xattn path/to/sym_roi_xattn_params.json --mode eval_test_locked
python -m src.multiview_4v.train_sym_roi_xattn path/to/sym_roi_xattn_params.json --mode eval_tta_val
python -m src.multiview_4v.train_sym_roi_xattn path/to/sym_roi_xattn_params.json --mode eval_tta_test
```

---

## Documentation

* **[Guide Technique de Lancement des Notebooks](docs/GUIDE_LANCEMENT_NOTEBOOKS.md)** : procédures Colab (`NB 04`, `NB 05`), scénarios (`smoke-test`, `LP-FT 3+12`, reprise crash-safe, `eval_only`, `Test Vierge` + `6× TTA-WBF`), options CLI et dépannage.
* **[Archive — Rapport technique `EC-CrossSE` v2](docs/article_architecture_ec_cross_se.md)** : documentation et résultats complets de la baseline précédente au niveau FPN (`EC-CrossSE` v2, conservée comme référence comparative).

---

## Structure du Dépôt

```text
Embed_TransReg/
├── .github/workflows/
│   └── tests.yml                                # CI GitHub Actions (pytest sur push/PR)
├── docs/
│   ├── GUIDE_LANCEMENT_NOTEBOOKS.md             # Guide technique complet des notebooks & CLI
│   ├── article_architecture_ec_cross_se.md      # Archive baseline EC-CrossSE v2
│   └── figures/ec_cross_se_architecture.jpg
├── notebooks/
│   ├── 04_build_4view_manifest_16bit.ipynb      # Manifeste 1class_focal CC <-> MLO (< 10 s CPU)
│   └── 05_train_eval_sym_roi_xattn.ipynb        # Pré-vol / Train / Courbes / Val Causal / Test / TTA / Galerie
├── src/
│   ├── data/
│   │   ├── build_4view_manifest.py              # Construction manifeste 0 fuite patiente + invariant 1:1
│   │   ├── companion_index.py                   # Indexation des vues compagnes ipsilatérales
│   │   └── decode_missing_companions.py         # Décodage incrémental DICOM 16-bit
│   ├── evaluation/
│   │   ├── clinical_froc.py                     # FROC / AP50 / AP25 / seuils verrouillés CLAIM
│   │   ├── preflight_visual.py                  # Audit pré-vol PNL + courbes 300 DPI
│   │   └── gallery_viewer.py                    # Galerie continue 08h-style (6 images/bloc, RAM O(1))
│   └── multiview_4v/
│       ├── anatomy_pnl.py                       # Cartes d_PNL, r_nipple, pectoral MLO & érosion cutanée
│       ├── roi_xattn.py                         # SymRoI-XAttn + RoIXAttnCascadeROIHeads + appariement Val
│       ├── vitdet_v3_backbone.py                # DINOv2 ViT-L/14 + LoRA + SPM v3 + FPN + presets Detectron2
│       ├── train_sym_roi_xattn.py               # Boucle LP-FT crash-safe, EMA, LLRD & CLI
│       └── val_diagnostics.py                   # Diagnostic causal Val, verrous CLAIM & 6× TTA-WBF
└── tests/
    ├── test_sym_roi_xattn.py                    # Tests unitaires architecture, géométrie, reprise, TTA, galerie
    ├── test_clinical_froc.py                    # Parité métriques FROC / AP
    ├── test_decode_companions.py                # Décodage compagnons 16-bit
    └── test_notebooks_valid.py                  # Validation nbformat v4, sorties vides & AST des notebooks
```
