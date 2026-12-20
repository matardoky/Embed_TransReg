# Embed_TransReg — Architecture Multi-Vues 4-Vues (`L_CC`, `R_CC`, `L_MLO`, `R_MLO`)

Dépôt dédié à l'extension **4-vues 16-bit** du détecteur mammographique `08f` (**DINOv2 ViT-L/14 + LoRA + SPM + Cascade R-CNN**). L'ancienne architecture bi-vue Faster R-CNN TransReg (`NB 01–03`, `src/modeling`, `src/engine`, `configs/`) a été retirée afin de repartir d'une base propre.

## Architecture Actuelle (`multiview_4v`)

1. **Manifeste 4-vues 16-bit** ([04_build_4view_manifest_16bit.ipynb](notebooks/04_build_4view_manifest_16bit.ipynb)) :
   - Regroupe les splits COCO par examen `(empi_anon, acc_anon)` sur les 4 slots **`(L_CC, R_CC, L_MLO, R_MLO)`**.
   - Récupère et décode en PNG 16-bit les vues compagnes manquantes en respectant strictement la séparation `Val/Test` screening (`supervise=False` : contexte visuel uniquement, zéro fuite dans le dénominateur FROC/AP).

2. **Brique 4A — Re-scoreur Anatomique `4-vues`** ([05_extract_and_train_4a.ipynb](notebooks/05_extract_and_train_4a.ipynb)) :
   - Extrait en une passe (`bf16`) les détections top-K, logits Cascade, embeddings RoI et grilles contralatérales `3×3` (`L ↔ R`) depuis un détecteur `08f` gelé.
   - Entraîne `AnatomicalMultiViewRescorer` (résiduel sur `logit_mono`) combinant géométrie mammaire normalisée (`8-d`), contraste bilatéral `L ↔ R` (`6-d`) et appariement par bande radiale ipsilatérale `CC ↔ MLO` (`8-d`).

3. **Brique 4B — Adaptateur Bilatéral Pré-RPN** ([06_train_eval_bilateral_4b.ipynb](notebooks/06_train_eval_bilateral_4b.ipynb)) :
   - Backbone `08f` strictement gelé (`torch.no_grad()`).
   - Aligne les cartes FPN contralatérales (`p3, p4, p5`) via `grid_sample` affine et injecte un contraste local `3×3` dilaté (`LocalToleranceBilateralDiff`, `ZeroConv` + gate active `alpha_init=0.15`) avant le RPN et `CascadeROIHeads`, avec reprise crash-safe complète.

## Structure du Projet

```text
Embed_TransReg/
├── src/
│   ├── data/          # companion_index.py, decode_missing_companions.py, build_4view_manifest.py
│   ├── evaluation/    # clinical_froc.py (parité stricte 08d/08f)
│   └── multiview_4v/  # extract_4view_features.py, train_rescorer_4a.py,
│                      # bilateral_fpn_adapter.py, train_bilateral_4b.py
├── notebooks/
│   ├── 04_build_4view_manifest_16bit.ipynb
│   ├── 05_extract_and_train_4a.ipynb
│   └── 06_train_eval_bilateral_4b.ipynb
└── tests/             # Suite pytest (CPU)
```

## Exécution des Tests Unitaires

```bash
pytest -v
```
