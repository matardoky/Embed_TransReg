# Embed_TransReg — Détection Multi-Vues 16-bit (`CC ↔ MLO`) par Cross-Attention

Dépôt autonome implémentant l'architecture **TransReg Multi-View** (inspirée de *Nguyen et al., arXiv:2311.05192*, [`levi3001/multiview-mamo`](https://github.com/levi3001/multiview-mamo)) adaptée nativement à notre pipeline **EMBED 16-bit Multi-Fenêtrage (`float32` BGR `[0, 255]`)** sur **Detectron2 Faster R-CNN `ResNet-101-FPN`**.

## Principes Clés & Différences vs `08d` (Mono-Vue)

1. **Backbone Siamois 100 % Warm-Start depuis le Champion `08d`** (`model_best.pth`, **Test FROC `58.69 %`**, **AP@50 `28.88 %`**) :
   - Les branches CC et MLO partagent strictement les mêmes poids (`backbone`, `proposal_generator`, `box_pooler`, `box_head`, `box_predictor`).
   - Encodage positionnel sinusoïdal `PositionEmbeddingSine(512)` (`1024-d`) sur le centre normalisé `(cx/W, cy/H)` des propositions RPN.
   - `CrossviewTransformer` bidirectionnel (`d_model=1024, nhead=8, num_layers=2, dim_feedforward=2048`) : `CC ← MLO` et `MLO ← CC`.
   - **Porte résiduelle LayerScale `γ`** (initialisée à `1e-3`) garantissant qu'à l'initialisation (`γ → 0`), le détecteur reproduit exactement le score baseline `08d` avant d'apprendre la corrélation inter-vues (`Phase 1` gelé puis `Phase 2` end-to-end différentiel).

2. **Appariement Ipsilatéral `(acc_anon, side)` & Récupération des Compagnons (Option 1)** :
   - À partir des splits stricts du notebook `08a` (`instances_detection_1class_{train,val,test}.json`), les paires `(CC, MLO)` ipsilatérales déjà présentes (~75 % en Train) sont assemblées directement.
   - Lorsqu'une vue compagne manque dans le JSON `08a` (e.g. cliché sain controlatéral/ipsilatéral présent dans l'export 16-bit `NB 03`), elle est rattachée comme **contexte visuel uniquement (`supervise=False`)** : aucune perte RPN/ROI ni faux négatif n'est injecté, et elle est **strictement exclue** du dénominateur FROC/AP lors de l'évaluation.
   - Les examens véritablement mono-vue (~2–5 %) basculent proprement via `has_both_views=False` (zéro NaN, zéro suppression d'image en `Val`/`Test` : comparaison `1:1` exacte avec `08d`/`08c`/`08e`).

3. **Augmentations & Protocole d'Évaluation Strict** :
   - Préservation totale des choix `08a`/`08d` : entrée 16-bit continue `[CLAHE16, Dense-FG, Global]`, augmentation photométrique post-resize `float32`, `Lesion-Aware Random Crop` (`supervise=True` uniquement), **jamais de flip vertical**, aucune fuite patiente `Train / Val / Test`.
   - Évaluation clinique identique à `08d` (`compute_ap_and_froc`, `Test @ τ_Val`, audits stratifiés Densité `A/B vs C/D` et `C` isolé, `CC vs MLO`, Sous-types, Constructeur).

## Structure du Projet

```text
Embed_TransReg/
├── configs/transreg_r101_16bit.yaml
├── src/
│   ├── data/        # Appariement JSON, mapper 16-bit paire, DataLoader
│   ├── modeling/    # PositionEmbeddingSine, CrossviewTransformer, TransRegROIHeads, RCNN Siamois
│   ├── evaluation/  # Évaluateur clinique FROC & audits stratifiés (parité 08d)
│   └── engine/      # Entraînement 2 phases crash-safe & évaluation + export article
├── notebooks/       # 3 notebooks Colab (01 appariement, 02 train/eval, 03 attention CC<->MLO)
└── tests/           # Suite de tests unitaires pytest (CPU)
```

## Exécution des Tests Unitaires

```bash
pytest -v
```
