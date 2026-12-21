# Embed_TransReg — Architecture Ipsilatérale `EC-CrossSE` (`CC ↔ MLO`)

Dépôt dédié à l'architecture multi-vues ipsilatérale **`EC-CrossSE`** (*Epipolar Contrastive Cross-SE*) sur **`1class_focal` (`NB 08b`)**, sans altération d'image, sans contraste bilatéral `L ↔ R`, et sans `LesionCrop`.

## Architecture Canonique

```text
Image CC  (800×1333, intacte) ──┐                                              ┌──► [ Détecteur partagé : RPN + Cascade ] ──► Détections CC
                                ├──► [ Encodeur/FPN partagé : 08f v3 ] ────────┤      (poids partagés 08f v3)
                                │              p2..p6 (CC & MLO)               │    [ Pont EC-CrossSE (CC ↔ MLO) ]
Image MLO (800×1333, intacte) ──┘                                              └──► [ Détecteur partagé : RPN + Cascade ] ──► Détections MLO
```

* **Encodeur/FPN partagé** ([vitdet_v3_backbone.py](src/multiview_4v/vitdet_v3_backbone.py)) : `DINOv2 ViT-L/14 (NB 04) + LoRA hybride + SPM v3 + Unpack-then-Align MultiScaleFPN`, avec dégel progressif en 3 paliers (`LP → LoRA 16..23 → LoRA 5..23`).
* **Pont `EC-CrossSE`** ([ec_cross_se.py](src/multiview_4v/ec_cross_se.py)) :
  * Géométrie `(d_PNL, r_nipple)` avec exclusion sécurisée du muscle pectoral `MLO` (`[12°, 55°]`, `≤ 18 %`, **uniquement sur `kv_eroded_mask` et `L_PNL`**, jamais sur les *queries* cibles) + érosion cutanée `3 %`.
  * Attention annulaire multi-têtes (`H=4`, `σ_d/σ_r` appris) sous `gradient_checkpointing` + soupape `max_kv_tokens = 2048`.
  * Contraste *In-Band vs Out-of-Band* avec garde-bande stricte $D_{\text{geo}} \ge 2\sigma$ et température hors-bande apprise $\tau_{\text{out}}$ (`v_contrast = v_in - γ v_out`, `ΔS_epi = S_in - S_out`) + Hadamard Cross-SE stable + `ZeroConv` (`alpha_init = 1.0`, `lr_bridge = 3e-4`).
* **Entraînement crash-safe & protocole CLAIM** ([train_ec_cross_se.py](src/multiview_4v/train_ec_cross_se.py), [val_diagnostics.py](src/multiview_4v/val_diagnostics.py)) : sans `LesionCrop`, radiométrie 16-bit pure (`PHOTOMETRIC_AUG_PROB = 0.0`), accumulation exacte à **`16` vues supervisées/step**, `EMA 0.995`, **Early Stopping *Stage-Aware***, sélection `0.65 × FROC + 0.35 × AP50`, diagnostic causal `Val` (`ON / OFF / Shuffled`) + calibration verrouillée (`NMS`, `alpha_scale`, densité `A/B vs C/D`, Platt) avant `Test Vierge`.

## Documentation Technique

* **[Guide Technique de Lancement des Notebooks](docs/GUIDE_LANCEMENT_NOTEBOOKS.md)** : tous les modes de lancement (`NB 04`, `NB 05`, `NB 06`), les 6 scénarios Colab (`smoke-test`, `LP-FT 2+12` depuis `DINOv2 NB 04`, ablation, reprise crash-safe, `eval_only` 1-clic, `Test Vierge` verrouillé CLAIM), options CLI `--mode`, lecture du diagnostic causal et dépannage.

## Structure du Dépôt

```text
Embed_TransReg/
├── docs/
│   └── GUIDE_LANCEMENT_NOTEBOOKS.md             # Guide technique complet des modes de lancement
├── src/
│   ├── data/          # companion_index.py, decode_missing_companions.py, build_4view_manifest.py
│   ├── evaluation/    # clinical_froc.py (parité stricte 08d/08f)
│   └── multiview_4v/  # vitdet_v3_backbone.py, ec_cross_se.py, train_ec_cross_se.py, val_diagnostics.py
├── notebooks/
│   ├── 04_build_4view_manifest_16bit.ipynb      # Manifeste 1class_focal CC <-> MLO (< 10 s CPU)
│   ├── 05_train_eval_ec_cross_se.ipynb          # Pré-vol / Train / Early Stop / Val Causal / Test CLAIM
│   └── 06_visualize_ec_cross_se_attention.ipynb # Galerie continue 6 paires/bloc RAM O(1)
└── tests/             # Suite pytest CPU (14/14 tests)
```

## Tests Unitaires

```bash
pytest -v
```
