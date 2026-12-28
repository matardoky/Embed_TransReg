# Guide Technique de Lancement des Notebooks (`Embed_TransReg`)

Ce guide documente les **modes d'exécution**, **scénarios Colab**, **options CLI**, **contrôles CLAIM** et **artefacts produits** par les 2 notebooks de l'architecture bi-vue ipsilatérale **`SymRoI-XAttn` (`CC ↔ MLO`)**.

---

## 1. Vue d'ensemble & ordre d'exécution

| Ordre | Notebook | Runtime | Durée typique | Rôle |
| :---: | :--- | :---: | :---: | :--- |
| **1** | [`notebooks/04_build_4view_manifest_16bit.ipynb`](../notebooks/04_build_4view_manifest_16bit.ipynb) | **CPU** | `< 10 s` *(sans décodage)* | Construit `manifest_4view.json` et `exams_4view_{train,val,test}.json` sur **`1class_focal`** (`NB 08b`), vérifie l'invariant `1:1` et `0` fuite patiente. |
| **2** | [`notebooks/05_train_eval_sym_roi_xattn.ipynb`](../notebooks/05_train_eval_sym_roi_xattn.ipynb) | **GPU** *(L4 / A100 / T4)* | `~15 s` pré-vol · `~3 min` smoke · `~10–14 h` run L4 | Pré-vol géométrique `PNL` (Étape 3.5), entraînement crash-safe `LP-FT 3+12` (Étape 4), courbes 300 DPI (Étape 5), diagnostic causal & calibration `Val` (Étape 5.5), **1 passe officielle `Test Vierge`** (Étape 6), **`6× TTA-WBF`** (Étape 6B) et galerie visuelle continue `08h`-style (Étape 7). |

### Prérequis sur Google Drive
- Annotations propres `1class_focal` générées par **`NB 08b`** dans :
  `/content/drive/MyDrive/EMBED_Dataset/outputs/08a_detection_dataset_export/annotations_focal/`
- Archives PNG 16-bit :
  - `outputs/08a_detection_dataset_export/images.zip`
  - `outputs/09_transreg_multiview_16bit/companion_images_16bit.zip` *(compagnons ipsilatéraux déjà décodés)*
- Checkpoint SSL DINOv2 (`NB 04`) :
  `outputs/04_dinov2_ssl_pretraining/checkpoints/dinov2_mammography_final.pth`

---

## 2. Notebook `04_build_4view_manifest_16bit.ipynb` — Construction du Manifeste

### Paramètres principaux (Cellule 2)
```python
DATASET_VARIANT         = "1class_focal"  # "1class_focal" (recommandé, NB 08b) | "1class_all" (NB 08a)
ONLY_IPSILATERAL_CC_MLO = True            # True = apparie uniquement la vue orthogonale CC <-> MLO des seins présents
RUN_DECODE              = False           # False = audit à blanc | True = décodage DICOM 16-bit incrémental
```

### Modes de lancement
| Mode | Configuration | Quand l'utiliser |
| :--- | :--- | :--- |
| **Mode standard `SymRoI-XAttn` *(recommandé)*** | `DATASET_VARIANT = "1class_focal"`, `ONLY_IPSILATERAL_CC_MLO = True`, `RUN_DECODE = False` | Les compagnons ipsilatéraux sont déjà dans `09_transreg_multiview_16bit` (`0` nouveau DICOM à décoder). Exécute Phases A + C en `< 10 s` sur CPU. |
| **Mode décodage incrémental** | `RUN_DECODE = True` | Uniquement si la Phase A signale des DICOMs manquants à décoder. Reprise crash-safe toutes les 100 images via `contra_companion_decode_journal.parquet`. |
| **Mode historique complet** | `DATASET_VARIANT = "1class_all"` | Uniquement pour comparabilité rétroactive avec le benchmark `08a` historique (`933` clichés Test). |

### Sorties produites
- `outputs/10_multiview_4v_16bit_focal/exams_json_4view/manifest_4view.json`
- `outputs/10_multiview_4v_16bit_focal/exams_json_4view/exams_4view_{train,val,test}.json`
- Contrôles automatiques : `0` fuite patiente (`Train ∩ Val = ∅`, `Train ∩ Test = ∅`, `Val ∩ Test = ∅`), invariant exact `1:1` (`3 621` Train / `661` Val / `702` Test vues `supervise=True`).

---

## 3. Notebook `05_train_eval_sym_roi_xattn.ipynb` — Entraînement, Calibration, TTA & Galerie

Le notebook applique un **protocole CLAIM strict en 3 étages** :
1. **Entraînement (`Étape 4`)** : s'arrête par défaut après le train (`RUN_MODE = "train_only"`), le **`Test Vierge` reste scellé**.
2. **Diagnostic Causal & Calibration sur `Val` (`Étape 5.5`)** : compare `model_best` vs `model_final`, exécute `ON / OFF / Shuffled` (à résolution rigoureusement identique), calcule le taux d'appariement `CC ↔ MLO`, optimise `alpha_scale`, `NMS`, seuils `tau_Val`, seuils adaptatifs densité (`A/B` vs `C/D`) et Platt scaling → verrouille `rapports/sym_roi_xattn_val_locked_config.json`.
3. **Test Vierge Unique (`Étapes 6 & 6B`)** : exécuté **une seule fois** lorsque vous passez explicitement `RUN_FINAL_TEST_VIERGE = True` (Single-Pass) et/ou `RUN_TTA_TEST_VIERGE = True` (`6× TTA-WBF`).

### Matrice des 5 scénarios de lancement (copier-coller dans l'Étape 1)

#### Scénario 1 — Pré-vol visuel + Smoke-test GPU (`~5 min`, avant un premier run)
Valide les cartes `PNL`/pectoral, le `FlipH`, la VRAM et la reprise crash-safe sur 16 paires :
```python
DETECTOR_PRESET                = "vitdet_4conv_fc512"
RUN_MODE                       = "train_only"
SMOKE_TEST_PAIRS               = 16
RUN_PREFLIGHT_VISUAL_CHECK     = True
RUN_VAL_CAUSAL_AND_CALIBRATION = True
RUN_FINAL_TEST_VIERGE          = False
```
> **Point à vérifier en Étape 3.5** : la concordance réelle `|Δd_PNL|` sur les 100 paires `Val` (médiane attendue `~0.08`) et le plafond pectoral MLO (`≤ 18 %`).

#### Scénario 2 — Entraînement officiel `SymRoI-XAttn` (`LP-FT 3 + 12 = 15` époques)
Même backbone SSL `DINOv2 NB 04`, Phase 1 `LP` portée à `3` époques pour stabiliser `SPM + FPN + RPN + s1 + SymRoI-XAttn` avant dégel LoRA, évaluation `Val` toutes les **`0.5` époque** :
```python
DETECTOR_PRESET                = "vitdet_4conv_fc512"  # ou "vitdet_4conv_fc256" (16.7M) | "mamm_cascade" (13.2M)
STAGE_EPOCHS                   = (3.0, 12.0)
BBOX_REG_LOSS_TYPE             = "smooth_l1"
RUN_MODE                       = "train_only"
SMOKE_TEST_PAIRS               = None
EARLY_STOPPING_ENABLED         = False                 # Termine les 15 ép. du cosine complet
RUN_VAL_CAUSAL_AND_CALIBRATION = True
RUN_FINAL_TEST_VIERGE          = False
```
*Phases automatiques* : **Phase 1 `LP`** (`ep 0 → 3`, `DINOv2` gelé, `SPM + FPN + RPN + Cascade + SymRoI-XAttn` actifs) → **Phase 2 `FT`** (`ep 3 → 15`, + `LoRA attn 5..23` + `MLP 16..23`).

#### Scénario 3 — Reprise automatique après coupure Colab
**Aucune modification nécessaire** : relancez simplement les Étapes 1 → 2 → 3 → 4 avec la **même configuration**.
- Le script détecte automatiquement le dernier `ckpt_step_*.pth` valide sur Drive (avec fallback sur l'avant-dernier et sur les checkpoints legacy `ckpt_ec_step_*.pth`),
- Restaure modèle, optimiseur `AdamW`, `EMA`, `GradScaler`, `StageAwareEarlyStopper`, états RNG et l'index exact de la paire dans l'époque via `EpochResumableSampler`,
- Si `run_state.json` indique déjà `status = "train_completed"`, l'entraînement est sauté automatiquement.

#### Scénario 4 — Mode `eval_only` 1-clic (Calibration `Val` uniquement, lecture seule)
Permet de charger un run terminé (y compris un ancien run Drive) sans jamais relancer le train ni écraser les poids :
```python
RUN_MODE                       = "eval_only"
EVAL_RUN_DIR_OVERRIDE          = ""     # Vide pour EXP_TAG courant, ou chemin Drive d'archive
RUN_PREFLIGHT_VISUAL_CHECK     = False
RUN_VAL_CAUSAL_AND_CALIBRATION = True   # Exécute Étape 5.5 (Val seul)
RUN_FINAL_TEST_VIERGE          = False  # Garde le Test Vierge scellé
```

#### Scénario 5 — Évaluation Finale Unique `Test Vierge` + `6× TTA-WBF` (Verrouillée CLAIM)
À exécuter **une seule fois** après validation des résultats de l'Étape 5.5 sur `Val` :
```python
RUN_MODE                       = "eval_only"
EVAL_RUN_DIR_OVERRIDE          = ""     # ou chemin du run validé
RUN_VAL_CAUSAL_AND_CALIBRATION = False  # Déjà fait (sym_roi_xattn_val_locked_config.json présent)
RUN_FINAL_TEST_VIERGE          = True   # Déverrouille l'Étape 6 (1 passe officielle Single-Pass)
```
Puis en Étape 6B : exécuter d'abord `RUN_TTA_VAL_CALIBRATION = True`, inspecter le sweep `WBF_IoU` sur `Val`, puis passer `RUN_TTA_TEST_VIERGE = True` pour la passe officielle `6× TTA-WBF` et la galerie Étape 7.

---

### Référence complète des options CLI (`src.multiview_4v.train_sym_roi_xattn`)

```bash
python -m src.multiview_4v.train_sym_roi_xattn <chemin/sym_roi_xattn_params.json> [--mode MODE]
```

| Valeur `--mode` | Effet exact | Touche au `Test Vierge` ? |
| :--- | :--- | :---: |
| `train_only` *(défaut)* | Entraîne (ou reprend), sauvegarde `model_best.pth` et `model_final.pth`, puis s'arrête. | **Non** |
| `val_calibrate` | Exécute Étape 5.5 : `best vs final`, test causal `ON / OFF / Shuffled`, `|Δlogit|`, `AUROC(Δlogit)`, appariement `CC ↔ MLO`, sweeps `alpha_scale` & `NMS`, seuils `tau_Val`, densité `A/B vs C/D`, Platt → écrit `sym_roi_xattn_val_locked_config.json`. | **Non** |
| `eval_test_locked` | Exécute Étape 6 : recharge `sym_roi_xattn_val_locked_config.json`, applique checkpoint + `alpha_scale` + `NMS` + seuils verrouillés + Platt sur **`Test Vierge`** (1 passe) et écrit tous les rapports/CSV. | **Oui (1×)** |
| `eval_tta_val` | Exécute Étape 6B (1/2) : `6× TTA-WBF` natif bi-vue sur **`Val`** + verrouillage `WBF_IoU` et densité. | **Non** |
| `eval_tta_test` | Exécute Étape 6B (2/2) : `6× TTA-WBF` verrouillé sur **`Test Vierge`** (espace isolé `sym_roi_xattn_tta_*`). | **Oui (1×)** |
| `eval_only` *(notebook)* | Géré par l'Étape 4 du notebook : saute le train et prépare les paramètres en lecture seule pour `val_calibrate` / `eval_test_locked`. | Selon Étape 6 |

---

### Lecture du Diagnostic Causal & Matrice de Décision (Étape 5.5)

| Indicateur | Valeur saine (Feu vert `READY_FOR_TEST`) | Signal d'alerte & action recommandée |
| :--- | :--- | :--- |
| **Test causal 3 passes** | **`Bridge ON > Bridge OFF > Shuffled`** | Si `ON ≈ Shuffled` : le pont ignore la géométrie `PNL` → vérifier Étape 3.5 (`|Δd_PNL|`) ou `λd / λr`. |
| **Normes `w_norm_s2/s3` & `\|Δlogit\|`** | `w_norm > 0.05` et `\|Δlogit\| > 0.05` | Si `< 0.01` : module trop timide → vérifier `lr_bridge` (`3e-4`) ou durée Phase 1 (`LP`). |
| **Appariement `correspondence_val`** | **`hit_rate >> chance_rate`** (`p_match` équilibré) | Prouve que les RoIs d'une lésion ciblent la même lésion dans la vue compagne. |
| **Compromis `FROC` / `AP50`** | `FROC` **et** `AP50` progressent vs `Bridge OFF` | Si `FROC` monte mais `AP50` recule (`< -0.8 pt`) : le sweep `alpha_scale` verrouille automatiquement `< 1.0`. |
| **`AUROC(Δlogit)` (GT vs fond)** | `AUROC > 0.65` (`mean_GT > mean_BG`) | Prouve que la correction cross-vue sépare les vraies lésions 3D des faux positifs du fond. |

---

### Arborescence des sorties d'un run sur Drive (`OUT_DIR`)

```text
<OUT_DIR>/
├── sym_roi_xattn_params.json                      # Hyperparamètres complets figés du run
├── run_state.json                                 # État machine (training / train_completed / eval_completed)
├── last_checkpoint                                # Nom du dernier checkpoint roulant atomique
├── ckpt_step_XXXXXX.pth                           # 2 derniers checkpoints complets (keep = 2, reprise intra-époque)
├── model_best.pth                                 # Meilleur modèle EMA sur Val (0.65 × FROC + 0.35 × AP50)
├── model_final.pth                                # Modèle EMA en fin de train
├── preflight_check/                               # Étape 3.5 : planches PNG d'audit anatomique PNL
├── figures_300dpi/                                # Étape 5 : courbes Val, ||W_zero||, λd/λr, Can@1FP en 300 DPI
└── rapports/
    ├── sym_roi_xattn_val_history.json             # Historique Val toutes les 0.5 ép. + gates (w_norm, λd, λr)
    ├── sym_roi_xattn_val_causal_diagnostic.json   # Étape 5.5 : ON/OFF/Shuffled, |Δlogit|, AUROC, appariement, verdict
    ├── sym_roi_xattn_val_locked_config.json       # Étape 5.5 : verrou CLAIM (ckpt, alpha_scale, NMS, tau_Val, A/B-C/D, Platt)
    ├── sym_roi_xattn_val_operating_thresholds.json
    ├── sym_roi_xattn_val_predictions.json
    ├── sym_roi_xattn_test_summary.json            # Étape 6 : bilan officiel Test Vierge Single-Pass
    ├── sym_roi_xattn_test_predictions.json
    ├── sym_roi_xattn_test_locked_eval.csv
    ├── sym_roi_xattn_test_density_adaptive_eval.csv
    ├── sym_roi_xattn_test_{densite,view,pairing,subtypes}_audit.csv
    └── sym_roi_xattn_tta_*                        # Étape 6B : cache, verrou Val, bilan & audits 6× TTA-WBF
```

---

## 4. Dépannage rapide (Colab)

| Symptôme | Cause probable | Solution immédiate |
| :--- | :--- | :--- |
| `❌ Manifeste introuvable` à l'Étape 3 de `NB 05` | `NB 04` pas encore exécuté pour `DATASET_VARIANT` | Exécuter `04_build_4view_manifest_16bit.ipynb` (`CPU`, `< 10 s`). |
| `FileNotFoundError: Image compagne introuvable` | Archive `companion_images_16bit.zip` non décompressée ou incomplète | Vérifier `UNZIP_TO_SSD = True` à l'Étape 3 ou relancer `NB 04` avec `RUN_DECODE = True`. |
| `🔒 Test Vierge toujours scellé` à l'Étape 6 | Comportement voulu par le protocole CLAIM | Inspecter l'Étape 5.5 (`Val`), puis passer `RUN_FINAL_TEST_VIERGE = True`. |
| `pytest` hors Colab (Windows / Linux CPU) | Tests unitaires conçus pour tourner sans GPU ni `detectron2` | Exécuter `python -m pytest -v` depuis la racine du dépôt (`15 passed, 1 skipped` sans Detectron2). |
