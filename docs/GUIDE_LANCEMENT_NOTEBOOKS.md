# Guide Technique de Lancement des Notebooks (`Embed_TransReg`)

Ce guide documente l'ensemble des **modes d'exécution**, **scénarios Colab**, **options CLI**, **contrôles CLAIM** et **artefacts produits** par les 3 notebooks de l'architecture ipsilatérale **`EC-CrossSE` (`CC ↔ MLO`)**.

---

## 1. Vue d'ensemble & ordre d'exécution

| Ordre | Notebook | Runtime | Durée typique | Rôle |
| :---: | :--- | :---: | :---: | :--- |
| **1** | [`notebooks/04_build_4view_manifest_16bit.ipynb`](../notebooks/04_build_4view_manifest_16bit.ipynb) | **CPU** | `< 10 s` *(sans décodage)* | Construit `manifest_4view.json` et `exams_4view_{train,val,test}.json` sur **`1class_focal`** (`NB 08b`), vérifie l'invariant `1:1` et `0` fuite patiente. |
| **2** | [`notebooks/05_train_eval_ec_cross_se.ipynb`](../notebooks/05_train_eval_ec_cross_se.ipynb) | **GPU** *(L4 / A100 / T4)* | `~15 s` pré-vol · `~2–3 min` smoke · `~1–4 h` run | Pré-vol visuel (Étape 3.5), entraînement crash-safe 3 paliers + Early Stopping (Étape 4), diagnostic causal & calibration `Val` (Étape 5.5), puis **1 passe officielle `Test Vierge`** (Étape 6). |
| **3** | [`notebooks/06_visualize_ec_cross_se_attention.ipynb`](../notebooks/06_visualize_ec_cross_se_attention.ipynb) | **GPU** | `~1–3 min` | Galerie continue `6 paires / bloc` (`RAM O(1)`, sans pagination) des cartes $\Delta S_{\text{epi}}$ et des heatmaps d'attention annulaire $w_{i \to u}$. |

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
| **Mode standard `EC-CrossSE` *(recommandé)*** | `DATASET_VARIANT = "1class_focal"`, `ONLY_IPSILATERAL_CC_MLO = True`, `RUN_DECODE = False` | Les compagnons ipsilatéraux sont déjà dans `09_transreg_multiview_16bit` (`0` nouveau DICOM à décoder). Exécute Phases A + C en `< 10 s` sur CPU. |
| **Mode décodage incrémental** | `RUN_DECODE = True` | Uniquement si la Phase A signale des DICOMs manquants à décoder. Reprise crash-safe toutes les 100 images via `contra_companion_decode_journal.parquet`. |
| **Mode historique complet** | `DATASET_VARIANT = "1class_all"` | Uniquement pour comparabilité rétroactive avec le benchmark `08a` historique (`933` clichés Test). |

### Sorties produites
- `outputs/10_multiview_4v_16bit_focal/exams_json_4view/manifest_4view.json`
- `outputs/10_multiview_4v_16bit_focal/exams_json_4view/exams_4view_{train,val,test}.json`
- Contrôles automatiques : `0` fuite patiente (`Train ∩ Val = ∅`, `Train ∩ Test = ∅`, `Val ∩ Test = ∅`), invariant exact `1:1` (`3 621` Train / `661` Val / `702` Test vues `supervise=True`).

---

## 3. Notebook `05_train_eval_ec_cross_se.ipynb` — Entraînement, Calibration & Test

Le notebook suit un **protocole CLAIM strict en 3 étages** :
1. **Entraînement (`Étape 4`)** : s'arrête par défaut après le train (`RUN_MODE = "train_only"`), le **`Test Vierge` reste scellé**.
2. **Diagnostic Causal & Calibration sur `Val` (`Étape 5.5`)** : évalue `ON / OFF / Shuffled`, choisit `model_best` vs `model_final`, optimise `alpha_scale`, `NMS`, seuils `tau_Val`, seuils adaptatifs densité (`A/B` vs `C/D`) et Platt scaling → verrouille `rapports/ec_cross_se_val_locked_config.json`.
3. **Test Vierge Unique (`Étape 6`)** : exécuté **une seule fois** lorsque vous passez explicitement `RUN_FINAL_TEST_VIERGE = True`.

### Matrice des 7 scénarios de lancement (copier-coller dans l'Étape 1)

#### Scénario 1 — Pré-vol visuel + Smoke-test GPU (`~5 min`, avant le premier vrai run)
Valide les cartes `PNL`/pectoral, la bande épipolaire $2\sigma$, le `FlipH`, la VRAM et la reprise crash-safe sur 16 paires :
```python
INIT_MODE                      = "from_nb04_14ep"
RUN_MODE                       = "train_only"
SMOKE_TEST_PAIRS               = 16
RUN_PREFLIGHT_VISUAL_CHECK     = True
RUN_VAL_CAUSAL_AND_CALIBRATION = True
RUN_FINAL_TEST_VIERGE          = False
```
> **Point à vérifier en Étape 3.5** : la concordance réelle `|Δd_PNL|` et `|Δr_nipple|` sur les 100 paires `Val` (doit cadrer `σ_d ∈ [0.08..0.20]`, `σ_r ∈ [0.12..0.28]`), le plafond pectoral MLO (`≤ 18 %`), et `M_kv ≤ 2048`.

#### Scénario 2 — 1er vrai run rapide : Warm-Start depuis `08f v3` (`6` époques) *(recommandé en premier)*
Isole **100 % du gain pur de `EC-CrossSE`** (grâce à `ZeroConv`, l'évaluation `ep 0.0` reproduit exactement `08f v3` mono-vue) :
```python
INIT_MODE                      = "warm_08f_v3"
WARM_08F_V3_RUN_DIR            = "/content/drive/MyDrive/EMBED_Dataset/outputs/08f_detection_dinov2_vitdet_16bit/train_val_test/<NOM_DU_RUN_08F_V3>"
USE_OUT_OF_BAND_CONTRAST       = True
RUN_MODE                       = "train_only"
SMOKE_TEST_PAIRS               = None
EARLY_STOPPING_ENABLED         = True   # Armé en Palier 3 (ep >= 4.5), patience = 4 évals (2.0 ép.)
RUN_VAL_CAUSAL_AND_CALIBRATION = True
RUN_FINAL_TEST_VIERGE          = False
```
*Paliers automatiques* : `1.5` ép. (`EC-CrossSE` seul) → `2.0` ép. (`+ RPN/Cascade + LoRA 16..23`) → `2.5` ép. (`+ FPN/SPM + LoRA 5..23`).

#### Scénario 3 — Entraînement conjoint complet depuis `DINOv2 NB 04` (`14` époques)
Entraîne le détecteur et le pont conjointement dès le début (comparaison directe avec `08f v3` from `NB 04`) :
```python
INIT_MODE                      = "from_nb04_14ep"
WARM_08F_V3_RUN_DIR            = ""
USE_OUT_OF_BAND_CONTRAST       = True
RUN_MODE                       = "train_only"
SMOKE_TEST_PAIRS               = None
EARLY_STOPPING_ENABLED         = True   # Armé en Palier 3 (ep >= 7.0), patience = 4 évals (2.0 ép.)
RUN_VAL_CAUSAL_AND_CALIBRATION = True
RUN_FINAL_TEST_VIERGE          = False
```
*Paliers automatiques* : `2.0` ép. (`LP`, DINOv2 gelé) → `4.0` ép. (`+ LoRA 16..23`) → `8.0` ép. (`+ LoRA 5..23`).

#### Scénario 4 — Ablation scientifique (sans contraste Out-of-Band, style PMVNet)
Crée automatiquement un dossier séparé `pmvnet_cosse_...` sans écraser `ec_cross_se_...` :
```python
USE_OUT_OF_BAND_CONTRAST       = False  # Force gamma = 0 (désactive S_out / v_out)
INIT_MODE                      = "warm_08f_v3"  # ou "from_nb04_14ep" (identique au run EC-CrossSE comparé)
RUN_MODE                       = "train_only"
SMOKE_TEST_PAIRS               = None
```

#### Scénario 5 — Reprise automatique après coupure Colab
**Aucune modification nécessaire** : relancez simplement les Étapes 1 → 2 → 3 → 4 avec la **même configuration**.
- Le script détecte automatiquement le dernier `ckpt_ec_step_*.pth` valide sur Drive (avec fallback sur l'avant-dernier en cas de corruption),
- Restaure modèle, optimiseur `AdamW`, `EMA`, `GradScaler`, `StageAwareEarlyStopper`, états RNG et l'index exact de la paire dans l'époque via `EpochResumableSampler`,
- Si `run_state.json` indique déjà `status = "train_completed"`, l'entraînement est sauté automatiquement.

#### Scénario 6 — Mode `eval_only` 1-clic (Calibration `Val` uniquement, lecture seule)
Permet de charger un run terminé (même depuis une nouvelle session Colab) pour diagnostiquer et optimiser les hyperparamètres d'inférence **sans jamais relancer le train ni écraser les poids** :
```python
RUN_MODE                       = "eval_only"
EVAL_RUN_DIR_OVERRIDE          = ""     # Laisser vide pour EXP_TAG courant, ou coller un chemin Drive d'archive
RUN_PREFLIGHT_VISUAL_CHECK     = False
RUN_VAL_CAUSAL_AND_CALIBRATION = True   # Exécute Étape 5.5 (Val seul)
RUN_FINAL_TEST_VIERGE          = False  # Garde le Test Vierge scellé
```
> En mode `eval_only`, l'Étape 4 recharge automatiquement `ec_cross_se_params.json` depuis Drive dans un fichier de session local (`/content/ec_eval_params.json`) en rafraîchissant uniquement `image_search_dirs` avec le SSD `/content` de la session courante.

#### Scénario 7 — Évaluation Finale Unique `Test Vierge` (Verrouillée CLAIM)
À exécuter **une seule fois** après validation des résultats de l'Étape 5.5 sur `Val` :
```python
RUN_MODE                       = "eval_only"
EVAL_RUN_DIR_OVERRIDE          = ""     # ou chemin du run validé
RUN_VAL_CAUSAL_AND_CALIBRATION = False  # Déjà fait (ec_cross_se_val_locked_config.json présent)
RUN_FINAL_TEST_VIERGE          = True   # Déverrouille l'Étape 6 (1 passe officielle Test Vierge)
```

---

### Référence complète des options CLI (`src.multiview_4v.train_ec_cross_se`)

Le notebook pilote en interne le module Python suivant (également lançable depuis un terminal ou un job batch) :

```bash
python -m src.multiview_4v.train_ec_cross_se <chemin/ec_cross_se_params.json> [--mode MODE]
```

| Valeur `--mode` | Effet exact | Touche au `Test Vierge` ? |
| :--- | :--- | :---: |
| `train_only` *(défaut)* | Entraîne (ou reprend), sauvegarde `model_best.pth` et `model_final.pth`, puis s'arrête. | **Non** |
| `val_calibrate` | Exécute Étape 5.5 : `best vs final`, test causal `ON / OFF / Shuffled`, `‖ΔF‖/‖F_T‖`, `AUROC(ΔS_epi)`, sweeps `alpha_scale` & `NMS`, seuils `tau_Val`, seuils densité `A/B vs C/D`, Platt → écrit `ec_cross_se_val_locked_config.json`. | **Non** |
| `eval_test_locked` | Exécute Étape 6 : recharge `ec_cross_se_val_locked_config.json`, applique checkpoint + `alpha_scale` + `NMS` + seuils verrouillés + Platt sur **`Test Vierge`** (1 passe) et écrit tous les rapports/CSV. | **Oui (1×)** |
| `auto` *(hérité)* | Enchaîne entraînement + évaluation Val/Test basique sans balayage post-train. Déconseillé face au flux CLAIM `train_only → val_calibrate → eval_test_locked`. | Oui |
| `eval_only` *(notebook)* | Géré par la Cellule 4 du notebook : saute le train, prépare `/content/ec_eval_params.json` en lecture seule pour enchaîner sur `val_calibrate` / `eval_test_locked`. | Selon Étape 6 |

---

### Lecture du Diagnostic Causal & Matrice de Décision (Étape 5.5)

L'Étape 5.5 calcule sur `Val` les métriques suivantes avant de toucher au `Test Vierge` :

| Indicateur | Valeur saine (Feu vert `READY_FOR_TEST`) | Signal d'alerte & action recommandée |
| :--- | :--- | :--- |
| **Test causal 3 passes** | **`Bridge ON > Bridge OFF > Shuffled`** | Si `ON ≈ Shuffled` : le pont ignore la géométrie `PNL` → vérifier Étape 3.5 (`|Δd_PNL|`) ou resserrer le plafond de `σ_d / σ_r`. |
| **Norme `w_norm_p4/p5`** & **$\|\Delta F\|/\|F_T\|$** | `w_norm > 0.1` et `‖ΔF‖/‖F_T‖ ∈ [5 %, 25 %]` | Si `< 2 %` : pont trop timide → augmenter `LR_BRIDGE` (`3e-4 → 6e-4`) ou allonger Palier 1. |
| **Compromis `FROC` / `AP50`** | `FROC` **et** `AP50` progressent vs `Bridge OFF` | Si `FROC` monte mais `AP50` recule (`< -0.8 pt`) : vérifier `alpha_scale = 0.75` ou envisager un pont limité à la branche `cls` RoI. |
| **`AUROC(ΔS_epi)` spatial (`p4`)** | `AUROC > 0.65` (`mean_GT > mean_BG`) | Prouve directement que le contraste *In-Band vs Out-of-Band* sépare les vraies lésions 3D du parenchyme dense normal. |

---

### Arborescence des sorties d'un run sur Drive (`OUT_DIR`)

```text
<OUT_DIR>/
├── ec_cross_se_params.json                    # Hyperparamètres complets figés du run
├── run_state.json                             # État machine (training / train_completed / eval_completed + early_stopped)
├── last_checkpoint                            # Nom du dernier checkpoint roulant atomique
├── ckpt_ec_step_XXXXXX.pth                    # 2 derniers checkpoints complets (keep = 2, reprise intra-époque)
├── model_best.pth                             # Meilleur modèle EMA sur Val (0.65 × FROC + 0.35 × AP50)
├── model_final.pth                            # Modèle EMA en fin de train (ou à l'Early Stopping)
├── preflight_check/                           # Étape 3.5 : 3 planches PNG (anatomie, bande 2σ, dual16+FlipH)
├── figures_300dpi/                            # Étape 5 : courbes Val, α/γ, σ_d/σ_r en 300 DPI
└── rapports/
    ├── ec_cross_se_val_history.json           # Historique Val toutes les 0.5 ép. + gates
    ├── ec_cross_se_val_causal_diagnostic.json # Étape 5.5 : ON/OFF/Shuffled, ||ΔF||/||F_T||, AUROC ΔS_epi, verdict
    ├── ec_cross_se_val_locked_config.json     # Étape 5.5 : verrou CLAIM (ckpt, alpha_scale, NMS, tau_Val, A/B-C/D, Platt)
    ├── ec_cross_se_val_operating_thresholds.json
    ├── ec_cross_se_val_predictions.json
    ├── ec_cross_se_test_summary.json          # Étape 6 : bilan officiel Test Vierge (+ Platt & densité adaptative)
    ├── ec_cross_se_test_predictions.json
    ├── ec_cross_se_test_locked_eval.csv       # Points opératoires globaux verrouillés (tau_Val)
    ├── ec_cross_se_test_density_adaptive_eval.csv # Points opératoires adaptatifs densité (A/B vs C/D)
    └── ec_cross_se_test_{densite,view,pairing,subtypes}_audit.csv
```

---

## 4. Notebook `06_visualize_ec_cross_se_attention.ipynb` — Galerie d'Attention Continue

### Paramètres principaux (Cellule 1)
```python
RUN_DIR_OVERRIDE    = ""         # Vide = sélectionne automatiquement le run EC-CrossSE le plus récent
SPLIT_TO_VIS        = "test"     # "val" (recommandé tant que Test scellé) | "test"
FILTER_PAIRS        = "cancers"  # "cancers" | "positives" | "all"
PAIRS_PER_BLOCK     = 6          # 6 paires/bloc en flux continu (RAM O(1), sans pagination)
MAX_PAIRS           = 0          # 0 = toutes les paires ; ex. 18 pour un aperçu rapide (3 blocs)
SAVE_300DPI_SAMPLES = False      # True = exporte des planches 300 DPI pour l'Article 4
```

### Lecture des planches
- **Colonne gauche (vue cible)** : boîtes GT (*or* = cancer prouvé, *cyan* = lésion), prédictions (*vert* = TP, *rouge* = FP), mamelon détecté, et saillance contrastive $\Delta S_{\text{epi}}(x, y)$.
- **Colonne droite (vue compagne orthogonale)** : heatmap d'attention annulaire $w_{i \to u}$ depuis la lésion principale et valeurs numériques **`(S_in, S_out, ΔS_epi)`**.

---

## 5. Dépannage rapide (Colab)

| Symptôme | Cause probable | Solution immédiate |
| :--- | :--- | :--- |
| `❌ Manifeste introuvable` à l'Étape 3 de `NB 05` | `NB 04` pas encore exécuté pour `DATASET_VARIANT` | Exécuter `04_build_4view_manifest_16bit.ipynb` (`CPU`, `< 10 s`). |
| `❌ ec_cross_se_params.json introuvable` en `eval_only` | `OUT_DIR` / `EVAL_RUN_DIR_OVERRIDE` ne pointe pas vers un run existant | Renseigner le chemin Drive exact du dossier du run dans `EVAL_RUN_DIR_OVERRIDE`. |
| `🔒 Test Vierge toujours scellé` à l'Étape 6 | Comportement voulu par le protocole CLAIM | Inspecter l'Étape 5.5 (`Val`), puis passer `RUN_FINAL_TEST_VIERGE = True`. |
| OOM GPU sur T4 (`15 Go`) | `USE_GRAD_CHECKPOINT = False` ou résolution augmentée | Garder `USE_GRAD_CHECKPOINT = True`, `MAX_KV_TOKENS = 2048`, `MAX_SIZE_TRAIN = 1333`. |
| Lenteur I/O en entraînement | `UNZIP_TO_SSD = False` (lecture PNG directement sur Drive FUSE) | Laisser `UNZIP_TO_SSD = True` (décompression une seule fois sur `/content/det_dataset`). |
| `pytest` hors Colab (Windows / Linux CPU) | Tests unitaires conçus pour tourner sans GPU ni `detectron2` | Exécuter `python -m pytest tests -v` depuis la racine du dépôt (`14/14` tests). |
