# Documentation Technique & Scientifique — Module d'Asymétrie Bilatérale Mammaire (`t = 0`, EMBED 16-bit)

> **Statut** : Implémenté, testé unitairement (CPU) et prêt pour exécution sur Google Colab (`notebooks/asym/`).  
> **Périmètre** : Module **100 % indépendant** (`src/asymmetry/`, `notebooks/asym/`, sorties Drive `/EMBED_Dataset/outputs/asym/`).  
> **Section 6** : Réservée aux **Résultats & Analyse** après exécution de `Run 0`, `Run 1` et `Run 2`.

---

## 1. Objectif Clinique & Positionnement Méthodologique

En mammographie de dépistage, le radiologue compare systématiquement les vues controlatérales face à face (`L_CC ↔ R_CC` et `L_MLO ↔ R_MLO`) car **le sein controlatéral constitue le témoin normal personnalisé le plus fidèle de chaque patiente** (même génétique, même âge, même statut hormonal, même densité fibroglandulaire et même mammographe).

Ce module modélise l’**asymétrie bilatérale à `t = 0`** par **classification faiblement supervisée** :
- **Aucune bounding box** n’est utilisée à l’entraînement : seules les étiquettes histologiques prouvées au niveau examen et sein `(y_exam, y_L, y_R)` supervisent le réseau.
- **Couverture morphologique totale** : masses, asymétries focales, distorsions architecturales **et calcifications malignes** (1ʳᵉ morphologie de cancer dans EMBED).
- **Interprétabilité intrinsèque (*by design*)** : le modèle produit directement deux cartes de chaleur spatiales $(A_L, A_R)$ mesurant la contribution locale de chaque zone parenchymateuse au score de risque, sans recourir à une approximation post-hoc de type Grad-CAM.
- **Anti-biais structurel** : l’analyse de `EMBED_screening_clean.parquet` a révélé un écart d’âge médian de **9.3 ans** entre cancers (`64.5 ans`, `93.2 %` Hologic) et faux rappels (`55.2 ans`, `87.2 %` Hologic). En excluant toute branche `[CLS]` globale non soustraite et en supervisant la différence intra-patiente $(s_{\text{ipsi}} - s_{\text{contra}})$ sur les cancers unilatéraux (`98.3 %` des cas), les facteurs globaux identiques entre sein gauche et sein droit s’annulent par construction.

---

## 2. Données, Protocole de Cohorte & Gouvernance (CLAIM)

Implémentation : [`src/asymmetry/cohort_builder.py`](../src/asymmetry/cohort_builder.py) · Notebook : [`notebooks/asym/00_prepare_asym_data.ipynb`](../notebooks/asym/00_prepare_asym_data.ipynb)

### 2.1 Source & Critères d'Inclusion
- **Source** : `EMBED_screening_clean.parquet` (`257,138` lignes, `54,270` examens, `20,127` patientes) — déjà filtré à 100 % en `FinalImageType == '2D'` FFDM et `spot_mag == 0`.
- **Critère 4-vues complet** : uniquement les examens possédant au moins un cliché `L_CC`, `R_CC`, `L_MLO` et `R_MLO` (`52,035 / 54,270` examens = `95.9 %`, `19,585` patientes).
- **Splits patiente SSOT** : alignement strict sur `EMBED_patient_splits.json` (`seed = 42`, **0 patiente partagée** entre `Train`, `Val` et `Test`, vérifié par assertion).

### 2.2 Définition Clinique des Classes
| Groupe | Critère exact dans `EMBED_screening_clean.parquet` | Rôle dans le protocole |
|---|---|---|
| **Positifs `t = 0`** (`y_exam = 1`, latéralité `y_L, y_R`) | `final_path_severity ∈ {0, 1}` *(invasif = 0, DCIS = 1 ; inclut le suivi diagnostique post-rappel, récupérant +47 cancers vs `path_severity` brute)* | 100 % inclus (`208` Train / `40` Val / `45` Test ; `98.3 %` unilatéraux) |
| **Cancers d'intervalle 1 an** | `is_interval_cancer_1yr == True` hors `final_path_severity ∈ {0, 1}` | Exclus du Train par défaut ; isolés dans `interval_stress_test` (`24` examens) pour évaluation clinique dédiée |
| **Lésions haut risque** | `final_path_severity == 2` *(ADH / LCIS / Borderline)* | **Strictement exclues des négatifs** (zone grise histologique) |
| **Témoins sains confirmés 1 an** (`y = 0`) | `is_confirmed_1yr_healthy == True` sur **les deux seins** (`L` et `R`) ET `asses ∈ {'N', 'B'}` | Noyau négatif Gold Standard (`max 1 examen / patiente`, stratifié par densité `D1–D4`) |
| **Hard negatives (`asses = 'A'`)** (`y = 0`) | `asses == 'A'` sans cancer ni intervalle ni haut risque *(faux rappels et biopsies bénignes `path ∈ {3, 4}`)* | Enseigne au modèle à distinguer asymétrie maligne vs asymétrie bénigne (`max 1 examen / patiente`) |

### 2.3 Équilibre de Classe & Composition des Splits (*Case-Control* maîtrisé)

| Split | Cancers `t = 0` *(+ interv. séparés)* | Sains confirmés 1 an (`N/B`) | *Hard negatives* (`asses=A`) | Total `t = 0` | Ratio `pos:neg` |
|---|---:|---:|---:|---:|---:|
| **Train** | `208` *(+19)* | `690` *(66.3 %)* | `350` *(33.7 %)* | **`1,248`** | **`1 : 5`** |
| **Val** | `40` *(+2)* | `240` *(75.0 %)* | `80` *(25.0 %)* | **`360`** | **`1 : 8`** |
| **Test** *(scellé)* | `45` *(+3)* | `270` *(75.0 %)* | `90` *(25.0 %)* | **`405`** | **`1 : 8`** |
| **TOTAL** | **`293`** *(+24)* | **`1,200`** | **`520`** | **`2,013`** | **`1 : 5.9`** |

> **Remarque sur les proportions négatives** : dans EMBED, parmi les examens non-cancers suivis, la répartition naturelle est d’environ `75 %` sains confirmés 1 an / `25 %` faux rappels. Le mélange `66.3 % / 33.7 %` en Train (et `6 / 3` dans chaque fenêtre d’accumulation) assure à la fois une forte exposition aux *hard negatives* et une cohérence de distribution avec `Val` / `Test` (`75 % / 25 %`).

### 2.4 Déduplication Multi-DICOM Aveugle aux Annotations
Dans `45.7 %` des examens 4-vues, une même vue (ex. `L_MLO`) comporte plusieurs DICOMs (reprise de cliché ou *tiling*). Pour éviter tout *selection shortcut*, `select_canonical_view_dicoms` applique une règle **100 % indépendante de `n_roi`, `asses` et `path_severity`** :
1. Réutilisation prioritaire du PNG 16-bit déjà décodé dans `08a`, `09` ou `10` (`margin_px = 15`, vérifié 100 % homogène) ;
2. Sinon tri purement technique : résolution native `(Rows × Columns)` maximale, puis ordre lexicographique sur `anon_dicom_path`.

---

## 3. Pipeline Détaillé de Prétraitement 16-bit & Géométrie Physique

Implémentation : [`src/asymmetry/data_prep.py`](../src/asymmetry/data_prep.py) & [`src/asymmetry/preprocessing.py`](../src/asymmetry/preprocessing.py)

### 3.1 Étape Offline (Sur Disque — Zéro Resizing)
Exécutée **une seule fois** par `00_prepare_asym_data.ipynb` uniquement sur les `~3,930` vues absentes des archives `08a / 09 / 10` :
1. **Lecture DICOM & Calibration physique simultanée** : extraction de `PixelSpacing` (ou `ImagerPixelSpacing / MagnificationFactor`) dans `outputs/asym/cohort/pixel_spacing_asym.json` (`Hologic ≈ 0.065 mm/px`, `GE ≈ 0.094 mm/px`, `Fujifilm = 0.050 mm/px`).
2. **Décodage 16-bit fidèle** (`decode_dicom`) : inversion `MONOCHROME1`, orientation horizontale `check_flip_horz`, fenêtre douce `(0.5 %, 99.5 %)` → `uint16 [0, 65535]`.
3. **Recadrage sein natif** (`segment_breast(margin=15)`) : suppression de l’air inutile avec marge `15 px` identique bit-à-bit à `08a/09/10`. **Aucun redimensionnement destructif n’est appliqué sur disque** : les images restent à leur résolution native complète.
4. **Archive unique `outputs/asym/asym_cohort_16bit.zip` (`ZIP_STORED`, sans recompression)** : regroupe 100 % des PNG 16-bit de la cohorte (extraction sélective depuis `08a/09/10` + nouveaux clichés de `png_delta_16bit/`), avec manifeste `asym_cohort_16bit_manifest.json` et vérification d’intégrité (`missing_count == 0`). Les 3 notebooks de runs (`01_run0`, `02_run1`, `03_run2`) extraient uniquement cette archive unique (~`55–65 Go` au lieu de ~`141 Go`) sur le SSD local Colab (`/content/asym_cohort_16bit/`) → **zéro lecture Drive FUSE pendant l’entraînement**.

### 3.2 Étape Online (À la Volée durant l'Entraînement & l'Inférence)
Exécutée à chaque chargement d’examen par `prepare_single_view_16bit` dans un ordre mathématiquement garanti sans fuite de bord noir :

```mermaid
flowchart LR
    A["PNG uint16 natif<br/>(pleine résolution)"] --> B["1. anatomy_pnl (mm)<br/>d_PNL, kv_eroded_mask,<br/>chest_side sur uint16"]
    B --> C["2. Canonisation gauche<br/>FlipH si chest_side=right<br/>(L et R alignés paroi gauche)"]
    C --> D["3. Multi-Window 6 ch f32<br/>Glob16 x3 | CLAHE16 | Dense16 | Glob16<br/>(avant toute rotation)"]
    D --> E["4. Rotation rigide ±5°<br/>(Train seul, synchro anat)"]
    E --> F["5. ResizeShortestEdge isotrope<br/>Train: 640..800 / 1333<br/>Val/Test: 800 / 1333"]
    F --> G["6. Photométrie douce SPM<br/>+ Norm EMBED + Pad x14 air<br/>(kv_eroded_mask = 0 sur pad)"]
```

1. **Géométrie anatomique `PNL` en millimètres (`anatomy_pnl.py`)** :
   - Détection du mamelon (pic du contour antérieur lissé) et du triangle pectoral MLO (transformée de Hough bornée).
   - Calcul de la carte de profondeur physique $d_{\text{PNL}}(y, x) = \frac{\text{px} \times \text{mm\_per\_px}}{100.0}$ en **décimètres** (`0.10 == 1.0 cm`, aligné sur la règle clinique ACR / IARC).
   - Construction de `kv_eroded_mask` qui exclut l’air, la bordure cutanée érodée (`3 %` de $L_{\text{PNL}}$) et le cœur du muscle pectoral MLO.
2. **Canonisation bilatérale paroi à gauche** :
   - Si `chest_side == "right"` (typiquement le sein gauche `L` en convention radiologique), l’image et ses cartes anatomiques subissent un `FlipH` sans perte.
   - Ainsi, **les deux seins `L` et `R` partagent exactement le même repère orienté** (paroi à gauche, mamelon à droite, axe vertical haut → bas), condition nécessaire pour la symétrie des convolutions et l’équivariance `Swap(L ↔ R)`.
3. **Encodage Multi-Window 16-bit en `float32` (parité exacte avec la détection)** :
   - `ch0..2` (`DINOv2`) : fenêtre globale linéaire `(1 %, 99 %)` → normalisée par `mean = 71.4` (`0.280 × 255`), `std = 67.575` (`0.265 × 255`).
   - `ch3` (`SPM`) : **CLAHE 16-bit natif** (`clipLimit = 2.0`, `tile = 8×8`) mettant en relief microcalcifications et spicules.
   - `ch4` (`SPM`) : fenêtre tissu dense `(25 %, 99.5 %)` sur le premier plan mammaire.
   - `ch5` (`SPM`) : fenêtre globale linéaire `(1 %, 99 %)`.
   - `ch3..5` normalisés par `mean = 127.5`, `std = 127.5`.
4. **Augmentations géométriques & multi-échelle à la volée (Train uniquement)** :
   - **`Swap(L ↔ R)` (`p = 0.5`)** : échange les vues `(L_CC, L_MLO) ↔ (R_CC, R_MLO)` ainsi que `(y_left, y_right)`.
   - **Rotation rigide douce (`±5°`)** en `float32` synchronisée avec `d_PNL` et `kv_eroded_mask`.
   - **`ResizeShortestEdge` isotrope multi-échelle** : côté court tiré dans `(640, 672, 704, 736, 768, 800)`, côté long borné à `1333` (`800 / 1333` fixe en Val/Test) → préserve intégralement le ratio anatomique (`dx == dy` en `mm`, aucune distorsion d’aspect).
   - **Jitter photométrique doux (`p = 0.4`, `spm_only`)** : gain `[0.92, 1.08]`, biais `[-6, +6]`, gamma `[0.92, 1.08]`, air masqué strictement à `0.0`.
   - **Padding minimal multiple de `14`** (`0..13 px` en bas et à droite, côté air) avec `kv_eroded_mask = 0.0` sur la zone paddée.
   - **Coordonnée verticale relative $y_{\text{rel}} \in [0, 1]$** normalisée sur l’étendue verticale utile du parenchyme (invariante aux marges de recadrage).

---

## 4. Architecture Détaillée du Modèle (`BilateralAsymmetryNet`)

Implémentation : [`src/asymmetry/bilateral_model.py`](../src/asymmetry/bilateral_model.py)

```mermaid
flowchart TD
    V["4 vues canonisées (L_CC, R_CC, L_MLO, R_MLO)<br/>Image 6 ch (H_pad x W_pad) + d_PNL (mm) + y_rel + kv_mask"]
    BB["Backbone DINOv2 ViT-L/14 NB04 (SHA256 f92392deb26cb5d9)<br/>Combinaison apprise (4 scalaires) couches (5, 11, 17, 23)<br/>Run 0/1: Gelé | Run 2: LoRA blocs 18..23 (r=4, qkv+proj)"]
    E1["Étage 1 — Projection & s14 -> s28 (1 couche)<br/>LN2d(1024) -> Conv1x1(128) -> LN2d -> GELU -> AvgPool2x2"]
    SPM["Lite-SPM 16-bit (Run 0, Run 1 & Run 2, ~155k params)<br/>3 Conv GN+GELU (s2/s4/s8) + MultiScaleSpiculeBlock(128)<br/>Fusion résiduelle: z + gamma_SPM * LiteSPM (gamma_init=0.05)"]
    E2["Étage 2 — Contexte local & Pyramide (Run 1/2)<br/>MultiScaleSpiculeBlock(128) (d=1 & d=2)<br/>Pyramide masquée: s28 (local ~7mm) + s56 (régional ~14mm)"]
    E3["Étage 3 — Cross-Attention Bilatérale Partagée L <-> R (1 couche, 4 têtes)<br/>in_norm -> q_L k_R^T / sqrt(32) - lambda_d |Δd_PNL| - lambda_y |Δy_rel| + M_kv + null_kv<br/>v_proj init I => diff = z_L,n - z_tilde_R : [diff || |diff| || p_null]"]
    E4["Étage 4 — Scorer Local -> Heatmap intrinsèque (2 couches)<br/>Linear(260->64) -> LN -> GELU -> Drop(0.2) -> Linear(64->1)<br/>Fusion w28*A_s28 + w56*Up(A_s56) => Heatmaps (A_L, A_R)"]
    E5["Étage 5 — Agrégation Multi-Vues & Examen<br/>Top-K Mean (K=6) sur kv_mask -> s_L_CC, s_L_MLO, s_R_CC, s_R_MLO<br/>Sein: 0.5*(CC+MLO) + tanh(sp(α_3D))·σ(s_CC)·σ(s_MLO)·exp(-|Δd_peak|/σ)<br/>Examen: LogSumExp_beta(s_L, s_R)"]

    V --> BB --> E1
    V -.->|"ch3..5 (Run 0, 1 & 2)"| SPM --> E1
    E1 --> E2 --> E3 --> E4 --> E5
```

### 4.1 Propriétés Mathématiques Garanties
1. **Zéro `BatchNorm`** : uniquement `LayerNorm`, `LayerNorm2d` et `GroupNorm` → 100 % stable à `B = 1` examen + accumulation de gradient.
2. **Équivariance `L ↔ R` exacte** : la fonction `_one_direction(Q, KV)` est appliquée avec exactement les mêmes poids dans les sens `L → R` et `R → L`, garantissant $|s_L(L, R) - s_R(R, L)| < 10^{-5}$ et $\|A_L(L, R) - A_R(R, L)\|_\infty < 10^{-5}$, **même lorsque les grilles spatiales diffèrent** ($(H_L, W_L) \neq (H_R, W_R)$).
3. **Attention croisée guidée physiquement en `mm` & token poubelle `null_kv`** (`Run 1 & Run 2`) :
   $$\text{logits}_{ij}^{(h)} = \frac{q_L^{(h)}(i)^\top k_R^{(h)}(j)}{\sqrt{32}} - \lambda_d^{(h)} \left|d_{\text{PNL}, L}(i) - d_{\text{PNL}, R}(j)\right| - \lambda_y^{(h)} \left|y_{\text{rel}, L}(i) - y_{\text{rel}, R}(j)\right| + M_{\text{kv}}(j)$$
   - **Pre-`LayerNorm` & `v_proj` identité** : $z_{q,n} = \text{LN}(z_q)$, $z_{k,n} = \text{LN}(z_k)$ et $W_V = I$ à l’initialisation, garantissant un résidu signé exactement nul sur un tissu symétrique sans amplifier le bruit.
   - **Token poubelle `null_kv` invariant en résolution** (`Run 1 & Run 2`, `+260` params) : ajouté après biais anatomique et masque avec compensation de densité de grille $+\log(N_{\text{valid}, k} / 256.0)$ afin de garder $p_{\text{null}}$ invariant entre `s28`/`s56` et `640..800 px` **tout en préservant le rejet géométrique** quand $\Delta d_{\text{PNL}}$ est grand. Le `scorer` reçoit $[d,\; |d|,\; p_{\text{null}}]$ (`260` dims ; `256` en `Run 0`).
   - **Zéro `TokenDropout` destructif sur `z28`** (`token_dropout_prob = 0.0` par défaut ; si réactivé en ablation, le masque agit uniquement sur `m28`).
   - Les 4 têtes sont initialisées de façon échelonnée (`stagger` de `1.3×` à `0.7×` autour de $\lambda_d = 4.5, \lambda_y = 3.0$) via `softplus` afin de couvrir simultanément l’appariement strict (`≤ 1 cm`) et l’appariement tolérant (`2–3 cm`).
4. **Bonus de concordance 3D `CC ↔ MLO` gaté & strictement amplificateur** (`Run 1 & Run 2`) :
   $$b_{3\text{D}}(s) = \tanh\!\big(\text{softplus}(\alpha_{3\text{D}})\big) \cdot \sigma(s_{\text{CC}})\,\sigma(s_{\text{MLO}}) \cdot \exp\!\left(-\frac{\left|d_{\text{peak},\text{CC}} - d_{\text{peak},\text{MLO}}\right|}{\sigma_d}\right)$$
   Initialisé à $\alpha_{3\text{D}} = -2.0$ (`gain ≈ 0.126 > 0`), il ne s’active que lorsque **les deux vues** détectent conjointement une asymétrie à la même profondeur physique `d_PNL` et ne peut jamais devenir une pénalité négative sur un sein sain.
5. **Fonction de perte composite (`BilateralAsymmetryLoss`)** :
   $$\mathcal{L} = \mathcal{L}_{\text{BCE}}(s_{\text{exam}}, y_{\text{exam}}) + 0.75 \cdot \frac{\mathcal{L}_{\text{BCE}}(s_L, y_L) + \mathcal{L}_{\text{BCE}}(s_R, y_R)}{2} + 0.50 \cdot \max\!\big(0,\; 1.0 - (s_{\text{ipsi}} - s_{\text{contra}})\big)$$
   Le terme de *ranking* intra-patiente n’est actif que sur les cancers strictement unilatéraux ($y_L \neq y_R$) et impose au modèle de désigner le bon côté au sein de la même patiente.

### 4.2 Progression des 3 Runs Figés (`notebooks/asym/`)

| Run (`notebooks/asym/`) | Backbone DINOv2 | Couches après DINOv2 | Géométrie & Convolutions | Params entraînables |
|---|---|---|---|---:|
| **`01_run0_baseline_frozen.ipynb`** | NB04 **gelé** (`no_grad`) + **`Lite-SPM`** | **4 couches** + **`Lite-SPM`** (`Proj 1×1`, `1 XAttn`, `MLP 2 couches`) | Même backbone unifié que `Run 1/2`, 1 échelle `s28`, sans `d_PNL`, sans `kv_mask`, sans `null_kv` ni 3D, BCE seule | `~355k` |
| **`02_run1_anat_mm_ms_frozen.ipynb`** | NB04 **gelé** (`no_grad`) + **`Lite-SPM`** | **6 couches** + **`Lite-SPM`** (`4` blocs conv 16-bit) | + `d_PNL (mm)`, `kv_eroded_mask`, pyramide `s28+s56`, concordance `CC↔MLO`, ranking `s_ipsi > s_contra`, hautes fréquences CLAHE 16-bit | `~445k` |
| **`03_run2_anat_mm_spm_lora.ipynb`** | **Même backbone (`DINOv2 + Lite-SPM`) warm-start `Run 1` → + LoRA (`18..23`, `r=4`)** | **6 couches** + **`Lite-SPM`** (identique `Run 1`) | Ablation pure : identique à `Run 1` + adaptation LoRA conservatrice sur les 6 derniers blocs | `~641k` *(0.2 % de DINOv2)* |

---

## 5. Protocole d’Entraînement, Évaluation, Calibration & Déploiement

Implémentation : [`src/asymmetry/train_eval.py`](../src/asymmetry/train_eval.py), [`src/asymmetry/metrics.py`](../src/asymmetry/metrics.py), [`src/asymmetry/inference.py`](../src/asymmetry/inference.py)

### 5.1 Entraînement
- **Micro-batching stratifié (`B = 1` examen, `accum_steps = 12`)** : chaque pas d’optimiseur accumule exactement **`3` cancers + `6` témoins sains 1 an + `3` faux rappels** (`StratifiedAccumulationSampler`).
- **Optimiseur `AdamW` différentiel** : `lr_head = 2e-4` (`1e-4` en `Run 2`), `lr_spm = 1e-4`, `lr_lora = 2e-5`, `weight_decay = 1e-2` (`0.0` sur normes, biais et gates), warmup linéaire (`1` ép.) + cosinus, gradient clipping `max_norm = 1.0`, `bfloat16` + `gradient_checkpointing`.
- **Régularisation & robustesse** : `TrainableEMA` (`decay = 0.995`), `Early Stopping` (`patience = 8`, sélection `model_best.pth` sur `Val AUROC_exam`), sauvegarde atomique crash-safe à chaque époque (`last_checkpoint.pth`, `model_best.pth`, `train_history.jsonl`).

### 5.2 Batterie d'Évaluation & Calibration (Sauvegardée dans `outputs/asym/<run>/`)
- **Discrimination** : AUROC + **IC 95 % bootstrap (1,000×)** et AUPRC pour : Global (`75/25`), Cancer vs Sains 1 an (`N/B`), Cancer vs Faux rappels (`A`), et niveau sein (`2×N` seins).
- **Calibration** : *Temperature Scaling* ajusté strictement sur `Val`, Brier Score, ECE et *Reliability Diagram*.
- **Matrices de confusion (effectifs bruts + `%` normalisés)** à **3 seuils cliniques calibrés sur `Val`** :
  - `youden` ($J = \text{Sens} + \text{Spec} - 1$), `sens90` ($\text{Sens} \ge 90\,\%$), `spec90` ($\text{Spec} \ge 90\,\%$), avec tableau complet (`TN, FP, FN, TP, Sensibilité, Spécificité, PPV, NPV, F1, Balanced Accuracy, Accuracy, MCC`).
- **Métriques anti-biais & sous-groupes** : *Lateralization Accuracy* (`L` vs `R` sur cancers unilatéraux), stress-test **cancers d'intervalle 1 an**, audits par **densité** (`A/B` vs `C/D`), **histologie** (`Invasif` vs `DCIS`), **morphologie** (`Mass / Asymmetry / ArchDistortion / Calcification`), **constructeur** (`Hologic` vs `Non-Hologic`) et **âge** (`<55 / 55–65 / >65`).
- **Test Vierge scellé (CLAIM)** : verrouillé par `RUN_SEALED_TEST = False`, appliquant strictement la température et les seuils figés sur `Val`.

### 5.3 Déploiement (`AsymmetryInferenceEngine`)
Chaque run exporte automatiquement un dossier `deployment_bundle/` autonome et **signé SHA-256** (`model_bundle.pt`, `config.json`, `calibration_val.json`, `bundle_manifest_sha256.json`), rechargeable via `AsymmetryInferenceEngine.from_bundle(..., verify_sha256=True)` avec deux modes d’appel (`predict_from_png_paths` et `predict_from_features`).

---

## 6. Résultats & Analyse *(À compléter après exécution Colab)*

### 6.1 Audit d’Exécution `00_prepare_asym_data.ipynb`
- **Vues décodées (delta 16-bit natif)** : `___ / ___` (`___ %` de succès)
- **Couverture `PixelSpacing` (`mm/px`)** : `___ / ___` vues
- **Temps total de préparation** : `___ min`

### 6.2 Tableau Comparatif d’Ablation sur Validation (`Run 0` vs `Run 1` vs `Run 2`)

| Run | AUROC Global [IC 95 %] | AUROC vs Sains (`N/B`) | AUROC vs Faux Rappels (`A`) | AUROC Sein | AUPRC | Lateralization Acc (`L/R`) | F1 (Youden) | MCC (Youden) | Spec @ Sens≥90 % | Brier / ECE |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Run 0** (`run0_baseline`) | *À remplir* | *À remplir* | *À remplir* | *À remplir* | *À remplir* | *À remplir* | *À remplir* | *À remplir* | *À remplir* | *À remplir* |
| **Run 1** (`run1_anat_mm_ms`) | *À remplir* | *À remplir* | *À remplir* | *À remplir* | *À remplir* | *À remplir* | *À remplir* | *À remplir* | *À remplir* | *À remplir* |
| **Run 2** (`run2_anat_mm_spm_lora`) | *À remplir* | *À remplir* | *À remplir* | *À remplir* | *À remplir* | *À remplir* | *À remplir* | *À remplir* | *À remplir* | *À remplir* |

### 6.3 Matrices de Confusion & Points Opératoires (Meilleur Run — Val)
- **Seuil Youden (`τ = ___`)** : `TN = ___ | FP = ___ | FN = ___ | TP = ___` (`Sens = ___ %`, `Spec = ___ %`, `PPV = ___ %`, `NPV = ___ %`)
- **Seuil Haute Sensibilité (`τ = ___`)** : `TN = ___ | FP = ___ | FN = ___ | TP = ___` (`Sens = ___ %`, `Spec = ___ %`)
- **Seuil Haute Spécificité (`τ = ___`)** : `TN = ___ | FP = ___ | FN = ___ | TP = ___` (`Sens = ___ %`, `Spec = ___ %`)

### 6.4 Audits en Sous-Groupes & Stress-Test Cancers d’Intervalle 1 an
- **Densité** : Seins graisseux (`A/B`) `AUROC = ___` vs Seins denses (`C/D`) `AUROC = ___`
- **Histologie** : Invasif `AUROC = ___` vs DCIS `AUROC = ___`
- **Morphologie** : `Mass = ___` | `Asymmetry = ___` | `ArchDistortion = ___` | `Calcification = ___`
- **Équité / Anti-biais** : Hologic `AUROC = ___` vs Non-Hologic `AUROC = ___` | Âge `<55 / 55–65 / >65` : `___ / ___ / ___`
- **Cancers d’intervalle 1 an (`n = ___`)** : Sensibilité au seuil `Sens90 = ___ %` | au seuil `Youden = ___ %`

### 6.5 Analyse Qualitative des Cartes de Chaleur `L ↔ R` (TP / FN / FP)
- *(À rédiger après inspection de `heatmaps_val_qualitative.png` : précision visuelle de la localisation sur masses/asymétries/calcifications, causes principales des faux négatifs et faux positifs, concordance `|Δd_PNL|` entre `CC` et `MLO`.)*

### 6.6 Évaluation Finale sur Test Vierge Scellé *(Exécution unique après verrouillage)*
- **Modèle retenu** : *À préciser* · **Température figée `Val`** : `T = ___` · **Seuils figés `Val`** : `___`
- **Résultats Test Scellé** : `AUROC Global = ___ [___ - ___]` | `vs Sains = ___` | `vs Faux Rappels = ___` | `Lat Acc = ___ %` | `Spec @ Sens90 = ___ %`
