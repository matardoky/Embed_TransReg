# Asymétrie Bilatérale Mammaire à `t = 0` sur Mammographie 16-bit : Architecture Équivariante, Fondements Mathématiques, Protocole Clinique et Guide Complet pour Nouveaux Arrivants

> **Version technique :** `Embed_TransReg` — branche `main` (commit [`1079e5f`](..)) · **Périmètre :** module indépendant [`src/asymmetry/`](../src/asymmetry/) & [`notebooks/asym/`](../notebooks/asym/) · **Dataset :** EMBED 16-bit FFDM (`8,148` clichés natifs, `2,037` examens 4-vues) · **Conformité :** CLAIM 2020/2024 (*Test Vierge* scellé).  
> **Statut des résultats :** **PRÊT POUR LANCEMENT COLAB** — la **Section 11** est pré-structurée pour accueillir les résultats définitifs de `Run 1`, `Run 2` et `Run 0` dès la fin des entraînements.  
> **Comment lire cet article ?** Aucun prérequis avancé n'est supposé. Chaque concept — même élémentaire (qu'est-ce qu'un *pixel 16-bit*, un *logit*, une *sigmoïde*, une *convolution*, un *patch*, l'*attention*, une *perte*, une *matrice de confusion* ou l'*AUROC* ?) — est expliqué en **trois temps** :
> 1. **Intuition simple** (*avec une image concrète ou une analogie médicale*),
> 2. **Définition mathématique exacte** (*formules et dimensions des tenseurs*),
> 3. **Utilité pratique & risque évité** (*pourquoi ce choix précis existe dans notre code*).

---

## Résumé

Lors d'un dépistage mammographique, un radiologue compare systématiquement le sein gauche (**L**) et le sein droit (**R**) face à face sur les deux incidences standard : **`CC`** (*cranio-caudale*, vue de dessus) et **`MLO`** (*médio-latérale oblique*, vue de profil incliné). Ce réflexe repose sur une vérité biologique simple : **le sein controlatéral est le meilleur témoin normal personnalisé de chaque patiente** (même âge, même génétique, même statut hormonal, même densité mammaire et même appareil de radiographie).

Cet article présente de bout en bout notre module indépendant d'**asymétrie bilatérale à `t = 0`** (`BilateralAsymmetryNet`), conçu pour détecter des lésions malignes **sans aucune boîte englobante (*bounding box*) à l'entraînement** — uniquement à partir du diagnostic histologique final au niveau de l'examen et de chaque sein (`y_exam`, `y_left`, `y_right`). Cette supervision dite *faible* permet de couvrir **toutes les morphologies cancéreuses**, y compris les **calcifications malignes** (1ʳᵉ morphologie de cancer dans EMBED), les masses, les asymétries focales et les distorsions architecturales.

Le système combine :
1. un **backbone unifié `DINOv2 ViT-L/14 NB04` + `Lite-SPM` 16-bit** (commun aux 3 runs d'ablation `Run 0`, `Run 1`, `Run 2`),
2. un **prétraitement physique en millimètres** à résolution native complète (aucun redimensionnement destructif sur disque),
3. une **attention croisée bilatérale strictement équivariante `L ↔ R`** guidée par la profondeur anatomique $d_{\text{PNL}}$, dotée d'un **résidu signé pré-normalisé** et d'un **token de rejet `null_kv`** invariant d'échelle,
4. une **concordance physique 3D `CC ↔ MLO`** strictement amplificatrice et gatée,
5. une **perte composite avec *ranking* intra-patiente** qui annule algébriquement un biais d'âge de **9.3 ans** découvert dans les données,
6. une **explicabilité intrinsèque** produisant directement des **cartes de dissimilarité**, des **contours seuillés calibrés** et des **boîtes ROI**, sans approximation post-hoc de type Grad-CAM.

---

## 0. Petit Guide des Notations & Concepts Élémentaires

Si vous découvrez l'apprentissage profond (*Deep Learning*), gardez ces quelques définitions de poche sous les yeux avant de lire la suite :

| Terme | Définition simple (sans jargon) | Exemple concret dans notre projet |
|---|---|---|
| **Tenseur** | Tableau de nombres à plusieurs dimensions (`1D` vecteur, `2D` image, `3D` empilement d'images/canaux). | Une image 6 canaux de taille $800 \times 1100$ est un tenseur `(6, 800, 1100)`. |
| **Paramètre / Poids** | Nombre appris automatiquement par le réseau pendant l'entraînement pour améliorer ses prédictions. | `Run 1` a **`~629 000`** paramètres entraînables (tête + `Lite-SPM` + normes). |
| **Logit ($s$)** | Score brut réel sorti par un modèle, allant de $-\infty$ à $+\infty$. Plus $s$ est grand, plus le modèle soupçonne un cancer ; $s = 0$ correspond à l'indécision. | $s_{\text{left}} = +2.5$ (suspect), $s_{\text{right}} = -2.0$ (calme). |
| **Sigmoïde ($\sigma$)** | Fonction mathématique $\sigma(x) = \frac{1}{1 + e^{-x}}$ qui écrase n'importe quel score réel dans $[0, 1]$ pour en faire une probabilité (ou une porte d'ouverture entre 0 % et 100 %). | $\sigma(0) = 0.50$, $\sigma(+2.5) = 0.92$, $\sigma(-2.0) = 0.12$. |
| **Softmax** | Version multi-choix de la sigmoïde : transforme un vecteur de scores $(z_1, \dots, z_n)$ en poids positifs dont la somme vaut exactement $1$ ($100\,\%$). $\text{softmax}(z)_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$. | Sert à répartir l'attention d'un patch gauche sur les patchs du sein droit. |
| **Softplus** | Version lisse et strictement positive de $\max(0, x)$ : $\text{softplus}(x) = \ln(1 + e^x) > 0$. | Force les pénalités géométriques $\lambda_d, \lambda_y$ et le bonus 3D à rester $> 0$. |
| **Hyperbolic tangent ($\tanh$)** | Écrase un nombre réel dans $[-1, +1]$ ; appliqué après `softplus`, il borne proprement un gain dans $(0, 1)$. | Borne le bonus 3D `CC ↔ MLO` : $\tanh(\text{softplus}(\alpha_{3\text{D}})) \in (0, 1)$. |
| **Convolution (`Conv2d`)** | Petite loupe glissante (ex. fenêtre $3\times 3$ pixels) qui détecte des motifs locaux (bords, fins spicule, petits grains brillants). | Cœur du module **`Lite-SPM`** qui repère les microcalcifications 16-bit. |
| **Normalisation (`LayerNorm` / `GroupNorm`)** | Recentrer et mettre à l'échelle les nombres ($\frac{x - \mu}{\sigma}$) pour empêcher les calculs d'exploser ou de s'éteindre. | Nous utilisons **exclusivement** `LayerNorm` et `GroupNorm` (jamais `BatchNorm`). |
| **Batch / Accumulation** | Nombre d'exemples traités avant de mettre à jour les poids. | Nous lisons `1` examen à la fois (`B = 1`), puis accumulons `12` examens avant un pas d'optimiseur. |
| **Époque** | Un passage complet du modèle sur les données d'entraînement. | Nos runs durent `10` époques (avec arrêt anticipé si la validation plafonne). |
| **Gradient & *Backpropagation*** | Le gradient indique dans quel sens bouger chaque poids pour réduire l'erreur ; la *backpropagation* calcule ce sens automatiquement à rebours. | Contrôlé par *gradient clipping* (`max_norm = 1.0`) pour éviter les à-coups. |

---

## 1. Motivation Clinique & Positionnement du Module

### 1.1 Pourquoi un module indépendant d'asymétrie bilatérale ?

Notre projet `Embed_TransReg` développe deux approches complémentaires mais **totalement isolées** :

| Critère | Détecteur ipsilatéral (`SymRoI-XAttn`) | **Module d'asymétrie bilatérale (`src/asymmetry/`)** |
|---|---|---|
| **Comparaison anatomique** | Même sein, deux vues : `L_CC ↔ L_MLO` (ou `R_CC ↔ R_MLO`) | **Deux seins face à face : `L_CC ↔ R_CC` et `L_MLO ↔ R_MLO`** |
| **Supervision à l'entraînement** | **Forte** : boîtes englobantes `(x1, y1, x2, y2)` dessinées par des radiologues | **Faible** : diagnostic prouvé par examen et par sein `(y_exam, y_L, y_R)` |
| **Morphologies couvertes** | Lésions focales localisables (`Mass`, `Asymmetry`, `ArchDistortion`) | **Toutes morphologies** : y compris **microcalcifications** et lésions diffuses |
| **Sortie principale** | Boîtes de détection avec score | **Probabilité calibrée + latéralisation `L/R` + carte de chaleur + contours ROI** |
| **Rôle futur en clinique** | Localisation fine | Dépistage/triage global, filet de sécurité anti-FN et **fusion tardive/spatiale** |

**Utilité pratique.** Séparer les deux modules évite toute interférence expérimentale : on prouve d'abord la valeur propre de chaque approche avant d'envisager leur fusion sur un **backbone `DINOv2` partagé** (en clinique, une image ne traversera `DINOv2` qu'une seule fois grâce au mode `predict_from_features`).

### 1.2 Pourquoi éviter *Grad-CAM* et viser une interprétabilité intrinsèque ?

* **Le problème des explications *post-hoc* (type Grad-CAM)** : on entraîne d'abord un réseau « boîte noire » qui rend un score global, puis on tente *après coup* d'estimer quelles zones ont compté via des gradients. Ces cartes sont souvent floues, instables et ne prouvent pas que la zone surlignée a réellement causé la décision.
* **Notre approche *intrinsèque* (*by design*)** : le modèle calcule **d'abord** une note locale d'anomalie $A(h, w)$ pour **chaque petite zone** $(h, w)$ du sein gauche et du sein droit (en la comparant à la zone anatomique en face), puis agrège simplement les `6` notes les plus élevées pour décider. **La carte de chaleur *est* le calcul de décision lui-même.**

---

## 2. Données, Cohorte CLAIM & Lutte Contre les Biais Confondants

Implémentation : [`src/asymmetry/cohort_builder.py`](../src/asymmetry/cohort_builder.py) & [`src/asymmetry/data_prep.py`](../src/asymmetry/data_prep.py) · Notebook : [`notebooks/asym/00_prepare_asym_data.ipynb`](../notebooks/asym/00_prepare_asym_data.ipynb)

### 2.1 Source & Protocole de Qualité CLAIM (Zéro Fuite Patiente)

Le standard **CLAIM** (*Checklist for Artificial Intelligence in Medical Imaging*) impose des règles strictes pour garantir qu'un score d'IA soit scientifiquement honnête :
1. **Zéro fuite patiente** : une même patiente ne doit **jamais** apparaître à la fois dans l'entraînement (`Train`), la validation (`Val`) et le test final (`Test`). Tous les splits respectent exactement le fichier maître `EMBED_patient_splits.json` (`seed = 42`, assertion vérifiée à `0` chevauchement).
2. **Critère 4 vues complètes** : à partir de `EMBED_screening_clean.parquet` (`257,138` lignes, `54,270` examens 2D FFDM *full-field digital mammography*, sans clichés de compression localisée `spot_mag == 0`), seuls les examens disposant des **4 vues** `L_CC, R_CC, L_MLO, R_MLO` sont retenus (`52,035` examens, `95.9 %`).
3. **Test Vierge strictement scellé** : l'entraînement et le choix des hyperparamètres, de la température $T$ et des seuils ne voient **jamais** le split `Test` (verrou `RUN_SEALED_TEST = False` par défaut).

### 2.2 Définition Clinique Exacte des Classes

| Groupe | Règle exacte (`EMBED_screening_clean.parquet`) | Explication simple & Utilité |
|---|---|---|
| **Positifs `t = 0`** (`y_exam = 1`, `y_L, y_R`) | `final_path_severity ∈ {0, 1}` *(0 = cancer invasif, 1 = DCIS / carcinome in situ)* | Preuve histologique finale après rappel et biopsie (+`47` cancers récupérés par rapport à la colonne brute `path_severity` seule). `98.3 %` sont unilatéraux. |
| **Cancers d'intervalle 1 an** (`interval_stress_test`) | `is_interval_cancer_1yr == True` hors `final_path_severity ∈ {0, 1}` | Cancers diagnostiqués *dans l'année* suivant un dépistage jugé normal à `t = 0`. Isolés hors `Train` et hors métriques principales (`24` examens) pour mesurer si notre IA détecte des signes précoces manqués ! |
| **Lésions haut risque** | `final_path_severity == 2` *(ADH, LCIS, borderline)* | Zone grise histologique : **strictement exclues des négatifs** pour éviter d'enseigner au modèle qu'une lésion pré-cancéreuse est « normale ». |
| **Témoins sains confirmés 1 an** (`y = 0`) | `is_confirmed_1yr_healthy == True` sur `L` et `R` **et** `asses ∈ {'N', 'B'}` | Patientes saines vérifiées sur au moins un an de suivi (**1 seul examen max par patiente**, stratifié par densité mammaire `BI-RADS 1–4`). |
| ***Hard negatives* (`asses = 'A'`)** (`y = 0`) | `asses == 'A'` sans cancer, ni intervalle, ni haut risque *(faux rappels et biopsies bénignes)* | Examens **difficiles** ayant déclenché un faux rappel chez le radiologue humain. Indispensables pour apprendre à distinguer une *asymétrie bénigne* d'une *asymétrie maligne* (**1 seul examen max par patiente**). |

### 2.3 Composition Exacte de la Cohorte (*Case-Control* Maîtrisé)

Dans le vrai dépistage, moins de `0.5 %` des mammographies sont cancéreuses. Entraîner un modèle sur `99.5 %` de négatifs noierait le signal ; à l'inverse, un `1:1` artificiel serait trop facile. Nous adoptons un ratio ***case-control* maîtrisé** :

| Split | Cancers `t = 0` *(+ interv. isolés)* | Sains confirmés 1 an (`N/B`) | *Hard negatives* (`A`) | Total `t = 0` | Ratio `pos : neg` |
|---|---:|---:|---:|---:|---:|
| **Train** | `208` *(+19)* | `690` *(66.3 %)* | `350` *(33.7 %)* | **`1,248`** | **`1 : 5`** |
| **Val** | `40` *(+2)* | `240` *(75.0 %)* | `80` *(25.0 %)* | **`360`** | **`1 : 8`** |
| **Test** *(scellé)* | `45` *(+3)* | `270` *(75.0 %)* | `90` *(25.0 %)* | **`405`** | **`1 : 8`** |
| **TOTAL** | **`293`** *(+24)* | **`1,200`** | **`520`** | **`2,013`** *(2,037 avec interv.)* | **`1 : 5.9`** |

*(Les `2,037 × 4 = 8,148` clichés 16-bit natifs sont tous assemblés sans perte dans l'archive unique `outputs/asym/asym_cohort_16bit.zip`, `59.49 Go`, `missing_count = 0` : `5,018` nouveaux PNG delta + `1,378` de `08a/images.zip` + `1,116` de `10/contra_companions` + `348` de `08a/images` + `288` de `09/companions`.)*

### 2.4 Deux Pièges Silencieux Découverts et Neutralisés

1. **Biais d'âge de `9.3 ans` et biais de constructeur** :
   Dans EMBED, les cancers ont un âge médian de **`64.5 ans` (`93.2 %` Hologic)** contre **`60.9 ans` (`89.5 %`)** pour les sains et **`55.2 ans` (`87.2 %`)** pour les faux rappels. Un classifieur naïf pourrait obtenir un faux bon score en se contentant de reconnaître « sein plus âgé » ou « appareil Hologic » !
   * **Parade** : **zéro branche `[CLS]` globale**, **comparaison purement différentielle `L ↔ R`**, ***ranking* intra-patiente** (`s_ipsi > s_contra`) et audit obligatoire par **tranche d'âge** et par **constructeur**.
2. **Déduplication multi-DICOM aveugle aux labels** :
   `45.7 %` des examens ont plusieurs clichés candidats pour une même vue (ex. reprise technique). Choisir le cliché contenant une annotation `n_roi > 0` créerait une fuite d'information (*shortcut*). Notre règle est **100 % aveugle à `n_roi`, `asses` et `path_severity`** : priorité au PNG 16-bit déjà extrait, puis résolution native maximale `(Rows × Columns)`, puis tri lexicographique déterministe.

---

## 3. Prétraitement 16-bit, Géométrie Physique `PNL` & Augmentations

Implémentation : [`src/asymmetry/preprocessing.py`](../src/asymmetry/preprocessing.py)

### 3.1 Pourquoi garder le 16-bit pleine résolution sur disque ?

* **8-bit vs 16-bit** : une photo JPEG classique (8-bit) n'a que $2^8 = 256$ niveaux de gris. Une mammographie numérique DICOM (16-bit) offre jusqu'à $2^{16} = 65\,536$ niveaux de gris — indispensable pour voir de fines microcalcifications dans un tissu mammaire dense et lumineux.
* **Zéro resizing sur disque** : nous ne réduisons jamais les PNG lors de la préparation (`00_prepare_asym_data.ipynb`). Le redimensionnement est fait **à la volée pendant l'entraînement**, ce qui préserve les images originales intactes et permet l'apprentissage **multi-échelle** (`640..800 px`).

### 3.2 Chaîne de transformation *Online* (dans l'ordre exact)

```mermaid
flowchart LR
    A["PNG uint16 natif<br/>(pleine résolution)"] --> B["1. Géométrie PNL (mm)<br/>d_PNL, masque kv_eroded<br/>sur image intacte"]
    B --> C["2. Canonisation gauche<br/>FlipH si paroi à droite<br/>(L et R même repère)"]
    C --> D["3. Multi-Window 6 canaux<br/>Glob16 x3 | CLAHE16 |<br/>Dense16 | Glob16 (f32)"]
    D --> E["4. Rotation ±5°<br/>(Train seul, synchro anat)"]
    E --> F["5. Resize isotrope<br/>Train: 640..800 / 1333<br/>Val/Test: 800 / 1333"]
    F --> G["6. Photométrie SPM<br/>+ Normalisation + Pad x14<br/>(air exact -μ/σ, M_kv=0)"]
```

### 3.3 Géométrie anatomique `PNL` calibrée en millimètres (`d_PNL`, `y_rel`, `M_kv`)

Différents appareils ont des tailles de pixels différentes (`Hologic ≈ 0.065 mm/px`, `GE ≈ 0.094 mm/px`, `Fujifilm = 0.050 mm/px`). Raisonner en *pixels bruts* fausserait la notion de distance entre deux hôpitaux ou entre deux résolutions. Nous utilisons donc la balise DICOM **`PixelSpacing`** pour convertir les distances en **décimètres physiques** (`0.10 ≡ 1.0 cm`) :

$$d_{\text{PNL}}(y, x) = \text{clip}\!\left(\frac{\text{dist}_{\text{px}}\!\big((y,x),\;\text{mamelon}\big) \cdot s_{\text{mm/px}}}{100.0},\; 0,\; 3.0\right)$$

* **`d_PNL`** mesure la profondeur réelle depuis le mamelon le long de la ligne *Posterior Nipple Line* (`PNL`). Un écart $|d_{\text{PNL}, L} - d_{\text{PNL}, R}| = 0.10$ signifie exactement **1 centimètre d'écart anatomique**.
* **`y_rel ∈ [0, 1]`** est la hauteur verticale relative dans le sein (entre le haut et le bas du parenchyme utile), insensible aux marges de recadrage.
* **`kv_eroded_mask` ($M_{\text{kv}} \in \{0, 1\}$)** est un masque binaire valant `1` uniquement sur le **parenchyme mammaire utile** : il met à `0` l'air noir extérieur, une fine bordure cutanée érodée (**`3 %`** de $L_{\text{PNL}}$, où se trouvent des plis et artéfacts de peau) et le cœur du **muscle pectoral en vue `MLO`**.

### 3.4 Canonisation bilatérale « paroi toujours à gauche »

En radiologie, le sein gauche et le sein droit sont disposés en miroir dos à dos. Si la paroi thoracique se trouve à droite (`chest_side == "right"`), nous appliquons un retournement horizontal (`FlipH`) sans perte à l'image **et** à toutes ses cartes anatomiques. **Utilité** : les deux seins partagent exactement le même repère orienté (paroi à gauche, mamelon à droite, haut vers bas), condition sine qua non pour comparer proprement `L` et `R` avec des poids partagés.

### 3.5 Encodage Multi-Window 6 canaux (séparation `DINOv2` vs `Lite-SPM`)

Pour offrir à la fois une vision globale stable et un contraste local ultra-fin, chaque cliché `uint16` produit **6 canaux en `float32`** :

| Canaux | Fenêtrage radiométrique | Normalisation $\frac{x - \mu}{\sigma}$ | Destinataire | Utilité |
|---|---|---|---|:---:|
| `ch0, ch1, ch2` | **`Glob16`** : étirement linéaire entre les percentiles `(1 %, 99 %)` répliqué ×3 | $\mu = 71.4,\; \sigma = 67.575$ | **`DINOv2 NB04`** | Respecte exactement la distribution apprise pendant le pré-entraînement SSL. |
| `ch3` | **`CLAHE16`** (*Contrast Limited Adaptive Histogram Equalization*, `clip=2.0`, tuiles `8×8`) | $\mu = 127.5,\; \sigma = 127.5$ | **`Lite-SPM`** | Fait ressortir les **microcalcifications** et fins **spicules** noyés dans le gris. |
| `ch4` | **`Dense16`** : percentiles `(25 %, 99.5 %)` sur le tissu mammaire | $\mu = 127.5,\; \sigma = 127.5$ | **`Lite-SPM`** | Débouche le contraste interne des **seins denses BI-RADS C/D**. |
| `ch5` | **`Glob16`** linéaire `(1 %, 99 %)` | $\mu = 127.5,\; \sigma = 127.5$ | **`Lite-SPM`** | Fournit un repère de luminosité absolue au CNN. |

### 3.6 Redimensionnement isotrope, augmentations & piège du padding air

* **Redimensionnement isotrope (`ResizeShortestEdge`)** : *isotrope* signifie que la hauteur et la largeur sont multipliées par le **même** facteur d'échelle ($\Delta x = \Delta y$ en `mm`, zéro écrasement ou étirement des formes). En `Train`, le petit côté est tiré aléatoirement dans `(640, 672, 704, 736, 768, 800)` avec grand côté borné à `1333` (**multi-échelle à la volée** pour la robustesse). En `Val/Test`, la taille est fixée à `800 / 1333`.
* **Augmentations (`Train` uniquement)** :
  * **`Swap(L ↔ R)` (`p = 0.5`)** : échange les vues gauches et droites **ainsi que** leurs labels `y_left ↔ y_right`, doublant la symétrie vue à l'entraînement.
  * **Rotation rigide douce (`±5°`)** : appliquée *après* `CLAHE16` (pour ne pas contaminer l'histogramme par du noir) et synchronisée avec `d_PNL` et `M_kv`.
  * **Jitter photométrique (`p = 0.4`, `spm_only`)** : petite variation aléatoire de luminosité/contraste (`gain ∈ [0.92, 1.08]`, `biais ∈ [-6, +6]`, `gamma ∈ [0.92, 1.08]`) sur les canaux `ch3..5` uniquement, avec l'air maintenu à `0.0`.
* **Padding minimal multiple de `14` (air exact $-\mu_c / \sigma_c$)** : un ViT `patch14` découpe l'image en carrés de $14 \times 14$ pixels ; il faut donc ajouter `0..13` pixels en bas et à droite. **Piège subtil corrigé** : après normalisation $\frac{x - \mu}{\sigma}$, la valeur `0.0` représente du **gris moyen** (`71.4` / `127.5`), et non de l'air noir ! Nous paddons donc avec la vraie valeur d'air noir normalisé : **`-1.0566`** sur `ch0..2` et **`-1.0000`** sur `ch3..5`, tout en mettant `M_kv = 0` sur cette marge.

---

## 4. Backbone Unifié (`DINOv2 NB04 + Lite-SPM`) & Adaptation `LoRA`

Implémentation : [`src/asymmetry/bilateral_model.py`](../src/asymmetry/bilateral_model.py)

> **Principe d'ablation propre.** Les **3 runs (`Run 0`, `Run 1`, `Run 2`)** partagent exactement le même backbone unifié **`DINOv2 ViT-L/14 NB04` + `Lite-SPM` 16-bit**. Cela permet de mesurer isolément *(1)* le module d'asymétrie anatomique (`Run 0 → Run 1`), puis *(2)* l'apport de `LoRA` (`Run 1 → Run 2`).

### 4.1 Extraction multi-couches `DINOv2 ViT-L/14`

Un *Vision Transformer* (**ViT**) découpe l'image en *patchs* de $14 \times 14$ pixels (comme des pièces de puzzle), convertit chaque patch en un vecteur de `1024` nombres, puis fait dialoguer tous les patchs à travers `24` couches (*blocs Transformer*). Notre modèle **`NB04`** a été pré-entraîné de façon auto-supervisée (**SSL**) directement sur des mammographies EMBED (sans étiquette).

Au lieu de ne lire que la dernière couche (`23`, très sémantique mais plus floue spatialement), nous fusionnons **4 niveaux** (`5` textures fines, `11` formes locales, `17` structures régionales, `23` sémantique globale) via `4` poids appris :

$$F_{14} = \sum_{k \in \{5, 11, 17, 23\}} \alpha_k \, \Phi_k(X_{\text{DINO}}), \qquad \alpha = \text{softmax}(w_{\text{lvl}}), \quad w_{\text{lvl}}^{(0)} = [0.0,\; 0.1,\; 0.3,\; 0.6]$$

*(Dimensions : $F_{14} \in \mathbb{R}^{1024 \times H_{14} \times W_{14}}$, avec $H_{14} = H_{\text{pad}} / 14$ et $W_{14} = W_{\text{pad}} / 14$.)*

### 4.2 Projection `s14 → s28`, `Lite-SPM` 16-bit & Pyramide Multi-Échelle

1. **Projection & réduction spatiale (`proj`, `133,376` params)** : réduit `1024 → 128` canaux (`LayerNorm2d → Conv1×1 → LayerNorm2d → GELU`) pour éviter le sur-apprentissage sur `208` cancers, puis applique un `AvgPool2d(2×2)` vers le **stride 28** (`1` patch $\approx 7\text{ mm}$ de sein réel).
2. **Module haute fréquence `Lite-SPM` (`258,208` params)** : inspiré de *ViT-Adapter*, c'est un petit CNN parallèle (3 convolutions `stride 2` : `3 → 32 → 64 → 128` avec `GroupNorm` et `GELU`, suivies d'un `MultiScaleSpiculeBlock` à convolutions dilatées `d=1` et `d=2`). Il lit directement $X_{\text{SPM}}$ (`CLAHE16 / Dense16 / Glob16`) et s'additionne de façon résiduelle :
   $$Z_{28}^{\text{fused}} = \text{AvgPool}_{2\times 2}\!\big(\text{Proj}(F_{14})\big) + \gamma_{\text{SPM}} \odot \text{LN}_{2\text{d}}\!\big(\text{LiteSPM}(X_{\text{SPM}})\big)$$
   La porte $\gamma_{\text{SPM}}$ est initialisée à **`0.05`** (très douce au démarrage pour ne pas perturber `DINOv2`, libre de s'ouvrir ensuite si les hautes fréquences aident).
3. **Contexte local `MultiScaleSpiculeBlock` (`164,352` params, `Run 1 & Run 2`)** : combine une convolution normale (`d = 1`, petits grains) et une convolution dilatée (`d = 2`, champ élargi pour spicules/asymétries), afin d'enrichir $Z_{28}$ avant la comparaison bilatérale.
4. **Seconde échelle régionale `s56` masquée (`Run 1 & Run 2`)** : pour capter aussi les **grandes asymétries diffuses** (`~14 mm/patch`), nous construisons $Z_{56}$ par moyenne `2×2` **strictement masquée par $M_{28}$** (`sum(F·M) / sum(M)`) afin que l'air noir extérieur ne dilue jamais la moyenne d'un bord mammaire.

### 4.3 Trois choix d'ingénierie critiques

* **Zéro `BatchNorm` dans tout le réseau** : `BatchNorm` estime moyenne et variance sur un *batch* d'images. Comme nos images ont des tailles différentes et tournent à **`B = 1`**, `BatchNorm` serait instable et bruyant. `LayerNorm` et `GroupNorm` normalisent chaque image indépendamment $\Rightarrow$ **100 % stables à `B = 1`**.
* **Zéro `TokenDropout` sur $Z_{28}$ (`token_dropout_prob = 0.0`)** : éteindre aléatoirement `10 %` des patchs de $Z_{28}$ à `0` avant la comparaison bilatérale creuserait des « trous artificiels » dans le sein sain d'en face — créant de **fausses asymétries**. La régularisation se fait proprement dans le `scorer` (`Dropout(0.20)`). *(Si réactivé en ablation, le code masque uniquement `M_kv` sans jamais altérer $Z_{28}$.)*
* **`LoRA` conservateur (`Run 2` uniquement, `147,456` params)** : *Low-Rank Adaptation* consiste à **laisser figés** les `304 M` poids d'origine de `DINOv2` et à n'entraîner que de minuscules matrices de rang faible $B A$ ($r = 4$, $\alpha = 8$, `dropout = 0.10`) greffées sur `qkv` et `proj` des **6 derniers blocs (`18..23`)**. Cela représente **`~0.25 %`** du ViT, réduit le risque de sur-apprentissage et permet de démarrer proprement par *warm-start* depuis `Run 1` (*principe `LP → FT`*).

---

## 5. Cœur Mathématique : Cross-Attention Bilatérale Équivariante `L ↔ R`

Implémentation : `SharedBilateralCrossAttention` dans [`src/asymmetry/bilateral_model.py`](../src/asymmetry/bilateral_model.py) (`66,573` params en `Run 1/2`, `66,049` en `Run 0`)

```mermaid
flowchart TD
    INL["Patchs sein L : z_L (C, H_L, W_L)<br/>+ cartes d_PNL, y_rel, M_kv"] --> N["Pre-LayerNorm partagée (in_norm)<br/>z_hat_L, z_hat_R"]
    INR["Patchs sein R : z_R (C, H_R, W_R)<br/>+ cartes d_PNL, y_rel, M_kv"] --> N
    N --> QKV["Projections partagées W_Q, W_K, W_V<br/>(4 têtes x 32 dims | init W_V = I)"]
    QKV --> LOG["Logits L -> R :<br/>q_L · k_R^T / sqrt(32)<br/>- λ_d |Δd_PNL| - λ_y |Δy_rel| + M_kv"]
    LOG --> NULL["Ajout 1 colonne Dustbin null_kv<br/>(sans pénalité geom.)<br/>+ log(N_valid_k / 256)"]
    NULL --> SM["Softmax(N_k + 1)<br/>-> poids réels a_ij + poids rejet p_null"]
    SM --> REC["Reconstruction controlatérale :<br/>z_tilde_R = sum(a_ij v_j) + p_null · v_null"]
    REC --> DIFF["Résidu signé exact :<br/>Δ_i = z_hat_L(i) - z_tilde_R(i)<br/>u_i = [ Δ_i || |Δ_i| || p_null_i ] (260 dims)"]
    DIFF --> MLP["Scorer MLP local (260 -> 64 -> 1)<br/>=> Heatmap A_L(h, w)"]
    MLP -.->|"Mêmes poids exacts<br/>dans le sens R -> L"| HR["Heatmap A_R(h, w)"]
```

### 5.1 Intuition radiologique du mécanisme `Q, K, V`

Imaginez un radiologue qui pose le doigt sur un patch précis $i$ du sein gauche (*la **Requête**, Query $Q$*) et demande :
> *« Montrez-moi, dans le sein droit à peu près à la même profondeur au mamelon et à la même hauteur, le tissu qui ressemble le plus à ce patch (*les **Clés**, Keys $K$*), et reconstruisez-moi à quoi ce patch devrait normalement ressembler (*les **Valeurs**, Values $V$*). »*

Si le sein gauche et le sein droit portent tous deux du tissu normal au même endroit, la reconstruction $\tilde{z}_i$ est presque identique à $\hat{z}_{q, i}$ $\Rightarrow$ la différence $\Delta_i = \hat{z}_{q, i} - \tilde{z}_i$ vaut **`0`**. Si le sein gauche contient une tumeur ou une asymétrie absente en face, $\Delta_i$ est **fortement non nul** et s'allume dans la carte de chaleur $A_L$.

### 5.2 Formulation exacte pas à pas

1. **Pre-`LayerNorm` & initialisation identité $W_V^{(0)} = I$** :
   $$\hat{z}_q = \text{LN}(z_q), \quad \hat{z}_k = \text{LN}(z_k), \quad Q = \hat{z}_q W_Q, \quad K = \hat{z}_k W_K, \quad V = \hat{z}_k W_V \;\text{ avec }\; W_V^{(0)} = I$$
   * **Pourquoi est-ce crucial ?** Une version naïve appliquait `LayerNorm` *après* la soustraction (`LN(z_q - recon)`). Sur une zone saine parfaitement symétrique (`diff ≈ 0`), `LayerNorm` divisait le micro-bruit résiduel par son propre écart-type minuscule et le **regonflait à variance `1`**, créant du bruit partout ! En normalisant **avant** la soustraction et en initialisant $W_V^{(0)} = I$, **`diff` vaut mathématiquement `0` (`< 10⁻⁵`) sur tissu symétrique dès l'époque 0**, tout en préservant **signe** (*sur-densité ici* vs *anomalie bénigne en face*) **et amplitude**.

2. **Priors anatomiques physiques $(\lambda_d, \lambda_y)$ échelonnés sur 4 têtes** (`Run 1 & Run 2`) :
   Pour chaque tête $h \in \{0, 1, 2, 3\}$ ($D_h = 128 / 4 = 32$ dimensions), la similarité entre le patch requête $i$ et le patch clé $j$ est pénalisée par leur distance physique :
   $$\ell_{ij}^{(h)} = \frac{q_i^{(h)\top} k_j^{(h)}}{\sqrt{32}} - \lambda_d^{(h)}\!\left|d_{\text{PNL}, q}(i) - d_{\text{PNL}, k}(j)\right| - \lambda_y^{(h)}\!\left|y_{\text{rel}, q}(i) - y_{\text{rel}, k}(j)\right| + M_{\text{kv}}(j)$$
   * **$\lambda_d^{(h)} = \text{softplus}(\theta_d^{(h)}) > 0$** et **$\lambda_y^{(h)} = \text{softplus}(\theta_y^{(h)}) > 0$** sont **appris** pendant l'entraînement et échelonnés dès l'initialisation :
     * **$\lambda_d^{(0)}$ à l'init** : **`[5.85, 4.95, 4.05, 3.15]`** (tête `0` stricte `≤ 1 cm`, tête `3` tolérante `2–3 cm` face aux différences de compression !),
     * **$\lambda_y^{(0)}$ à l'init** : **`[3.60, 3.20, 2.80, 2.40]`** (plus souple verticalement car la compression en `MLO` décale plus en hauteur qu'en profondeur `PNL`).
   * **Masque $M_{\text{kv}}(j)$** : vaut `0` dans le parenchyme utile (`kv_eroded_mask == 1`) et **`-10⁴`** ailleurs (air, peau, pectoral MLO), empêchant le modèle d'aller chercher un « faux homologue » dans le muscle pectoral ou le fond noir.
   * **Précision numérique** : les logits et le `softmax` sont calculés en **`float32`** même sous accélération **`bfloat16`**, évitant les arrondis destructeurs.

3. **Token poubelle appris `null_kv` (*dustbin*, `+260` params) invariant d'échelle** (`Run 1 & Run 2`) :
   * **Problème sans `null_kv`** : le `softmax` force la somme des poids d'attention sur les patchs du sein opposé à valoir `100 %`. Si un bord mammaire ou une grosse tumeur n'a **aucun vrai tissu homologue** en face, le modèle est quand même forcé de la reconstruire sur du tissu inapproprié.
   * **Solution** : on ajoute **1 seul token virtuel apprenable** $(k_{\text{null}}^{(h)}, v_{\text{null}}^{(h)}, b_{\text{null}}^{(h)})$, **sans pénalité anatomique ni masque**, et avec une **compensation de densité de grille** :
     $$\ell_{i, \text{null}}^{(h)} = \frac{q_i^{(h)\top} k_{\text{null}}^{(h)}}{\sqrt{32}} + b_{\text{null}}^{(h)} + \log\!\left(\frac{\max(N_{\text{valid}, k},\; 1)}{256}\right)$$
   * **Pourquoi $+\log(N_{\text{valid}, k} / 256)$ et non $\log Z_{\text{anat}}(i)$ ?**
     * Entre l'échelle `s28` et l'échelle `s56`, le nombre de patchs valides $N_{\text{valid}, k}$ est divisé par **`4`** (`~256 → ~64`). Sans compensation, $p_{\text{null}}$ gonflerait artificiellement d'un facteur `4` à `s56` (et varierait entre `640 px` et `800 px`) ! Ajouter $\log(N_{\text{valid}, k}/256)$ rend $p_{\text{null}}$ **strictement invariant à la résolution** (`p_null ≈ 0.14 %` à l'init avec $b_{\text{null}} = -1.0$ sur tissu aligné).
     * À l'inverse, diviser par la somme anatomique locale $Z_{\text{anat}}(i) = \sum_j e^{-\lambda_d \Delta d_{ij} - \lambda_y \Delta y_{ij}}$ **simplifierait et annulerait la pénalité géométrique** face au token poubelle ! Notre formule **préserve le rejet géométrique** : si un patch est décalé de `5 cm` sans homologue (`Δd_PNL = 0.5`), notre test unitaire confirme que $p_{\text{null}}$ est multiplié par **`~11.5×`** (jusqu'à **`18×`** sur la tête `0`).

4. **Reconstruction, vecteur résiduel signé & score local** :
   $$\big[a_{i, 1..N_k}^{(h)},\; p_{\text{null}, i}^{(h)}\big] = \text{softmax}\!\big([\ell_{i, 1..N_k}^{(h)},\; \ell_{i, \text{null}}^{(h)}]\big), \qquad \tilde{z}_i = \sum_{j=1}^{N_k} a_{ij} v_j + p_{\text{null}, i} v_{\text{null}}$$
   $$\Delta_i = \hat{z}_{q, i} - \tilde{z}_i, \qquad u_i = \big[\Delta_i \;\|\; |\Delta_i| \;\|\; p_{\text{null}, i}\big] \in \mathbb{R}^{260}, \qquad A(i) = \text{MLP}_{260 \to 64 \to 1}(u_i)$$
   * **Pourquoi concaténer $\Delta_i$, $|\Delta_i|$ et $p_{\text{null}, i}$ ?**
     * $\Delta_i$ (`128` dims) conserve le **signe** (*excès ici* vs *excès en face*, élimine les échos fantômes) ;
     * $|\Delta_i|$ (`128` dims) mesure la **magnitude brute** d'asymétrie ;
     * $p_{\text{null}, i}$ (`4` dims, `1` par tête) signale explicitement **« ce patch n'a pas d'homologue en face »**.
     *(En `Run 0`, sans `null_kv`, $u_i = [\Delta_i \| |\Delta_i|] \in \mathbb{R}^{256}$.)*

5. **Fusion multi-échelle (`Run 1 & Run 2`)** :
   On applique la **même** `SharedBilateralCrossAttention` à `s28` (détails fins `~7 mm`) et à `s56` (régions `~14 mm`), on ré-échantillonne `s56` à la taille de `s28`, puis on fusionne :
   $$A_c = w_{28} A_{c, 28} + w_{56}\,\text{Up}(A_{c, 56}), \qquad (w_{28}, w_{56}) = \text{softmax}(\text{scale\_logits}), \quad \text{init } [0.5, 0.0] \Rightarrow [62\,\%, 38\,\%]$$

6. **Équivariance `L ↔ R` exacte par construction** :
   Parce que `L → R` et `R → L` appellent exactement la même fonction $\mathcal{F}$ avec les mêmes poids :
   $$A_L(L, R) \equiv A_R(R, L), \qquad s_L(L, R) \equiv s_R(R, L), \qquad s_{\text{exam}}(L, R) \equiv s_{\text{exam}}(R, L)$$
   à mieux que **`10⁻⁵`**, **même si les deux seins n'ont pas la même taille d'image** ($(H_L, W_L) \neq (H_R, W_R)$).

---

## 6. Agrégation `Top-K`, Concordance Physique 3D `CC ↔ MLO` & Score Examen

À ce stade, nous disposons de **4 cartes de chaleur** : $A_{L,\text{CC}}, A_{R,\text{CC}}, A_{L,\text{MLO}}, A_{R,\text{MLO}}$. Comment passer de ces cartes à **un score par sein**, puis **un score pour l'examen complet** ?

### 6.1 Pooling `Top-K Mean` ($K = 6$) par vue — pourquoi pas moyenne globale ni `max` ?

* **Moyenne globale** : un cancer occupe souvent `< 2 %` du sein. Moyenner sur `300` patchs noierait la tumeur dans `294` patchs sains !
* **`max` pur** : dépend d'un **unique** patch — très sensible à un artéfact ponctuel ou un vaisseau calcifié.
* **Compromis choisi : `Top-K Mean` (`K = 6` patchs à `stride 28`, restreints au masque $M_{\text{kv}} = 1$)** :
  $$s_{c, v} = \frac{1}{K}\sum_{i \in \text{TopK}(A_{c, v})} A_{c, v}(i), \qquad d_{\text{peak}, c, v} = \sum_{i \in \text{TopK}} \text{softmax}\!\big(2\,A_{c, v}\big)_i \, d_{\text{PNL}}(i)$$
  `6` patchs à `s28` couvrent typiquement une zone focale de `1–3 cm` tout en restant différentiables et robustes au bruit ponctuel. En bonus, $d_{\text{peak}, c, v}$ calcule la **profondeur physique (en `dm`) du pic d'asymétrie** sur la vue $v$.

### 6.2 Bonus de concordance physique 3D `CC ↔ MLO` (gaté & strictement positif)

En géométrie mammaire, une **vraie lésion 3D** détectée en `CC` et en `MLO` sur le même sein doit se trouver **à la même distance du mamelon** (`|d_peak_CC - d_peak_MLO|` petit). À l'inverse, deux fausses alarmes dues à des superpositions fortuites tombent rarement à la même profondeur physique.

$$s_c = \frac{s_{c, \text{CC}} + s_{c, \text{MLO}}}{2} + \underbrace{\tanh\!\big(\text{softplus}(\alpha_{3\text{D}})\big)}_{\text{gain } \in (0, 1)} \cdot \underbrace{\sigma(s_{c, \text{CC}})\,\sigma(s_{c, \text{MLO}})}_{\text{porte conjointe } \in (0, 1)} \cdot \underbrace{\exp\!\left(-\frac{|d_{\text{peak}, c, \text{CC}} - d_{\text{peak}, c, \text{MLO}}|}{\sigma_d}\right)}_{\text{proximité 3D } \in (0, 1)}$$

* **$\sigma_d = 0.12$ (`1.2 cm`)** : tolérance physique de concordance entre `CC` et `MLO`.
* **Pourquoi la porte $\sigma(s_{c, \text{CC}})\,\sigma(s_{c, \text{MLO}})$ ?** Sur un sein `100 %` sain ($s_{\text{CC}} = -4, s_{\text{MLO}} = -4$), deux fluctuations de bruit peuvent tomber au hasard à la même profondeur rétro-aréolaire (`Δd ≈ 0`). La porte vaut alors $0.018 \times 0.018 = 0.0003$ et **éteint complètement le bonus** (`< 10⁻³`). Dès que **les deux vues** s'allument, le bonus s'active pleinement !
* **Pourquoi $\tanh(\text{softplus}(\alpha_{3\text{D}}))$ avec $\alpha_{3\text{D}}^{(0)} = -2.0$ ?** Avec `21` seins négatifs pour `3` positifs par fenêtre d'entraînement, un paramètre libre `tanh(alpha_3d)` risquerait de devenir **négatif** (transformant la concordance 3D en pénalité). `softplus` garantit une **amplification strictement positive** ($\approx 0.126$ au départ, bornée dans `(0, 1)`).

### 6.3 Agrégation Examen symétrique (`LogSumExp`)

Une patiente a un cancer si **le sein gauche OU le sein droit** (ou les deux) est atteint :

$$s_{\text{exam}} = \frac{1}{\beta}\Big(\log\!\big(e^{\beta s_L} + e^{\beta s_R}\big) - \log 2\Big), \qquad \beta = \text{softplus}(\theta_\beta) \in [0.5,\; 10.0], \quad \beta^{(0)} \approx 2.13$$

C'est un **compromis lisse et différentiable** entre la moyenne ($\beta \to 0$) et le maximum $\max(s_L, s_R)$ ($\beta \to \infty$), strictement symétrique en `L` et `R` (échanger `L` et `R` ne change jamais $s_{\text{exam}}$).

---

## 7. Fonctions de Perte & Protocole d'Entraînement

Implémentation : `BilateralAsymmetryLoss` dans [`src/asymmetry/bilateral_model.py`](../src/asymmetry/bilateral_model.py) & [`src/asymmetry/train_eval.py`](../src/asymmetry/train_eval.py)

### 7.1 Entropie croisée binaire (*BCE*) & *Label Smoothing*

La perte standard pour une question *Oui / Non* (cancer = `1`, sain = `0`) est la ***Binary Cross-Entropy*** (`BCE`). Avec une prédiction $p = \sigma(s)$ :
$$\mathcal{L}_{\text{BCE}}(s, y;\; w_+) = -\Big[w_+\,\tilde{y}\ln(\sigma(s)) + (1 - \tilde{y})\ln(1 - \sigma(s))\Big]$$
* **$w_+$ (`pos_weight`)** : comme les cancers sont minoritaires, manquer un cancer coûte plus cher que déclencher une fausse alarme ($w_+ = 1.5$ au niveau examen, $w_+ = 2.0$ au niveau sein).
* ***Label Smoothing* ($\varepsilon = 0.02$)** : remplace la cible dure $\{0, 1\}$ par $\tilde{y} = y(1 - \varepsilon) + 0.5\varepsilon \in \{0.01, 0.99\}$. Cela évite que le modèle devienne excessivement sûr de lui (logits qui explosent vers $\pm \infty$) sur `208` cancers.

### 7.2 Perte composite à 3 termes (`BilateralAsymmetryLoss`)

$$\mathcal{L} = \underbrace{\mathcal{L}_{\text{BCE}}(s_{\text{exam}}, y_{\text{exam}};\; 1.5)}_{\text{1. Détecter si la patiente est malade}} + \underbrace{0.75 \cdot \frac{\mathcal{L}_{\text{BCE}}(s_L, y_L;\; 2.0) + \mathcal{L}_{\text{BCE}}(s_R, y_R;\; 2.0)}{2}}_{\text{2. Désigner le(s) sein(s) atteint(s)}} + \underbrace{0.50 \cdot \mathbb{1}_{y_L \neq y_R}\,\max\!\big(0,\; 1.0 - (s_{\text{ipsi}} - s_{\text{contra}})\big)}_{\text{3. Ranking intra-patiente (anti-biais)}}$$

* **Pourquoi le 3ᵉ terme (*Margin Ranking*) est-il brillant contre le biais d'âge ?**
  Supposez qu'un raccourci d'âge ou de constructeur ajoute un biais constant $+b_{\text{âge}}$ aux deux seins de la même femme :
  $$(s_{\text{ipsi}} + b_{\text{âge}}) - (s_{\text{contra}} + b_{\text{âge}}) = s_{\text{ipsi}} - s_{\text{contra}}$$
  **Le biais s'annule exactement !** Sur tout cancer unilatéral ($y_L \neq y_R$, soit `98.3 %` des cancers), le modèle est poussé à donner au sein malade un logit supérieur d'au moins **`1.0`** à celui de son propre sein sain controlatéral. (Désactivé en `Run 0` pour une baseline pure `BCE`.)

### 7.3 Accumulation stratifiée, Optimiseur & Robustesse

* **Accumulation stratifiée exacte (`B = 1`, `accum_steps = 12`)** : chaque mise à jour de poids accumule le gradient de **exactement `3` cancers + `6` témoins sains 1 an + `3` *hard negatives*** (`StratifiedAccumulationSampler`). **Utilité** : zéro fenêtre « sans cancer », variance de gradient effondrée, mémoire GPU très faible (`bfloat16` + *gradient checkpointing*).
* **Optimiseur `AdamW` différentiel** : taux d'apprentissage adaptés à chaque composant (`lr_head = 2e-4` en `Run 0/1`, `1e-4` en `Run 2` ; `lr_spm = 1e-4` / `5e-5` ; `lr_lora = 2e-5`), **`weight_decay = 1e-2`** sur les poids matriciels et **`0.0` (`no_decay`)** sur les normes, biais, gates, `λ`, `α_3D`, `β`, `level_weights`, `scale_logits` et `null_*`.
* **Planificateur Cosine + Warmup** : montée linéaire sur `1` époque (`warmup`), puis décroissance douce en cosinus jusqu'à `5 %` du LR initial ; *gradient clipping* `max_norm = 1.0`.
* **EMA (`TrainableEMA`, `decay = 0.995`)** : moyenne mobile exponentielle des poids entraînables utilisée pour l'évaluation `Val` — lisse les oscillations stochastiques et généralise mieux.
* **`Early Stopping` (`patience = 8`) & reprise crash-safe** : sélection de `model_best.pth` sur **`Val AUROC_exam`**, sauvegarde atomique (fichier temporaire + `os.replace`) à chaque époque de `last_checkpoint.pth`, `model_best.pth` et `train_history.jsonl`.
* **Note importante sur le point d'équilibre de Bayes** : dans une fenêtre d'entraînement (`3` pos : `9` neg, `pos_weight = 1.5`), le logit d'équilibre vaut $\ln\!\big(\frac{1.5 \times 3}{9}\big) = \mathbf{-0.693}$ (`33.3 %`), alors qu'en `Val/Test` (`1:8`), la vraie prévalence donne $\ln(1/8) = \mathbf{-2.079}$ (`11.1 %`). Cela n'affecte **jamais** `AUROC`, `AUPRC` ni `LatAcc`, mais explique pourquoi une calibration de probabilité post-hoc (Section 8.3) est indispensable.

---

## 8. Métriques d'Évaluation, Calibration & Matrices de Confusion

Implémentation : [`src/asymmetry/metrics.py`](../src/asymmetry/metrics.py)

### 8.1 Discrimination (le modèle classe-t-il les cancers avant les non-cancers ?)

| Métrique | Définition simple & Formule | Plage (hasard → parfait) | Utilité clinique |
|---|---|:---:|---|
| **`AUROC`** *(+ IC 95 % bootstrap `1,000×`)* | Probabilité qu'un cancer tiré au hasard ait un score **supérieur** à un non-cancer tiré au hasard (aire sous la courbe ROC *Sensibilité vs `1 − Spécificité`*). | `0.50 → 1.00` | Mesure globale **indépendante du seuil** de décision. L'IC 95 % bootstrap stratifié quantifie l'incertitude statistique (`40` cancers en `Val`). |
| **`AUROC vs Sains (N/B)`** | `AUROC` restreinte aux cancers vs patientes saines confirmées 1 an. | `0.50 → 1.00` | Performance en dépistage standard (*triage facile*). |
| **`AUROC vs Faux rappels (A)`** | `AUROC` restreinte aux cancers vs *hard negatives* (`asses = 'A'`). | `0.50 → 1.00` | **Le vrai juge clinique** : distingue-t-on un vrai cancer d'une asymétrie bénigne rappelée ? |
| **`AUROC niveau sein`** | `AUROC` sur les $2 \times N$ seins (`L` et `R` pris séparément). | `0.50 → 1.00` | Vérifie la qualité de détection individuelle de chaque sein. |
| **`AUPRC`** (*Average Precision*) | Aire sous la courbe *Précision (`PPV`) vs Rappel (`Sensibilité`)*. | `prévalence → 1.00` | Beaucoup plus sévère que l'`AUROC` en cas de **classes déséquilibrées** (`1:8`, prévalence = `0.111`). |

### 8.2 La métrique anti-biais reine : `Lateralization Accuracy`

Sur les cancers strictement unilatéraux ($y_L \neq y_R$), on mesure simplement :
$$\text{LatAcc} = \frac{1}{N_{\text{unilat}}}\sum_{i=1}^{N_{\text{unilat}}} \mathbb{1}\!\Big[\big(s_{\text{ipsi}}^{(i)} - s_{\text{contra}}^{(i)}\big) > 0\Big]$$
**Pourquoi est-elle imbattable ?** Un modèle qui tricherait avec l'âge ou le constructeur obtient `LatAcc = 50 %` (hasard pur !). Un modèle qui lit réellement la lésion sur le bon sein dépasse **`80–90 %`**.

### 8.3 Calibration des probabilités (`Temperature Scaling`, `Brier`, `ECE`)

Un modèle peut bien *classer* (`AUROC = 0.85`) tout en donnant de *mauvaises probabilités* (ex. prédire `90 %` de risque sur un examen qui n'a en réalité que `40 %` de risque).

* ***Temperature Scaling*** : ajuste **un seul scalaire $T > 0$** sur `Val` en minimisant la perte NLL binaire (*negative log-likelihood*) par recherche dorée déterministe :
  $$p_{\text{calib}} = \sigma\!\left(\frac{s}{T}\right)$$
  Si $T > 1$, le modèle était trop confiant (on adoucit) ; si $T < 1$, il était trop timide (on accentue). *Sans modifier l'`AUROC`.* *(Remarque : en présence d'un décalage constant de prévalence Train `33.3 %` vs Val `11.1 %`, un **Platt Scaling** $\sigma((s - b)/T)$ ajoutant 1 biais $b$ pourra aussi être comparé en post-traitement sur `val_predictions.parquet`.)*
* **`Brier Score`** : erreur quadratique moyenne des probabilités : $\frac{1}{N}\sum_i (p_i - y_i)^2$ (`0.00` = parfait).
* **`ECE`** (*Expected Calibration Error*, 10 bins) : écart moyen pondéré entre probabilité annoncée et taux réel de cancer observé dans chaque tranche (`0.00` = parfait) — visualisé par le ***Reliability Diagram***.

### 8.4 Matrices de confusion & 3 seuils cliniques calibrés sur `Val`

Pour prendre une décision concrète (*Rappeler* vs *Rassurer*), il faut fixer un **seuil** $\tau \in [0, 1]$ sur $p_{\text{calib}}$. Chaque prédiction tombe dans l'une des **4 cases** :

* **`TP`** (*True Positive* / Vrai Positif) : cancer correctement alerté.
* **`FN`** (*False Negative* / Faux Négatif) : cancer **manqué** (le plus dangereux).
* **`TN`** (*True Negative* / Vrai Négatif) : femme saine correctement rassurée.
* **`FP`** (*False Positive* / Faux Positif) : fausse alarme (anxiété / examen complémentaire inutile).

À partir de `(TN, FP, FN, TP)`, nous rapportons toutes les métriques standards :
$$\text{Sensibilité} = \frac{TP}{TP + FN}, \quad \text{Spécificité} = \frac{TN}{TN + FP}, \quad \text{PPV} = \frac{TP}{TP + FP}, \quad \text{NPV} = \frac{TN}{TN + FN}$$
$$F_1 = \frac{2 \cdot \text{PPV} \cdot \text{Sens}}{\text{PPV} + \text{Sens}}, \quad \text{BalAcc} = \frac{\text{Sens} + \text{Spec}}{2}, \quad \text{MCC} = \frac{TP \cdot TN - FP \cdot FN}{\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}}$$
*(Le **`MCC`**, *Matthews Correlation Coefficient* $\in [-1, +1]$, est la métrique binaire la plus honnête en classe déséquilibrée : `0` = hasard, `+1` = parfait.)*

Nous publions systématiquement **3 matrices de confusion** correspondant à 3 usages médicaux distincts (calibrés strictement sur `Val`, puis figés sur `Test`) :
1. **`youden`** : maximise l'indice $J = \text{Sensibilité} + \text{Spécificité} - 1$ *(compromis équilibré)*.
2. **`sens90`** : seuil le plus élevé garantissant **`Sensibilité ≥ 90 %`** *(mode dépistage / filet de sécurité : ne manquer presque aucun cancer)*.
3. **`spec90`** : seuil le plus bas garantissant **`Spécificité ≥ 90 %`** *(mode haute précision : limiter drastiquement les faux rappels)*.

### 8.5 Audits en sous-groupes & Stress-test Cancers d'intervalle

Chaque évaluation découpe automatiquement les performances selon :
* **Densité mammaire** : seins graisseux (`A/B`) vs seins denses (`C/D`),
* **Histologie** : cancer invasif vs `DCIS` (*in situ*),
* **Morphologie principale** : `Mass` / `Asymmetry` / `ArchDistortion` / `Calcification`,
* **Équité & anti-biais** : `Hologic` vs `Non-Hologic`, tranches d'âge `<55` / `55–65` / `>65`,
* **Stress-test cancers d'intervalle 1 an** : sensibilité aux seuils `youden`, `sens90`, `spec90` sur les `24` examens manqués en dépistage à `t = 0`.

---

## 9. Explicabilité Intrinsèque, Contours Seuillés & Post-Traitement

Implémentation : `extract_asymmetry_regions`, `plot_bilateral_heatmaps_300dpi`, `plot_exam_threshold_contours_300dpi` dans [`src/asymmetry/metrics.py`](../src/asymmetry/metrics.py) + **Étape 8** des notebooks `Run 0 / 1 / 2`.

1. **Échelle bilatérale partagée `(L, R)`** :
   Sur `heatmaps_val_qualitative.png`, chaque paire `(L_CC, R_CC)` et `(L_MLO, R_MLO)` partage les **mêmes bornes `[5 %, 99.5 %]`**. Si l'on normalisait chaque sein indépendamment, un sein droit parfaitement sain à `-2.5 ± 0.1` apparaîtrait en **rouge vif** ! L'échelle partagée garantit que le sein atteint s'allume et le sein sain reste froid.
2. **Seuillage & extraction de contours ROI (`extract_asymmetry_regions`)** :
   * **Mode `"prob"` (défaut recommandé)** : applique $\sigma(\text{heatmap} / T)$ avec la température $T$ calibrée sur `Val`, puis extrait les contours OpenCV au-dessus des seuils choisis (ex. `0.50` jaune, `0.75` cyan, avec croix blanche au barycentre du pic). **Avantage clé** : sur un sein sain, **aucun faux contour fantôme n'apparaît**.
   * **Modes `"relative"`** (échelle partagée `L/R` dans `[0, 1]`) et **`"logit"`** (brut) : utiles pour l'exploration fine.
   * Chaque région extraite fournit : **polygone `contour_xy`**, **boîte englobante `bbox_xyxy`**, **surface (`%` du sein)**, **`peak_score`**, **`mean_score`** et **`peak_xy`**. Les micro-bruits (`< 0.2 %` de la surface du sein) sont filtrés.
3. **Étape 8 interactive dans chaque notebook** : permet après entraînement (sans relancer de GPU) de choisir `CASE_MODE` (`top_tp`, `top_fn`, `top_fp`, `index`), `CONTOUR_THRESHOLDS`, `CONTOUR_MODE` et `DRAW_BBOXES`, de visualiser le balayage multi-seuils sur les 4 vues et d'afficher le tableau exact des ROI extraites.
4. **Diagnostics v2 & leviers de post-traitement sans ré-entraîner** :
   `train_history.jsonl` journalise à chaque époque `train_loss_exam/side/rank`, `level_weights`, `scale_weights`, `lambda_d_heads`, `lambda_y_heads`, `null_bias_heads`, `bonus_3d`, `spm_gate_abs_mean`, `exam_lse_beta`, `lr_head` et `lr_lora`.
   `val_predictions.parquet` sauvegarde par examen les **14 signaux détaillés** (`logit_{L,R}_{CC,MLO}`, `d_peak_*`, `p_null_*`, `conc_bonus_*`), alimentant automatiquement `val_metrics.json["v2_diagnostics"]` :
   * **`view_postproc_ablation`** : compare `CC` seul, `MLO` seul, `mean`, `max` et `LogSumExp` ;
   * **`concordance_3d_audit`** : médiane `|Δd_PNL|` en `mm` et `conc_bonus` (sein atteint vs controlatéral vs sains) ;
   * **`null_token_audit`** : `p_null` moyen (sein atteint vs controlatéral vs sains).

---

## 10. Protocole d'Ablation (`Run 0 / 1 / 2`), Vérification & Déploiement

### 10.1 Matrice d'ablation propre (backbone unifié `DINOv2 + Lite-SPM`)

| Run (`notebooks/asym/`) | Backbone | Module d'asymétrie | `LoRA (18..23, r=4)` | Params entraînables | Question scientifique isolée |
|---|---|---|:---:|---:|---|
| **`Run 0`** (`run0_baseline`) | `DINOv2` gelé + `Lite-SPM` | Naïf (`s28`, sans `d_PNL`, `kv_mask`, `null_kv`, 3D, ni ranking) | ❌ Non | `~464k` *(+ `2k` `model.norm`)* | Baseline de référence à backbone identique |
| **`Run 1`** (`run1_anat_mm_ms`) | `DINOv2` gelé + `Lite-SPM` | **Complet** (`d_PNL mm`, `kv_mask`, `null_kv`, `Spicule`, `s28+s56`, 3D, ranking) | ❌ Non | `~629k` *(+ `2k` `model.norm`)* | **Apport pur du module d'asymétrie anatomique** (`Run 0 → Run 1`) |
| **`Run 2`** (`run2_anat_mm_spm_lora`) | `DINOv2 + Lite-SPM` *(warm-start `Run 1`)* | **Complet** (100 % identique à `Run 1`) | ✅ Oui | `~776k` *(`~0.25 %` ViT-L)* | **Apport pur de `LoRA`** (`Run 1 → Run 2`) |

*(Si `Run 2` surpasse nettement `Run 1`, un `Run 0b` = `Run 0` + warm-start `LoRA` pourra compléter le plan `2 × 2`. Ordre recommandé sur Colab : **`Run 1` $\rightarrow$ puis `Run 2`**, et `Run 0` ensuite.)*

### 10.2 Suite de **24 tests automatisés** ([`tests/test_asymmetry.py`](../tests/test_asymmetry.py))

Avant tout lancement GPU, **`24 / 24` tests unitaires et d'intégration (`0 failed, 0 warnings`)** valident mathématiquement le pipeline :
* **Cohorte & données** : `0` fuite patiente, `max 1` examen/patiente négative, exclusion `path_severity == 2`, séparation `interval_stress_test`, déduplication aveugle à `n_roi`, assemblage idempotent `ZIP_STORED` et `fail-fast`.
* **Prétraitement** : isotropie `ResizeShortestEdge`, canonisation gauche, rotation + photométrie, **padding air exact `-mean/std`**, synchronisation `Swap(L ↔ R)` images & labels.
* **Invariants mathématiques du modèle** : zéro `BatchNorm`, **équivariance `L ↔ R` `< 10⁻⁵`** sur grilles de tailles différentes, **résidu signé nul `< 10⁻⁵`** dès l'init sur vues identiques, **invariance densité `s28` vs `s56`** de `null_kv`, **rejet géométrique `~11.5×`** sous `Δd_PNL = 5 cm`, stabilité `float32 / bfloat16` sur masques extrêmes (`1` seul pixel ou `0` pixel), direction exacte des gradients de `BilateralAsymmetryLoss`, non-négativité et extinction du bonus 3D sur sein sain, et **warm-start bit-à-bit `Run 1 → Run 2`**.
* **Entraînement, métriques & déploiement** : reprise crash-safe, `lr_head` vs `lr_lora`, télémétrie v2 (`train_history.jsonl`, `14` colonnes parquet, `v2_diagnostics`), calibration, matrices 3 seuils, isolation `interval_stress_test`, Test scellé figé, extraction de contours (`0` faux contour sur sein sain), parité exacte `predict_from_features`, **bundle SHA-256** et validation `nbformat v4 + AST` des 4 notebooks.

### 10.3 Déploiement clinique (`AsymmetryInferenceEngine`, SHA-256)

Chaque run exporte automatiquement dans `deployment_bundle/` un paquet autonome et **signé cryptographiquement SHA-256** (`model_bundle.pt`, `config.json`, `calibration_val.json`, `bundle_manifest_sha256.json`), vérifié au rechargement (`verify_sha256=True`). Il expose deux modes d'appel :
1. **`predict_from_png_paths(...)`** : exécution autonome depuis 4 fichiers PNG 16-bit natifs ;
2. **`predict_from_features(...)`** : exécution légère sur des grilles `DINOv2` déjà extraites (**backbone unique partagé avec le détecteur**).

---

## 11. Résultats & Analyse *(À compléter après exécution Colab)*

### 11.1 Tableau Comparatif d'Ablation sur Validation (`Run 0` vs `Run 1` vs `Run 2`)

| Run | AUROC Global [IC 95 %] | AUROC vs Sains (`N/B`) | AUROC vs Faux rappels (`A`) | AUROC Sein | AUPRC | `Lat_Acc` (`L/R`) | F1 (`Youden`) | MCC (`Youden`) | Spec @ `Sens≥90%` | Brier / ECE |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Run 0** (`run0_baseline`) | *À remplir* | *À remplir* | *À remplir* | *À remplir* | *À remplir* | *À remplir* | *À remplir* | *À remplir* | *À remplir* | *À remplir* |
| **Run 1** (`run1_anat_mm_ms`) | *À remplir* | *À remplir* | *À remplir* | *À remplir* | *À remplir* | *À remplir* | *À remplir* | *À remplir* | *À remplir* | *À remplir* |
| **Run 2** (`run2_anat_mm_spm_lora`) | *À remplir* | *À remplir* | *À remplir* | *À remplir* | *À remplir* | *À remplir* | *À remplir* | *À remplir* | *À remplir* | *À remplir* |

### 11.2 Matrices de Confusion & Points Opératoires (Meilleur Run — Val)
* **`youden` (`τ = ___`)** : `TN = ___ | FP = ___ | FN = ___ | TP = ___` (`Sens = ___%`, `Spec = ___%`, `PPV = ___%`, `NPV = ___%`, `MCC = ___`)
* **`sens90` (`τ = ___`)** : `TN = ___ | FP = ___ | FN = ___ | TP = ___` (`Sens = ___%`, `Spec = ___%`)
* **`spec90` (`τ = ___`)** : `TN = ___ | FP = ___ | FN = ___ | TP = ___` (`Sens = ___%`, `Spec = ___%`)

### 11.3 Diagnostics Internes v2, Sous-Groupes & Stress-Test Intervalle
* **Couches DINOv2 (`5, 11, 17, 23`)** : `level_weights = [___, ___, ___, ___]`
* **Balance multi-échelle (`s28 / s56`)** : `[___, ___]` · **`spm_gate_abs_mean`** : `___` · **`bonus_3d`** : `___` · **`exam_lse_beta`** : `___`
* **Têtes physiques** : `λ_d = [___, ___, ___, ___]` · `λ_y = [___, ___, ___, ___]` · `null_bias = [___, ___, ___, ___]`
* **Ablation post-proc des vues** : `CC = ___` | `MLO = ___` | `mean = ___` | `max = ___` | `LSE = ___`
* **Audit `|Δd_PNL|` (mm) & `p_null`** : `Pos ipsi = ___ / ___` | `Pos contra = ___ / ___` | `Neg = ___ / ___`
* **Sous-groupes** : `A/B = ___` vs `C/D = ___` | `Invasif = ___` vs `DCIS = ___` | `Mass / Asym / Arch / Calc = ___` | `Hologic = ___` vs `Non-Hologic = ___` | `Âge <55 / 55–65 / >65 = ___`
* **Cancers d'intervalle 1 an (`n = 24`, dont `2` Val / `3` Test)** : `Sens@Sens90 = ___%` | `Sens@Youden = ___%`

### 11.4 Inspection Qualitative (`heatmaps_val_qualitative.png` & Étape 8) + Test Vierge Scellé
* *(Analyse des `TP / FN / FP`, précision des contours ROI, causes d'échecs, puis verrouillage unique `RUN_SEALED_TEST = True` avec $T$ et seuils figés sur `Val`.)*

---

## 12. Limites Connues, Pistes v2 & Références

### 12.1 Limites assumées & pistes d'évolution v2
1. **`Top-K` fixe (`K = 6`) vs microcalcifications ponctuelles** : sur une micro-grappe (`1–2` patchs à `s28`), `K = 6` peut légèrement diluer le pic — l'audit `primary_morphology` dira s'il faut tester `K = 3..4` ou `LogSumExp` en v2.
2. **Précision asymétrique `d_PNL (mm)` vs `y_rel`** : `y_rel` reste sensible à la compression en `MLO` ; l'analyse finale des `λ_d, λ_y` appris guidera son affinage.
3. **Calibration *Temperature* vs *Platt Scaling*** : si le *Reliability Diagram* reflète le décalage de prévalence Train (`33.3 %`) / Val (`11.1 %`), un simple biais $b$ (`Platt Scaling`) sera évalué sur `val_predictions.parquet`.
4. **Validation *Pointing Game* / *Energy-in-BBox*** : mesurer sur les examens `Val` annotés si le pic et les contours extraits tombent bien dans les *bounding boxes* réelles (alors qu'aucune boîte n'a été vue en entraînement !).
5. **Fusion avec `SymRoI-XAttn`** : *late fusion* des scores et filtrage spatial des boîtes candidates du détecteur par la heatmap d'asymétrie `A_L / A_R` (sur un backbone `DINOv2` unique partagé).

### 12.2 Références clés
* Mongan, Moy & Kahn (2020) — **CLAIM** : *Checklist for Artificial Intelligence in Medical Imaging* (*Radiology: AI*).
* Jeong et al. (2023) — **EMBED** : *The EMory BrEast imaging Dataset* (*Radiology: AI*).
* Oquab et al. (2023) — **DINOv2** : *Learning Robust Visual Features without Supervision*.
* Chen et al. (2023) — **ViT-Adapter / Spatial Prior Module (`SPM`)** : enrichissement haute fréquence par CNN parallèle pour Vision Transformer.
* Hu et al. (2022) — **LoRA** : *Low-Rank Adaptation of Large Language Models* (adapté aux blocs attention `qkv/proj` de `DINOv2`).
* Guo et al. (2017) — **Temperature Scaling** : *On Calibration of Modern Neural Networks* (ICML).
* Loshchilov & Hutter (2019) — **AdamW** : *Decoupled Weight Decay Regularization* (ICLR).

---

## Annexe A — Glossaire Complet des Symboles & Acronymes

| Symbole / Acronyme | Signification |
|---|---|
| **`FFDM`** | *Full-Field Digital Mammography* : mammographie numérique plein champ 2D (non localisée). |
| **`CC` / `MLO`** | Incidences *cranio-caudale* (vue de dessus) et *médio-latérale oblique* (profil incliné). |
| **`BI-RADS`** | Échelle clinique standardisée décrivant la densité mammaire (`1/A` graisseux → `4/D` très dense) et la suspicion (`asses`). |
| **`DCIS` / `ADH` / `LCIS`** | Carcinome canalaire *in situ* (`path_severity=1`, inclus positif) vs lésions haut risque non invasives (`path_severity=2`, exclues des négatifs). |
| **`PNL` / $d_{\text{PNL}}$** | *Posterior Nipple Line* : distance anatomique physique du mamelon vers la paroi thoracique (`0.10 dm = 1 cm`). |
| **`CLAHE`** | Amélioration adaptative du contraste local préservant le 16-bit sans saturer les zones déjà lumineuses. |
| **$M_{\text{kv}}$** | Masque binaire du parenchyme utile (`1` = tissu analysé ; `0` = air, peau érodée `3 %`, pectoral MLO, padding). |
| **$\lambda_d^{(h)}, \lambda_y^{(h)}$** | Pénalités géométriques apprises (`> 0`) par tête d'attention selon les écarts en profondeur (`d_PNL`) et hauteur (`y_rel`). |
| **`null_kv` / $p_{\text{null}}$** | Token poubelle appris absorbant les patchs sans homologue en face ; $p_{\text{null}} \in [0, 1]$ est sa probabilité d'activation. |
| **$\Delta_i$** | Résidu signé $\hat{z}_{q, i} - \tilde{z}_i$ entre le patch observé et sa reconstruction controlatérale. |
| **$A_L, A_R$** | Cartes de chaleur intrinsèques (logits locaux de dissimilarité) pour les seins gauche et droit. |
| **$\alpha_{3\text{D}}, \sigma_d$** | Paramètre et écart-type physique (`1.2 cm`) contrôlant le bonus de concordance 3D `CC ↔ MLO`. |
| **$\beta$** | Température du *LogSumExp* agrégeant $s_L$ et $s_R$ en $s_{\text{exam}}$. |
| **$T$ / $\tau$** | Température de calibration (*Temperature Scaling*) et seuil de décision / contour. |
| **`ECE` / `MCC`** | *Expected Calibration Error* (qualité des probabilités) / *Matthews Correlation Coefficient* (qualité binaire déséquilibrée). |
| **`EMA`** | *Exponential Moving Average* : moyenne mobile lissée des poids pour mieux généraliser en `Val/Test`. |
| **`SHA-256`** | Empreinte cryptographique garantissant qu'aucun fichier du modèle déployé n'a été altéré ou corrompu. |
