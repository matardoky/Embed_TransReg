# [Archive] Architecture `EC-CrossSE` v2 + `08f v3` : Détection Bi-Vues Ipsilatérale (`CC ↔ MLO`) de Lésions Mammaires par Contraste Épipolaire en Mammographie 16-bit

> **Archive de référence :** Ce document décrit la baseline précédente **`EC-CrossSE` v2** (couplage au niveau FPN `p4/p5`) et conserve ses résultats complets sur *Test Vierge* pour comparabilité. La branche `main` implémente désormais l'architecture successeure **`SymRoI-XAttn`** (cross-attention symétrique au niveau RoI `s2/s3` sur `CascadeROIHeads` natif Detectron2 ; voir [`README.md`](../README.md)).
>
> **Version technique :** `Embed_TransReg` — commit [`a8793d1`](..) · **Protocole :** `LP-FT 2+12` (14 époques, comparaison 1:1 avec `08f v3`) · **Dataset :** EMBED `1class_focal` (`NB 08b` + `NB 04`) · **Conformité :** CLAIM 2020/2024 (*Test Vierge* scellé).  
> **Note de lecture :** Chaque brique est présentée en **double niveau** — *(i)* l’**intuition clinique et visuelle** (compréhensible sans bagage mathématique), suivie *(ii)* de la **formulation exacte et des dimensions des tenseurs** (reproductibilité totale).  
> **Statut des résultats :** **COMPLET** — tous les tableaux de la Section 7 intègrent les résultats définitifs du run `LP-FT 2+12` (`model_best.pth @ ep 12.50`, `step 3090`), incluant le diagnostic causal `Val`, le *Test Vierge* `Single-Pass`, le **`6× TTA-WBF`**, l’alignement logit `δ_CD` et la calibration `Platt` par densité.

---

## Résumé

En mammographie de dépistage, un modèle mono-vue atteint rapidement un plafond physique dans les seins denses (BI-RADS `C/D`), où le tissu fibroglandulaire normal masque les lésions et crée de nombreux faux positifs. Sur notre référence mono-vue **`08f v3`** (`DINOv2-ViT-L/14 + LoRA + SPM v3 + Cascade R-CNN 16-bit`), évaluée sur `702` clichés du *Test Vierge* (`1class_focal`, `663` lésions, `49` cancers), l’amélioration de l’inférence (`Single-Pass → 6× TTA-WBF`) porte le `FROC Mean` de `63.35 %` à `66.11 %`, mais **creuse encore l’écart** entre seins non denses (`A/B : 70.83 %`, `Can@1FP = 70.59 %`) et seins denses (`C/D : 59.85 %`, `Can@1FP = 40.62 %`, soit **`-10.98 pts FROC`** et **`-29.97 pts Can@1FP`**).

Cet article décrit de façon exhaustive l’architecture bi-vues ipsilatérale **`EC-CrossSE` v2** (*Epipolar Contrastive Cross-View Squeeze-and-Excitation*), conçue pour reproduire le raisonnement du radiologue entre l’incidence cranio-caudale (`CC`) et l’incidence médio-latérale oblique (`MLO`) du même sein. Un pont symétrique **`EC-CrossSE`**, inséré dans la pyramide `FPN (p4, p5)` **avant le RPN**, confronte les caractéristiques de chaque pixel cible aux tokens de la vue compagne situés **dans la même bande épipolaire** (`PNL`, *Posterior Nipple Line*) tout en **soustrayant le fond dense hors bande** ($D_{\text{geo}} \ge 2\sigma$). Grâce à une fusion **100 % cross-view** (sans raccourci mono-vue), une `LayerNorm` calculée uniquement sur le parenchyme, une recalibration *Hadamard Cross-SE* rescalée par tête et une initialisation **`ZeroConv`** ($W=0, b=0$), le réseau reste strictement neutre à l’itération 0 et apprend de bout en bout à partir des seules pertes de détection (`RPN + Cascade R-CNN`), sous un protocole **LP-FT `2+12` époques** strictement identique à `08f v3`.

**Principaux résultats.** Sur `Val`, le diagnostic causal valide nettement la contribution bi-vues : **`Bridge ON` (`49.21 %`) > `Bridge OFF` (`47.56 %`, `+1.65 pt`) > `Shuffled Companion` (`46.18 %`, `+3.03 pts` de gain causal)**. Sur *Test Vierge*, **`EC-CrossSE` v2 + `6× TTA-WBF`** (`WBF_IoU = 0.35`) surpasse `08f v3 + 6× TTA-WBF` sur **toutes** les métriques : **`FROC Mean = 67.87 %`** (`68.07 %` avec Platt, **`+1.96 pt`**), **`AP50 = 33.79 %`** (`34.00 %` avec Platt, **`+2.05 pts`**), **`AP25 = 53.55 %`** (`+1.91 pt`), **`Select = 55.94 %`** (`56.15 %` avec Platt, **`+1.99 pt`**), **`CanFROC = 55.10 %`** (**`57.82 %`** avec `δ_CD = +0.15`, **`+7.48 pts`**), **`Can@1FP = 53.06 %`** (**`57.14 %`** avec `δ_CD`, **`+10.20 pts`**) et **`C/D Can@1FP = 50.00 %`** (`+9.38 pts` vs `40.62 %` en `TTA`, et **`56.25 %`** en Single-Pass vs `37.50 %`). Le rappel plafond Stage 1 (`IoU ≥ 0.20`) atteint **`96.83 %`** (`642/663` lésions).

---

## 1. Introduction et Motivation Clinique

### 1.1 Pourquoi un détecteur mono-vue plafonne-t-il en sein dense ?

**Intuition clinique.** Lorsqu’un radiologue lit une mammographie, il ne pose jamais son verdict sur une seule image : lorsqu’une opacité douteuse apparaît en vue `CC`, il mesure mentalement sa **distance au mamelon** et vérifie immédiatement dans la vue `MLO` du même sein si une structure correspondante se trouve **à la même profondeur** (*Posterior Nipple Line*, `PNL`). Une vraie lésion focale tridimensionnelle apparaît sur les deux vues au même rayon anatomique ; une superposition fortuite de tissu dense normal disparaît généralement ou ressemble indistinctement à l’ensemble du parenchyme voisin.

Notre baseline mono-vue verrouillée **`08f v3`** confirme quantitativement cette limite physique :

| Configuration `08f v3` (*Test Vierge*, `702` clichés) | FROC Global | A/B (Non-Dense) | C/D (Dense) | Écart C/D − A/B | Can@1FP (A/B vs C/D) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Single-Pass (`800×1333`, `NMS = 0.30`) | `63.35 %` | `67.69 %` | `58.42 %` | `-9.27 pts` | `64.71 %` vs `37.50 %` (**`-27.21 pts`**) |
| `6× TTA-WBF` (`WBF_IoU = 0.40`) | `66.11 %` | `70.83 %` | `59.85 %` | **`-10.98 pts`** | `70.59 %` vs `40.62 %` (**`-29.97 pts`**) |

Le fait que le `TTA-WBF` élargisse encore l’écart démontre que le goulot d’étranglement n’est plus la capacité du réseau mono-vue, mais **l’absence d’information inter-vues**.

### 1.2 Positionnement face à la littérature

La littérature de détection mammographique multi-vues exploite déjà la complémentarité `CC ↔ MLO` :
- **CVR-RCNN** (Ma et al., 2021) et le **Bipartite GCN** (Liu et al., 2020) relient les régions candidates **après** le RPN. *Limite critique* : si une lésion est manquée par le RPN sur une vue dense, la vue compagne ne peut jamais la secourir.
- **PMVnet** (Seo et al.) couple deux encodeurs U-Net par corrélation **cosinus** et recalibration **Squeeze-and-Excitation (`SE`)** (Hu et al., 2018), mais sans contrainte géométrique épipolaire fine ni mécanisme de réjection du fond dense hors bande.
- **ControlNet** (Zhang et al., 2023) montre qu’une couche **`ZeroConv`** ($W=0, b=0$) permet de greffer proprement un module de conditionnement sur une pyramide pré-entraînée en garantissant une identité mathématique stricte à `step 0` tout en transmettant un gradient plein dès la première mise à jour.

**Contribution de `EC-CrossSE` v2 :** combiner **(1)** le couplage **avant le RPN** dans l’espace FPN (`p4, p5`, propagé vers `p3`), **(2)** une **bande épipolaire anisotrope apprenable** (`σ_d, σ_r`), **(3)** un **contraste *In-Band* vs *Out-of-Band*** doux pour neutraliser le parenchyme dense `C/D`, et **(4)** une validation **causale 3 conditions** (`Bridge ON / OFF / Shuffled Companion`).

---

## 2. Données 16-bit, Routage 6 Canaux et Géométrie PNL à la Volée

### 2.1 Cohorte EMBED `1class_focal` et appariement ipsilatéral (`NB 04`)

L’architecture est entraînée et évaluée sur le jeu nettoyé **`1class_focal` (`NB 08b`)**, qui exclut les codes diffus/non localisables (`S`, `B`, `T`) tout en conservant `Mass`, `Focal/Developing Asymmetry (F/V)` et `ArchDistortion (Q/A)`. Le manifeste ipsilatéral (`build_4view_manifest.py`) garantit **zéro fuite patiente** entre `Train`, `Val` et `Test`, et un **invariant strict `1:1`** (chaque cliché annoté apparaît exactement une fois avec `supervise = True`).

| Split | Clichés supervisés (`08b`) | Lésions GT | Cancers GT | Paires ipsilatérales `CC ↔ MLO` | Couverture paire `CC ↔ MLO` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | `3 621` | `3 247` | `188` | `2 044` | **`99.70 %`** |
| **Val** | `661` | `599` | `27` | `376` | **`99.32 %`** |
| **Test Vierge** | `702` | `663` | `49` | `389` | **`100.00 %`** |

*Note sur les vues compagnes.* Lorsqu’une vue compagne provient d’un cliché sain hors `08b` ou d’un doublon de contexte (`supervise = False`), elle sert uniquement à informer le pont `EC-CrossSE` sous `torch.no_grad()` et n’est **jamais** comptée dans les pertes ni dans les métriques.

### 2.2 Routage Dual 16-bit à 6 canaux (séparation stricte `DINOv2` vs `SPM`)

Avant d’entrer dans le réseau, chaque mammographie brute `uint16` est encodée en **6 canaux** (`build_dual_16bit_view_and_anatomy`) sans aucune altération géométrique ni `LesionCrop` :

| Canaux | Contenu radiométrique | Module destinataire | Rôle exact |
| :--- | :--- | :--- | :--- |
| **`ch 0, 1, 2`** | `[Glob16, Glob16, Glob16]` (percentiles `p1–p99` répliqués ×3) | **`DINOv2 ViT-L/14` uniquement** | Conserver exactement la distribution visuelle du pré-entraînement SSL `NB 04`. |
| **`ch 3`** | `CLAHE16` (`clipLimit = 2.0`, tuiles `8×8` sur 16-bit normalisé) | **`SPM v3` uniquement** | Rehausser les micro-contours, spicules et distorsions architecturales. |
| **`ch 4`** | `Dense16` (percentiles `p25–p99.5` calculés sur l’avant-plan mammaire) | **`SPM v3` uniquement** | Révéler le contraste interne noyé dans les seins denses BI-RADS `C/D`. |
| **`ch 5`** | `Glob16` (référence globale linéaire) | **`SPM v3` uniquement** | Offrir au CNN un repère de luminosité absolue. |

> **Point clé.** Les canaux `3, 4, 5` **ne traversent jamais `DINOv2`**. Ils alimentent uniquement le CNN résiduel parallèle `SPM v3`, qui vient ensuite s’additionner aux cartes du `FPN`.

### 2.3 Géométrie anatomique `PNL` calculée à la volée (hors image et hors JSON)

Aucun paramètre géométrique n’est stocké dans les fichiers `coco.json` ni `exams_4view.json`. Pour chaque image chargée par le `DataLoader` CPU, la fonction `compute_anatomical_pnl_maps` calcule en **< 3 ms** (sur une miniature `≤ 512 px`) quatre cartes anatomiques normalisées par la longueur mammaire $L_{\text{PNL}}$ (invariantes au `Resize` et parfaitement synchronisées au `FlipH`) :

1. **Masque du sein (`parenchyma_mask`, $M_q$)** : plus grande composante connexe du tissu (`norm > 0.025`, ouverture/fermeture morphologique). Il sert de masque pour les **requêtes (`Q`)** : **aucun pixel du sein n’est exclu en sortie cible**.
2. **Détection sécurisée du muscle pectoral en `MLO`** (`_detect_mlo_pectoral_triangle_left`) : détection par transformée de Hough sous **4 bornes géométriques strictes** :
   - angle avec la verticale $\in [12^\circ, 55^\circ]$,
   - intercept supérieur $x_{\text{top}} \in [0.05 W, 0.55 W]$,
   - intercept paroi $y_{\text{wall}} \in [0.10 H, 0.65 H]$,
   - aire exclue $\le 18\,\%$ de l’aire totale du sein.  
   Si une borne échoue, le système bascule proprement sur une paroi thoracique verticale.
3. **Masque des clés/valeurs (`kv_eroded_mask`, $M_{kv}$)** : obtenu en retirant du sein le triangle pectoral `MLO` **et** en appliquant une érosion cutanée de **`3 %` de $L_{\text{PNL}}$** (en protégeant la bordure postérieure contre la paroi thoracique). *Garde-fou clinique :* le pectoral est retiré uniquement de `K/V` (pour éviter qu’une zone dense bénigne ne pollue la corrélation), **jamais** de `M_q` (si un cancer siège près du pectoral, il reste détectable).
4. **Repère anatomique continu (`d_pnl_map`, `r_nipple_map`)** :
   - Le mamelon $(x_n, y_n)$ est défini comme la médiane des `2 %` de pixels tissulaires les plus antérieurs sur l’axe `PNL` (normal à la droite pectorale/paroi).
   - $d_{\text{PNL}}(x, y) \in [0, 1.3]$ vaut `0` au mamelon et `1` à la paroi/droite pectorale (les 3 courbes cyan/jaune/orange des visuels de pré-vol correspondent simplement aux lignes de niveau `0.25`, `0.50` et `0.75`).
   - $r_{\text{nipple}}(x, y) = \sqrt{(x - x_n)^2 + (y - y_n)^2} / L_{\text{PNL}} \in [0, 1.6]$ est la distance radiale normalisée au mamelon.

Sur `Val` (`55` lésions bi-annotées vérifiées au pré-vol), l’erreur réelle d’alignement entre `CC` et `MLO` vaut en médiane $|\Delta d_{\text{PNL}}| = 0.077$ (p75 = `0.115`) et $|\Delta r_{\text{nipple}}| = 0.087$ (p75 = `0.186`), ce qui cadre exactement les tolérances initiales d’`EC-CrossSE`.

---

## 3. Architecture Complète Étape par Étape

La **Figure 1** illustre l’ensemble du pipeline siamois `CC ↔ MLO` et le détail interne du module **`EC-CrossSE` v2**.

![Architecture complète EC-CrossSE v2 + 08f v3 : (a) Pipeline siamois bi-vue CC ↔ MLO et routage des 6 canaux, (b) Zoom interne du module EC-CrossSE v2](figures/ec_cross_se_architecture.jpg)

### 3.1 Parcours des tenseurs de bout en bout

Pour une image mammographique redimensionnée à $(H, W)$ (typiquement `800 × 1333` au test, `(640..800) × 1333` en entraînement), chaque composant intervient dans l’ordre exact suivant :

| Étape | Composant (Partagé `CC`/`MLO`) | Entrée | Sortie | Moment d’intervention & rôle principal |
| :---: | :--- | :--- | :--- | :--- |
| **0** | Pré-traitement CPU (`DataLoader`) | Image `uint16` $(H_0, W_0)$ | Image `6 ch` $(6, H, W)$ + `anatomy` | Avant GPU : encode `Dual-16-bit` et extrait `(d_PNL, r_nipple, M_q, M_kv)`. |
| **1** | **`DINOv2 ViT-L/14` (`NB 04`) + LoRA** | `ch 0..2` $(B, 3, H, W)$ | 4 grilles `stride 14` $(B, 1024, h_p, w_p)$ | Extracteur sémantique global (`[L5, L11, L17, L23]`). |
| **2** | **`SPM v3`** (CNN dilaté) | `ch 3..5` $(B, 3, H, W)$ | `(s2, s3, s4)` (`256 ch`, strides `4, 8, 16`) | Branche parallèle contournant `DINOv2` pour les bords fins & seins `C/D`. |
| **3** | **`FPN` Unpack-then-Align** | Sorties `DINOv2` + `SPM` | `(p2, p3, p4, p5, p6)` (`256 ch`, strides `4..64`) | Réaligne la grille ViT `14→16`, fusionne `SPM` et propage le contexte *top-down*. |
| **4** | **Pont `EC-CrossSE` v2** *(cœur du modèle)* | `(p3..p6)` de `CC` & `MLO` + `anatomy` | `(p2, p3', p4', p5', p6')` | **Entre FPN et RPN** : confronte chaque vue à sa compagne épipolaire et annule le fond dense. |
| **5a** | **`RPN` Partagé** | `(p2, p3', p4', p5', p6')` | Propositions d’ancres (RoIs) | Propose les zones suspectes déjà enrichies par la vue compagne. |
| **5b** | **`Cascade R-CNN ×3` Partagé** | `(p2, p3', p4', p5')` + RoIs | Boîtes affinées + scores (`CC` et `MLO`) | Affine progressivement localisation et score (`IoU 0.45 → 0.58 → 0.70`). |
| **6** | Post-traitement (inférence) | Boîtes brutes par vue | Détections finales | `NMS` + seuils `tau_Val` ou seuils adaptatifs `A/B vs C/D`. |

---

### 3.2 Brique 1 — Backbone partagé `DINOv2 ViT-L/14 (NB 04)` + LoRA hybride

**Rôle et intuition.** `DINOv2 ViT-L/14` (Oquab et al., 2024), pré-entraîné en auto-supervision spécifiquement sur nos mammographies (`NB 04`, chargé `strict = True`), joue le rôle d’un « lecteur global » capable de reconnaître l’organisation anatomique du sein, les asymétries et les distorsions architecturales. Pour l’adapter sans détruire ses connaissances (risque de sur-apprentissage sur `3 247` lésions), ses poids de base restent **totalement figés** et seuls de petits adaptateurs **LoRA** (*Low-Rank Adaptation*, Hu et al., 2022) sont ajoutés :

- **LoRA sur l’attention (`attn.qkv`, `attn.proj`)** des blocs `5..23` (`r = 16`, `α = 32`, `dropout = 0.05`) : adapte *où* le réseau regarde (localisation spatiale).
- **LoRA sur les MLP (`mlp.fc1`, `mlp.fc2`)** des blocs profonds `16..23` (`r = 8`, `α = 16`, `dropout = 0.10`) : adapte *ce que* le réseau reconnaît (distinction lésion vs tissu dense normal).
- Les blocs `0..4` et `pos_embed` restent **100 % sous `torch.no_grad()`** (`TRAIN_POS_EMBED = False`), offrant un gain de vitesse/VRAM d’environ `25–30 %`.
- Quatre niveaux multi-profondeurs sont extraits : **`[L5, L11, L17, L23]`** (`embed_dim = 1024`), normalisés (`level_norms` sur `L5/L11/L17` et `model.norm` sur `L23`).

### 3.3 Brique 2 — Module parallèle `SPM v3` (*Spatial Prior Module*)

**Rôle et intuition.** Un Transformer patché en `14×14 px` lisse inévitablement les détails très fins (bords de masses, spicules, fibres de distorsion). `SPM v3` (inspiré de *ViT-Adapter*, Chen et al., 2023) est un petit CNN haute fréquence dédié aux canaux `3..5` (`[CLAHE16, Dense16, Glob16]`) :
- Génère uniquement les niveaux haute/moyenne résolution **`s4` (stride 4), `s8` (stride 8) et `s16` (stride 16)** — pas de `s32 → p5`, où `DINOv2 L23` est déjà supérieur.
- Intègre à `s8` et `s16` un **`MultiScaleSpiculeBlock`** combinant en parallèle une convolution `3×3` standard (`dilation = 1`, bords fins) et une convolution dilatée (`dilation = 2`, spicules et distorsions architecturales).
- Chaque sortie est injectée dans le `FPN` via une **porte vectorielle par canal** apprenable `g2, g3, g4` (shape `(1, 256, 1, 1)`, initialisée à `0.10`), permettant au réseau de dédier certains canaux aux bords fins et d’autres à la sémantique DINOv2.

### 3.4 Brique 3 — Pyramide `FPN` *Unpack-then-Align* (`p2..p6`)

**Rôle et intuition.** `DINOv2` produit des cartes de stride `14`, alors que Detectron2 exige des strides puissances de `2` (`4, 8, 16, 32, 64`). Plutôt que d’interpoler `4 × 1024` canaux, chaque niveau est d’abord **projeté vers `256` canaux** puis réaligné géométriquement (`F.grid_sample` bilinéaire sur les centres exacts $(v + 0.5) \cdot \text{stride}$), ce qui réduit par `4×` le coût d’interpolation. Après addition résiduelle de `SPM` (`f2..f4`), la fusion *top-down* pondérée par `td_gate4/3/2` (init `0.50`) traverse quatre **`ResidualFPNBlock`** (`pre_norm → Conv3×3 → LN → GELU → Conv3×3 → LN`, LayerScale `0.20`) pour produire `(p2, p3, p4, p5)` et `p6 = MaxPool(p5)`.

### 3.5 Brique 4 — Pont symétrique **`EC-CrossSE` v2** (cœur de la contribution)

**À quel moment intervient-il ?** Exactement **entre le `FPN` et le `RPN`** — c’est un choix architectural fondamental :
- Agir **avant le RPN** permet à une lésion clairement visible sur `CC` de réveiller la région épipolaire correspondante sur `MLO` *avant* la génération des propositions (impossible si le couplage était placé après le RPN).
- Il agit directement sur **`p4` (stride 16)** et **`p5` (stride 32)** (là où résident `~85 %` des lésions d’`1class_focal`), propage la correction vers **`p3`** (`p3' = p3 + p4_to_p3(↑Δp4)`), recalcule **`p6' = MaxPool(p5')`**, et laisse **`p2` inchangé** (préservant les micro-détails fins).
- Le pont est **strictement symétrique** (`CC` corrige `MLO` et `MLO` corrige `CC` avec les **mêmes poids partagés**).

Voici les **6 opérations internes** d’une direction `F_T` (cible) ← `F_C` (compagne), toutes exécutées dans le noyau critique en **`fp32`** pour garantir une stabilité numérique absolue en `AMP fp16` sur Tesla T4 :

1. **Similarité cosinus multi-têtes ($H = 4, D_h = 64$)** :  
   On extrait uniquement les $N$ tokens du parenchyme cible (`M_q`) et les $M$ tokens érodés non-pectoraux de la compagne (`M_kv`, plafonné de manière déterministe à `max_kv_tokens = 2048` en cas d’image géante). Après projection linéaire `Q, K, V` et normalisation L2 par tête ($\hat{q}_h, \hat{k}_h$ avec garde `+1e-4`), on calcule la matrice de similarité :
   $$S(h, i, j) = \langle \hat{q}_{h,i},\, \hat{k}_{h,j} \rangle \in [-1, 1]$$

2. **Bande épipolaire anisotrope apprenable (`D_geo`)** :  
   Chaque tête $h \in \{1..4\}$ projette pour chaque pixel cible $i$ une « ellipse épipolaire » sur la vue compagne grâce à deux tolérances apprises ($\sigma_{d,h} \in [0.03, 0.60]$ init `[0.08, 0.11, 0.15, 0.20]` et $\sigma_{r,h} \in [0.05, 0.80]$ init `[0.12, 0.16, 0.22, 0.28]`) :
   $$D_{\text{geo}}(h, i, j) = \frac{(d_i - d_j)^2}{2\,\sigma_{d,h}^2} + \frac{(r_i - r_j)^2}{2\,\sigma_{r,h}^2}$$
   Ainsi, la tête 1 regarde une bande fine et précise, tandis que la tête 4 tolère une déformation mammaire plus large due à la compression.

3. **Double attention : *In-Band* vs *Out-of-Band* ($D_{\text{geo}} \ge 2\sigma$)** :
   - **Dans la bande (`In-Band`)** — cherche la correspondance anatomique (température apprise $\tau_h$, init `10.0`) :
     $$w_{\text{in}}(h, i, \cdot) = \operatorname{softmax}\!\bigl(\tau_h\, S(h,i,\cdot) - D_{\text{geo}}(h,i,\cdot)\bigr), \quad s_{\text{in}} = \sum_j w_{\text{in}}\, S, \quad v_{\text{in}} = \sum_j w_{\text{in}}\, v_j$$
   - **Hors de la bande (`Out-of-Band`)** — estime à quel point le pixel cible ressemble au *reste* du sein (tissu dense normal !), avec une **garde stricte $D_{\text{geo}} \ge 2.0$** et une **température douce $\tau_{\text{out},h}$** (init `4.0`, évitant qu’un 2e foyer cancéreux isolé ne fasse exploser $s_{\text{out}}$) :
     $$w_{\text{out}}(h, i, \cdot) = \operatorname{softmax}\!\bigl(\tau_{\text{out},h}\, S(h,i,\cdot) \big|_{D_{\text{geo}} \ge 2.0}\bigr), \quad s_{\text{out}} = \sum_j w_{\text{out}}\, S, \quad v_{\text{out}} = \sum_j w_{\text{out}}\, v_j$$
   *(En mode ablation `USE_OUT_OF_BAND_CONTRAST = False`, $s_{\text{out}} = 0$ et $v_{\text{out}} = 0$.)*

4. **Signaux contrastifs ($\Delta S_{\text{epi}}$ et $v_{\text{contrast}}$)** :
   $$\Delta S_{\text{epi}} = s_{\text{in}} - s_{\text{out}}, \qquad v_{\text{contrast}} = v_{\text{in}} - \gamma\, v_{\text{out}}, \qquad \gamma = \sigma(\text{raw\_gamma}) \in (0, 1)\;(\text{init } 0.70)$$
   - **Propriété clé vérifiée par test unitaire :** sur un fond dense uniforme ($s_{\text{in}} = s_{\text{out}}$), **$\Delta S_{\text{epi}} = 0$ exactement** — le faux positif est annulé. Sur une vraie lésion focale (même dans un cancer multifocal), $\Delta S_{\text{epi}}$ reste fortement positif.

5. **Recalibration *Hadamard Cross-SE* normalisée par tête** :  
   Pour décider quels canaux de la vue compagne amplifier ou inhiber, les vecteurs $v_{\text{in},h}$ et $v_{\text{out},h}$ sont normalisés **par tête** puis croisés par produit de Hadamard avec $\hat{q}_h$ et rescalés par $\sqrt{D_h} = 8$ (amplitude $O(1)$ homogène à $\Delta S_{\text{epi}}$, ce qui évite l’effondrement de gradient observé en v1) :
   $$c_{\text{diff}} = \sqrt{D_h}\; \hat{q}_h \odot \bigl(\hat{v}_{\text{in},h} - \gamma\,\hat{v}_{\text{out},h}\bigr), \qquad g = \sigma\!\Bigl(W_2\, \operatorname{GELU}\!\bigl(W_1 [c_{\text{diff}} \,\|\, \Delta S_{\text{epi}}]\bigr)\Bigr) \in (0,1)^C$$

6. **Fusion 100 % cross-view, `LayerNorm` parenchyme seule et `ZeroConv`** :  
   *(Correctif majeur v2 — commit `e1df9bd`)* Aucune copie brute de $F_T$ n’est injectée dans la fusion, ce qui interdit au module de « tricher » comme un bloc résiduel mono-vue :
   - Concaténation pure cross-view : $u = \bigl[g \odot v_{\text{contrast}} \,\|\, s_{\text{in}},\, s_{\text{out}},\, \Delta S_{\text{epi}}\bigr] \in \mathbb{R}^{N \times (C + 3H)}$.
   - **`LayerNorm`** appliquée **exclusivement sur les $N$ tokens du parenchyme avant le scatter** (zéro contamination par les 40–65 % de pixels d’air à zéro).
   - Scatter sur la grille $(H, W)$ puis convolutions **masquées** par $M_q$ (`sans biais`, sans `GroupNorm` sur l’air) :
     $$h_1 = \operatorname{Dropout}_{0.10}\!\bigl(\operatorname{GELU}(\operatorname{Conv}_{1\times 1}(U))\bigr) \odot M_q, \qquad h_2 = \operatorname{GELU}(\operatorname{Conv}_{3\times 3}(h_1)) \odot M_q$$
   - **`ZeroConv` finale** (`Conv 1×1`, $W=0, b=0$, buffer fixe $\alpha = 1.0$) :
     $$\Delta F = \operatorname{ZeroConv}(h_2) \odot M_q, \qquad F_{\text{out}} = F_T + \Delta F$$
   - **Propagation vers `p3` :** `p4_to_p3` est initialisée avec une loi normale légère ($\text{std} = 0.02$, biais $0$) — cela évite le blocage « double zéro » (`0 × 0`) au démarrage tout en préservant l’identité exacte à `step 0` puisque $\Delta p_4 = 0$ via `bridge_p4.zero_conv`.

### 3.6 Brique 5 — Détecteur partagé (`RPN` + `Cascade R-CNN ×3`)

**Rôle et intuition.** Une fois enrichie par `EC-CrossSE`, chaque vue traverse le **même détecteur** que dans `08f v3` :
- **`RPN` multi-échelles** sur `(p2, p3', p4', p5', p6')`, avec ancres adaptées aux tailles mammographiques : `[[24, 32], [48, 64], [96, 128], [192, 256], [384, 512]]` et ratios `[0.5, 1.0, 2.0]`.
- **`Cascade R-CNN` à 3 étages** (Cai & Vasconcelos, 2018) : `ROIAlign` sur `(p2, p3', p4', p5')`, tête légère **`FastRCNNConvFCHead` (`4 conv × 256 + 1 FC × 512`, `LayerNorm`)** et régression agnostique à la classe (`1` classe focale). Les seuils IoU progressifs **`(0.45, 0.58, 0.70)`** tolèrent les contours flous des asymétries focales à l’étage 1 tout en resserrant fermement la boîte aux étages 2 et 3.

---

## 4. Fonctions de Perte et Normalisation Siamoise Exacte

**Choix fondamental : zéro perte auxiliaire artificielle.** Le module `EC-CrossSE` est entraîné **100 % de bout en bout** par les seules pertes cliniques de détection sur les vues supervisées. Ce choix évite de forcer des alignements géométriques heuristiques bruités (par exemple sur des asymétries visibles sur une seule incidence) et laisse le réseau optimiser uniquement ce qui améliore la détection finale.

Pour chaque vue supervisée $v$, la perte vaut :
$$\mathcal{L}(v) = \underbrace{\mathcal{L}_{\text{rpn\_cls}}(v) + \mathcal{L}_{\text{rpn\_loc}}(v)}_{\text{Proposition de régions (RPN)}} + \underbrace{\sum_{s=1}^{3} \Bigl(\mathcal{L}_{\text{cls}}^{(s)}(v) + \mathcal{L}_{\text{reg}}^{(s)}(v)\Bigr)}_{\text{Raffinement Cascade R-CNN (IoU } 0.45/0.58/0.70\text{)}}$$

où :
- **$\mathcal{L}_{\text{rpn\_cls}}$** (*Binary Cross-Entropy*) : apprend au RPN à distinguer une ancre contenant une lésion (*objet*, IoU ≥ 0.7) d’une ancre de parenchyme sain (*fond*, IoU < 0.3).
- **$\mathcal{L}_{\text{rpn\_loc}}$** (*Smooth $L_1$*) : décale légèrement les coordonnées $(\Delta x, \Delta y, \Delta w, \Delta h)$ des ancres positives vers la boîte GT.
- **$\mathcal{L}_{\text{cls}}^{(s)}$** (*Cross-Entropy 2 classes : Lésion vs Fond*, à chaque étage $s \in \{1, 2, 3\}$) : pénalise les faux positifs (tissu dense normal) et les faux négatifs (lésions/cancers manqués).
- **$\mathcal{L}_{\text{reg}}^{(s)}$** (*Smooth $L_1$ agnostique à la classe*, sur les RoIs positives selon le seuil IoU de l’étage $s$) : resserre précisément les 4 bords de la boîte autour de la lésion.

### Normalisation exacte sur `16` vues supervisées (accumulation siamoise)

Comme une paire ipsilatérale peut contenir soit **2 vues supervisées** (`dual_supervised`), soit **1 vue supervisée + 1 vue compagne** (`single_with_companion`, compagne sous `torch.no_grad()`), les paires ne portent pas le même nombre de cibles. Pour éviter de sur-pondérer les paires doubles et respecter les contraintes VRAM d’un GPU T4 (`15 Go`), le gradient est accumulé sur exactement **`target_supervised_views_per_step = 16` vues supervisées** :

$$\mathcal{L}_{\text{step}} = \frac{1}{16} \sum_{p \in \mathcal{B}} \sum_{v \in p,\; \text{sup}(v)=1} \mathcal{L}(v)$$

*(Si le dernier reliquat en fin d’époque contient $K < 16$ vues, les gradients sont renormalisés par $16 / K$ avant `optimizer.step()`, garantissant une moyenne parfaitement non biaisée.)*

---

## 5. Protocole d’Entraînement et Hyperparamètres Expliqués

Le protocole est un **miroir exact de `08f v3`** (`LP-FT 2 + 12 = 14` époques, initialisation depuis le même checkpoint SSL **`DINOv2 NB 04`**) afin d’assurer une comparaison scientifique strictement équitable :

| Catégorie | Hyperparamètre | Valeur | Pourquoi ce choix ? |
| :--- | :--- | :---: | :--- |
| **Schedule** | **`LP-FT` (`STAGE_EPOCHS`)** | **`(2.0, 12.0)`** (`14` ép.) | Phase 1 (`ep 0→2`, `DINOv2` gelé) stabilise `SPM + FPN + EC-CrossSE + RPN + Cascade` avant de dégeler LoRA en Phase 2 (`ep 2→14`) — évite le *feature distortion* (Kumar et al., 2022). |
| **Batch** | `TARGET_SUPERVISED_VIEWS_PER_STEP` | **`16` vues** | Équivaut exactement au batch effectif de `08f v3` sur T4/L4 sans OOM. |
| **Résolutions** | Train / Test (`ResizeShortestEdge`) | `(640..800)×1333` / `800×1333` | Standard Detectron2 identique à `08f v3` ; préserve les petites lésions. |
| **Augmentations** | `FlipH` synchrone | `p = 0.50` | Appliqué à l’identique sur image, boîtes GT et cartes `PNL`. |
| | `LesionCrop` / `PhotometricAug` | **Désactivés (`0.0`)** | Radiométrie 16-bit pure et contexte anatomique complet requis pour la géométrie `PNL`. |
| **Optimiseur** | `AdamW` ($\beta = 0.9, 0.999$) | `wd = 0.05` | Standard ViT/DINOv2 ; **`no_decay` (`wd = 0.0`)** sur biais, normes (`_norm`/`.norm`), `td_gate`, `spm.g*`, `raw_gamma`, `log_sigma_*`, `log_tau*`. |
| **LR par groupe** | `lr_bridge` (`EC-CrossSE` poids) | **`3.0e-4`** | `2× lr_head` pour réveiller rapidement `ZeroConv` et la fusion cross-view. |
| | **`lr_bridge_scalars`** | **`3.0e-3` (`×10`)** | Nécessaire pour que les 5 scalaires bornés (`raw_gamma`, `log_sigma_d/r`, `log_tau/out`) convergent réellement en 14 époques *(audit v2 : gradients ×239 sur `raw_gamma`)*. |
| | `lr_head` (`SPM + FPN + RPN + Cascade`) | **`1.5e-4`** | Identique à `08f v3` (composants entraînés from scratch). |
| | `lr_backbone` (LoRA) + `LLRD` | **`1.0e-4`**, `LLRD = 0.90` | Adaptation douce des blocs profonds, quasi nulle sur les couches précoces. |
| **Scheduler** | Warmup linéaire + Cosine | `8 %` warmup → `0.02×` | Montée progressive stable puis descente fine vers la convergence. |
| **Régularisation** | `DropPath` (`DINOv2`) / `Bridge Dropout` | `0.25` / **`0.10`** | Limite le sur-apprentissage (particulièrement important sans `LesionCrop`). |
| | Gradient Clipping | `1.0` | Protège les têtes et l’attention lors des pics de gradient en `fp16`. |
| **EMA** | `EMA_DECAY` + **rampe warmup** | `0.995` | `d = min(0.995, (1+u)/(10+u))` : oublie immédiatement l’initialisation aléatoire de Phase 1 avant de lisser les poids en Phase 2 *(correctif review `b9219cf`)*. |
| **Précision mixte** | `AMP` auto (`sm_80+` / `sm_75`) | `bf16` (L4/A100) ou `fp16 + GradScaler` (T4) | Noyau `EC-CrossSE` forcé en `fp32` ; zéro overflow numérique. |
| **Évaluation** | `EVAL_EVERY_EPOCHS` | **`0.5` ép.** (`[1022, 2044]`) | Jalons exacts **sans doublon** (`ep 1.00 + 1.04` éliminé), logger périodique Detectron2 (`5` steps / `50` paires). |
| **Early Stopping** | `StageAwareEarlyStopper` | Armé dès **`ep ≥ 6.0`**, patience `4` évals (`2.0` ép.), `Δ ≥ +0.20 pt` | Ne coupe jamais pendant la Phase 1 ni le début du dégel LoRA. |
| **Résilience** | Checkpoints atomiques | Tous les `50` steps (`keep = 2`), `SIGTERM` | Reprise intra-époque exacte via `EpochResumableSampler` (RNG, optimiseur, EMA, `GradScaler`, stopper). |

---

## 6. Métriques d’Évaluation, Diagnostic Causal et Protocole CLAIM

### 6.1 Métriques cliniques et de détection

| Métrique | Définition mathématique / critère | Utilité clinique concrète |
| :--- | :--- | :--- |
| **`FROC Mean`** | Moyenne de la sensibilité lésionnelle à **`{0.25, 0.5, 1.0, 2.0}` faux positifs par image (FPPI)**, matching `IoU ≥ 0.20`. | **Métrique reine du dépistage mammaire** : mesure combien de lésions le modèle trouve pour un taux tolérable d’alertes inutiles. |
| **`AP50` / `AP25`** | Aire sous la courbe Précision-Rappel COCO à `IoU ≥ 0.50` / `0.25`. | Mesure la **qualité géométrique de localisation** (boîtes serrées) et le classement global des scores. |
| **`Cancer FROC` / `Can@1FP`** | Même courbe FROC restreinte aux **lésions biopsiées malignes** (`49` cancers sur *Test Vierge* : `17` A/B, `32` C/D). | Indique si le modèle protège réellement les patientes porteuses d’un cancer prouvé (priorité clinique absolue). |
| **`Select_Score`** | $0.65 \times \text{FROC Mean} + 0.35 \times \text{AP50}$ | **Critère de sélection `model_best.pth`** : évite de sacrifier `+1 pt` de précision géométrique (`AP50`) pour un micro-gain bruité de rappel. |
| **`Healthy_Spec_0FP`** | Fraction des clichés **sains** (`122` sur *Test Vierge*) ne déclenchant **aucun** faux positif au seuil opérationnel verrouillé. | Quantifie la tranquillité clinique et la réduction des rappels inutiles. |

### 6.2 Diagnostic causal 3 conditions (prouver que `CC ↔ MLO` travaille vraiment)

Un score global élevé ne suffit pas en recherche médicale : il faut **prouver** que le gain vient réellement de la correspondance anatomique `CC ↔ MLO` (et non d’un simple sur-paramétrage). L’Étape 5.5 exécute donc sur **`Val` uniquement** trois inférences sur le **même** modèle :

1. **`Bridge ON`** (`eval_alpha_scale = 1.0`, vraie compagne) : performance nominale.
2. **`Bridge OFF`** (`eval_alpha_scale = 0.0`, bypass exact) : mesure le comportement mono-vue du même détecteur.
3. **`Shuffled Companion`** (vue compagne remplacée aléatoirement par une autre patiente) : **test de causalité fort** — si le réseau exploite vraiment la géométrie `PNL`, alors $\text{Select}(\text{ON}) > \text{Select}(\text{Shuffled})$.

Deux indicateurs internes complètent l’audit :
- **Ratio résiduel $\|\Delta F\| / \|F_T\|$** sur `p4` et `p5` (cible saine : `5 % – 25 %` ; `< 2 %` signalerait un pont trop timide).
- **AUROC spatial de $\Delta S_{\text{epi}}$ (`p4`)** : mesure si la carte de contraste épipolaire seule discrimine les boîtes GT du parenchyme sain (sans même utiliser le détecteur).
- **Dynamique des paramètres** : norme `w_norm_p4/p5` de `ZeroConv`, convergence de `γ_p4/p5`, resserrement de `σ_d / σ_r`.

### 6.3 Protocole CLAIM strict et calibration verrouillée sur `Val`

Le **`Test Vierge` (`389` paires / `702` clichés)** reste **scellé** (`RUN_FINAL_TEST_VIERGE = False`) pendant tout le développement et toute la calibration. Tous les hyperparamètres d’inférence sont optimisés puis **verrouillés** dans `ec_cross_se_val_locked_config.json` sur `Val` uniquement :
1. Choix du checkpoint (`model_best.pth` vs `model_final.pth`) ;
2. Balayage `alpha_scale ∈ {0.5, 0.75, 1.0, 1.25}` (modifié `≠ 1.0` uniquement si gain Val $\ge +0.30$ pt) ;
3. Balayage `NMS_THRESH ∈ {0.25..0.45}` ;
4. Verrouillage des seuils globaux `tau_Val` (`0.25 / 0.5 / 1.0 / 2.0 FPPI`) ;
5. Calibration **adaptative par densité mammaire (`A/B` vs `C/D`)** : grille de ratio optimal $(\tau_{AB}, \tau_{CD})$ + décalage logit dense $\delta_{CD}$ (qui avait déjà apporté `+10.20 pts Can` et `70.49 % Spec` sur `08f v3` en mode `screening_0.5fp`).

---

## 7. Résultats Expérimentaux Définitifs (`LP-FT 2+12`, 14 Époques)

L’entraînement complet a atteint `14` époques (`global_opt_step = 3090`, sans arrêt anticipé). Le checkpoint retenu sur `Val` selon le critère composite est **`model_best.pth` (`ep 12.50`)**. La calibration **`6× TTA-WBF`** (`[704, 800, 896] × FlipH` synchronisé avec les cartes `PNL`, pré-NMS `0.45`, balayage `WBF_IoU ∈ {0.35..0.55}`) a été verrouillée strictement sur `Val` (**`WBF_IoU = 0.35`**, **`alpha_scale = 1.0`**) dans un espace isolé (`ec_cross_se_tta_*`, zéro écrasement du `Single-Pass`).

### 7.1 Diagnostic causal et interne sur `Val` (`376` paires / `661` clichés, `599` GT, `27` cancers)

| Condition / Métrique (`NMS = 0.35` brut) | FROC Mean | AP50 | AP25 | Select (65/35) | Can@1FP | `‖ΔF‖/‖F_T‖` (p4/p5) | `AUROC(ΔS_epi)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `08f v3` Mono-Vue (réf. `NMS=0.30`) | `62.05 %` | `26.91 %` | `45.32 %` | `49.75 %` | `55.56 %` | — | — |
| `EC-CrossSE` — **Bridge ON** *(vraie compagne)* | **`61.60 %`** | **`26.19 %`** | **`45.16 %`** | **`49.21 %`** | **`51.85 %`** | **`10.25 % / 8.75 %`** | **`0.6441`** |
| `EC-CrossSE` — **Bridge OFF** *(bypass mono-vue)* | `59.54 %` | `25.32 %` | `43.02 %` | `47.56 %` | `48.15 %` | `0.00 %` | — |
| `EC-CrossSE` — **Shuffled Companion** | `57.93 %` | `24.35 %` | `41.70 %` | `46.18 %` | `51.85 %` | — | — |
| **Gain net `ON − OFF`** | **`+2.06 pt`** | **`+0.87 pt`** | **`+2.14 pts`** | **`+1.65 pt`** | **`+3.70 pts`** | — | — |
| **Gain causal `ON − Shuffled`** | **`+3.67 pts`** | **`+1.84 pt`** | **`+3.46 pts`** | **`+3.03 pts`** | `0.00 pt` | — | — |

*Verdict d’architecte automatique :* **`READY_FOR_TEST`**.  
*Évolution notable entre `ep 7.50` et `ep 12.50` :* le gain causal `ON − Shuffled` a presque doublé (`+1.61 pt → +3.03 pts Select`), le ratio résiduel `‖ΔF‖/‖F_T‖` est passé de `7.22 % / 6.25 %` à **`10.25 % / 8.75 %`**, et l’**AUROC spatial de $\Delta S_{\text{epi}}$** (sans détecteur) est monté de `0.6298` à **`0.6441`** (`mean_GT = 0.1460` vs `mean_BG = 0.0637`, $\Delta = +0.0823$).

*Paramètres appris (`model_best.pth @ ep 12.50`) :*
- `ZeroConv` : `w_norm_p4 = 1.459`, `w_norm_p5 = 1.063`, `alpha_p3/p4/p5 = 1.0` (fixes).
- Contraste *In-Band vs Out-of-Band* : `γ_p4 = 0.7369`, `γ_p5 = 0.7121`, `τ_out_p4 = 5.266`, `τ_out_p5 = 4.767`.
- Tolérances radiales multi-têtes :
  - `p4` : `σ_d = [0.0528, 0.1030, 0.1019, 0.1671]`, `σ_r = [0.1369, 0.1586, 0.2283, 0.2525]`.
  - `p5` : `σ_d = [0.0418, 0.1085, 0.1320, 0.1845]`, `σ_r = [0.1002, 0.1837, 0.2369, 0.2898]`.
- Verrous `Val` : **Single-Pass** (`NMS = 0.25`, `δ_CD = 0.0`, `Val FROC = 63.44 % | AP50 = 24.84 % | Select = 49.93 %`) ; **`6× TTA-WBF`** (`WBF_IoU = 0.35`, `δ_CD = +0.15`, `Val FROC = 65.78 % | AP50 = 27.51 % | Select = 52.38 % | Plafond IoU ≥ 0.20 = 96.66 %`).

### 7.2 Performance globale sur *Test Vierge* (`389` paires / `702` clichés, `663` GT, `49` cancers)

| Modèle (Protocole CLAIM verrouillé Val) | FROC Mean | Sens@0.5 | Sens@1.0 | Sens@2.0 | CanFROC | Can@1FP | AP50 | AP25 | Select (65/35) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`08f v3` Single-Pass** (`NMS=0.30`) | `63.35 %` | `54.00 %` | `63.35 %` | `72.70 %` | `49.66 %` | `46.94 %` | `31.61 %` | `49.48 %` | `52.24 %` |
| **`08f v3` `6× TTA-WBF`** (`WBF=0.40`) | `66.11 %` | `56.26 %` | `66.21 %` | `75.87 %` | `50.34 %` | `46.94 %` | `31.95 %` | `51.64 %` | `54.16 %` |
| **`EC-CrossSE` v2 Single-Pass** (`NMS=0.25`) | `63.75 %` | `52.94 %` | `63.35 %` | `74.96 %` | `53.06 %` | **`57.14 %`** | `31.30 %` | `48.94 %` | `52.39 %` |
| **`EC-CrossSE` v2 Single + Platt** | `63.75 %` | `52.79 %` | `63.50 %` | `74.96 %` | `53.06 %` | **`57.14 %`** | `31.42 %` | `48.86 %` | `52.43 %` |
| **`EC-CrossSE` v2 `6× TTA-WBF`** (`WBF=0.35`) | **`67.87 %`** | **`57.16 %`** | **`68.78 %`** | **`77.68 %`** | `55.10 %` | `53.06 %` | **`33.79 %`** | **`53.55 %`** | **`55.94 %`** |
| **`EC-CrossSE` v2 `6× TTA + δ_CD = +0.15`** | `67.47 %` | `57.01 %` | `68.33 %` | `77.07 %` | **`57.82 %`** | **`57.14 %`** | `33.78 %` | **`53.56 %`** | `55.68 %` |
| **`EC-CrossSE` v2 `6× TTA + Platt`** | **`68.07 %`** | **`57.62 %`** | `68.63 %` | **`77.98 %`** | `55.78 %` | `53.06 %` | **`34.00 %`** | `53.51 %` | **`56.15 %`** |

> **Constat majeur.** En **`6× TTA-WBF`**, `EC-CrossSE` v2 surpasse `08f v3` sur **toutes les métriques** : **`+1.76 pt FROC` (`+1.96 pt` Platt)**, **`+1.84 pt AP50` (`+2.05 pts` Platt)**, **`+1.91 pt AP25`**, **`+1.78 pt Select` (`+1.99 pt` Platt)**, **`+4.76 pts CanFROC` (`+7.48 pts` avec `δ_CD`)**, **`+6.12 pts Can@1FP` (`+10.20 pts` avec `δ_CD`)**.  
> Le gain interne du `6× TTA-WBF` est nettement plus fort sur `EC-CrossSE` (`+4.12 pts FROC`, `+2.49 pts AP50`, `+4.61 pts AP25`) que sur `08f v3` (`+2.76 pts FROC`, `+0.34 pt AP50`), car la fusion WBF agrège de façon cohérente les boîtes bi-vues là où un `NMS = 0.25` strict en Single-Pass les supprimait.

*Rappel plafond Stage 1 (`Test Vierge`, `663` masses GT) :* **`IoU ≥ 0.20 = 96.83 %`** (`642/663`, vs `95.8 %` pour `08f v3 TTA`) | `[0.20, 0.50[ = 18.25 %` | `IoU ≥ 0.50 = 78.58 %` (vs `82.0 %` pour `08f v3 TTA`) | `IoU ≥ 0.75 = 17.50 %`.

### 7.3 Audit stratifié par densité, sous-type, vue et appariement (*Test Vierge*)

| Strate | Effectif | `08f v3` Single (FROC / Can@1FP) | `08f v3` `6× TTA` (FROC / Can@1FP) | `EC-CrossSE` Single (FROC / Can@1FP) | **`EC-CrossSE` `6× TTA`** (FROC / Can@1FP) | Δ (`EC TTA − 08f TTA`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Non-Dense (`A/B`)** | `394` img / `17` can | `67.69 %` / `64.71 %` | `70.83 %` / `70.59 %` | `67.78 %` / `64.71 %` | **`72.69 %` / `70.59 %`** | **`+1.86 pt`** / `0.00 pt` |
| **Dense (`C/D`)** *(cible n°1)* | `308` img / `32` can | `58.42 %` / `37.50 %` | `59.85 %` / `40.62 %` | `58.75 %` / **`56.25 %`** | **`62.60 %` / `50.00 %`** | **`+2.75 pts` / `+9.38 pts`** |
| **Densité `C` (`3`)** | `289` img / `32` can | — | — | `59.34 %` / `56.25 %` | `62.65 %` / `50.00 %` | — |
| **Densité `D` (`4`)** | `19` img / `0` can | — | — | `55.56 %` / — | `60.32 %` / — *(AP50 `38.91 %`)* | — |
| **Écart `C/D − A/B`** | — | `-9.27 pts` / `-27.21 pts` | `-10.98 pts` / `-29.97 pts` | `-9.03 pts` / **`-8.46 pts`** | `-10.09 pts` / **`-20.59 pts`** | **Réduit** |
| `Mass` | `217` GT / `13` can | `64.52 %` | `64.52 %` | `65.44 %` / `92.31 %` | **`67.74 %` / `92.31 %`** *(AP50 `20.25 %`)* | **`+3.22 pts`** |
| `Focal Asymmetry (F/V)` | `364` GT / `24` can | `59.98 %` | `62.36 %` | `59.43 %` / `41.67 %` | **`63.37 %` / `41.67 %`** *(AP50 `17.49 %`)* | **`+1.01 pt`** |
| `ArchDistortion (Q/A)` | `82` GT / `12` can | `32.52 %` | `35.77 %` | `28.86 %` / `50.00 %` | **`36.59 %` / `33.33 %`** *(AP50 `1.33 %`)* | **`+0.82 pt`** |
| Vue `CC` / Vue `MLO` | `348` / `354` img | — | — | `65.52 %` / `61.79 %` | **`69.78 %` / `66.08 %`** *(AP50 `37.60 / 30.56 %`)* | — |
| `dual_supervised` / `single_ctx` | `626` / `76` img | — | — | `64.65 %` / `56.72 %` | **`68.57 %` / `61.19 %`** *(AP50 `35.26 / 21.77 %`)* | — |

### 7.4 Points opératoires verrouillés (`tau_Val`) et adaptatifs densité (*Test Vierge*)

#### (a) Seuils globaux verrouillés sur `Val` (`EC-CrossSE` `6× TTA-WBF`)
| Mode | `tau_Val` | FPPI Réalisé | Sens. Lésions | Sens. Cancers | Spéc. Saine (`0 FP`) | vs `08f v3 6× TTA` |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `high_precision_0.25fp` | `0.4769` | `0.2194` | **`45.40 %`** | **`44.90 %`** | **`79.51 %`** | `+1.96` lés. / **`+8.17` can.** / `+2.46` spéc. |
| `screening_0.5fp` | `0.3320` | `0.4558` | **`55.51 %`** | **`53.06 %`** | **`64.75 %`** | `+0.61` lés. / **`+8.16` can.** / `+2.45` spéc. |
| `balanced_1.0fp` | `0.1962` | **`1.0028`** | **`68.78 %`** | **`67.35 %`** (`33/49`) | **`34.43 %`** | **`+2.57` lés.** / **`+2.04` can.** / `+1.64` spéc. |
| `high_recall_2.0fp` | `0.1010` | `1.9858` | **`77.68 %`** | **`75.51 %`** (`37/49`) | `10.66 %` | **`+2.11` lés.** / **`+2.04` can.** |

#### (b) Seuils adaptatifs par densité (`A/B` vs `C/D`, *Test Vierge*)
| Mode adaptatif verrouillé Val | `08f v3` Single (FPPI / Lés. / Can / Spec) | `08f v3` `6× TTA` (FPPI / Lés. / Can / Spec) | `EC-CrossSE` Single (FPPI / Lés. / Can / Spec) | **`EC-CrossSE` `6× TTA`** (FPPI / Lés. / Can / Spec) |
| :--- | :---: | :---: | :---: | :---: |
| `adaptive_screening_0.5fp` | `0.472 / 50.1% / 51.0% / 71.3%` | `0.453 / 52.0% / 55.1% / 70.5%` | `0.526 / 53.9% / 57.1% / 56.6%` | `0.452 /` **`56.3%`** `/ 53.1% / 62.3%` |
| `adaptive_balanced_1.0fp` | `1.054 / 64.0% / 67.4% / 34.4%` | `1.054 / 67.4% / 65.3% / 34.4%` | `1.090 / 64.4% / 61.2% / 35.3%` | `1.014 /` **`68.9%`** `/` **`67.4%`** `/ 32.8%` |
| `adaptive_high_recall_1.5fp` | `1.541 / 68.9% / 71.4% / 25.4%` | `1.520 / 72.4% / 73.5% / 23.0%` | `1.556 / 70.9% / 63.3% / 21.3%` | `1.510 /` **`73.6%`** `/` **`73.5%`** `/ 17.2%` |

---

## 8. Limites, Perspective `EpiRoI-Match (v3)` et Références

### 8.1 Limites actuelles et enseignements empiriques de la v2

1. **Coût et complexité du pont dense pré-RPN.** Bien que la v2 prouve le gain causal du contraste épipolaire (`+3.03 pts` `ON − Shuffled`), opérer en `2048 × 2048` tokens sur `p4/p5` avant le RPN mobilise `~1.8 M` paramètres, exige `gradient_checkpointing` et un groupe `LR ×10` dédié aux scalaires (`σ_d, σ_r, γ, τ`).
2. **Précision géométrique fine (`IoU ≥ 0.50`) et `ArchDistortion`.** Le plafond `IoU ≥ 0.20` progresse à **`96.83 %`**, mais le plafond `IoU ≥ 0.50` plafonne à `78.58 %` (vs `82.0 %` pour `08f v3 TTA`), et les distorsions architecturales (`82` GT en Test, `12/49` cancers) restent le sous-type le plus difficile (`FROC = 36.59 %`, `AP50 = 1.33 %`) car le pont n’agit pas sur `p2/p3` et modifie légèrement les features avant la régression de boîte.
3. **Écart `dual_supervised` vs `single_with_companion`.** Les paires bi-annotées (`68.57 %`) surpassent les paires avec compagne non supervisée (`61.19 %`), suggérant un bénéfice potentiel du *Drop-View* aléatoire en entraînement.
4. **Incertitude géométrique `PNL` et déséquilibre constructeur.** La compression non linéaire induit une erreur médiane `~0.08` sur `d_PNL`, et la cohorte EMBED est majoritairement Hologic (`95.4 %`).
5. **Absence de vue controlatérale (`L ↔ R`).** `EC-CrossSE` exploite volontairement uniquement le couplage **ipsilatéral** (`CC ↔ MLO`), disponible à `~100 %` (contre `~17 %` pour `L ↔ R` dans EMBED).

### 8.2 Perspective directe : `EpiRoI-Match` (`v3`) — 100 % dans le détecteur

Puisque le bloc **`DINOv2 + SPM v3 + FPN + RPN`** atteint déjà **`92.2 % → 96.8 %`** de rappel plafond, la suite logique pour une future `v3` plus légère et plus précise consiste à **laisser `Backbone / FPN / RPN` 100 % intacts** et à déplacer la vérification épipolaire **à l’intérieur de `CascadeROIHeads` (`RoI ↔ RoI`)** :
- **~66 000 paramètres** au lieu de `1.8 M` (`÷27`) : une seule projection partagée (`512 → 128`) comparant chaque RoI cible aux `top-128` propositions RPN brutes de la vue compagne dans les bandes `|Δd_PNL| ≤ 0.12` (*In-Band*) vs `≥ 0.25` (*Out-of-Band*).
- **Découplage strict `BBox` / `Cls`** : régression de boîte **100 % mono-vue** (+ perte **`GIoU`** pour relever `IoU ≥ 0.50` et `AP50`), tandis que le score épipolaire modifie **uniquement `cls_score`** (aux étages 2 & 3).
- **Couverture native `p2/p3`** (cible directement les `ArchDistortion`) + supervision auxiliaire légère sur `ΔS_epi(RoI)` + `Drop-View 15 %`.
- **Ablation complémentaire v2** : `USE_OUT_OF_BAND_CONTRAST = False` (`γ = 0`, dossier `pmvnet_cosse_...`) pour isoler l’apport pur du terme hors-bande en sein dense `C/D`.

### 8.3 Références Bibliographiques

1. **Jeong JJ, Vey BL, Bhimireddy A, et al.** *The EMory BrEast imaging Dataset (EMBED): A Racially Diverse, Granular Dataset of 3.4 Million Screening and Diagnostic Mammographic Images.* Radiology: Artificial Intelligence, 2023; 5(1):e220047.
2. **Mongan J, Moy L, Kahn CE Jr.** *Checklist for Artificial Intelligence in Medical Imaging (CLAIM): A Guide for Authors and Reviewers.* Radiology: Artificial Intelligence, 2020; 2(2):e200029.
3. **Tejani AS, Klontzas ME, Gatti AA, et al.** *Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 Update.* Radiology: Artificial Intelligence, 2024.
4. **Oquab M, Darcet T, Moutakanni T, et al.** *DINOv2: Learning Robust Visual Features without Supervision.* Transactions on Machine Learning Research (TMLR), 2024.
5. **Li Y, Mao H, Girshick R, He K.** *Exploring Plain Vision Transformer Backbones for Object Detection (ViTDet).* ECCV, 2022.
6. **Chen Z, Duan Y, Wang W, He J, Lu T, Dai J, Qiao Y.** *Vision Transformer Adapter for Dense Predictions (ViT-Adapter).* ICLR, 2023.
7. **Cai Z, Vasconcelos N.** *Cascade R-CNN: Delving into High Quality Object Detection.* CVPR, 2018.
8. **Hu EJ, Shen Y, Wallis P, et al.** *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR, 2022.
9. **Kumar A, Raghunathan A, Jones R, Ma T, Liang P.** *Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution (LP-FT).* ICLR, 2022.
10. **Hu J, Shen L, Sun G.** *Squeeze-and-Excitation Networks (SENet).* CVPR, 2018.
11. **Zhang L, Rao A, Agrawala M.** *Adding Conditional Control to Text-to-Image Diffusion Models (ControlNet / ZeroConv).* ICCV, 2023.
12. **Solovyev R, Wang W, Gabruseva T.** *Weighted Boxes Fusion: Ensembling Boxes from Different Object Detection Models.* Image and Vision Computing, 2021; 107:104117.
13. **Ma J, Li X, Li H, Wang R, Menze B, Zheng WS.** *Cross-View Relation Networks for Mammogram Mass Detection (CVR-RCNN).* ICPR, 2021.
14. **Liu Y, Zhang F, Zhang Q, Zhang S, Wang Y, Yu Y.** *Cross-View Correspondence Reasoning Based on Bipartite Graph Convolutional Network for Mammogram Mass Detection.* CVPR, 2020.
15. **Seo H, et al.** *PMVnet: Paired Mammogram View-based Network for Breast Lesion Detection/Segmentation* (double U-Net, corrélation cosinus et recalibration SE inter-vues).
16. **Ribli D, Horváth A, Unger Z, Pollner P, Csabai I.** *Detecting and Classifying Lesions in Mammograms with Deep Learning.* Scientific Reports, 2018; 8:4165.
17. **Nguyen HT, Nguyen HQ, Pham HH, et al.** *VinDr-Mammo: A Large-Scale Benchmark Dataset for Computer-Aided Diagnosis in Full-Field Digital Mammography.* Scientific Data, 2023; 10:277.
