# Projet 7 — Classification d'images (OpenClassrooms)

## Sommaire

- [1) Mise en place du projet](#1-mise-en-place-du-projet)
- [2) Smoke test (device + imports)](#2-smoke-test-device--imports)
- [3) Notebook d'exploration des données](#3-notebook-dexploration-des-données)
- [4) Notebook de preprocessing et extraction de features](#4-notebook-de-preprocessing-et-extraction-de-features)
- [5) Doublons exacts et stratégie de suppression](#5-doublons-exacts-et-stratégie-de-suppression)
- [6) Quasi-doublons : point d’attention méthodologique](#6-quasi-doublons--point-dattention-méthodologique)
- [7) Commandes utiles](#7-commandes-utiles)
- [8) Config projet](#8-config-projet)
- [9) Notes importantes pour le projet 7](#9-notes-importantes-pour-le-projet-7)
- [10) Pseudo-labelling (étape 3)](#10-pseudo-labelling-étape-3)
- [11) Baseline supervisée (étape 4)](#11-baseline-supervisée-étape-4)
- [12) Semi-supervisé (étape 4)](#12-semi-supervisé-étape-4)
- [13) Tuning hyperparamètres & comparaison finale (étape 4)](#13-tuning-hyperparamètres--comparaison-finale-étape-4)
- [14) Évaluation multi-seeds (étape 4)](#14-évaluation-multi-seeds-étape-4)

## 1) Mise en place du projet

Structure de départ du projet : arborescence, Poetry, configuration centralisée, notebook de smoke test et commandes utiles.

```text
.
├── data/
│   ├── external/
│   ├── interim/
│   ├── processed/
│   └── raw/
├── logs/
├── models/
├── notebooks/
│   ├── 00_smoke_test.ipynb
│   ├── 00_near_duplicates_review.ipynb
│   ├── 01_import_data.ipynb
│   ├── 02_preprocessing_and_feature_extraction.ipynb
│   ├── 03_unsupervised_analysis.ipynb
│   └── 04_semi_supervised_method.ipynb
├── reports/
│   └── figures/
├── scripts/
│   ├── dry_run_repro.py
│   ├── find_duplicated_hashes.py
│   ├── find_near_duplicates.py
│   └── smoke_test.py
├── src/
│   ├── __init__.py
│   ├── config.py
│   └── utils/
│       ├── __init__.py
│       ├── duplicated_hashes.py
│       ├── images.py
│       └── io.py
├── tests/
├── .gitignore
├── Makefile
├── pyproject.toml
└── README.md
```

```bash
poetry env use python3.12
poetry install
```

Si nécessaire (macOS/Homebrew) :
```bash
poetry env use /opt/homebrew/bin/python3.12
poetry install
```

```bash
poetry shell
```

Alternative sans shell :
```bash
poetry run python -V
```

## 2) Smoke test (device + imports)

Notebook :
- Ouvrir `notebooks/00_smoke_test.ipynb`
- Sélectionner le kernel Poetry
- Exécuter les cellules

Script :
```bash
make smoke
# ou
poetry run python scripts/smoke_test.py
```

Run dry de reproductibilité :
```bash
poetry run python scripts/dry_run_repro.py
```

Ce script écrit :
- un log JSON dans `logs/runs/<run_name>/run_info.json`
- une ligne de synthèse dans `logs/runs_summary.csv`
- un fichier texte dans `logs/runs/<run_name>/notes.txt`
- une figure de test dans `reports/figures/`

## 3) Notebook d'exploration des données

Le notebook `notebooks/01_import_data.ipynb` couvre l'étape d'import et d'exploration initiale du dataset :
- vérification de l'arborescence
- inventaire des images
- contrôle des formats, tailles et canaux
- exploration visuelle par échantillons
- contrôles qualité simples (images corrompues, doublons exacts, quasi-doublons, outliers)

Exports utiles générés par le notebook :
- `data/processed/step1/problem_files.csv` : liste consolidée des fichiers problématiques détectés
- `data/processed/step1/unlabeled_files_to_remove.csv` : liste des fichiers non labellisés à supprimer selon la règle retenue pour les doublons exacts
- `data/processed/step1/near_duplicates.txt` : résultats textuels de la détection des quasi-doublons

## 4) Notebook de preprocessing et extraction de features

Le notebook `notebooks/02_preprocessing_and_feature_extraction.ipynb` couvre l'étape 2 du projet : préparation des images et extraction d'embeddings avec un backbone pré-entraîné.

Principaux éléments couverts :
- définition de deux pipelines de transformation (`eval_transforms` et `train_transforms`)
- redimensionnement des images en `224×224`
- conversion grayscale → RGB (3 canaux) pour compatibilité avec `ResNet18`
- normalisation avec les statistiques `ImageNet`
- augmentations légères pour l'entraînement (`RandomRotation`, `RandomAffine`)
- création d'un `Dataset` PyTorch et d'un `DataLoader`
- extraction des embeddings via un hook sur la couche `avgpool` de `ResNet18`
- contrôles d'exploitabilité des embeddings (shape, dtype, absence de `NaN` / `Inf`, stats descriptives)
- sauvegarde des embeddings et des métadonnées associées
- vérification du rechargement depuis disque

Sorties générées par le notebook :
- `data/processed/embeddings/resnet18_avgpool.npy` : matrice d'embeddings `95 × 512` en `float32`
- `data/processed/embeddings/resnet18_metadata.csv` : métadonnées associées (`filename`, `label`, `label_idx`)

## 5) Doublons exacts et stratégie de suppression

L'exploration du dataset a mis en évidence des **doublons exacts** (fichiers avec le même hash SHA256).

Bilan observé à l'étape 1 :
- `186` fichiers impliqués dans des doublons exacts
- `90` groupes de doublons exacts
- `59` groupes uniquement dans `sans_label`
- `31` groupes entre `avec_labels` et `sans_label`

### Point de vigilance
- certains doublons se trouvent entre `avec_labels` et `sans_label`
- ces doublons ne sont pas considérés comme intentionnels
- ils doivent être traités avant les étapes suivantes pour éviter une redondance inutile et un risque de fuite d'information

### Règle retenue
- si un doublon exact existe entre `avec_labels` et `sans_label`, la version **labellisée** est conservée
- la version **non labellisée** correspondante est supprimée
- si plusieurs doublons exacts existent uniquement dans `sans_label`, une seule occurrence est conservée et les autres sont supprimées
- les doublons ne sont pas supprimés automatiquement dans le notebook ; une liste dédiée est exportée pour traçabilité

### Export associé
- `data/processed/step1/unlabeled_files_to_remove.csv` : liste des fichiers non labellisés à supprimer selon la règle retenue

### Script dédié

Le script `scripts/find_duplicated_hashes.py` permet de :
- recalculer les hashes SHA256 sur le dataset
- qualifier les groupes de doublons exacts
- lister les fichiers à supprimer selon la règle retenue
- exporter des grilles d'illustration en PNG pour vérification visuelle

Exports produits par ce script :
- `data/processed/step1/duplicate_files_to_remove.csv`
- `data/processed/step1/duplicate_problem_files.csv`
- `reports/figures/duplicate_groups_size_2_part_*.png`
- `reports/figures/duplicate_groups_size_3.png`

## 6) Quasi-doublons : détection et filtrage

Une analyse complémentaire a mis en évidence de nombreux **quasi-doublons** (images très similaires après comparaison perceptuelle), y compris après certaines transformations simples (`flip_h`, `flip_v`, `rot180`).

### Seuil retenu : 98.5 %

Après revue visuelle des paires entre 98 % et 98.5 % (faux positifs identifiés), le seuil de suppression a été fixé à **98.5 %**.

Bilan observé :
- `110` paires détectées (≥ 98.5 %)
- `188` images distinctes impliquées
- `89` clusters de quasi-doublons
- `99` images supprimées (1 gardée par cluster) : 95 non-label, 4 normal, 0 cancer

### Stratégie de filtrage
- les quasi-doublons identifiés sont exclus dans les notebooks **02** (embeddings labeled) et **03** (clustering + pseudo-labelling)
- la liste des images à supprimer est exportée dans `data/processed/step1/near_duplicates_to_remove.csv`
- dans chaque cluster, l’image **labellisée** est conservée en priorité

### Fichiers associés
- `notebooks/00_near_duplicates_review.ipynb` : revue visuelle et export CSV
- `scripts/find_near_duplicates.py` : détection pixel-à-pixel avec transformations
- `data/processed/step1/near_duplicates.txt` : résultats bruts (toutes paires ≥ 95 %)
- `data/processed/step1/near_duplicates_to_remove.csv` : 99 images à exclure

## 7) Commandes utiles

Le `Makefile` fournit des raccourcis facultatifs vers les commandes Poetry.

Exemples :
```bash
make install      # poetry install
make test         # pytest
make lint         # ruff check src tests
make format       # black src tests
make smoke        # script de smoke test
```

Exemples utiles pour les contrôles qualité :
```bash
poetry run python scripts/find_duplicated_hashes.py
poetry run python scripts/find_near_duplicates.py
```

Toutes les commandes peuvent aussi être lancées avec `poetry run ...`.

## 8) Config projet

Le fichier `src/config.py` centralise :
- les chemins (`data/`, `notebooks/`, `reports/`, `models/`, etc.)
- les chemins dédiés aux données labellisées et non labellisées
- les répertoires de logs / runs
- la seed
- les paramètres image (taille, batch size, workers)
- le choix du device (`cpu`, `cuda`, `mps`)
- quelques helpers (création des dossiers, seed, résumé de config)

Le fichier peut évoluer au fil du projet (paths des embeddings, pseudo-labels, etc.).

## 9) Notes importantes pour le projet 7

- Séparer les données fortement labellisées et faiblement labellisées (pseudo-labels / clustering)
- Sauvegarder les artefacts intermédiaires (embeddings, visualisations, résultats)
- La seed de reproductibilité est définie dans `src/config.py`
- Les doublons exacts entre sous-ensembles ont été détectés dès l'étape 1 et font l'objet d'une stratégie de suppression documentée dans ce README
- Les quasi-doublons (≥ 98.5 % de similarité) sont détectés au notebook 00 et filtrés dans les notebooks 02 et 03 (99 images exclues)
- Les embeddings `ResNet18 avgpool` sont extraits à l'étape 2 et sauvegardés dans `data/processed/embeddings/` pour les étapes suivantes (clustering, classification)

## 10) Pseudo-labelling (étape 3)

Le notebook `notebooks/03_unsupervised_analysis.ipynb` inclut, après l'analyse non supervisée, une section de **pseudo-labelling** des images non labellisées.

### Pipeline

1. Extraction des embeddings ResNet18 (`avgpool`, 512 dims) pour les 1 203 images non labellisées (après déduplication + filtrage quasi-doublons)
2. Application du pipeline ajusté sur les données labellisées (jamais de re-fit) :
   - `StandardScaler.transform()` → `PCA(50).transform()` → `KMeans(k=2).predict()`
3. Calcul des scores de confiance (ratio de distances aux centroïdes, borné [0.5, 1.0])
4. Sauvegarde des pseudo-labels dans `data/processed/weak_labels/`

### Séparation stricte labeled / weakly_labeled

Les données **fortement labellisées** et **faiblement labellisées** (pseudo-labels) sont toujours maintenues séparées :

| Artefact | Chemin |
|---|---|
| Embeddings labeled | `data/processed/embeddings/resnet18_avgpool.npy` (95 × 512) |
| Metadata labeled | `data/processed/embeddings/resnet18_metadata.csv` |
| Embeddings unlabeled | `data/processed/embeddings/resnet18_avgpool_unlabeled.npy` (1203 × 512) |
| **Pseudo-labels** | **`data/processed/weak_labels/pseudo_labels.csv`** |
| Manifeste labeled | `data/processed/weak_labels/strongly_labeled_manifest.csv` |

### Garde-fous de non-contamination

Des assertions dans le notebook vérifient systématiquement :
1. **0 fichier en commun** entre les sets labeled et pseudo-labeled
2. **Chemins de sortie distincts** pour chaque artefact
3. **Embeddings labellisés intacts** après l'opération (vérification `np.allclose`)
4. **Cohérence des tailles** : labeled + pseudo = total attendu

## 11) Baseline supervisée (étape 4)

Le notebook `notebooks/04_semi_supervised_method.ipynb` construit une **baseline supervisée pure** entraînée uniquement sur les images fortement labellisées, servant de référence pour la comparaison avec le semi-supervisé.

### Pipeline

1. Chargement des images labellisées (exclusion des doublons + quasi-doublons)
2. Split stratifié train (70%) / val (15%) / test (15%)
3. Phase 1 : fine-tune du head de classification (backbone ResNet18 gelé, lr=1e-3)
4. Phase 2 : dégel partiel de `layer4` + fine-tune à lr réduit (1e-4)
5. Évaluation sur le jeu de test : F1 weighted, accuracy, ROC-AUC, confusion matrix
6. Logging MLflow + sauvegarde modèle et courbes d'apprentissage

### Gestion du déséquilibre

- `WeightedRandomSampler` pour équilibrer les classes dans le train loader
- Métrique principale : F1 weighted (adaptée au déséquilibre)

### Artefacts

| Artefact | Chemin |
|---|---|
| Modèle (best) | `models/baseline_best.pt` |
| Courbes d'apprentissage | `reports/figures/baseline_learning_curves.png` |
| Confusion matrix | `reports/figures/baseline_confusion_matrix.png` |
| Splits | `data/processed/splits/{train,val,test}.csv` |

### Definition of Done

- Score baseline (F1, ROC-AUC) sur le jeu de test
- Confusion matrix
- Modèle sauvegardé + courbes d'apprentissage
- Run MLflow loggé

## 12) Semi-supervisé (étape 4)

Le même notebook `notebooks/04_semi_supervised_method.ipynb` inclut (partie 2) une approche **semi-supervisée** : pré-entraînement sur les pseudo-labels puis fine-tune sur les labels forts.

### Pipeline

1. Chargement des 1 203 pseudo-labels + assertions de non-contamination (0 overlap avec train/val/test)
2. Pré-entraînement sur weak labels (backbone gelé, lr=1e-3, `label_smoothing=0.1`)
3. Fine-tune head sur labels forts (backbone gelé, lr=1e-3)
4. Dégel `layer4` + fine-tune (lr=1e-4)
5. Évaluation sur le même test set (15 images)
6. Comparaison avec la baseline supervisée

### Résultats comparés

| Métrique | Baseline | Semi-supervisé | Delta |
|---|---|---|---|
| Train F1 (last epoch) | 0.940 | 0.955 | +0.015 |
| Test F1 (weighted) | **0.933** | 0.866 | -0.067 |
| Test ROC-AUC | **1.000** | **1.000** | 0.000 |
| Test Accuracy | **0.933** | 0.867 | -0.067 |

**Conclusion** : le pré-entraînement sur les pseudo-labels n'apporte pas de gain sur ce dataset (-6.7 pts F1). Les scores train sont comparables — la différence se situe en généralisation. Causes probables : qualité limitée des pseudo-labels (confiance ~0.58), bruit résiduel malgré le label smoothing.

### Artefacts

| Artefact | Chemin |
|---|---|
| Modèle pré-entraîné | `models/semi_pretrained.pt` |
| Modèle semi (best) | `models/semi_best.pt` |
| Courbes semi | `reports/figures/semi_learning_curves.png` |
| Confusion semi | `reports/figures/semi_confusion_matrix.png` |
| Comparaison matrices | `reports/figures/comparison_confusion_matrices.png` |
| MLflow run | `semi_supervised` |

## 13) Tuning hyperparamètres & comparaison finale (étape 4)

Le notebook 04 inclut (partie 3) un **tuning léger** d'hyperparamètres : 8 configurations testées (4 baseline + 4 semi-supervisé) pour vérifier la robustesse des conclusions.

### Configurations testées

| Config | Stratégie | Description |
|---|---|---|
| `base_default` | baseline | Config de référence |
| `base_no_unfreeze` | baseline | Head seul, sans dégel layer4 |
| `base_bs16` | baseline | Batch size 16 |
| `base_dropout05` | baseline | Dropout 0.5 |
| `semi_default` | semi | Config de référence |
| `semi_high_conf` | semi | Pseudo-labels haute confiance (≥ 0.65) |
| `semi_ls02` | semi | Label smoothing 0.2 |
| `semi_no_ls` | semi | Sans label smoothing |

### Résultats (triés par F1 test)

| Config | F1 test | AUC | FN | FP |
|---|---|---|---|---|
| `semi_ls02` | **0.933** | 1.000 | 1 | 0 |
| `base_default` | **0.933** | 1.000 | 0 | 1 |
| `base_dropout05` | **0.933** | 1.000 | 0 | 1 |
| `semi_default` | 0.866 | 1.000 | 2 | 0 |
| `base_bs16` | 0.866 | 0.929 | 2 | 0 |
| `semi_no_ls` | 0.866 | 1.000 | 2 | 0 |
| `base_no_unfreeze` | 0.733 | 0.929 | 2 | 2 |
| `semi_high_conf` | 0.667 | 0.786 | 3 | 2 |

### Décision finale

Les F1 sont quasi-identiques entre `semi_ls02` (0.9333) et `base_default` (0.9327). Cependant :
- La baseline a **0 FN** (aucun cancer raté) vs 1 FN pour le semi
- Le dégel de layer4 est indispensable (sans = -20 pts F1)
- Le filtrage par haute confiance dégrade fortement les résultats
- Sur 15 images test, 1 erreur = ~6.7 pts F1 → conclusions fragiles

**Verdict** : les deux approches sont comparables. En contexte médical, la baseline (0 FN) est préférable.

### Artefacts

| Artefact | Chemin |
|---|---|
| Barplot F1 | `reports/figures/hyperparams_comparison_f1.png` |
| Top 3 confusion matrices | `reports/figures/hyperparams_top3_confusion.png` |
| Tableau CSV | `reports/figures/hyperparams_comparison.csv` |
| MLflow run | `hyperparams_comparison` |

## 14) Évaluation multi-seeds (étape 4)

Évaluation robuste sur **5 seeds** (splits différents) pour vérifier la stabilité des conclusions.

### Protocole

- Seeds : `[0, 1, 2, 3, 4]` — chaque seed produit un split train/val/test différent
- 2 runs par seed : baseline (supervisé pur) + semi-supervisé (label_smoothing=0.2)
- Garde-fous anti data leakage : assert 0 overlap pseudo ∩ {train, val, test} pour chaque seed
- 10 runs MLflow avec tag `multiseed=true`

### Résultats agrégés (moyenne ± std)

| Métrique | Baseline | Semi-supervisé |
|---|---|---|
| F1 test | **0.919 ± 0.088** | 0.919 ± 0.111 |
| ROC-AUC | **0.975 ± 0.030** | 0.950 ± 0.050 |
| Recall cancer | 0.900 ± 0.105 | 0.900 ± 0.163 |
| FN moyen | **0.8 ± 0.8** | 0.8 ± 1.3 |

### Conclusion

F1 et FN moyens identiques sur 5 seeds. La baseline a une **variance plus faible** (plus stable) et une **AUC légèrement meilleure**. Par prudence médicale, la **baseline supervisée pure reste le choix par défaut**.

### Artefacts

| Artefact | Chemin |
|---|---|
| Tableau CSV multi-seeds | `reports/figures/multiseed_results.csv` |
| Confusion matrices (10) | `reports/figures/multiseed_*_cm.png` |
| MLflow runs | 10 runs individuels + `multiseed_summary` |
