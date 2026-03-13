# Projet 7 — BrainScanAI : classification d’IRM cérébrales

## Sommaire

- [1) Mise en place du projet](#1-mise-en-place-du-projet)
- [2) Vérification rapide (device + imports)](#2-vérification-rapide-device--imports)
- [3) Notebook d'exploration des données](#3-notebook-dexploration-des-données)
- [4) Notebook de prétraitement et extraction d'embeddings](#4-notebook-de-prétraitement-et-extraction-dembeddings)
- [5) Doublons exacts et stratégie de suppression](#5-doublons-exacts-et-stratégie-de-suppression)
- [6) Quasi-doublons : point d’attention méthodologique](#6-quasi-doublons--point-dattention-méthodologique)
- [7) Commandes utiles](#7-commandes-utiles)
- [8) Config projet](#8-config-projet)
- [9) Pseudo-labellisation (étape 3)](#9-pseudo-labellisation-étape-3)
- [10) Référence supervisée (étape 4)](#10-référence-supervisée-étape-4)
- [11) Approche semi-supervisée (étape 4)](#11-approche-semi-supervisée-étape-4)
- [12) Réglages simples et comparaison finale (étape 4)](#12-réglages-simples-et-comparaison-finale-étape-4)
- [13) Évaluation multi-seeds (étape 4)](#13-évaluation-multi-seeds-étape-4)

## Notebooks

- `00_smoke_test.ipynb` : vérifie l’environnement, les imports et le device
- `00_near_duplicates_review.ipynb` : revue visuelle des quasi-doublons détectés
- `01_import_data.ipynb` : import, exploration initiale et nettoyage (à exécuter après `00_near_duplicates_review.ipynb`)
- `02_preprocessing_and_feature_extraction.ipynb` : prétraitement des images et extraction des embeddings
- `03_unsupervised_analysis.ipynb` : analyse non supervisée et pseudo-labellisation
- `04_semi_supervised_method.ipynb` : référence supervisée, semi-supervisé, variantes et comparaison
- `05_error_analysis_best_models.ipynb` : analyse qualitative des erreurs des meilleurs modèles
- `06_error_patterns_multiseed.ipynb` : motifs d’erreurs sur plusieurs seeds

**Ordre conseillé pour l’étape 1**

Exécuter d’abord `00_near_duplicates_review.ipynb`, puis `01_import_data.ipynb`, afin que les quasi-doublons validés soient bien pris en compte dans le nettoyage.

## 1) Mise en place du projet

Structure de départ du projet : arborescence, Poetry, configuration centralisée, notebook de vérification rapide et commandes utiles.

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
│   ├── 04_semi_supervised_method.ipynb
│   ├── 05_error_analysis_best_models.ipynb
│   └── 06_error_patterns_multiseed.ipynb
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

## 2) Vérification rapide (device + imports)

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

Le notebook `notebooks/01_import_data.ipynb` couvre l'étape d'import et d'exploration initiale du jeu de données :
- vérification de l'arborescence
- inventaire des images
- contrôle des formats, tailles et canaux
- exploration visuelle par échantillons
- contrôles qualité simples (images corrompues, doublons exacts, quasi-doublons, outliers)

Exports utiles générés par le notebook :
- `data/processed/step1/problem_files.csv` : source interne de référence pour les exclusions décidées à l'étape 1 (`a_supprimer=True`)
- `data/processed/step1/duplicate_files_to_remove.csv` : export d'audit des doublons exacts

> **Note**
> 
> Le notebook `01_import_data.ipynb` suppose que la revue des quasi-doublons a déjà été faite.
> Il faut donc exécuter `00_near_duplicates_review.ipynb` avant `01_import_data.ipynb` afin de générer le fichier `data/processed/step1/near_duplicates_to_remove.csv`.

## 4) Notebook de prétraitement et extraction d'embeddings

Le notebook `notebooks/02_preprocessing_and_feature_extraction.ipynb` couvre l'étape 2 du projet : préparation des images et extraction d'embeddings avec un modèle pré-entraîné.

Principaux éléments couverts :
- définition de deux pipelines de transformation (`eval_transforms` et `train_transforms`)
- redimensionnement des images en `224×224`
- conversion grayscale → RGB (3 canaux) pour compatibilité avec `ResNet18`
- normalisation avec les statistiques `ImageNet`
- augmentations légères pour l'entraînement (`RandomRotation`, `RandomAffine`)
- création d'un `Dataset` PyTorch et d'un `DataLoader`
- extraction des embeddings à partir de la couche `avgpool` de `ResNet18`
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
- `data/processed/step1/problem_files.csv` : exclusions internes retenues pour le pipeline (`97` fichiers uniques : `96` sans label, `1` normal)
- `data/processed/step1/duplicate_files_to_remove.csv` : export d'audit des doublons exacts (`96` suppressions)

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
- `99` images supprimées (1 gardée par cluster) : 95 sans label, 4 normal, 0 cancer

### Stratégie de filtrage
- les quasi-doublons identifiés sont exclus dans les notebooks **02** (embeddings labellisés) et **03** (clustering + pseudo-labellisation)
- la liste des images à supprimer est exportée dans `data/processed/step1/near_duplicates_to_remove.csv`
- dans chaque cluster, l’image **labellisée** est conservée en priorité

### Fichiers associés
- `notebooks/00_near_duplicates_review.ipynb` : revue visuelle et export CSV
- `scripts/find_near_duplicates.py` : détection pixel-à-pixel avec transformations
- `data/processed/step1/near_duplicates_to_remove.csv` : 99 images à exclure (export principal utilisé dans le pipeline)
- `data/processed/step1/near_duplicates.txt` : résultats bruts (toutes paires ≥ 95 %, générés par le notebook de revue)

### Bilan de nettoyage retenu pour la suite

- exclusions internes via `problem_files.csv` : `97` fichiers uniques (`96` sans label, `1` normal, `0` cancer)
- quasi-doublons externes via `near_duplicates_to_remove.csv` : `99` fichiers (`95` sans label, `4` normal, `0` cancer)
- images supprimées au total après union : `196`
- jeu de données final : `1310 / 1506`
- `sans_label` : `1215 / 1406`
- avec labels : `95 / 100` (`50` cancer, `45` normal)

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
- les paramètres image (taille, taille de lot, workers)
- le choix du device (`cpu`, `cuda`, `mps`)
- quelques helpers (création des dossiers, seed, résumé de config)

Le fichier peut évoluer au fil du projet (chemins des embeddings, pseudo-labels, etc.).

## 9) Pseudo-labellisation (étape 3)

Le notebook `notebooks/03_unsupervised_analysis.ipynb` inclut, après l'analyse non supervisée, une section de **pseudo-labellisation** des images non labellisées.

### Pipeline

1. Extraction des embeddings ResNet18 (`avgpool`, 512 dims) pour les `1 215` images non labellisées conservées après application de `problem_files.csv` + `near_duplicates_to_remove.csv`
2. Application du pipeline ajusté sur les données labellisées (jamais de re-fit) :
   - `StandardScaler.transform()` → `PCA(50).transform()` → `KMeans(k=2).predict()`
3. Calcul des scores de confiance (ratio de distances aux centroïdes, borné [0.5, 1.0])
4. Sauvegarde des pseudo-labels dans `data/processed/weak_labels/`

### Séparation stricte labels forts / pseudo-labels

Les données **fortement labellisées** et les **pseudo-labels** sont toujours maintenus séparés :

| Artefact | Chemin |
|---|---|
| Embeddings labellisés | `data/processed/embeddings/resnet18_avgpool.npy` (95 × 512) |
| Métadonnées labellisées | `data/processed/embeddings/resnet18_metadata.csv` |
| Embeddings sans label | `data/processed/embeddings/resnet18_avgpool_unlabeled.npy` (1215 × 512) |
| **Pseudo-labels** | **`data/processed/weak_labels/pseudo_labels.csv`** |
| Manifeste des labels forts | `data/processed/weak_labels/strongly_labeled_manifest.csv` |

### Garde-fous de non-contamination

Des assertions dans le notebook vérifient systématiquement :
1. **0 fichier en commun** entre les ensembles labels forts et pseudo-labels
2. **Chemins de sortie distincts** pour chaque artefact
3. **Embeddings labellisés intacts** après l'opération (vérification `np.allclose`)
4. **Cohérence des tailles** : labels forts + pseudo-labels = total attendu

## 10) Référence supervisée (étape 4)

Le notebook `notebooks/04_semi_supervised_method.ipynb` construit une **référence supervisée pure** entraînée uniquement sur les images fortement labellisées, servant de point de comparaison pour le semi-supervisé.

### Pipeline

1. Chargement des images labellisées (exclusion des doublons + quasi-doublons)
2. Split stratifié train (70%) / val (15%) / test (15%)
3. Phase 1 : ajustement de la couche finale (`ResNet18` gelé, lr=1e-3)
4. Phase 2 : dégel partiel de `layer4` + ajustement fin à lr réduit (1e-4)
5. Évaluation sur le jeu de test : F1 weighted, accuracy, ROC-AUC, confusion matrix
6. Logging MLflow + sauvegarde modèle et courbes d'apprentissage

### Gestion du déséquilibre

- `WeightedRandomSampler` pour équilibrer les classes dans le loader d'entraînement
- Métrique principale : F1 weighted (adaptée au déséquilibre)

### Artefacts

| Artefact | Chemin |
|---|---|
| Modèle (best) | `models/baseline_best.pt` |
| Courbes d'apprentissage | `reports/figures/baseline_learning_curves.png` |
| Confusion matrix | `reports/figures/baseline_confusion_matrix.png` |
| Splits | `data/processed/splits/{train,val,test}.csv` |

### Livrables attendus

- Score baseline (F1, ROC-AUC) sur le jeu de test
- Confusion matrix
- Modèle sauvegardé + courbes d'apprentissage
- Run MLflow loggé

## 11) Approche semi-supervisée (étape 4)

Le même notebook `notebooks/04_semi_supervised_method.ipynb` inclut (partie 2) une approche **semi-supervisée** : pré-entraînement sur les pseudo-labels puis ajustement sur les labels forts.

### Pipeline

1. Chargement des `1 215` pseudo-labels + vérifications de non-contamination (0 fichier en commun avec train/val/test)
2. Pré-entraînement sur pseudo-labels (`ResNet18` gelé, lr=1e-3, `label_smoothing=0.1`)
3. Ajustement de la couche finale sur labels forts (`ResNet18` gelé, lr=1e-3)
4. Dégel `layer4` + ajustement fin (lr=1e-4)
5. Évaluation sur le même test set (15 images)
6. Comparaison avec la référence supervisée

### Résultats comparés

| Métrique | Baseline | Semi-supervisé | Delta |
|---|---|---|---|
| Train F1 (last epoch) | 0.924 | **0.985** | +0.060 |
| Test F1 (weighted) | 0.635 | **0.867** | +0.232 |
| Test ROC-AUC | 0.911 | **0.964** | +0.054 |
| Test Accuracy | 0.667 | **0.867** | +0.200 |

**Conclusion** : sur le run principal par défaut (`seed=42`), le semi-supervisé fait mieux que la référence supervisée brute. En revanche, ce signal ne suffit pas à conclure, car les réglages simples montrent ensuite qu'une référence légèrement ajustée reprend l'avantage. Il faut donc lire cette partie comme un point de départ, pas comme le verdict final.

### Artefacts

| Artefact | Chemin |
|---|---|
| Modèle pré-entraîné | `models/semi_pretrained.pt` |
| Modèle semi (best) | `models/semi_best.pt` |
| Courbes semi | `reports/figures/semi_learning_curves.png` |
| Confusion semi | `reports/figures/semi_confusion_matrix.png` |
| Comparaison matrices | `reports/figures/comparison_confusion_matrices.png` |
| MLflow run | `semi_supervised` |

## 12) Réglages simples et comparaison finale (étape 4)

Le notebook 04 inclut (partie 3) quelques **réglages simples** : 8 configurations testées (4 référence supervisée + 4 semi-supervisé) pour vérifier la robustesse des conclusions.

### Configurations testées

| Config | Stratégie | Description |
|---|---|---|
| `base_default` | baseline | Config de référence |
| `base_no_unfreeze` | baseline | Couche finale seule, sans dégel de `layer4` |
| `base_bs16` | baseline | Taille de lot 16 |
| `base_dropout05` | baseline | Dropout 0.5 |
| `semi_default` | semi | Config de référence |
| `semi_high_conf` | semi | Pseudo-labels haute confiance (≥ 0.65) |
| `semi_ls02` | semi | Label smoothing 0.2 |
| `semi_no_ls` | semi | Sans label smoothing |

### Résultats (triés par F1 test)

| Config | F1 test | AUC | FN | FP |
|---|---|---|---|---|
| `base_dropout05` | **0.933** | 0.964 | 0 | 1 |
| `semi_default` | 0.867 | 0.964 | 1 | 1 |
| `semi_ls02` | 0.867 | 0.964 | 1 | 1 |
| `semi_no_ls` | 0.800 | 0.946 | 2 | 1 |
| `semi_high_conf` | 0.798 | 0.911 | 1 | 2 |
| `base_bs16` | 0.789 | 0.893 | 0 | 3 |
| `base_default` | 0.635 | 0.911 | 5 | 0 |
| `base_no_unfreeze` | 0.635 | 0.911 | 5 | 0 |

### Décision finale

Sur le split principal, le semi-supervisé par défaut fait mieux que la référence brute, mais la meilleure configuration globale reste une **référence supervisée ajustée** :
- `base_dropout05` atteint `F1=0.9327`, avec `0 FN` et `1 FP` ;
- les meilleures variantes semi plafonnent à `F1=0.8667`, avec `1 FN` et `1 FP` ;
- le filtrage haute confiance dégrade fortement les résultats ;
- sur 15 images test, une seule erreur change fortement les métriques, donc il faut rester prudent.

**Verdict** : ces réglages simples ne confirment pas un avantage du semi-supervisé. À ce stade, la référence supervisée reste la meilleure option.

### Artefacts

| Artefact | Chemin |
|---|---|
| Barplot F1 | `reports/figures/hyperparams_comparison_f1.png` |
| Top 3 confusion matrices | `reports/figures/hyperparams_top3_confusion.png` |
| Tableau CSV | `reports/figures/hyperparams_comparison.csv` |
| MLflow run | `hyperparams_comparison` |

## 13) Évaluation multi-seeds (étape 4)

Évaluation robuste sur **5 seeds** (splits différents) pour vérifier la stabilité des conclusions.

### Protocole

- Seeds : `[0, 1, 2, 3, 4]` — chaque seed produit un split train/val/test différent
- 2 runs par seed : baseline (supervisé pur) + semi-supervisé (label_smoothing=0.2)
- Garde-fous contre la fuite d'information : assertion `0` recouvrement pseudo ∩ {train, val, test} pour chaque seed
- 10 runs MLflow avec tag `multiseed=true`

### Résultats agrégés (moyenne ± std)

| Métrique | Baseline | Semi-supervisé |
|---|---|---|
| F1 test | **0.907 ± 0.076** | 0.862 ± 0.130 |
| ROC-AUC | **0.979 ± 0.020** | 0.932 ± 0.064 |
| Recall cancer | **0.900 ± 0.105** | 0.750 ± 0.234 |
| FN moyen | **0.8 ± 0.8** | 2.0 ± 1.9 |

### Conclusion

Le signal robuste reste clair : sur **5 seeds**, le semi-supervisé rate davantage de cancers en moyenne et obtient une F1 plus faible. Le worst-case est aussi moins bon (`4 FN` pour le semi contre `2 FN` max pour la baseline). Par prudence médicale, la **baseline supervisée pure reste le choix par défaut**.

### Artefacts

| Artefact | Chemin |
|---|---|
| Tableau CSV multi-seeds | `reports/figures/multiseed_results.csv` |
| Confusion matrices (10) | `reports/figures/multiseed_*_cm.png` |
| MLflow runs | 10 runs individuels + `multiseed_summary` |
