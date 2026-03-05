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
│   └── 02_preprocessing_and_feature_extraction.ipynb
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
- `data/processed/embeddings/resnet18_avgpool.npy` : matrice d'embeddings `99 × 512` en `float32`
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

## 6) Quasi-doublons : point d’attention méthodologique

Une analyse complémentaire a mis en évidence de nombreux **quasi-doublons** (images très similaires après comparaison perceptuelle), y compris après certaines transformations simples (`flip_h`, `flip_v`, `rot180`).

Bilan observé avec un seuil de similarité élevé :
- `128` paires détectées
- `213` images distinctes impliquées
- `100` clusters de quasi-doublons
- `113` images potentiellement redondantes si l’on conserve une seule image par cluster

### Point de vigilance
- la redondance visuelle du dataset est non négligeable
- certains quasi-doublons concernent des croisements entre `avec_labels` et `sans_label`
- cette structure peut potentiellement biaiser l’apprentissage ou rendre l’évaluation trop optimiste

### Position retenue à ce stade
- aucune suppression automatique n’est appliquée pour les quasi-doublons
- les résultats sont conservés comme **signal de qualité des données** et comme **point d’attention méthodologique**
- une décision de nettoyage éventuelle sera prise après discussion avec le mentor

### Fichiers associés
- `notebooks/00_near_duplicates_review.ipynb`
- `scripts/find_near_duplicates.py`
- `data/processed/step1/near_duplicates.txt`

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
- Les quasi-doublons ont également été explorés ; ils constituent à ce stade un point d’attention méthodologique, sans suppression automatique appliquée
- Les embeddings `ResNet18 avgpool` sont extraits à l'étape 2 et sauvegardés dans `data/processed/embeddings/` pour les étapes suivantes (clustering, classification)

## 10) Pseudo-labelling (étape 3)

Le notebook `notebooks/03_unsupervised_analysis.ipynb` inclut, après l'analyse non supervisée, une section de **pseudo-labelling** des images non labellisées.

### Pipeline

1. Extraction des embeddings ResNet18 (`avgpool`, 512 dims) pour les 1 298 images non labellisées (après déduplication)
2. Application du pipeline ajusté sur les données labellisées (jamais de re-fit) :
   - `StandardScaler.transform()` → `PCA(50).transform()` → `KMeans(k=2).predict()`
3. Calcul des scores de confiance (ratio de distances aux centroïdes, borné [0.5, 1.0])
4. Sauvegarde des pseudo-labels dans `data/processed/weak_labels/`

### Séparation stricte labeled / weakly_labeled

Les données **fortement labellisées** et **faiblement labellisées** (pseudo-labels) sont toujours maintenues séparées :

| Artefact | Chemin |
|---|---|
| Embeddings labeled | `data/processed/embeddings/resnet18_avgpool.npy` (99 × 512) |
| Metadata labeled | `data/processed/embeddings/resnet18_metadata.csv` |
| Embeddings unlabeled | `data/processed/embeddings/resnet18_avgpool_unlabeled.npy` (1298 × 512) |
| **Pseudo-labels** | **`data/processed/weak_labels/pseudo_labels.csv`** |
| Manifeste labeled | `data/processed/weak_labels/strongly_labeled_manifest.csv` |

### Garde-fous de non-contamination

Des assertions dans le notebook vérifient systématiquement :
1. **0 fichier en commun** entre les sets labeled et pseudo-labeled
2. **Chemins de sortie distincts** pour chaque artefact
3. **Embeddings labellisés intacts** après l'opération (vérification `np.allclose`)
4. **Cohérence des tailles** : labeled + pseudo = total attendu
