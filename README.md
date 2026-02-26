# Projet 7 — Classification d'images (OpenClassrooms)

Structure de départ du projet : arborescence, Poetry, configuration centralisée, notebook de smoke test et commandes utiles.

## Arborescence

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
│   └── 01_import_data.ipynb
├── reports/
│   └── figures/
├── scripts/
│   ├── dry_run_repro.py
│   ├── find_duplicated_hashes.py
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

## 1) Installation

```bash
poetry env use python3.12
poetry install
```

Si nécessaire (macOS/Homebrew) :
```bash
poetry env use /opt/homebrew/bin/python3.12
poetry install
```

## 2) Activer l'environnement

```bash
poetry shell
```

Alternative sans shell :
```bash
poetry run python -V
```

## 3) Smoke test (device + imports)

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

## 4) Notebook d'exploration des données

Le notebook `notebooks/01_import_data.ipynb` couvre l'étape d'import et d'exploration initiale du dataset :
- vérification de l'arborescence
- inventaire des images
- contrôle des formats, tailles et canaux
- exploration visuelle par échantillons
- contrôles qualité simples (images corrompues, doublons exacts, outliers)

Exports utiles générés par le notebook :
- `data/processed/step1/problem_files.csv` : liste consolidée des fichiers problématiques détectés
- `data/processed/step1/unlabeled_files_to_remove.csv` : liste des fichiers non labellisés à supprimer selon la règle retenue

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

## 6) Commandes utiles

Le `Makefile` fournit des raccourcis facultatifs vers les commandes Poetry.

Exemples :
```bash
make install      # poetry install
make test         # pytest
make lint         # ruff check src tests
make format       # black src tests
make smoke        # script de smoke test
```

Exemple utile pour les doublons exacts :
```bash
poetry run python scripts/find_duplicated_hashes.py
```

Toutes les commandes peuvent aussi être lancées avec `poetry run ...`.

## 7) Config projet

Le fichier `src/config.py` centralise :
- les chemins (`data/`, `notebooks/`, `reports/`, `models/`, etc.)
- les chemins dédiés aux données labellisées et non labellisées
- les répertoires de logs / runs
- la seed
- les paramètres image (taille, batch size, workers)
- le choix du device (`cpu`, `cuda`, `mps`)
- quelques helpers (création des dossiers, seed, résumé de config)

Le fichier peut évoluer au fil du projet (paths des embeddings, pseudo-labels, etc.).

## 8) Notes importantes pour le projet 7

- Séparer les données fortement labellisées et faiblement labellisées (pseudo-labels / clustering)
- Sauvegarder les artefacts intermédiaires (embeddings, visualisations, résultats)
- La seed de reproductibilité est définie dans `src/config.py`
- Les doublons exacts entre sous-ensembles ont été détectés dès l'étape 1 et font l'objet d'une stratégie de suppression documentée dans ce README
