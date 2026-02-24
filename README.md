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
├── models/
├── notebooks/
├── reports/
│   └── figures/
├── src/
│   ├── __init__.py
│   ├── config.py
│   └── utils/
│       └── __init__.py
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

## 4) Commandes utiles

Le `Makefile` fournit des raccourcis facultatifs vers les commandes Poetry.

Exemples :
```bash
make install      # poetry install
make test         # pytest
make lint         # ruff check src tests
make format       # black src tests
make smoke        # script de smoke test
```

Toutes les commandes peuvent aussi être lancées avec `poetry run ...`.

## 5) Config projet

Le fichier `src/config.py` centralise :
- les chemins (`data/`, `notebooks/`, `reports/`, `models/`, etc.)
- la seed
- les paramètres image (taille, batch size, workers)
- le choix du device (`cpu`, `cuda`, `mps`)
- quelques helpers (création des dossiers, seed, résumé de config)

Le fichier peut évoluer au fil du projet (paths des embeddings, pseudo-labels, etc.).

## 6) Notes importantes pour le projet 7

- Séparer les données fortement labellisées et faiblement labellisées (pseudo-labels / clustering)
- Sauvegarder les artefacts intermédiaires (embeddings, visualisations, résultats)
- La seed de reproductibilité est définie dans `src/config.py`
