from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover
    torch = None


# -----------------------------
# Global constants
# -----------------------------
PROJECT_NAME = "OC-P7-Classification-Images"
SEED = 42
IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 0  # 0 = safe default on macOS / notebooks
NUM_CLASSES = 2  # à adapter si besoin
LABELED_DIRNAME = "avec_labels"
UNLABELED_DIRNAME = "sans_label"
WEAK_LABELS_DIRNAME = "weakly_labeled"

# Pour le prétraitement
IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
RANDOM_ROTATION_DEGREES = 15
RANDOM_AFFINE_TRANSLATE = (0.05, 0.05)

# Pour la déduplication/outliers
MANUAL_EXCLUSIONS = {
    "ca4c389b-8e9b-40d0-b149-1c81934ea251.jpg",  # image illisible
}
# Seuil éventuel pour détecter des images avec trop de fond noir
NON_BLACK_RATIO_THRESHOLD = 0.4  # à ajuster si besoin


# -----------------------------
# Project paths (no absolute paths)
# -----------------------------
@dataclass(frozen=True)
class Paths:
    root: Path
    data: Path
    raw: Path
    interim: Path
    processed: Path
    external: Path
    labeled: Path
    unlabeled: Path
    weakly_labeled: Path

    notebooks: Path
    src: Path
    tests: Path
    scripts: Path

    reports: Path
    figures: Path
    models: Path
    logs: Path
    runs: Path
    tmp: Path

    features: Path
    embeddings: Path
    weak_labels: Path
    splits: Path


def get_paths() -> Paths:
    here = Path(__file__).resolve()
    root = here.parents[1] if here.parent.name == "src" else here.parent

    data = root / "data"
    processed = data / "processed"
    raw = data / "raw"
    labeled = raw / LABELED_DIRNAME
    unlabeled = raw / UNLABELED_DIRNAME

    return Paths(
        root=root,
        data=data,
        raw=raw,
        interim=data / "interim",
        processed=processed,
        external=data / "external",
        labeled=labeled,
        unlabeled=unlabeled,
        weakly_labeled=processed / WEAK_LABELS_DIRNAME,
        notebooks=root / "notebooks",
        src=root / "src",
        tests=root / "tests",
        scripts=root / "scripts",
        reports=root / "reports",
        figures=root / "reports" / "figures",
        models=root / "models",
        logs=root / "logs",
        runs=root / "logs" / "runs",
        tmp=root / "tmp",
        features=processed / "features",
        embeddings=processed / "embeddings",
        weak_labels=processed / "weak_labels",
        splits=processed / "splits",
    )


PATHS = get_paths()


def get_device() -> str:
    if torch is None:
        return "cpu"

    # CUDA (NVIDIA)
    if torch.cuda.is_available():
        return "cuda"

    # Apple Silicon (MPS)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"

    return "cpu"


DEVICE = get_device()


def ensure_dirs() -> None:
    dirs = [
        PATHS.raw,
        PATHS.labeled,
        PATHS.unlabeled,
        PATHS.interim,
        PATHS.processed,
        PATHS.external,
        PATHS.notebooks,
        PATHS.reports,
        PATHS.figures,
        PATHS.models,
        PATHS.logs,
        PATHS.runs,
        PATHS.tmp,
        PATHS.features,
        PATHS.embeddings,
        PATHS.weak_labels,
        PATHS.splits,
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    if torch is None:
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        # Peut ralentir un peu, mais utile pour la reproductibilité
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def get_runtime_summary() -> str:
    torch_version = getattr(torch, "__version__", "not-installed")
    return (
        f"device={DEVICE} | torch={torch_version} | seed={SEED} | "
        f"image_size={IMAGE_SIZE} | batch_size={BATCH_SIZE}"
    )

# -----------------------------
# Safe display helpers (avoid exposing local absolute paths in notebooks)
# -----------------------------
SAFE_ROOT_LABEL = "<PROJECT_ROOT>"

def mask_path(value: str | Path) -> str:
    """Mask the absolute project root in a path for safe display/logging."""
    p = Path(value)
    try:
        s = str(p.resolve())
    except Exception:
        s = str(p)

    root_str = str(PATHS.root.resolve())
    return s.replace(root_str, SAFE_ROOT_LABEL)


def get_notebook_header() -> str:
    """Return a safe one-line header for notebooks (no absolute local path)."""
    return f"{PATHS.root.name} ({SAFE_ROOT_LABEL})"
