from __future__ import annotations

import hashlib
import math
import random
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError

from src.config import PATHS, SEED


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def find_image_files(root: Path) -> list[Path]:
    """Return all image files under a root directory."""
    if not root.exists():
        return []
    files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    return sorted(files)


def summarize_tree(root: Path, max_depth: int = 2) -> pd.DataFrame:
    """Summarize number of direct files and image files for subfolders up to max_depth."""
    rows = []
    if not root.exists():
        return pd.DataFrame(columns=["relative_path", "depth", "n_files", "n_images"])

    for p in sorted([root] + [x for x in root.rglob("*") if x.is_dir()]):
        rel = p.relative_to(root)
        depth = 0 if p == root else len(rel.parts)
        if depth > max_depth:
            continue
        direct_files = [x for x in p.iterdir() if x.is_file()]
        direct_images = [x for x in direct_files if x.suffix.lower() in IMAGE_EXTENSIONS]
        rows.append(
            {
                "relative_path": "." if p == root else str(rel),
                "depth": depth,
                "n_files": len(direct_files),
                "n_images": len(direct_images),
            }
        )
    return pd.DataFrame(rows)


def inspect_image(path: Path, data_root: Path | None = None) -> dict:
    """Read lightweight metadata for one image file."""
    data_root = data_root or PATHS.data
    try:
        with Image.open(path) as img:
            width, height = img.size
            return {
                "path": path,
                "filename": path.name,
                "suffix": path.suffix.lower(),
                "parent": str(path.parent.name),
                "relative_path": str(path.relative_to(data_root)),
                "format": img.format,
                "mode": img.mode,
                "width": width,
                "height": height,
                "n_channels": len(img.getbands()),
                "is_corrupted": False,
                "error": None,
            }
    except (UnidentifiedImageError, OSError, ValueError) as e:
        return {
            "path": path,
            "filename": path.name,
            "suffix": path.suffix.lower(),
            "parent": str(path.parent.name),
            "relative_path": str(path.relative_to(data_root)) if data_root in path.parents else path.name,
            "format": None,
            "mode": None,
            "width": None,
            "height": None,
            "n_channels": None,
            "is_corrupted": True,
            "error": type(e).__name__,
        }


def compute_file_hash(path: Path, chunk_size: int = 8192) -> str:
    """Compute a SHA256 hash for a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def sample_image_paths(paths: list[Path], n: int = 9, seed: int = SEED) -> list[Path]:
    """Sample up to n image paths in a reproducible way."""
    if not paths:
        return []
    rng = random.Random(seed)
    if len(paths) <= n:
        return sorted(paths)
    return sorted(rng.sample(paths, n))


def show_image_grid(
    paths: list[Path],
    title: str,
    label_name: str | None = None,
    n_cols: int = 3,
) -> None:
    """Display a grid of images with filename and optional label."""
    if not paths:
        print(f"Aucune image à afficher pour : {title}")
        return

    n_images = len(paths)
    n_rows = math.ceil(n_images / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows))
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for ax, path in zip(axes, paths):
        with Image.open(path) as img:
            ax.imshow(img)
        subtitle = path.stem
        if label_name is not None:
            subtitle = f"{path.stem}\nlabel={label_name}"
        ax.set_title(subtitle, fontsize=9)
        ax.axis("off")

    for ax in axes[n_images:]:
        ax.axis("off")

    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    plt.show()


def compute_intensity_stats(path: Path) -> dict:
    """Compute simple intensity statistics for one image."""
    try:
        with Image.open(path) as img:
            arr = np.asarray(img).astype("float32")
        return {
            "path": path,
            "mean_intensity": float(arr.mean()),
            "std_intensity": float(arr.std()),
            "min_intensity": float(arr.min()),
            "max_intensity": float(arr.max()),
        }
    except Exception as e:
        return {
            "path": path,
            "mean_intensity": None,
            "std_intensity": None,
            "min_intensity": None,
            "max_intensity": None,
            "intensity_error": type(e).__name__,
        }


def compute_non_black_ratio(path: Path) -> dict:
    """Compute the proportion of pixels strictly above zero."""
    try:
        with Image.open(path) as img:
            arr = np.asarray(img).astype("float32")
        return {
            "path": path,
            "non_black_ratio": float((arr > 0).mean()),
        }
    except Exception as e:
        return {
            "path": path,
            "non_black_ratio": None,
            "non_black_error": type(e).__name__,
        }


def compute_blur_score(path: Path) -> dict:
    """Compute a simple sharpness score via Laplacian variance."""
    try:
        with Image.open(path) as img:
            gray = img.convert("L")
            arr = np.asarray(gray).astype("uint8")

        blur_score = cv2.Laplacian(arr, cv2.CV_64F).var()

        return {
            "path": path,
            "blur_score": float(blur_score),
        }
    except Exception as e:
        return {
            "path": path,
            "blur_score": None,
            "blur_error": type(e).__name__,
        }


def get_image_stats(path: Path) -> dict:
    """Return display and image-intensity statistics for one image."""
    with Image.open(path) as img:
        arr = np.asarray(img).astype("float32")
        return {
            "path": path,
            "filename": path.name,
            "file_hash": compute_file_hash(path),
            "parent": path.parent.name,
            "mode": img.mode,
            "width": img.width,
            "height": img.height,
            "n_channels": len(img.getbands()),
            "mean_intensity": float(arr.mean()),
            "std_intensity": float(arr.std()),
            "min_intensity": float(arr.min()),
            "max_intensity": float(arr.max()),
            "non_black_ratio": float((arr > 0).mean()),
        }


def compare_two_images(
    path_a: Path,
    path_b: Path,
    title_a: str = "Image A",
    title_b: str = "Image B",
    display_stats: bool = True,
    raw_root: Path | None = None,
) -> pd.DataFrame | None:
    """Display two images side by side and optionally return their stats."""
    raw_root = raw_root or PATHS.raw

    stats_a = get_image_stats(path_a)
    stats_b = get_image_stats(path_b)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    with Image.open(path_a) as img_a:
        axes[0].imshow(img_a)
    axes[0].set_title(title_a)
    axes[0].text(
        0.5,
        -0.08,
        f"Path : /{path_a.relative_to(raw_root).as_posix()}\nHash : {stats_a['file_hash']}",
        transform=axes[0].transAxes,
        ha="center",
        va="top",
        fontsize=8,
        color="white",
    )
    axes[0].axis("off")

    with Image.open(path_b) as img_b:
        axes[1].imshow(img_b)
    axes[1].set_title(title_b)
    axes[1].text(
        0.5,
        -0.08,
        f"Path : /{path_b.relative_to(raw_root).as_posix()}\nHash : {stats_b['file_hash']}",
        transform=axes[1].transAxes,
        ha="center",
        va="top",
        fontsize=8,
        color="white",
    )
    axes[1].axis("off")

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.18)
    plt.show()

    if not display_stats:
        return None

    df_compare = pd.DataFrame(
        [stats_a, stats_b],
        index=[title_a, title_b],
    ).drop(columns=["path"])

    preferred_cols = [
        "filename",
        "file_hash",
        "parent",
        "mode",
        "width",
        "height",
        "n_channels",
        "mean_intensity",
        "std_intensity",
        "min_intensity",
        "max_intensity",
        "non_black_ratio",
    ]
    ordered_cols = [col for col in preferred_cols if col in df_compare.columns]
    return df_compare[ordered_cols]


def flag_outliers_iqr(series: pd.Series, k: float = 1.5) -> pd.Series:
    """Return a boolean mask of outliers using the IQR rule."""
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - k * iqr
    upper = q3 + k * iqr
    return (series < lower) | (series > upper)


def flag_low_outliers_iqr(series: pd.Series, k: float = 1.5) -> pd.Series:
    """Return a boolean mask for unusually low values using the IQR rule."""
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - k * iqr
    return series < lower
