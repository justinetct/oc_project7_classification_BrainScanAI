#!/usr/bin/env python3
"""Détecte les quasi-doublons par transformation (rotation, flip) dans le dataset.

Pour chaque paire d'images (hors doublons exacts), teste :
  - original, rotation 180°, rotation 90°, flip horizontal, flip vertical
et affiche les paires dont la similarité dépasse le seuil (défaut 95 %).

Résolution native (pas de downscale). Calcul vectorisé numpy + threads.

Usage :
    python scripts/find_near_duplicates.py [--threshold 95] [--workers 6]
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

import numpy as np
import pandas as pd
from PIL import Image

# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src.config import PATHS  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
BATCH = 128  # images par lot (contrôle la mémoire temporaire)

# ---------------------------------------------------------------------------
# Résultats partagés entre threads
# ---------------------------------------------------------------------------
_results_lock = Lock()
_results: list[tuple[int, int, float, str]] = []


def _process_image(
    i: int,
    images: np.ndarray,
    transforms: dict[str, np.ndarray],
    n: int,
    n_pixels: int,
    threshold: float,
) -> None:
    """Compare l'image i contre toutes les images j > i (vectorisé numpy)."""
    local: list[tuple[int, int, float, str]] = []
    best_sims = np.zeros(n, dtype=np.float32)
    best_tnames = np.zeros(n, dtype=np.int8)

    t_names = list(transforms.keys())

    for t_idx, (t_name, X_t) in enumerate(transforms.items()):
        for start in range(i + 1, n, BATCH):
            end = min(start + BATCH, n)

            # Sens 1 : original(i) vs transform(j)
            sims_fwd = np.abs(images[i] - X_t[start:end]).sum(axis=1)
            sims_fwd = 100.0 * (1.0 - sims_fwd / (n_pixels * 255.0))

            # Sens 2 : original(j) vs transform(i)
            sims_rev = np.abs(images[start:end] - X_t[i]).sum(axis=1)
            sims_rev = 100.0 * (1.0 - sims_rev / (n_pixels * 255.0))

            sims = np.maximum(sims_fwd, sims_rev)

            # Mise à jour des meilleurs
            sl = slice(start, end)
            mask = sims > best_sims[sl]
            best_sims[sl] = np.where(mask, sims, best_sims[sl])
            best_tnames[sl] = np.where(mask, t_idx, best_tnames[sl])

    # Collecter les matches
    for j in range(i + 1, n):
        if best_sims[j] >= threshold:
            local.append((i, j, float(best_sims[j]), t_names[int(best_tnames[j])]))

    if local:
        with _results_lock:
            _results.extend(local)


# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--threshold", type=float, default=95.0,
        help="Seuil de similarité en %% (défaut : 95)",
    )
    parser.add_argument(
        "--workers", type=int, default=6,
        help="Nombre de threads (défaut : 6)",
    )
    args = parser.parse_args()
    threshold = args.threshold
    n_workers = args.workers

    # ------------------------------------------------------------------
    # 1. Exclure les doublons exacts (a_supprimer=True)
    # ------------------------------------------------------------------
    csv_path = PATHS.processed / "step1" / "problem_files.csv"
    files_to_exclude: set[str] = set()
    if csv_path.exists():
        problem_df = pd.read_csv(csv_path)
        files_to_exclude = set(
            problem_df.loc[
                (problem_df["type_probleme"] == "doublon_exact")
                & (problem_df["a_supprimer"] == True),  # noqa: E712
                "path",
            ].tolist()
        )
        print(f"Doublons exacts exclus : {len(files_to_exclude)}")

    # ------------------------------------------------------------------
    # 2. Lister les images
    # ------------------------------------------------------------------
    all_images = sorted(
        p
        for p in PATHS.raw.rglob("*")
        if p.suffix.lower() in EXTS
        and str(p.relative_to(PATHS.data)) not in files_to_exclude
    )
    n = len(all_images)
    n_pairs = n * (n - 1) // 2
    print(f"Images à comparer : {n}")
    print(f"Paires à tester   : {n_pairs:,}")
    print(f"Threads           : {n_workers}")
    print(f"Seuil             : {threshold}%\n")

    # ------------------------------------------------------------------
    # 3. Charger les images (résolution native, niveaux de gris)
    # ------------------------------------------------------------------
    print("Chargement des images…", flush=True)
    t0 = time.perf_counter()

    loaded: list[np.ndarray] = []
    rel_paths: list[str] = []
    target_size: tuple[int, int] | None = None

    for p in all_images:
        try:
            with Image.open(p) as img:
                gray = img.convert("L")
                if target_size is None:
                    target_size = gray.size
                elif gray.size != target_size:
                    gray = gray.resize(target_size, Image.LANCZOS)
                loaded.append(np.array(gray, dtype=np.float32).ravel())
                rel_paths.append("data/" + str(p.relative_to(PATHS.data)))
        except Exception as exc:
            print(f"  ⚠ {p.name} : {exc}", file=sys.stderr)

    assert target_size is not None
    images = np.array(loaded)
    n = len(images)
    img_w, img_h = target_size
    n_pixels = img_h * img_w
    mem_gb = images.nbytes / 1e9
    print(f"  {n} images ({img_w}×{img_h}), {mem_gb:.1f} Go")
    print(f"  Chargées en {time.perf_counter() - t0:.1f}s\n")

    # ------------------------------------------------------------------
    # 4. Pré-calculer les transformations
    # ------------------------------------------------------------------
    print("Pré-calcul des transformations…", flush=True)
    t0 = time.perf_counter()

    def transform_all(fn) -> np.ndarray:
        imgs_2d = images.reshape(-1, img_h, img_w)
        out = np.empty_like(imgs_2d)
        for k in range(len(imgs_2d)):
            out[k] = fn(imgs_2d[k])
        return out.reshape(-1, n_pixels)

    transforms: dict[str, np.ndarray] = {
        "original": images,
        "rot180": transform_all(lambda img: np.rot90(img, k=2)),
        "rot90": transform_all(lambda img: np.rot90(img, k=-1)),
        "flip_h": transform_all(lambda img: np.fliplr(img)),
        "flip_v": transform_all(lambda img: np.flipud(img)),
    }
    total_mem = sum(a.nbytes for a in transforms.values()) / 1e9
    print(f"  5 variantes, {total_mem:.1f} Go total")
    print(f"  Fait en {time.perf_counter() - t0:.1f}s\n")

    # ------------------------------------------------------------------
    # 5. Calcul vectorisé avec threads
    # ------------------------------------------------------------------
    print(f"Calcul des similarités ({n_workers} threads)…\n", flush=True)
    t0 = time.perf_counter()
    _results.clear()

    done_count = 0
    done_lock = Lock()

    def progress_wrapper(i: int) -> None:
        nonlocal done_count
        _process_image(i, images, transforms, n, n_pixels, threshold)
        with done_lock:
            done_count += 1
            if done_count % 25 == 0 or done_count == n:
                elapsed = time.perf_counter() - t0
                pct = 100.0 * done_count / n
                pairs_done = sum(n - 1 - k for k in range(done_count))
                speed = pairs_done / elapsed if elapsed > 0 else 0
                eta = (n_pairs - pairs_done) / speed if speed > 0 else 0
                print(
                    f"  {pct:5.1f}%  image {done_count}/{n}  "
                    f"({len(_results)} trouvées, "
                    f"{elapsed:.0f}s écoulées, ~{eta:.0f}s restantes)",
                    flush=True,
                )

    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = [executor.submit(progress_wrapper, i) for i in range(n)]
        for f in as_completed(futures):
            f.result()  # propage les exceptions

    total_time = time.perf_counter() - t0
    print(f"\nTerminé en {total_time:.1f}s\n")

    # ------------------------------------------------------------------
    # 6. Affichage + export dans un fichier de log
    # ------------------------------------------------------------------
    log_path = PATHS.processed / "step1" / "near_duplicates.txt"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    if not _results:
        msg = f"Aucune paire avec similarité ≥ {threshold}%."
        print(msg)
        log_path.write_text(msg + "\n")
        return

    _results.sort(key=lambda x: -x[2])

    lines: list[str] = []
    header = (
        f"{'=' * 90}\n"
        f"  {len(_results)} paire(s) avec similarité ≥ {threshold}%\n"
        f"  Calculé en {total_time:.1f}s sur {n} images ({n_pairs:,} paires)\n"
        f"{'=' * 90}\n"
    )
    lines.append(header)

    for i, j, sim_val, transform in _results:
        line1 = f"  {sim_val:5.1f}%  [{transform:>8s}]  {rel_paths[i]}"
        line2 = f"         {' ' * len(f'[{transform:>8s}]')}  {rel_paths[j]}"
        lines.append(line1)
        lines.append(line2)
        lines.append("")

    output = "\n".join(lines)
    print(output)

    log_path.write_text(output + "\n")
    print(f"\n→ Résultats sauvegardés dans : {log_path}")


if __name__ == "__main__":
    main()
