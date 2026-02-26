"""Minimal dry run for the reproducibility pipeline.

This script does not train a model. It validates that the project
configuration works end-to-end for a lightweight run:
- output directories are created,
- the global seed is applied,
- runtime information is logged,
- simple artifacts can be written without error.

Files written by this script:
- logs/runs/<run_name>/run_info.json
- logs/runs_summary.csv
- logs/runs/<run_name>/notes.txt
- reports/figures/<run_name>_dry_run.png
"""
from __future__ import annotations

import random

import matplotlib.pyplot as plt
import numpy as np

from src.config import (
    BATCH_SIZE,
    DEVICE,
    IMAGE_SIZE,
    PATHS,
    SEED,
    ensure_dirs,
    get_runtime_summary,
    set_seed,
)
from src.utils.io import (
    append_csv_row,
    build_run_paths,
    save_json,
    save_matplotlib_figure,
    save_text,
    timestamp_utc,
)


def main() -> None:
    """Execute a lightweight reproducibility check and save test artifacts."""
    ensure_dirs()
    set_seed(SEED)

    run_name = f"dry_run_{timestamp_utc()}"
    paths = build_run_paths(run_name)

    python_random = random.random()
    numpy_random = float(np.random.rand())

    run_info = {
        "run_name": run_name,
        "seed": SEED,
        "device": DEVICE,
        "runtime": get_runtime_summary(),
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "python_random": python_random,
        "numpy_random": numpy_random,
        "reports_dir": PATHS.reports,
        "figures_dir": PATHS.figures,
        "logs_dir": PATHS.logs,
    }

    save_json(run_info, paths["json"])
    append_csv_row(
        {
            "run_name": run_name,
            "seed": SEED,
            "device": DEVICE,
            "image_size": IMAGE_SIZE,
            "batch_size": BATCH_SIZE,
            "python_random": python_random,
            "numpy_random": numpy_random,
            "json_path": paths["json"],
            "figure_path": paths["figure"],
        },
        paths["csv"],
    )
    save_text(
        "Dry run completed successfully. This file validates logging and artifact saving.",
        paths["notes"],
    )

    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [python_random, numpy_random, SEED / 100.0], marker="o")
    ax.set_title("Dry run reproducibility check")
    ax.set_xlabel("step")
    ax.set_ylabel("value")
    save_matplotlib_figure(fig, paths["figure"])
    plt.close(fig)

    print("Dry run completed successfully")
    print(f"Run name: {run_name}")
    print(f"JSON log: {paths['json']}")
    print(f"CSV log: {paths['csv']}")
    print(f"Figure: {paths['figure']}")
    print(f"Notes: {paths['notes']}")


if __name__ == "__main__":
    main()
