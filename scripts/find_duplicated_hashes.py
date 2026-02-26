from __future__ import annotations

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

from src.config import PATHS, ensure_dirs, mask_path
from src.utils.images import find_image_files, inspect_image
from src.utils.duplicated_hashes import (
    attach_file_hashes,
    build_duplicate_files,
    build_duplicate_hashes,
    build_duplicate_problem_files,
    build_files_to_remove,
    export_duplicate_outputs,
    qualify_duplicate_groups,
)


def _build_duplicate_group_paths(duplicate_files_exact: pd.DataFrame, group_size: int) -> list[tuple[str, list[str]]]:
    """Return a list of (hash, relative_path_list) for duplicate groups of a given size."""
    groups = []
    grouped = duplicate_files_exact.groupby("file_hash")
    for file_hash, group in grouped:
        if len(group) == group_size:
            rel_paths = sorted(group["relative_path"].tolist())
            groups.append((file_hash, rel_paths))
    return groups


def _export_duplicate_grid(
    duplicate_groups: list[tuple[str, list[str]]],
    output_path,
    title: str,
    rows_per_figure: int = 12,
    groups_per_row: int = 1,
    spacer_cols: int = 0,
) -> list:
    """Export one or several PNG grids showing duplicate groups."""
    if not duplicate_groups:
        print(f"Aucun groupe à exporter pour : {title}")
        return []

    exported_paths = []

    # Display mode A: one duplicate group per row (default)
    if groups_per_row == 1:
        total_chunks = (len(duplicate_groups) + rows_per_figure - 1) // rows_per_figure

        for chunk_idx in range(total_chunks):
            start = chunk_idx * rows_per_figure
            end = start + rows_per_figure
            chunk_groups = duplicate_groups[start:end]

            n_rows = len(chunk_groups)
            n_cols = max(len(paths) for _, paths in chunk_groups)

            fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3.5 * n_rows))

            if n_rows == 1 and n_cols == 1:
                axes = [[axes]]
            elif n_rows == 1:
                axes = [axes]
            elif n_cols == 1:
                axes = [[ax] for ax in axes]

            chunk_title = title
            if total_chunks > 1:
                chunk_title = f"{title} ({chunk_idx + 1}/{total_chunks})"
            fig.suptitle(chunk_title, fontsize=16)

            for row_idx, (file_hash, rel_paths) in enumerate(chunk_groups):
                for col_idx in range(n_cols):
                    ax = axes[row_idx][col_idx]
                    ax.axis("off")

                    if col_idx >= len(rel_paths):
                        continue

                    rel_path = rel_paths[col_idx]
                    img_path = PATHS.data / rel_path
                    with Image.open(img_path) as img:
                        ax.imshow(img)

                    folder = "/".join(rel_path.split("/")[1:-1])
                    filename = rel_path.split("/")[-1]
                    ax.set_title(
                        f"Hash: {file_hash[:12]}...\n{folder}\n{filename}",
                        fontsize=8,
                    )
                    ax.axis("off")

            plt.tight_layout()
            plt.subplots_adjust(top=0.95)
            output_path.parent.mkdir(parents=True, exist_ok=True)

            if total_chunks == 1:
                chunk_output_path = output_path
            else:
                chunk_output_path = output_path.with_name(
                    f"{output_path.stem}_part_{chunk_idx + 1}{output_path.suffix}"
                )

            fig.savefig(chunk_output_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            exported_paths.append(chunk_output_path)
            print(f"Grille exportée : {mask_path(chunk_output_path)}")

        return exported_paths

    # Display mode B: several duplicate groups per row, with optional blank spacer columns
    chunk_size = rows_per_figure * groups_per_row
    total_chunks = (len(duplicate_groups) + chunk_size - 1) // chunk_size
    group_width = max(len(paths) for _, paths in duplicate_groups)
    total_cols = groups_per_row * group_width + (groups_per_row - 1) * spacer_cols

    for chunk_idx in range(total_chunks):
        start = chunk_idx * chunk_size
        end = start + chunk_size
        chunk_groups = duplicate_groups[start:end]

        n_rows = min(rows_per_figure, (len(chunk_groups) + groups_per_row - 1) // groups_per_row)
        fig, axes = plt.subplots(n_rows, total_cols, figsize=(2.8 * total_cols, 3.0 * n_rows))

        if n_rows == 1 and total_cols == 1:
            axes = [[axes]]
        elif n_rows == 1:
            axes = [axes]

        chunk_title = title
        if total_chunks > 1:
            chunk_title = f"{title} ({chunk_idx + 1}/{total_chunks})"
        fig.suptitle(chunk_title, fontsize=16)

        # Hide everything first, including spacer columns
        for row_axes in axes:
            for ax in row_axes:
                ax.axis("off")

        for idx, (file_hash, rel_paths) in enumerate(chunk_groups):
            row_idx = idx // groups_per_row
            group_idx = idx % groups_per_row
            base_col = group_idx * (group_width + spacer_cols)

            for local_col in range(group_width):
                if local_col >= len(rel_paths):
                    continue

                ax = axes[row_idx][base_col + local_col]
                rel_path = rel_paths[local_col]
                img_path = PATHS.data / rel_path
                with Image.open(img_path) as img:
                    ax.imshow(img)

                folder = "/".join(rel_path.split("/")[1:-1])
                filename = rel_path.split("/")[-1]
                ax.set_title(
                    f"Hash: {file_hash[:12]}...\n{folder}\n{filename}",
                    fontsize=7,
                )
                ax.axis("off")

        plt.tight_layout()
        plt.subplots_adjust(top=0.94)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if total_chunks == 1:
            chunk_output_path = output_path
        else:
            chunk_output_path = output_path.with_name(
                f"{output_path.stem}_part_{chunk_idx + 1}{output_path.suffix}"
            )

        fig.savefig(chunk_output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        exported_paths.append(chunk_output_path)
        print(f"Grille exportée : {mask_path(chunk_output_path)}")

    return exported_paths


def main() -> None:
    ensure_dirs()

    image_files = find_image_files(PATHS.raw)
    print(f"Images détectées : {len(image_files)}")

    records = [inspect_image(p) for p in image_files]
    df_images = pd.DataFrame(records)
    df_qc = df_images.loc[~df_images["is_corrupted"]].copy()

    df_qc = attach_file_hashes(df_qc)
    duplicate_hashes = build_duplicate_hashes(df_qc)
    duplicate_files_exact = build_duplicate_files(df_qc, duplicate_hashes)

    _, _, scope_summary = qualify_duplicate_groups(duplicate_files_exact)
    files_to_remove_df = build_files_to_remove(duplicate_files_exact)
    duplicate_problem_files_df = build_duplicate_problem_files(duplicate_files_exact)

    export_paths = export_duplicate_outputs(
        files_to_remove_df=files_to_remove_df,
        duplicate_problem_files_df=duplicate_problem_files_df,
    )

    print(f"Images corrompues : {int(df_images['is_corrupted'].sum())}")
    print(f"Fichiers impliqués dans des doublons exacts : {len(duplicate_files_exact)}")
    print(f"Groupes de doublons exacts : {len(duplicate_hashes)}")

    if not scope_summary.empty:
        print("\nRépartition des groupes de doublons :")
        print(scope_summary.to_string(index=False))

    print(f"\nFichiers à supprimer : {len(files_to_remove_df)}")
    if not files_to_remove_df.empty:
        files_to_remove_display = files_to_remove_df.copy()
        files_to_remove_display["dossier"] = files_to_remove_display["path"].apply(
            lambda p: str(PATHS.raw / p).split("/")[-2] if "/" in p else ""
        )

        if "group_size" not in files_to_remove_display.columns:
            hash_group_sizes = (
                duplicate_files_exact.groupby("file_hash")
                .size()
                .rename("group_size")
                .reset_index()
                .rename(columns={"file_hash": "hash"})
            )
            files_to_remove_display = files_to_remove_display.merge(
                hash_group_sizes,
                on="hash",
                how="left",
            )

        if "group_size_x" in files_to_remove_display.columns:
            files_to_remove_display["group_size"] = files_to_remove_display["group_size_x"]
        elif "group_size_y" in files_to_remove_display.columns:
            files_to_remove_display["group_size"] = files_to_remove_display["group_size_y"]

        files_to_remove_display = files_to_remove_display[
            ["hash", "group_size", "dossier", "nom"]
        ].sort_values(["group_size", "hash", "dossier", "nom"])

        files_to_remove_2 = files_to_remove_display.loc[
            files_to_remove_display["group_size"] == 2,
            ["hash", "dossier", "nom"],
        ]
        files_to_remove_3 = files_to_remove_display.loc[
            files_to_remove_display["group_size"] == 3,
            ["hash", "dossier", "nom"],
        ]

        if not files_to_remove_2.empty:
            print("\nFichiers à supprimer — groupes de 2 :")
            print(files_to_remove_2.to_string(index=False))

        if not files_to_remove_3.empty:
            print("\nFichiers à supprimer — groupes de 3 :")
            print(files_to_remove_3.to_string(index=False))

    duplicate_groups_2 = _build_duplicate_group_paths(duplicate_files_exact, group_size=2)
    duplicate_groups_3 = _build_duplicate_group_paths(duplicate_files_exact, group_size=3)

    output_grid_2 = PATHS.figures / "duplicate_groups_size_2.png"
    output_grid_3 = PATHS.figures / "duplicate_groups_size_3.png"


    print("\nExports :")
    for name, path in export_paths.items():
        print(f"- {name} : {mask_path(path)}")

    _export_duplicate_grid(
        duplicate_groups_2,
        output_grid_2,
        title="Doublons exacts — groupes de 2",
        rows_per_figure=6,
        groups_per_row=4,
        spacer_cols=1,
    )
    _export_duplicate_grid(
        duplicate_groups_3,
        output_grid_3,
        title="Doublons exacts — groupes de 3",
        rows_per_figure=12,
    )



if __name__ == "__main__":
    main()
