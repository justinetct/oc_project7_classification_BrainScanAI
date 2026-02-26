from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import PATHS
from src.utils.images import compute_file_hash


LABELED_TOKEN = "raw/avec_labels/"
UNLABELED_TOKEN = "raw/sans_label/"


def attach_file_hashes(df: pd.DataFrame, path_col: str = "path") -> pd.DataFrame:
    """Attach a SHA256 hash column to a dataframe of files."""
    out = df.copy()
    valid_mask = out[path_col].notna()
    out.loc[valid_mask, "file_hash"] = out.loc[valid_mask, path_col].map(compute_file_hash)
    return out


def build_duplicate_hashes(df: pd.DataFrame, hash_col: str = "file_hash") -> pd.DataFrame:
    """Return duplicate hash groups with their group size."""
    return (
        df.groupby(hash_col)
        .size()
        .rename("count")
        .reset_index()
        .query("count > 1")
        .sort_values(["count", hash_col], ascending=[False, True])
    )


def build_duplicate_files(df: pd.DataFrame, duplicate_hashes: pd.DataFrame, hash_col: str = "file_hash") -> pd.DataFrame:
    """Return all files involved in duplicate-hash groups."""
    return (
        df.merge(duplicate_hashes[[hash_col, "count"]], on=hash_col, how="inner")
        .sort_values(["count", hash_col, "relative_path"])
        .reset_index(drop=True)
    )


def _infer_subset_from_relative_path(relative_path: str) -> str:
    if LABELED_TOKEN in relative_path:
        return "labeled"
    if UNLABELED_TOKEN in relative_path:
        return "unlabeled"
    return "other"


def qualify_duplicate_groups(duplicate_files_exact: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Qualify duplicate groups by subset composition."""
    df_duplicates_qualified = duplicate_files_exact.copy()
    df_duplicates_qualified["subset"] = df_duplicates_qualified["relative_path"].map(_infer_subset_from_relative_path)

    hash_subset_summary = (
        df_duplicates_qualified.groupby(["file_hash", "subset"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )

    for col in ["labeled", "unlabeled", "other"]:
        if col not in hash_subset_summary.columns:
            hash_subset_summary[col] = 0

    hash_subset_summary["group_size"] = (
        hash_subset_summary["labeled"] + hash_subset_summary["unlabeled"] + hash_subset_summary["other"]
    )
    hash_subset_summary["duplicate_scope"] = "other"
    hash_subset_summary.loc[
        (hash_subset_summary["labeled"] > 0) & (hash_subset_summary["unlabeled"] > 0),
        "duplicate_scope",
    ] = "between_labeled_and_unlabeled"
    hash_subset_summary.loc[
        (hash_subset_summary["labeled"] > 1) & (hash_subset_summary["unlabeled"] == 0),
        "duplicate_scope",
    ] = "within_labeled_only"
    hash_subset_summary.loc[
        (hash_subset_summary["unlabeled"] > 1) & (hash_subset_summary["labeled"] == 0),
        "duplicate_scope",
    ] = "within_unlabeled_only"

    scope_summary = (
        hash_subset_summary["duplicate_scope"]
        .value_counts()
        .rename_axis("duplicate_scope")
        .reset_index(name="n_hash_groups")
    )
    return df_duplicates_qualified, hash_subset_summary, scope_summary


def build_files_to_remove(duplicate_files_exact: pd.DataFrame) -> pd.DataFrame:
    """Build the removal plan for duplicate hash groups.

    Policy:
    - if a group contains at least one labeled file, keep the first labeled file
      (sorted by relative_path) and remove all others (labeled + unlabeled)
    - if a group contains only unlabeled files, keep the first occurrence and remove the rest
    - groups with only labeled files are treated with the same rule: keep one, remove the others
    """
    rows_to_remove: list[dict] = []

    for file_hash, group in duplicate_files_exact.groupby("file_hash"):
        group = group.copy().sort_values("relative_path")
        labeled_group = group[group["relative_path"].str.contains(LABELED_TOKEN, na=False)]
        unlabeled_group = group[group["relative_path"].str.contains(UNLABELED_TOKEN, na=False)]

        if not labeled_group.empty:
            keep_row = labeled_group.iloc[0]
            rows_to_remove.extend(
                {
                    "path": row["relative_path"],
                    "nom": row["filename"],
                    "hash": row["file_hash"],
                    "subset": _infer_subset_from_relative_path(row["relative_path"]),
                    "raison": "duplicate_group_keep_first_labeled",
                    "action": "supprimer",
                    "kept_path": keep_row["relative_path"],
                    "group_size": int(row["count"]),
                    "n_labeled": int(len(labeled_group)),
                    "n_unlabeled": int(len(unlabeled_group)),
                }
                for _, row in group.iloc[1:].iterrows()
            )
        else:
            keep_row = group.iloc[0]
            rows_to_remove.extend(
                {
                    "path": row["relative_path"],
                    "nom": row["filename"],
                    "hash": row["file_hash"],
                    "subset": _infer_subset_from_relative_path(row["relative_path"]),
                    "raison": "duplicate_group_keep_first_unlabeled",
                    "action": "supprimer",
                    "kept_path": keep_row["relative_path"],
                    "group_size": int(row["count"]),
                    "n_labeled": int(len(labeled_group)),
                    "n_unlabeled": int(len(unlabeled_group)),
                }
                for _, row in group.iloc[1:].iterrows()
            )

    files_to_remove_df = pd.DataFrame(rows_to_remove)
    if files_to_remove_df.empty:
        return files_to_remove_df

    return files_to_remove_df.drop_duplicates().sort_values(["raison", "path"]).reset_index(drop=True)


def build_duplicate_problem_files(duplicate_files_exact: pd.DataFrame) -> pd.DataFrame:
    """Return all files involved in duplicate groups with subset metadata."""
    out = duplicate_files_exact.copy()
    out["subset"] = out["relative_path"].map(_infer_subset_from_relative_path)
    return out[
        ["relative_path", "filename", "file_hash", "count", "subset"]
    ].rename(
        columns={
            "relative_path": "path",
            "filename": "nom",
            "file_hash": "hash",
            "count": "group_size",
        }
    ).sort_values(["hash", "path"]).reset_index(drop=True)


def export_duplicate_outputs(
    files_to_remove_df: pd.DataFrame,
    duplicate_problem_files_df: pd.DataFrame,
    export_dir: Path | None = None,
) -> dict[str, Path]:
    """Export duplicate-related CSV files."""
    export_dir = export_dir or (PATHS.processed / "step1")
    export_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "files_to_remove": export_dir / "duplicate_files_to_remove.csv",
        "duplicate_problem_files": export_dir / "duplicate_problem_files.csv",
    }

    if not files_to_remove_df.empty:
        files_to_remove_df.to_csv(paths["files_to_remove"], index=False)
    else:
        pd.DataFrame(columns=["path", "nom", "hash", "subset", "raison", "action", "kept_path", "group_size", "n_labeled", "n_unlabeled"]).to_csv(paths["files_to_remove"], index=False)

    if not duplicate_problem_files_df.empty:
        duplicate_problem_files_df.to_csv(paths["duplicate_problem_files"], index=False)
    else:
        pd.DataFrame(columns=["path", "nom", "hash", "group_size", "subset"]).to_csv(paths["duplicate_problem_files"], index=False)

    return paths
