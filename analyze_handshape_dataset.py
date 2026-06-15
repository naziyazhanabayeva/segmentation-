from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


# Change this if your dataset lives somewhere else.
DATA_ROOT = Path("handshape-classification-dataset")
CSV_PATH = DATA_ROOT / "new_dataset.csv"
CLEANED_CSV_PATH = DATA_ROOT / "cleaned_handshape_dataset.csv"
CLASS_COUNTS_PATH = DATA_ROOT / "class_counts.csv"
CLASS_DISTRIBUTION_PATH = DATA_ROOT / "class_distribution.png"


def _drop_unnamed_columns(df: pd.DataFrame) -> pd.DataFrame:
    unnamed_columns = [column for column in df.columns if str(column).startswith("Unnamed")]
    if unnamed_columns:
        df = df.drop(columns=unnamed_columns)
    return df


def load_dataset(csv_path: Path) -> pd.DataFrame:
    print(f"Loading dataset metadata from: {csv_path}")
    df = pd.read_csv(csv_path)
    return _drop_unnamed_columns(df)


def _metadata_noise_mask(df: pd.DataFrame) -> pd.Series:
    path_text = df["path"].astype(str)
    name_text = df["name"].astype(str) if "name" in df.columns else pd.Series([""] * len(df), index=df.index)
    label_text = df["label"].astype(str) if "label" in df.columns else pd.Series([""] * len(df), index=df.index)

    return (
        path_text.str.endswith(".DS_Store", na=False)
        | name_text.str.contains(".DS_Store", regex=False, na=False)
        | label_text.str.contains(".DS_Store", regex=False, na=False)
        | path_text.str.strip().eq("")
    )


def summarize_dataset(df: pd.DataFrame) -> None:
    print("\nFirst 10 rows:")
    print(df.head(10).to_string(index=False))

    print("\nColumn names:")
    print(list(df.columns))

    print(f"\nTotal number of rows: {len(df)}")

    valid_summary_df = df.loc[~_metadata_noise_mask(df)].copy()

    unique_labels = valid_summary_df["label"].nunique(dropna=True)
    print(f"Number of unique labels/classes: {unique_labels}")

    class_counts = valid_summary_df["label"].value_counts(dropna=False)
    print("\nTop 20 most frequent classes:")
    print(class_counts.head(20).to_string())

    print("\nBottom 20 least frequent classes:")
    print(class_counts.tail(20).to_string())


def build_full_paths(df: pd.DataFrame, data_root: Path) -> pd.DataFrame:
    df = df.copy()
    df["full_path"] = df["path"].astype(str).apply(lambda relative_path: data_root / relative_path)
    return df


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    bad_rows = _metadata_noise_mask(df)

    file_exists = df["full_path"].apply(lambda full_path: Path(full_path).is_file())
    missing_count = int((~file_exists & ~bad_rows).sum())
    print(f"\nExisting image files: {int(file_exists.sum())}")
    print(f"Missing image files: {missing_count}")
    print(f"Rows flagged as bad metadata (.DS_Store or empty paths): {int(bad_rows.sum())}")

    cleaned_df = df.loc[~bad_rows & file_exists].copy()
    cleaned_df = cleaned_df.drop_duplicates(subset=["full_path"])
    return cleaned_df


def save_cleaned_outputs(df: pd.DataFrame) -> pd.DataFrame:
    class_counts = (
        df.groupby("label", dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values(["count", "label"], ascending=[False, True])
        .reset_index(drop=True)
    )

    class_counts.to_csv(CLASS_COUNTS_PATH, index=False)
    df.to_csv(CLEANED_CSV_PATH, index=False)

    print(f"\nSaved cleaned dataset to: {CLEANED_CSV_PATH}")
    print(f"Saved class counts to: {CLASS_COUNTS_PATH}")

    counts = class_counts["count"]
    print("\nImages per class after cleaning:")
    print(f"Min: {int(counts.min())}")
    print(f"Max: {int(counts.max())}")
    print(f"Mean: {counts.mean():.2f}")
    print(f"Median: {counts.median():.2f}")

    return class_counts


def plot_class_distribution(class_counts: pd.DataFrame) -> None:
    plt.figure(figsize=(18, 8))
    ordered_counts = class_counts.sort_values("count", ascending=False)
    plt.bar(ordered_counts["label"].astype(str), ordered_counts["count"], color="#2c7fb8")
    plt.title("Handshape Class Distribution After Cleaning")
    plt.xlabel("Class label")
    plt.ylabel("Number of images")
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig(CLASS_DISTRIBUTION_PATH, dpi=200)
    plt.close()
    print(f"Saved class distribution plot to: {CLASS_DISTRIBUTION_PATH}")


def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV file not found: {CSV_PATH}")

    dataset = load_dataset(CSV_PATH)
    summarize_dataset(dataset)

    dataset_with_paths = build_full_paths(dataset, DATA_ROOT)
    cleaned_dataset = clean_dataset(dataset_with_paths)
    class_counts = save_cleaned_outputs(cleaned_dataset)
    plot_class_distribution(class_counts)


if __name__ == "__main__":
    main()