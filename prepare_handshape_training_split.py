from __future__ import annotations

from pathlib import Path

import pandas as pd


DATA_ROOT = Path("handshape-classification-dataset")
CLEANED_CSV_PATH = DATA_ROOT / "cleaned_handshape_dataset.csv"
TRAIN_SPLIT_PATH = DATA_ROOT / "train_split.csv"
VAL_SPLIT_PATH = DATA_ROOT / "val_split.csv"
TEST_SPLIT_PATH = DATA_ROOT / "test_split.csv"

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
MIN_IMAGES_FOR_SPLIT = 5
RANDOM_SEED = 42


def load_cleaned_dataset(csv_path: Path) -> pd.DataFrame:
    print(f"Loading cleaned dataset from: {csv_path}")
    df = pd.read_csv(csv_path)
    if "label" not in df.columns:
        raise ValueError("Expected a 'label' column in the cleaned dataset CSV.")
    return df


def print_dataset_summary(df: pd.DataFrame) -> None:
    total_images = len(df)
    class_counts = df["label"].value_counts().sort_index()

    print(f"Total images: {total_images}")
    print(f"Number of classes: {class_counts.size}")

    print("\nImages per class:")
    print(class_counts.to_string())

    tiny_classes = class_counts[class_counts < MIN_IMAGES_FOR_SPLIT]
    if not tiny_classes.empty:
        print(f"\nWarning: classes with fewer than {MIN_IMAGES_FOR_SPLIT} images will stay in train only:")
        for label, count in tiny_classes.items():
            print(f"  - {label}: {count}")


def allocate_split_counts(num_images: int) -> tuple[int, int, int]:
    if num_images < MIN_IMAGES_FOR_SPLIT:
        return num_images, 0, 0

    val_count = max(1, int(round(num_images * VAL_RATIO)))
    test_count = max(1, int(round(num_images * TEST_RATIO)))
    train_count = num_images - val_count - test_count

    if train_count < 1:
        train_count = 1
        remaining = num_images - train_count
        val_count = max(1, remaining // 2)
        test_count = remaining - val_count

    while train_count + val_count + test_count > num_images:
        if train_count > val_count and train_count > test_count:
            train_count -= 1
        elif val_count >= test_count and val_count > 1:
            val_count -= 1
        elif test_count > 1:
            test_count -= 1
        else:
            break

    while train_count + val_count + test_count < num_images:
        train_count += 1

    return train_count, val_count, test_count


def split_by_class(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_parts: list[pd.DataFrame] = []
    val_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for index, (label, class_df) in enumerate(sorted(df.groupby("label"), key=lambda item: item[0])):
        class_df = class_df.sample(frac=1, random_state=RANDOM_SEED + index).reset_index(drop=True)
        train_count, val_count, test_count = allocate_split_counts(len(class_df))

        train_parts.append(class_df.iloc[:train_count])
        val_parts.append(class_df.iloc[train_count : train_count + val_count])
        test_parts.append(class_df.iloc[train_count + val_count : train_count + val_count + test_count])

        if len(class_df) >= MIN_IMAGES_FOR_SPLIT:
            print(
                f"Class {label}: total={len(class_df)}, train={train_count}, val={val_count}, test={test_count}"
            )

    train_df = pd.concat(train_parts, ignore_index=True) if train_parts else df.iloc[0:0].copy()
    val_df = pd.concat(val_parts, ignore_index=True) if val_parts else df.iloc[0:0].copy()
    test_df = pd.concat(test_parts, ignore_index=True) if test_parts else df.iloc[0:0].copy()

    return train_df, val_df, test_df


def preserve_columns(df: pd.DataFrame) -> pd.DataFrame:
    columns_to_keep = [column for column in ["path", "label", "name", "full_path"] if column in df.columns]
    return df[columns_to_keep].copy()


def save_splits(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    train_df.to_csv(TRAIN_SPLIT_PATH, index=False)
    val_df.to_csv(VAL_SPLIT_PATH, index=False)
    test_df.to_csv(TEST_SPLIT_PATH, index=False)

    print(f"\nSaved train split to: {TRAIN_SPLIT_PATH}")
    print(f"Saved validation split to: {VAL_SPLIT_PATH}")
    print(f"Saved test split to: {TEST_SPLIT_PATH}")


def print_split_summary(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    print("\nSplit summary:")
    print(f"Train: {len(train_df)}")
    print(f"Validation: {len(val_df)}")
    print(f"Test: {len(test_df)}")

    train_labels = set(train_df["label"].unique()) if not train_df.empty else set()
    val_labels = set(val_df["label"].unique()) if not val_df.empty else set()
    test_labels = set(test_df["label"].unique()) if not test_df.empty else set()

    print(f"Train classes: {len(train_labels)}")
    print(f"Validation classes: {len(val_labels)}")
    print(f"Test classes: {len(test_labels)}")


def main() -> None:
    if not CLEANED_CSV_PATH.exists():
        raise FileNotFoundError(f"Cleaned CSV not found: {CLEANED_CSV_PATH}")

    dataset = load_cleaned_dataset(CLEANED_CSV_PATH)
    dataset = preserve_columns(dataset)
    print_dataset_summary(dataset)

    train_df, val_df, test_df = split_by_class(dataset)
    save_splits(train_df, val_df, test_df)
    print_split_summary(train_df, val_df, test_df)


if __name__ == "__main__":
    main()