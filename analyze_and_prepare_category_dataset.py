from __future__ import annotations

import random
from pathlib import Path

import pandas as pd


DATA_ROOT = Path("handshape-classification-dataset")
CATEGORY_DIR = DATA_ROOT / "train_by_category"

CATEGORY_DATASET_PATH = DATA_ROOT / "category_dataset.csv"
CATEGORY_COUNTS_PATH = DATA_ROOT / "category_counts.csv"
BROAD_CATEGORY_COUNTS_PATH = DATA_ROOT / "broad_category_counts.csv"
SUBCATEGORIES_PER_BROAD_CATEGORY_PATH = DATA_ROOT / "subcategories_per_broad_category.csv"
CATEGORY_TRAIN_SPLIT_PATH = DATA_ROOT / "category_train_split.csv"
CATEGORY_VAL_SPLIT_PATH = DATA_ROOT / "category_val_split.csv"
CATEGORY_TEST_SPLIT_PATH = DATA_ROOT / "category_test_split.csv"
SUMMARY_PATH = DATA_ROOT / "category_dataset_summary.txt"
CATEGORY_DISTRIBUTION_PATH = DATA_ROOT / "category_distribution.png"
BROAD_CATEGORY_DISTRIBUTION_PATH = DATA_ROOT / "broad_category_distribution.png"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MIN_IMAGES_FOR_SPLIT = 5
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_SEED = 42


def list_category_folders(category_dir: Path) -> list[Path]:
    category_folders = sorted(
        [path for path in category_dir.iterdir() if path.is_dir() and not path.name.startswith(".")],
        key=lambda path: path.name,
    )
    print("Category folders:")
    for folder in category_folders:
        print(folder.name)
    print(f"\nTotal category folders: {len(category_folders)}")
    return category_folders


def is_supported_image(file_path: Path) -> bool:
    return file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS and not file_path.name.startswith(".")


def build_category_dataset(category_folders: list[Path]) -> pd.DataFrame:
    rows: list[dict[str, str]] = []

    for category_folder in category_folders:
        category = category_folder.name
        broad_category = category.split("_", 1)[0]

        for file_path in sorted(category_folder.iterdir(), key=lambda path: path.name):
            if not is_supported_image(file_path):
                continue

            relative_path = file_path.relative_to(DATA_ROOT)
            rows.append(
                {
                    "path": str(relative_path),
                    "category": category,
                    "broad_category": broad_category,
                    "name": file_path.name,
                    "full_path": str(DATA_ROOT / relative_path),
                }
            )

    dataset = pd.DataFrame(rows, columns=["path", "category", "broad_category", "name", "full_path"])
    return dataset


def print_category_distribution(category_counts: pd.DataFrame) -> None:
    print("\nTop 20 largest category folders:")
    print(category_counts.head(20).to_string(index=False))

    print("\nBottom 20 smallest category folders:")
    print(category_counts.tail(20).to_string(index=False))


def save_category_metadata(dataset: pd.DataFrame, category_counts: pd.DataFrame) -> None:
    dataset.to_csv(CATEGORY_DATASET_PATH, index=False)
    category_counts.to_csv(CATEGORY_COUNTS_PATH, index=False)
    print(f"\nSaved category metadata to: {CATEGORY_DATASET_PATH}")
    print(f"Saved category counts to: {CATEGORY_COUNTS_PATH}")


def save_broad_category_reports(dataset: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    broad_category_counts = (
        dataset.groupby("broad_category")
        .size()
        .reset_index(name="image_count")
        .sort_values(["image_count", "broad_category"], ascending=[False, True])
        .reset_index(drop=True)
    )

    subcategories_per_broad_category = (
        dataset.groupby("broad_category")["category"]
        .nunique()
        .reset_index(name="subcategory_count")
        .sort_values(["subcategory_count", "broad_category"], ascending=[False, True])
        .reset_index(drop=True)
    )

    broad_category_counts.to_csv(BROAD_CATEGORY_COUNTS_PATH, index=False)
    subcategories_per_broad_category.to_csv(SUBCATEGORIES_PER_BROAD_CATEGORY_PATH, index=False)

    print(f"Saved broad category counts to: {BROAD_CATEGORY_COUNTS_PATH}")
    print(f"Saved subcategory counts to: {SUBCATEGORIES_PER_BROAD_CATEGORY_PATH}")

    return broad_category_counts, subcategories_per_broad_category


def print_broad_category_summary(dataset: pd.DataFrame, broad_category_counts: pd.DataFrame, subcategories_per_broad_category: pd.DataFrame) -> None:
    print(f"\nNumber of broad categories: {dataset['broad_category'].nunique()}")

    print("\nImage count per broad_category:")
    print(broad_category_counts.to_string(index=False))

    print("\nNumber of subcategories per broad_category:")
    print(subcategories_per_broad_category.to_string(index=False))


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
        if train_count >= val_count and train_count >= test_count and train_count > 1:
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


def split_category_dataset(dataset: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_parts: list[pd.DataFrame] = []
    val_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    category_counts = dataset["category"].value_counts().sort_index()
    tiny_categories = category_counts[category_counts < MIN_IMAGES_FOR_SPLIT]

    if not tiny_categories.empty:
        print(f"\nWarning: categories with fewer than {MIN_IMAGES_FOR_SPLIT} images will stay in train only:")
        for category, count in tiny_categories.items():
            print(f"  - {category}: {count}")

    for index, (category, category_df) in enumerate(sorted(dataset.groupby("category"), key=lambda item: item[0])):
        shuffled = category_df.sample(frac=1, random_state=RANDOM_SEED + index).reset_index(drop=True)
        train_count, val_count, test_count = allocate_split_counts(len(shuffled))

        train_parts.append(shuffled.iloc[:train_count])
        val_parts.append(shuffled.iloc[train_count : train_count + val_count])
        test_parts.append(shuffled.iloc[train_count + val_count : train_count + val_count + test_count])

        if len(shuffled) >= MIN_IMAGES_FOR_SPLIT:
            print(
                f"Category {category}: total={len(shuffled)}, train={train_count}, val={val_count}, test={test_count}"
            )

    train_df = pd.concat(train_parts, ignore_index=True) if train_parts else dataset.iloc[0:0].copy()
    val_df = pd.concat(val_parts, ignore_index=True) if val_parts else dataset.iloc[0:0].copy()
    test_df = pd.concat(test_parts, ignore_index=True) if test_parts else dataset.iloc[0:0].copy()

    return train_df, val_df, test_df


def save_splits(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    train_df.to_csv(CATEGORY_TRAIN_SPLIT_PATH, index=False)
    val_df.to_csv(CATEGORY_VAL_SPLIT_PATH, index=False)
    test_df.to_csv(CATEGORY_TEST_SPLIT_PATH, index=False)

    print(f"\nSaved train split to: {CATEGORY_TRAIN_SPLIT_PATH}")
    print(f"Saved validation split to: {CATEGORY_VAL_SPLIT_PATH}")
    print(f"Saved test split to: {CATEGORY_TEST_SPLIT_PATH}")


def print_split_warnings(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    train_categories = set(train_df["category"].unique()) if not train_df.empty else set()
    val_categories = set(val_df["category"].unique()) if not val_df.empty else set()
    test_categories = set(test_df["category"].unique()) if not test_df.empty else set()

    missing_in_val = sorted(train_categories - val_categories)
    missing_in_test = sorted(train_categories - test_categories)

    if missing_in_val:
        print("\nWarning: categories missing from validation split:")
        print(", ".join(missing_in_val))

    if missing_in_test:
        print("\nWarning: categories missing from test split:")
        print(", ".join(missing_in_test))


def print_split_summary(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    print("\nSplit summary:")
    print(f"Images in train: {len(train_df)}")
    print(f"Images in validation: {len(val_df)}")
    print(f"Images in test: {len(test_df)}")

    train_categories = train_df["category"].nunique() if not train_df.empty else 0
    val_categories = val_df["category"].nunique() if not val_df.empty else 0
    test_categories = test_df["category"].nunique() if not test_df.empty else 0

    print(f"Category labels in train: {train_categories}")
    print(f"Category labels in validation: {val_categories}")
    print(f"Category labels in test: {test_categories}")

    train_broad = train_df["broad_category"].nunique() if not train_df.empty else 0
    val_broad = val_df["broad_category"].nunique() if not val_df.empty else 0
    test_broad = test_df["broad_category"].nunique() if not test_df.empty else 0

    print(f"Broad categories in train: {train_broad}")
    print(f"Broad categories in validation: {val_broad}")
    print(f"Broad categories in test: {test_broad}")


def build_summary_text(
    dataset: pd.DataFrame,
    category_counts: pd.DataFrame,
    broad_category_counts: pd.DataFrame,
    subcategories_per_broad_category: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> str:
    tiny_categories = category_counts[category_counts["image_count"] < MIN_IMAGES_FOR_SPLIT]
    missing_val_categories = sorted(set(train_df["category"].unique()) - set(val_df["category"].unique())) if not val_df.empty else sorted(train_df["category"].unique())
    missing_test_categories = sorted(set(train_df["category"].unique()) - set(test_df["category"].unique())) if not test_df.empty else sorted(train_df["category"].unique())

    lines = [
        "Handshape Category Dataset Summary",
        "=================================",
        f"Total category folders: {dataset['category'].nunique()}",
        f"Total image files: {len(dataset)}",
        f"Number of broad categories: {dataset['broad_category'].nunique()}",
        "",
        "Top 20 largest categories:",
        category_counts.head(20).to_string(index=False),
        "",
        "Bottom 20 smallest categories:",
        category_counts.tail(20).to_string(index=False),
        "",
        "Broad category counts:",
        broad_category_counts.to_string(index=False),
        "",
        "Subcategories per broad category:",
        subcategories_per_broad_category.to_string(index=False),
        "",
        "Tiny categories (< 5 images):",
        tiny_categories.to_string(index=False) if not tiny_categories.empty else "None",
        "",
        "Split sizes:",
        f"Train images: {len(train_df)}",
        f"Validation images: {len(val_df)}",
        f"Test images: {len(test_df)}",
        f"Train categories: {train_df['category'].nunique() if not train_df.empty else 0}",
        f"Validation categories: {val_df['category'].nunique() if not val_df.empty else 0}",
        f"Test categories: {test_df['category'].nunique() if not test_df.empty else 0}",
        f"Train broad categories: {train_df['broad_category'].nunique() if not train_df.empty else 0}",
        f"Validation broad categories: {val_df['broad_category'].nunique() if not val_df.empty else 0}",
        f"Test broad categories: {test_df['broad_category'].nunique() if not test_df.empty else 0}",
        "",
        "Missing categories in validation:",
        ", ".join(missing_val_categories) if missing_val_categories else "None",
        "",
        "Missing categories in test:",
        ", ".join(missing_test_categories) if missing_test_categories else "None",
    ]

    return "\n".join(lines)


def try_save_plots(category_counts: pd.DataFrame, broad_category_counts: pd.DataFrame) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - optional dependency
        print(f"\nMatplotlib not available, skipping plots: {exc}")
        return

    ordered_categories = category_counts.sort_values("image_count", ascending=False)
    plt.figure(figsize=(18, 8))
    plt.bar(ordered_categories["category"].astype(str), ordered_categories["image_count"], color="#2c7fb8")
    plt.title("Category Distribution")
    plt.xlabel("Category")
    plt.ylabel("Image count")
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig(CATEGORY_DISTRIBUTION_PATH, dpi=200)
    plt.close()
    print(f"Saved category distribution plot to: {CATEGORY_DISTRIBUTION_PATH}")

    ordered_broad = broad_category_counts.sort_values("image_count", ascending=False)
    plt.figure(figsize=(12, 6))
    plt.bar(ordered_broad["broad_category"].astype(str), ordered_broad["image_count"], color="#4d9221")
    plt.title("Broad Category Distribution")
    plt.xlabel("Broad category")
    plt.ylabel("Image count")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(BROAD_CATEGORY_DISTRIBUTION_PATH, dpi=200)
    plt.close()
    print(f"Saved broad category distribution plot to: {BROAD_CATEGORY_DISTRIBUTION_PATH}")


def main() -> None:
    if not CATEGORY_DIR.exists():
        raise FileNotFoundError(f"Category directory not found: {CATEGORY_DIR}")

    category_folders = list_category_folders(CATEGORY_DIR)
    dataset = build_category_dataset(category_folders)

    if dataset.empty:
        raise ValueError(f"No supported image files were found in {CATEGORY_DIR}")

    category_counts = (
        dataset.groupby("category")
        .size()
        .reset_index(name="image_count")
        .sort_values(["image_count", "category"], ascending=[False, True])
        .reset_index(drop=True)
    )

    print(f"\nTotal image files: {len(dataset)}")
    print_category_distribution(category_counts)

    broad_category_counts, subcategories_per_broad_category = save_broad_category_reports(dataset)
    print_broad_category_summary(dataset, broad_category_counts, subcategories_per_broad_category)

    save_category_metadata(dataset, category_counts)

    train_df, val_df, test_df = split_category_dataset(dataset)
    save_splits(train_df, val_df, test_df)
    print_split_summary(train_df, val_df, test_df)
    print_split_warnings(train_df, val_df, test_df)

    summary_text = build_summary_text(
        dataset=dataset,
        category_counts=category_counts,
        broad_category_counts=broad_category_counts,
        subcategories_per_broad_category=subcategories_per_broad_category,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
    )
    SUMMARY_PATH.write_text(summary_text)
    print(f"\nSaved summary text to: {SUMMARY_PATH}")

    try_save_plots(category_counts, broad_category_counts)


if __name__ == "__main__":
    random.seed(RANDOM_SEED)
    main()