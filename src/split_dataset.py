from pathlib import Path

import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit


DATASET_FILE = Path("data/processed/multi_label_dataset.csv")
OUTPUT_DIR = Path("data/processed")

RANDOM_STATE = 42

TRAIN_SIZE = 0.80
VALIDATION_SIZE = 0.10
TEST_SIZE = 0.10


def main() -> None:
    df = pd.read_csv(DATASET_FILE)

    label_columns = df.columns[1:]

    X = df[["image"]]
    y = df[label_columns]

    # First split: 80% train, 20% temporary
    first_split = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=1 - TRAIN_SIZE,
        random_state=RANDOM_STATE,
    )

    train_indices, temp_indices = next(
        first_split.split(X, y)
    )

    train_df = df.iloc[train_indices].reset_index(drop=True)
    temp_df = df.iloc[temp_indices].reset_index(drop=True)

    # Second split: temporary → 50% validation, 50% test
    temp_y = temp_df[label_columns]

    second_split = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=0.5,
        random_state=RANDOM_STATE,
    )

    validation_indices, test_indices = next(
        second_split.split(
            temp_df[["image"]],
            temp_y,
        )
    )

    validation_df = temp_df.iloc[validation_indices].reset_index(drop=True)
    test_df = temp_df.iloc[test_indices].reset_index(drop=True)

    train_df.to_csv(
        OUTPUT_DIR / "train.csv",
        index=False,
    )

    validation_df.to_csv(
        OUTPUT_DIR / "validation.csv",
        index=False,
    )

    test_df.to_csv(
        OUTPUT_DIR / "test.csv",
        index=False,
    )

    print("Dataset split completed.")
    print("-" * 40)

    print(f"Total:      {len(df)}")
    print(f"Train:      {len(train_df)}")
    print(f"Validation: {len(validation_df)}")
    print(f"Test:       {len(test_df)}")

    print("\nExpected ratios:")
    print(f"Train:      {TRAIN_SIZE:.0%}")
    print(f"Validation: {VALIDATION_SIZE:.0%}")
    print(f"Test:       {TEST_SIZE:.0%}")


if __name__ == "__main__":
    main()