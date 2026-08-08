from pathlib import Path

import pandas as pd


DATASET_FILE = Path("data/processed/multi_label_dataset.csv")

CLASSES = [
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
]


def main() -> None:
    df = pd.read_csv(DATASET_FILE)

    label_columns = df.columns[1:]

    print("Dataset shape:", df.shape)
    print("Number of label columns:", len(label_columns))

    print("\nChecking label values...")

    invalid_values = []

    for column in label_columns:
        values = set(df[column].unique())

        if not values.issubset({0, 1}):
            invalid_values.append((column, values))

    if invalid_values:
        print("Invalid label values found:")

        for column, values in invalid_values:
            print(column, values)

        return

    print("All labels contain only 0 and 1.")

    print("\nChecking class columns...")

    if list(label_columns) == CLASSES:
        print("Class order is correct.")
    else:
        print("Class order is incorrect.")

    print("\nLabels per image:")

    labels_per_image = df[label_columns].sum(axis=1)

    print(labels_per_image.describe())

    print("\nMinimum labels in an image:", labels_per_image.min())
    print("Maximum labels in an image:", labels_per_image.max())


if __name__ == "__main__":
    main()