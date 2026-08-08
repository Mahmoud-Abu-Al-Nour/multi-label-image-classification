from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


DATASET_FILE = Path("data/processed/multi_label_dataset.csv")


def plot_class_distribution(df: pd.DataFrame) -> None:
    label_columns = df.columns[1:]

    class_counts = df[label_columns].sum().sort_values(ascending=True)

    plt.figure(figsize=(10, 8))

    class_counts.plot(kind="barh")

    plt.title("Multi-Label Class Distribution")
    plt.xlabel("Number of Images")
    plt.ylabel("Class")

    plt.tight_layout()
    plt.show()


def plot_labels_per_image(df: pd.DataFrame) -> None:
    label_columns = df.columns[1:]

    labels_per_image = df[label_columns].sum(axis=1)

    plt.figure(figsize=(8, 5))

    labels_per_image.value_counts().sort_index().plot(kind="bar")

    plt.title("Number of Labels per Image")
    plt.xlabel("Number of Labels")
    plt.ylabel("Number of Images")

    plt.tight_layout()
    plt.show()


def main() -> None:
    df = pd.read_csv(DATASET_FILE)

    plot_class_distribution(df)
    plot_labels_per_image(df)


if __name__ == "__main__":
    main()