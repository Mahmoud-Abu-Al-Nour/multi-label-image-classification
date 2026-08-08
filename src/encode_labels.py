from pathlib import Path
import ast

import pandas as pd


LABELS_FILE = Path("data/processed/labels.csv")
OUTPUT_FILE = Path("data/processed/multi_label_dataset.csv")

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


def encode_labels(labels: list[str]) -> dict[str, int]:
    label_set = set(labels)

    return {
        class_name: int(class_name in label_set)
        for class_name in CLASSES
    }


def main() -> None:
    df = pd.read_csv(LABELS_FILE)

    df["labels"] = df["labels"].apply(ast.literal_eval)

    encoded_labels = df["labels"].apply(encode_labels)

    encoded_df = pd.DataFrame(encoded_labels.tolist())

    result = pd.concat(
        [
            df[["image"]],
            encoded_df,
        ],
        axis=1,
    )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    result.to_csv(OUTPUT_FILE, index=False)

    print(f"Dataset shape: {result.shape}")
    print(f"Saved to: {OUTPUT_FILE}")

    print("\nFirst 10 encoded samples:")
    print(result.head(10).to_string(index=False))


if __name__ == "__main__":
    main()