from pathlib import Path
import ast

import pandas as pd


LABELS_FILE = Path("data/processed/labels.csv")


def main() -> None:
    df = pd.read_csv(LABELS_FILE)

    class_counts = {}

    for labels_text in df["labels"]:
        labels = ast.literal_eval(labels_text)

        for label in labels:
            class_counts[label] = class_counts.get(label, 0) + 1

    class_counts = dict(
        sorted(
            class_counts.items(),
            key=lambda item: item[1],
            reverse=True,
        )
    )

    print(f"Number of unique classes: {len(class_counts)}")

    print("\nClass distribution:")
    print("-" * 35)

    for label, count in class_counts.items():
        print(f"{label:15} : {count}")


if __name__ == "__main__":
    main()