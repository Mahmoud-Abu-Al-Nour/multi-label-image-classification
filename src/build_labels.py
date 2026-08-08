from pathlib import Path
import xml.etree.ElementTree as ET

import pandas as pd


DATASET_DIR = Path("data/raw/VOCdevkit/VOC2012")
ANNOTATIONS_DIR = DATASET_DIR / "Annotations"
OUTPUT_FILE = Path("data/processed/labels.csv")


def extract_labels(annotation_file: Path) -> set[str]:
    tree = ET.parse(annotation_file)
    root = tree.getroot()

    labels = set()

    for obj in root.findall("object"):
        name = obj.find("name")

        if name is not None and name.text:
            labels.add(name.text.strip())

    return labels


def build_labels_dataframe() -> pd.DataFrame:
    records = []

    annotation_files = sorted(ANNOTATIONS_DIR.glob("*.xml"))

    for annotation_file in annotation_files:
        image_name = f"{annotation_file.stem}.jpg"
        labels = extract_labels(annotation_file)

        records.append(
            {
                "image": image_name,
                "labels": sorted(labels),
            }
        )

    return pd.DataFrame(records)


def main() -> None:
    df = build_labels_dataframe()

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(OUTPUT_FILE, index=False)

    print(f"Dataset samples: {len(df)}")
    print(f"Saved to: {OUTPUT_FILE}")

    print("\nFirst 10 samples:")
    print(df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()