from pathlib import Path
import xml.etree.ElementTree as ET


DATASET_DIR = Path("data/raw/VOCdevkit/VOC2012")
ANNOTATIONS_DIR = DATASET_DIR / "Annotations"
IMAGES_DIR = DATASET_DIR / "JPEGImages"


def get_labels(annotation_file: Path) -> list[str]:
    tree = ET.parse(annotation_file)
    root = tree.getroot()

    labels = []

    for obj in root.findall("object"):
        name = obj.find("name")

        if name is not None:
            labels.append(name.text)

    return labels


def inspect_dataset() -> None:
    annotation_files = list(ANNOTATIONS_DIR.glob("*.xml"))
    image_files = list(IMAGES_DIR.glob("*.jpg"))

    print(f"Number of annotations: {len(annotation_files)}")
    print(f"Number of images: {len(image_files)}")

    print("\nFirst 5 annotations:")

    for annotation_file in annotation_files[:5]:
        labels = get_labels(annotation_file)

        print(f"\nImage: {annotation_file.stem}")
        print(f"Labels: {labels}")


if __name__ == "__main__":
    inspect_dataset()