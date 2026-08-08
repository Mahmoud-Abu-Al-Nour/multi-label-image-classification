from pathlib import Path
from urllib.request import urlretrieve


DATA_DIR = Path("data/raw")
DATA_DIR.mkdir(parents=True, exist_ok=True)

DATASET_URL = (
    "http://host.robots.ox.ac.uk/pascal/VOC/voc2012/"
    "VOCtrainval_11-May-2012.tar"
)

OUTPUT_FILE = DATA_DIR / "VOCtrainval_11-May-2012.tar"


def download_dataset() -> None:
    if OUTPUT_FILE.exists():
        print("Dataset archive already exists.")
        return

    print("Downloading PASCAL VOC 2012...")
    print(f"Destination: {OUTPUT_FILE}")

    urlretrieve(DATASET_URL, OUTPUT_FILE)

    print("Download completed.")


if __name__ == "__main__":
    download_dataset()