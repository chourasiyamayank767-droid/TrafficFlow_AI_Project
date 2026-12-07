
from pathlib import Path
import gzip
import zipfile
import requests
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
CSV_PATH = DATA_DIR / "Metro_Interstate_Traffic_Volume.csv"

DATASET_URL = "https://archive.ics.uci.edu/static/public/492/metro+interstate+traffic+volume.zip"


def _extract_csv_from_zip(zip_path: Path, csv_path: Path) -> None:
    """Extract a .csv or .csv.gz dataset file from a ZIP archive."""
    if not zipfile.is_zipfile(zip_path):
        raise ValueError("Archive is not a valid ZIP file.")

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        names = zip_ref.namelist()
        csv_files = [name for name in names if name.lower().endswith(".csv")]
        gz_files = [name for name in names if name.lower().endswith(".csv.gz")]

        if csv_files:
            with zip_ref.open(csv_files[0]) as source:
                csv_path.write_bytes(source.read())
        elif gz_files:
            with zip_ref.open(gz_files[0]) as source:
                csv_path.write_bytes(gzip.decompress(source.read()))
        else:
            raise FileNotFoundError("CSV or CSV.GZ file not found inside ZIP.")


def load_dataset():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Check whether dataset already exists
    if CSV_PATH.exists():
        print("Dataset already exists. Loading...")
        return pd.read_csv(CSV_PATH)

    zip_path = DATA_DIR / "traffic_dataset.zip"

    # Extract from a pre-existing local ZIP archive if available
    if zip_path.exists() and zipfile.is_zipfile(zip_path):
        print("Local ZIP archive found. Extracting dataset...")
        _extract_csv_from_zip(zip_path, CSV_PATH)
        df = pd.read_csv(CSV_PATH)
        print("Dataset Shape:", df.shape)
        print("Dataset Loaded Successfully!")
        return df

    print("Dataset not found. Downloading from UCI...")

    try:
        response = requests.get(DATASET_URL, timeout=120)
        response.raise_for_status()

        zip_path.write_bytes(response.content)
        _extract_csv_from_zip(zip_path, CSV_PATH)
        zip_path.unlink(missing_ok=True)

        print("Dataset downloaded successfully!")

        df = pd.read_csv(CSV_PATH)

        print("Dataset Shape:", df.shape)
        print("Dataset Loaded Successfully!")

        return df

    except Exception as e:
        print("Dataset Download Error:", str(e))
        print("\nPlease check your internet connection.")
        print("Expected dataset location:", CSV_PATH)
        raise


if __name__ == "__main__":
    df = load_dataset()
    print(df.head())
