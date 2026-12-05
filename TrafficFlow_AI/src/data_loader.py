from pathlib import Path
import zipfile
import requests
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
CSV_PATH = DATA_DIR / "Metro_Interstate_Traffic_Volume.csv"

# UCI Machine Learning Repository dataset archive
DATASET_URL = "https://archive.ics.uci.edu/static/public/492/metro+interstate+traffic+volume.zip"

def load_dataset():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not CSV_PATH.exists():
        zip_path = DATA_DIR / "traffic_dataset.zip"
        print("Dataset not found. Downloading from UCI repository...")

        response = requests.get(DATASET_URL, timeout=60)
        response.raise_for_status()
        zip_path.write_bytes(response.content)

        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            csv_files = [
                name for name in zip_ref.namelist()
                if name.lower().endswith(".csv")
            ]
            if not csv_files:
                raise FileNotFoundError("No CSV file found inside the downloaded ZIP.")

            # Extract the dataset CSV and save it with a consistent filename.
            with zip_ref.open(csv_files[0]) as source:
                CSV_PATH.write_bytes(source.read())

        zip_path.unlink(missing_ok=True)
        print(f"Dataset downloaded: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)
    print(f"Dataset loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")
    return df
