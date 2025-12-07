# scripts/download_data.py
# Safe version without triple-quoted strings (Windows friendly)

from pathlib import Path
import shutil
import sys
import time

# Datasets to download
DATASETS = [
    "nirmalsankalana/crop-pest-and-disease-detection",
    "gauravduttakiit/agricultural-pests-dataset",
    "shruthisindhura/pestopia",
]

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_KAGGLE = PROJECT_ROOT / "kaggle.json"
USER_KAGGLE_DIR = Path.home() / ".kaggle"
USER_KAGGLE_FILE = USER_KAGGLE_DIR / "kaggle.json"
DATA_DIR = PROJECT_ROOT / "data"

def ensure_user_kaggle():
    if PROJECT_KAGGLE.exists():
        USER_KAGGLE_DIR.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copy2(PROJECT_KAGGLE, USER_KAGGLE_FILE)
            try:
                USER_KAGGLE_FILE.chmod(0o600)
            except Exception:
                pass
            print("Copied kaggle.json to user folder.")
            return True
        except Exception as e:
            print("Failed copying kaggle.json:", e)
            return False

    if USER_KAGGLE_FILE.exists():
        print("Found existing kaggle.json in user folder.")
        return True

    return False

def download_with_kaggle():
    try:
        import kaggle
    except Exception:
        print("kaggle package not installed. Run: pip install kaggle")
        sys.exit(1)

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    for ds in DATASETS:
        out = DATA_DIR / ds.split("/")[-1]
        out.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {ds}...")
        try:
            kaggle.api.dataset_download_files(ds, path=str(out), unzip=True, quiet=False)
            print(f"Done: {ds}")
        except Exception as e:
            print(f"Failed to download {ds}: {e}")
            print(f"Try manually: kaggle datasets download -d {ds} --unzip -p {out}")

def main():
    ok = ensure_user_kaggle()
    if not ok:
        print("ERROR: kaggle.json not found.")
        print("Place kaggle.json in project root or in:")
        print(str(USER_KAGGLE_FILE))
        sys.exit(1)

    time.sleep(0.2)
    download_with_kaggle()
    print("All done. Check the data/ folder.")

if __name__ == "__main__":
    main()
