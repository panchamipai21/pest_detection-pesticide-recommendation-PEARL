# src/utils.py
import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input as eff_preprocess_input
import unicodedata
import io

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "efficientnet_light_final.keras"
CLASS_MAP_PATH = PROJECT_ROOT / "processed_data" / "class_mapping.json"  # must be name->idx
CSV_PATH = PROJECT_ROOT / "pesticide_mapping.csv"   # put this in project root or update path

IMG_SIZE = (224, 224)

_model = None
_idx_to_class = None
# Helper: try reading CSV with several encodings / separators
def robust_read_csv(path: Path):
    """
    Try multiple encodings and simple sep detection to avoid UnicodeDecodeError.
    Returns a pandas.DataFrame or raises the last exception.
    """
    encodings = ["utf-8", "utf-8-sig", "latin-1", "cp1252", "utf-16"]
    # Try to sniff delimiter first from a small sample (safe)
    sample = None
    try:
        with open(path, "rb") as f:
            sample = f.read(4096)
    except Exception:
        sample = None

    possible_seps = [",","\t",";","|"]
    sniffed_sep = None
    if sample:
        try:
            text = sample.decode("utf-8", errors="ignore")
            sniffer = csv.Sniffer()
            sniffed_sep = sniffer.sniff(text).delimiter
        except Exception:
            sniffed_sep = None

    last_exc = None
    for enc in encodings:
        for sep in ([sniffed_sep] if sniffed_sep else possible_seps):
            try:
                # use engine='python' for more forgiving parsing when separators vary
                df = pd.read_csv(path, encoding=enc, sep=sep, engine="python", dtype=str)
                # basic sanity: must have at least one column and 1 row (or empty ok)
                if df.shape[1] >= 1:
                    return df.fillna("")
            except Exception as e:
                last_exc = e
                # continue trying other encodings/separators
                continue
    # If we reach here, raise a clear error
    raise last_exc if last_exc is not None else RuntimeError("Could not read CSV for unknown reasons")

def load_model_and_mapping():
    global _model, _idx_to_class
    if _model is None:
        print("Loading model from:", MODEL_PATH)
        _model = tf.keras.models.load_model(str(MODEL_PATH))

    if _idx_to_class is None:
        if not CLASS_MAP_PATH.exists():
            raise FileNotFoundError(f"Class mapping not found at {CLASS_MAP_PATH}. Run scripts/build_class_mapping.py")

        with open(CLASS_MAP_PATH, "r", encoding="utf-8") as f:
            mapping = json.load(f)

        # Normalize mapping into index->name
        idx_to_class = {}
        # If mapping is name -> idx
        try:
            for name, idx in mapping.items():
                idx_to_class[int(idx)] = name
        except Exception:
            # If mapping is idx -> name (string keys)
            try:
                for k, v in mapping.items():
                    idx_to_class[int(k)] = v
            except Exception as e:
                raise RuntimeError("Unknown class_mapping.json format: " + str(e))

        # Create fallback: if indices 0..n-1 not contiguous, make sorted mapping
        if idx_to_class:
            # ensure contiguous indices -> fill missing by sorting names
            keys = sorted(idx_to_class.keys())
            if keys != list(range(len(keys))):
                # fallback: sort class names and reassign 0..n-1
                names = sorted(list(idx_to_class.values()))
                idx_to_class = {i: names[i] for i in range(len(names))}
        _idx_to_class = idx_to_class

    return _model, _idx_to_class

def preprocess_pil_image(pil_image):
    """
    Convert a PIL image into a numpy batch for EfficientNet.
    This uses EfficientNet's preprocess_input (same as training).
    """
    # 1) ensure RGB and resize
    img = pil_image.convert("RGB").resize(IMG_SIZE)

    # 2) convert to numpy array, float32
    arr = np.asarray(img).astype("float32")

    # 3) call EfficientNet preprocess_input (this is important!!)
    arr = eff_preprocess_input(arr)   # same normalization used during training

    # 4) make batch dimension
    arr = np.expand_dims(arr, 0)  # shape (1, H, W, 3)
    return arr

def predict_topk(pil_image, k=5):
    model, idx_to_class = load_model_and_mapping()
    x = preprocess_pil_image(pil_image)
    preds = model.predict(x)[0]
    top_idxs = preds.argsort()[-k:][::-1]
    results = [(int(i), float(preds[i]), idx_to_class.get(int(i), f"class_{i}")) for i in top_idxs]
    return results

# Replace original find_pesticide_safe with this robust version
def find_pesticide_safe(pest_name, csv_path=CSV_PATH):
    """
    Attempts an exact match, then a unique partial match.
    Uses robust CSV reading to avoid encoding errors.
    Returns a dict (row) or None if not found or ambiguous.
    """
    p = Path(csv_path)
    if not p.exists():
        return None

    try:
        df = robust_read_csv(p)
    except Exception as e:
        print(f"ERROR reading CSV {p}: {e}")
        return None

    # Normalize column detection
    possible_cols = [c for c in df.columns if c.lower() in ("pest","pest_name","pesticide","name","pestname")]
    if not possible_cols:
        pest_col = df.columns[0]
    else:
        pest_col = possible_cols[0]

    # Normalize pest_name and column strings for matching
    def norm(s):
        return str(s).strip().lower()

    pest_norm = norm(pest_name)

    # 1) exact match
    exact = df[df[pest_col].apply(lambda t: norm(t) == pest_norm)]
    if len(exact) == 1:
        return exact.iloc[0].to_dict()

    # 2) unique partial match (contains)
    partial = df[df[pest_col].apply(lambda t: pest_norm in norm(t))]
    if len(partial) == 1:
        return partial.iloc[0].to_dict()

    # 3) fuzzy-ish normalized match (alnum compare)
    def alnum(s):
        return "".join(ch for ch in str(s).lower() if ch.isalnum())
    s_al = alnum(pest_name)
    alt = df[df[pest_col].apply(lambda t: s_al in alnum(t))]
    if len(alt) == 1:
        return alt.iloc[0].to_dict()

    # ambiguous or not found
    return None