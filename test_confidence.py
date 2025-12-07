# test_confidence.py  (place in project root!)
from pathlib import Path
from PIL import Image
from src.utils import predict_topk

# auto-find one sample from processed_data/val
val_root = Path("processed_data/val")
sample = None
for cls in val_root.iterdir():
    if cls.is_dir():
        files = list(cls.glob("*"))
        if files:
            sample = files[0]
            break

if sample is None:
    print("No sample found in processed_data/val.")
else:
    print("Testing with:", sample)
    img = Image.open(sample)
    topk = predict_topk(img, k=5)
    for idx, prob, name in topk:
        print(f"{name} — {prob:.4f}")
