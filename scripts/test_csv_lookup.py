import sys
import os

# FORCE Python to see the project root (c:\pest-detection-recom)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

print("Project root added to path:", PROJECT_ROOT)

from src.utils import robust_read_csv, find_pesticide_safe
from pathlib import Path

csv_path = Path(PROJECT_ROOT) / "pesticide_mapping.csv"
print("CSV exists:", csv_path.exists(), "| Path:", csv_path)

# Try reading CSV
try:
    df = robust_read_csv(csv_path)
    print("\n--- CSV Loaded Successfully ---")
    print("Columns:", df.columns.tolist())
    print(df.head().to_string(index=False))
except Exception as e:
    print("\n!!! CSV FAILED TO LOAD !!!")
    print("Error:", e)
    sys.exit()

# Test lookup
tests = [
    "weevil",
    "earwig",
    "cashew anthracnose",
    "tomato leaf blight"
]

print("\n--- Lookup Tests ---")
for pest in tests:
    rec = find_pesticide_safe(pest, csv_path)
    print(f"{pest:25} -> {rec}")
