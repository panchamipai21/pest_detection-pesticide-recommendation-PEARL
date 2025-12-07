# scripts/check_csv.py
import csv
from pathlib import Path
import pandas as pd

P = Path("pesticide_mapping.csv")

if not P.exists():
    print("CSV not found at:", P.resolve())
    raise SystemExit(1)

encodings_to_try = ["utf-8", "cp1252", "latin-1", "iso-8859-1"]
sample = P.read_bytes()[:8192]

# Try to detect delimiter using csv.Sniffer on a decoded sample
delimiter = ","
for enc in encodings_to_try:
    try:
        s = sample.decode(enc, errors="replace")
        sniffer = csv.Sniffer()
        dialect = sniffer.sniff(s)
        delimiter = dialect.delimiter
        break
    except Exception:
        continue

print("Using delimiter guess:", repr(delimiter))

df = None
used_enc = None
for enc in encodings_to_try:
    try:
        print(f"Trying encoding: {enc} ...", end=" ")
        df = pd.read_csv(P, dtype=str, encoding=enc, sep=delimiter).fillna("")
        used_enc = enc
        print("OK")
        break
    except Exception as e:
        print("Failed ->", type(e).__name__, e)

if df is None:
    # fallback: try python engine and no sep strictness
    try:
        df = pd.read_csv(P, dtype=str, encoding="latin-1", engine="python").fillna("")
        used_enc = "latin-1 (python engine)"
        print("Fallback read with latin-1 + python engine OK")
    except Exception as e:
        print("All attempts failed. Please open the CSV in a text editor and re-save as UTF-8.")
        raise SystemExit(1)

print("\nLoaded CSV with encoding:", used_enc)
print("Columns:", list(df.columns[:10]))
print("Rows:", len(df))

# detect likely pest-name column
candidates = [c for c in df.columns if c.strip().lower() in ("pest","pest_name","name","pest name","pesticide")]
if candidates:
    pest_col = candidates[0]
else:
    pest_col = df.columns[0]
print("Using pest column:", pest_col)

# show first 8 rows
print("\nSample rows (first 8):")
print(df.head(8).to_string(index=False))

# search for 'cashew anthracnose'
search = "cashew anthracnose"
exact = df[df[pest_col].str.strip().str.lower() == search]
print(f"\nExact matches for '{search}':", len(exact))
if len(exact):
    print(exact.iloc[0].to_dict())
else:
    partial = df[df[pest_col].str.strip().str.lower().str.contains("cashew", na=False)]
    print("Rows containing 'cashew':", len(partial))
    if len(partial):
        print(partial.head().to_string(index=False))

# offer to write a UTF-8 normalized copy
out = Path("pesticide_mapping.utf8.csv")
try:
    df.to_csv(out, index=False, encoding="utf-8")
    print(f"\nWrote UTF-8 normalized copy to: {out}")
except Exception as e:
    print("Failed to write UTF-8 copy:", e)
