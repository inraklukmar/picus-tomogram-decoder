"""Reverse-engineer every image in data/images (JPG/PNG). Image input only.

Usage:  python run_all.py
Outputs: results/<image>/{meta.json, electrodes.csv, outline_cm.csv, cells.csv, raster.npz, check.png}
         results/summary.csv  (one row per image; read the 'flags' column first)
Manual fixes: if a label is misread, add a row to data/manual_overrides.csv
         (columns: image, lo, hi) with the first and last scale labels, and run again.
"""
import csv
import json
from pathlib import Path

from tomoreverse.ocr import load_templates
from tomoreverse.pipeline import process

HERE = Path(__file__).resolve().parent
IMAGES = HERE / "data" / "images"
OUT = HERE / "results"


def manual_overrides():
    f = HERE / "data" / "manual_overrides.csv"
    if not f.exists():
        return {}
    out = {}
    for r in csv.DictReader(open(f)):
        out[r["image"]] = {k: float(v) for k, v in r.items() if k != "image" and v}
    return out


def main():
    tpl = load_templates()
    man = manual_overrides()
    files = sorted([p for p in IMAGES.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    keys = ["image", "status", "n_electrodes", "stem_equiv_diameter_cm", "scale_lo", "scale_hi",
            "scale_rule_ok", "rho_median", "clipped_low_frac", "clipped_high_frac", "n_cells", "flags"]
    rows = []
    for p in files:
        try:
            m = process(p, OUT / p.stem, tpl, man.get(p.name))
        except Exception as e:                       # keep going; report the failure
            m = {"image": p.name, "status": f"error: {e}", "flags": []}
        m["flags"] = "; ".join(m.get("flags", []))
        rows.append({k: m.get(k, "") for k in keys})
        print(f"{p.name}: {m['status']}" + (f"  [{m['flags']}]" if m["flags"] else ""))
    OUT.mkdir(exist_ok=True)
    with open(OUT / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    ok = sum(r["status"].startswith("ok") for r in rows)
    print(f"\n{ok}/{len(rows)} images processed; see results/summary.csv")


if __name__ == "__main__":
    main()
