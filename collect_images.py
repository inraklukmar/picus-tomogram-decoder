"""Copy PiCUS tomogram images (and nothing else) into data/images.

Usage:  python collect_images.py "C:\\path\\to\\folder1" "C:\\path\\to\\folder2" ...
Only files ending in _ERT.jpg are copied (search includes sub-folders).
.model and .xlsx files are never copied. A list of where each image came from is kept
in data/images/sources.csv.
"""
import csv
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEST = HERE / "data" / "images"
FORBIDDEN = {".model", ".xlsx", ".xls", ".csv"}


def main(folders):
    DEST.mkdir(parents=True, exist_ok=True)
    rows, n = [], 0
    for f in folders:
        for p in sorted(Path(f).rglob("*")):
            if not p.is_file() or p.suffix.lower() in FORBIDDEN:
                continue
            if not p.name.lower().endswith("_ert.jpg"):
                continue
            name = p.name.replace("m04s0020_ERT", "")
            target = DEST / name
            if target.exists():
                target = DEST / f"{p.parent.name}_{name}"
            shutil.copy2(p, target)
            rows.append({"image": target.name, "source": str(p)})
            n += 1
    with open(DEST / "sources.csv", "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["image", "source"])
        if fh.tell() == 0:
            w.writeheader()
        w.writerows(rows)
    print(f"copied {n} images into {DEST}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1:])
