"""Held-out test for Paper 1: images never used while developing or freezing the pipeline.

Runs the FROZEN code unchanged: it only points the frozen scripts at separate folders.
  images  -> data/images_holdout/      (copied *_ERT.jpg only; .model/.xlsx never copied)
  results -> results_holdout/
  accuracy-> validation_holdout/       (.model files read in place, never copied)

Usage (Anaconda Prompt, env ertimg, from the ERT_TomogramReverse folder):
  python holdout\\run_holdout.py collect "<folder>" "<folder>" ...
  python holdout\\run_holdout.py run
  python holdout\\run_holdout.py evaluate name="<folder>" name="<folder>" ...
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import collect_images                      # noqa: E402  frozen
import run_all                             # noqa: E402  frozen
from validation import evaluate_truth      # noqa: E402  frozen

IMAGES = HERE / "data" / "images_holdout"
RESULTS = HERE / "results_holdout"
VALID = HERE / "validation_holdout"


def collect(folders):
    """Copy only images that are NOT already in the development set (data/images)."""
    dev = {p.stem for p in (HERE / "data" / "images").glob("*.jpg")}
    collect_images.DEST = IMAGES
    collect_images.main(folders)
    dup = [p for p in IMAGES.glob("*.jpg") if p.stem in dev]
    for p in dup:                          # keep the held-out set strictly disjoint
        (IMAGES / "_overlap_with_development_set").mkdir(exist_ok=True)
        p.replace(IMAGES / "_overlap_with_development_set" / p.name)
    print(f"held-out images: {len(list(IMAGES.glob('*.jpg')))}; moved aside as overlapping: {len(dup)}")


def run():
    run_all.IMAGES = IMAGES
    run_all.OUT = RESULTS
    run_all.main()


def evaluate(args):
    evaluate_truth.RESULTS = RESULTS
    evaluate_truth.OUT = VALID
    evaluate_truth.TEMPLATE_IMAGES = set()     # no template image can be in the held-out set
    evaluate_truth.main(args)


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("collect", "run", "evaluate"):
        raise SystemExit(__doc__)
    {"collect": lambda: collect(sys.argv[2:]), "run": run, "evaluate": lambda: evaluate(sys.argv[2:])}[sys.argv[1]]()
