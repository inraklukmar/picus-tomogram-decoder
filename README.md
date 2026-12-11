# picus-tomogram-decoder

Decodes PiCUS TreeTronic electrical resistance tomogram **images** back into resistivity models.
The input is the picture only (JPG or PNG). From it the pipeline recovers:

- the resistivity scale (the six printed labels, read by a fixed-font digit reader and checked against the PiCUS label rule),
- the cm axes (pixel to cm, with a robust fit that drops a misread label),
- the electrode positions, numbered counter-clockwise from the top,
- the stem outline and equivalent diameter,
- resistivity (ohm m) for every pixel inside the stem.

Doubtful readings are reported as warnings (`flags`), never silently.

This repository contains **code only**. No tomogram images, model files or field data are included:
the scans come from protected trees and cannot be shared.

## Install

```
pip install -r requirements.txt
```

Python 3.9 or later; numpy, scipy, pillow, scikit-image, matplotlib.

## Use

1. Put PiCUS exports (`*_ERT.jpg`, 539 x 539 px) in `data/images/`, or copy them from your folders:
   `python collect_images.py "<folder>" "<folder>"`
2. Decode all images: `python run_all.py` -> `results/<image>/` and `results/summary.csv`
3. Check `results/<image>/check.png` and the `flags` column of `summary.csv`.

Per image: `meta.json` (readings, checks, flags), `electrodes.csv`, `outline_cm.csv`, `cells.csv`,
`raster.npz` (resistivity grid in cm), `check.png`.

## Validation against instrument model files (optional)

If you have the PiCUS `.model` files for your scans, they are read in place (never copied):

```
python validation/evaluate_truth.py setA="<folder>" setB="<folder>"
```

-> `validation/accuracy_per_scan.csv`, `accuracy_summary.csv`, `bland_altman.png`.
A held-out set can be run into separate folders with `holdout/run_holdout.py` (`collect`, `run`, `evaluate`),
and the paper's figures redrawn with `figures/make_figures.py dev="<folder>" holdout="<folder>"`.

## Published figures

`published/` holds semi-automatic tools for tomograms printed in papers: `crop_panels.py` cuts panels
from a figure, and `run_published.py` decodes them with the scale ends and axis ticks typed in
(`data/published_manual.csv`). Check the licence of any published figure before reusing it.

## Digit templates

`templates/digits.npz` holds the PiCUS digit glyphs used by the reader (132 small glyph vectors).
They were cut from four scans that are not distributed; `templates/examples.json` records the labels
typed for them. `make_templates.py` rebuilds templates from your own example images.

## What cannot be recovered

- Cells beyond the scale ends: PiCUS draws round(0.0523 n) cells at each end of an n-cell mesh in the end colours.
- Differences finer than one of the 256 colour steps; the typical error per scan is a few colour steps.

## Version

v1.3 (11 Dec 2026): the frozen pipeline used for the Paper 1 results. Changes after the held-out test:
robust axis fit (v1.1), warning when an axis label is dropped (v1.2), warning for colour scales wider
than 50x (v1.3). The decoding code in `tomoreverse/` is byte-identical to the frozen version;
only comments and default folder names in the validation and figure scripts were changed for release.

## Citation

See `CITATION.cff`. Please also cite the paper once published.
