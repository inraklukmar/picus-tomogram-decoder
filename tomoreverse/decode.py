"""Turn the coloured stem section back into resistivity, pixel by pixel."""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .layout import saturation


def _small_components(mask, max_px):
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return mask
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    keep = np.zeros(n + 1, bool)
    keep[1:] = sizes <= max_px
    return keep[lab]


def overlay_masks(im):
    """Electrode dots (olive green) and electrode numbers (red), as small blobs only.

    Large red or dark-green areas belong to the tomogram itself (jet colours), not to overlays.
    """
    r, g, b = [im[..., k].astype(int) for k in range(3)]
    green = (g > r + 15) & (g > b + 35) & (g < 140) & (r < 110)
    red = (r > 150) & (r > g + 80) & (r > b + 60) & (g < 120)
    return _small_components(green, 120), _small_components(red, 80)


def stem_mask(im, lut, top_row, max_dist=30.0):
    """Pixels that carry a colour from the scale, inside the stem outline."""
    H, W = im.shape[:2]
    sat = saturation(im)
    tree = cKDTree(lut)
    dist, idx = tree.query(im.reshape(-1, 3).astype(float))
    dist, idx = dist.reshape(H, W), idx.reshape(H, W)
    green, red = overlay_masks(im)
    coloured = ((dist < max_dist) & (sat > 60)) | green
    coloured[: top_row + 1] = False
    # largest connected coloured blob = the stem
    lab, n = ndimage.label(coloured)
    if n == 0:
        raise ValueError("no coloured stem found")
    sizes = ndimage.sum(coloured, lab, range(1, n + 1))
    stem = lab == (1 + int(np.argmax(sizes)))
    stem = ndimage.binary_closing(stem, structure=np.ones((3, 3)), iterations=2)
    stem = ndimage.binary_fill_holes(stem)
    return stem, idx, dist


def decode(im, lut, lo, hi, top_row, rim_px=2):
    """Resistivity per pixel inside the stem (NaN outside).

    Returns dict with rho (ohm m), c (colour position 0-1), stem mask, interior mask
    (stem minus a rim band where the blue outline and anti-aliasing sit), and clipped masks.
    """
    stem, idx, dist = stem_mask(im, lut, top_row)
    interior = ndimage.binary_erosion(stem, iterations=rim_px)
    green, red = overlay_masks(im)
    bad = (green | red | (dist > 30)) & interior
    c = idx / (len(lut) - 1.0)
    # fill overlay pixels from the nearest good pixel
    good = interior & ~bad
    if bad.any():
        _, (iy, ix) = ndimage.distance_transform_edt(~good, return_indices=True)
        c = c[iy, ix]
    c = np.where(interior, c, np.nan)
    rho = lo * (hi / lo) ** c
    eps = 1.5 / (len(lut) - 1)
    return {"rho": rho, "c": c, "stem": stem, "interior": interior,
            "clipped_low": interior & (c <= eps), "clipped_high": interior & (c >= 1 - eps),
            "filled_px": int(bad.sum())}
