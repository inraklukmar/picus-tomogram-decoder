"""Electrodes, stem outline and constant-colour cells, in cm."""
import numpy as np
from scipy import ndimage

from .decode import overlay_masks
from .scales import pixel_to_cm


def electrodes(im, stem, axes, min_px=3, max_rim_px=8, merge_px=8):
    """Electrode dots: centroids in px and cm, numbered counter-clockwise from the top one.

    PiCUS draws electrode 1 at the top and numbers counter-clockwise (as seen in the image).
    The numbering is therefore inferred from position; it is flagged when the top dot is ambiguous.
    """
    green, _ = overlay_masks(im)
    lab, n = ndimage.label(green, structure=np.ones((3, 3)))
    # distance of every pixel to the stem boundary (electrodes sit on the rim)
    d_in = ndimage.distance_transform_edt(stem)
    d_out = ndimage.distance_transform_edt(~stem)
    d_rim = np.where(stem, d_in, d_out)
    pts = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        size = (lab[sl] == i).sum()
        if size < min_px:
            continue
        cy, cx = ndimage.center_of_mass(lab == i)
        if d_rim[int(round(cy)), int(round(cx))] > max_rim_px:
            continue
        pts.append((cx, cy, size))
    # a dot cut by the rim line falls into two blobs: merge blobs closer than merge_px
    merged = []
    for p in sorted(pts, key=lambda q: -q[2]):
        for m in merged:
            if np.hypot(p[0] - m[0], p[1] - m[1]) < merge_px:
                w = m[2] + p[2]
                m[0], m[1], m[2] = (m[0] * m[2] + p[0] * p[2]) / w, (m[1] * m[2] + p[1] * p[2]) / w, w
                break
        else:
            merged.append([p[0], p[1], p[2]])
    pts = [tuple(m) for m in merged]
    flags = []
    if not pts:
        return [], ["electrodes: none found"]
    ys, xs = np.nonzero(stem)
    cx0, cy0 = xs.mean(), ys.mean()
    ang = np.degrees(np.arctan2(-(np.array([p[1] for p in pts]) - cy0), np.array([p[0] for p in pts]) - cx0))
    dtop = np.abs(((ang - 90) + 180) % 360 - 180)
    top = int(np.argmin(dtop))                                  # closest to 90 deg (top)
    order_key = (ang - ang[top]) % 360
    order = np.argsort(order_key)
    gaps = np.diff(np.sort(dtop))
    if len(pts) > 1 and gaps[0] < 8:
        flags.append("electrodes: two dots almost equally close to the top; check electrode 1")
    out = []
    for k, j in enumerate(order, start=1):
        x_cm, y_cm = pixel_to_cm(axes, pts[j][0], pts[j][1])
        out.append({"electrode": k, "x_px": round(pts[j][0], 2), "y_px": round(pts[j][1], 2),
                    "x_cm": round(float(x_cm), 3), "y_cm": round(float(y_cm), 3)})
    if len(out) not in (8, 12, 16, 24):
        flags.append(f"electrodes: found {len(out)}, an unusual count")
    return out, flags


def outline(stem, axes, step=2):
    """Outer boundary of the stem as a closed polygon in cm (every `step`-th boundary pixel)."""
    from skimage import measure
    cs = measure.find_contours(stem.astype(float), 0.5)
    c = max(cs, key=len)[::step]
    x, y = pixel_to_cm(axes, c[:, 1], c[:, 0])
    return np.stack([x, y], 1)


def polygon_area(poly):
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def cells(dec, axes, edge_levels=3, min_px=12):
    """Regions of constant colour (PiCUS mesh triangles; neighbours of equal colour merge)."""
    from skimage.measure import regionprops
    idx = np.round(dec["c"] * 255)
    interior = dec["interior"]
    filled = np.where(interior, idx, -100)
    gy = np.abs(np.diff(filled, axis=0, prepend=filled[:1]))
    gx = np.abs(np.diff(filled, axis=1, prepend=filled[:, :1]))
    edge = (np.maximum(gx, gy) > edge_levels) | ~interior
    lab, n = ndimage.label(~edge)
    rows = []
    px_area = abs(axes["x_fit"][1] * axes["y_fit"][1])
    for rp in regionprops(lab):
        if rp.area < min_px:
            continue
        vals = dec["rho"][rp.coords[:, 0], rp.coords[:, 1]]
        cc = dec["c"][rp.coords[:, 0], rp.coords[:, 1]]
        cy, cx = rp.centroid
        x_cm, y_cm = pixel_to_cm(axes, cx, cy)
        rows.append({"cell": len(rows) + 1, "x_cm": round(float(x_cm), 3), "y_cm": round(float(y_cm), 3),
                     "area_cm2": round(rp.area * px_area, 4), "n_px": int(rp.area),
                     "rho_ohm_m": round(float(np.median(vals)), 2), "colour_pos": round(float(np.median(cc)), 4),
                     "clipped": "low" if np.median(cc) <= 1.5 / 255 else ("high" if np.median(cc) >= 1 - 1.5 / 255 else "")})
    return rows, lab
