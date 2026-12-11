"""A small digit reader for the fixed grey font PiCUS uses for scale and axis labels.

No external OCR engine is needed. Glyphs are cut out by connected components and
matched against templates (templates/digits.npz) made from labelled example images
with make_templates.py. Each reading carries a confidence (template correlation).
"""
from pathlib import Path

import numpy as np
from scipy import ndimage

GLYPH_SHAPE = (14, 10)
TEMPLATE_FILE = Path(__file__).resolve().parent.parent / "templates" / "digits.npz"


def ink_mask(im_region):
    """Dark, unsaturated pixels = grey text."""
    g = im_region.astype(float).mean(2)
    sat = im_region.max(2).astype(int) - im_region.min(2).astype(int)
    return (g < 205) & (sat < 60), (255.0 - g)


def glyphs(im_region, min_height=4):
    """Return glyph boxes (x0, x1, y0, y1) sorted left to right."""
    mask, _ = ink_mask(im_region)
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    boxes = []
    for sl in ndimage.find_objects(lab):
        if sl is None:
            continue
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        h, w = y1 - y0, x1 - x0
        if h > 20 or w > 20 or (h * w) < 3 or (w <= 2 and h >= 10):   # lines, borders, specks
            continue
        boxes.append([x0, x1, y0, y1])
    if not boxes:
        return []
    H = max(b[3] - b[2] for b in boxes)
    # merge pieces that overlap in x (broken glyphs)
    boxes.sort()
    merged = [boxes[0]]
    for b in boxes[1:]:
        m = merged[-1]
        if b[0] < m[1] - 1:
            merged[-1] = [min(m[0], b[0]), max(m[1], b[1]), min(m[2], b[2]), max(m[3], b[3])]
        else:
            merged.append(b)
    merged = [b for b in merged if (b[3] - b[2]) <= 20 and (b[1] - b[0]) <= 30]
    if not merged:
        return []
    hs = [b[3] - b[2] for b in merged if b[3] - b[2] >= min_height]
    H = float(np.median(hs)) if hs else max(b[3] - b[2] for b in merged)   # typical digit height, robust to markers
    # split touching glyphs (e.g. "78") at the weakest ink column
    _, inten = ink_mask(im_region)
    maxw = max(6, int(round(0.75 * H)))

    def split(b):
        x0, x1, y0, y1 = b
        if x1 - x0 <= maxw:
            return [b]
        col = inten[y0:y1, x0:x1].sum(0)
        lo, hi = 3, (x1 - x0) - 3
        if hi <= lo:
            return [b]
        k = lo + int(np.argmin(col[lo:hi]))
        return split([x0, x0 + k, y0, y1]) + split([x0 + k, x1, y0, y1])

    merged = [p for b in merged for p in split(b)]
    out = []
    for b in merged:
        h = b[3] - b[2]
        w = b[1] - b[0]
        if w < 2:
            continue
        if max(min_height, 0.6 * H) <= h <= 1.4 * H and w <= 1.2 * H:
            out.append(tuple(b) + ("d",))
        elif h <= 0.35 * H and w <= 0.35 * H and b[3] >= 0.8 * max(bb[3] for bb in merged):
            out.append(tuple(b) + (".",))        # decimal point sits on the baseline
    return out


def glyph_vector(im_region, box):
    from PIL import Image
    x0, x1, y0, y1 = box[:4]
    _, inten = ink_mask(im_region)
    crop = inten[y0:y1, x0:x1]
    img = Image.fromarray(np.clip(crop, 0, 255).astype(np.uint8))
    v = np.asarray(img.resize(GLYPH_SHAPE[::-1], Image.BILINEAR), float).ravel()
    v = v - v.mean()
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def load_templates(path=TEMPLATE_FILE):
    d = np.load(path)
    return d["vectors"], d["labels"]


def text_lines(im_region, min_gap=2):
    """Row bands that contain ink (one band per text line)."""
    mask, _ = ink_mask(im_region)
    mask = mask.copy()
    mask[:, mask.mean(0) > 0.5] = False          # image border / axis lines
    mask[mask.mean(1) > 0.5, :] = False
    rows = np.where(mask.sum(1) > 0)[0]
    if rows.size == 0:
        return []
    bands, start, prev = [], rows[0], rows[0]
    for r in rows[1:]:
        if r - prev > min_gap:
            bands.append((start, prev + 1))
            start = r
        prev = r
    bands.append((start, prev + 1))
    return bands


def group_glyphs(im_region, gap_factor=0.45):
    """Glyph groups (numbers), line by line; boxes are in region coordinates."""
    groups = []
    for y0, y1 in text_lines(im_region):
        band = im_region[max(y0 - 1, 0): y1 + 1]
        off = max(y0 - 1, 0)
        gl = [(g[0], g[1], g[2] + off, g[3] + off, g[4]) for g in glyphs(band)]
        if not gl:
            continue
        digits = [g for g in gl if g[4] == "d"]
        H = max(g[3] - g[2] for g in digits) if digits else 8
        cur = [gl[0]]
        for g in gl[1:]:
            if g[0] - cur[-1][1] > gap_factor * H:
                groups.append(cur)
                cur = [g]
            else:
                cur.append(g)
        groups.append(cur)
    return groups


def _tight_vector(inten, mask, x0, x1, y0, y1):
    sub = mask[y0:y1, x0:x1]
    rows, cols = np.where(sub.any(1))[0], np.where(sub.any(0))[0]
    if rows.size == 0 or cols.size == 0:
        return None
    from PIL import Image
    crop = inten[y0 + rows[0]: y0 + rows[-1] + 1, x0 + cols[0]: x0 + cols[-1] + 1]
    img = Image.fromarray(np.clip(crop, 0, 255).astype(np.uint8))
    v = np.asarray(img.resize(GLYPH_SHAPE[::-1], Image.BILINEAR), float).ravel()
    v = v - v.mean()
    n = np.linalg.norm(v)
    return v / n if n > 0 else None


def _dp_segment(inten, mask, x0, x1, y0, y1, V, L, max_w=9, penalty=0.85):
    """Best split of one number into digits: every cut is tried, each piece is matched
    against the templates, and the sequence with the highest total (score - penalty) wins.
    PiCUS draws digits pixel-identically, so correct pieces score close to 1."""
    W = x1 - x0
    colink = mask[y0:y1, x0:x1].any(0)
    best = [-np.inf] * (W + 1)
    back = [None] * (W + 1)
    best[0] = 0.0
    cache = {}
    for a in range(W):
        if best[a] == -np.inf:
            continue
        if not colink[a] and best[a] > best[a + 1]:              # blank column: free
            best[a + 1], back[a + 1] = best[a], (a, None)
        if not colink[a]:
            continue
        for b in range(a + 2, min(W, a + max_w) + 1):
            key = (a, b)
            if key not in cache:
                v = _tight_vector(inten, mask, x0 + a, x0 + b, y0, y1)
                cache[key] = None if v is None else V @ v
            c = cache[key]
            if c is None:
                continue
            k = int(np.argmax(c))
            sc = best[a] + c[k] - penalty
            if sc > best[b]:
                best[b], back[b] = sc, (a, (k, c))
    if best[W] == -np.inf:
        return None
    pieces, b = [], W
    while b > 0:
        a, g = back[b]
        if g is not None:
            pieces.append(g)
        b = a
    pieces.reverse()
    text, conf, alts = "", 1.0, []
    for k, c in pieces:
        text += str(L[k])
        conf = min(conf, float(c[k]))
        bestd = {}
        for lab, sc in zip(L, c):
            bestd[int(lab)] = max(bestd.get(int(lab), -1.0), float(sc))
        alts.append(sorted(bestd.items(), key=lambda t: -t[1])[:3])
    return text, conf, alts


def read_numbers(im_region, templates=None, gap_factor=0.45):
    """Read the numbers in a region left to right.

    Returns a list of dicts: value (float or None), text, x, y (centre), confidence (min glyph corr),
    alternatives (top-3 digit classes per glyph, for joint decoding with the label rule).
    """
    if templates is None:
        templates = load_templates()
    V, L = templates
    mask, inten = ink_mask(im_region)
    out = []
    for grp in group_glyphs(im_region, gap_factor):
        x0, x1 = grp[0][0], grp[-1][1]
        y0 = min(g[2] for g in grp)
        y1 = max(g[3] for g in grp)
        res = None
        if all(g[4] == "d" for g in grp):
            res = _dp_segment(inten, mask, x0, x1, y0, y1, V, L)
        if res is None:                                   # fall back: glyph by glyph
            text, conf, alts = "", 1.0, []
            for g in grp:
                if g[4] == ".":
                    text += "."
                    alts.append([(".", 1.0)])
                    continue
                v = glyph_vector(im_region, g)
                c = V @ v
                k = int(np.argmax(c))
                text += str(L[k])
                conf = min(conf, float(c[k]))
                bestd = {}
                for lab, sc in zip(L, c):
                    bestd[int(lab)] = max(bestd.get(int(lab), -1.0), float(sc))
                alts.append(sorted(bestd.items(), key=lambda t: -t[1])[:3])
        else:
            text, conf, alts = res
        try:
            val = float(text) if text.strip(".") else None
        except ValueError:
            val = None
        out.append({"value": val, "text": text, "x": (x0 + x1) / 2, "y": (y0 + y1) / 2,
                    "confidence": conf, "alternatives": alts})
    return out
