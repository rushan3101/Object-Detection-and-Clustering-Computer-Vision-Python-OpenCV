"""
Find items on a plain background and give similar ones the same name.
Classical computer vision only: no labels, reference images or pre-trained models.

Reads images from ./input and writes result_<filename> to ./output.
"""
import time
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
INPUT_DIR = ROOT / "images"
OUTPUT_DIR = ROOT / "outputs"

WORK_WIDTH = 640        # images are processed at this width
MIN_AREA_FRAC = 0.003   # blobs smaller than this are noise
SAME_OBJECT = 0.35      # maximum distance to share a name
SHARED_NAMES = False    # True keeps the same names across all images
SHOW_RESULTS = True     # False on a device without a display


def colour_difference(bgr):
    """Lab difference of every pixel from the background colour."""
    lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    b = max(4, bgr.shape[1] // 40)
    border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                             lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    return lab - np.median(border, axis=0)


def fill_small_holes(mask, coloured):
    """Fill highlights, but keep the background gaps between touching items."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(255 - mask, connectivity=4)
    filled = mask.copy()
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        inside = x > 0 and y > 0 and x + w < mask.shape[1] and y + h < mask.shape[0]
        if inside and (area < 0.002 * mask.size or np.median(coloured[labels == i])):
            filled[labels == i] = 255
    return filled


def foreground_mask(bgr):
    diff = colour_difference(bgr)
    chroma = np.clip(np.linalg.norm(diff[..., 1:], axis=2), 0, 255).astype(np.uint8)
    otsu, _ = cv2.threshold(chroma, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    coloured = chroma > max(12, otsu)

    mask = (coloured | (diff[..., 0] < -150)).astype(np.uint8) * 255
    small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, small)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, small)
    mask = fill_small_holes(mask, coloured)

    trim = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))   # removes shadow tails
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, trim)


def find_centres(dist, depth):
    """Peaks that rise at least `depth` above the neck joining them."""
    base = np.maximum(dist - depth, 0)
    rec = base.copy()
    kernel = np.ones((3, 3), np.uint8)
    while True:                                   # morphological reconstruction
        nxt = np.minimum(cv2.dilate(rec, kernel), dist)
        if np.array_equal(nxt, rec):
            break
        rec = nxt
    peaks = ((dist - rec) >= 0.99 * depth).astype(np.uint8)
    return cv2.connectedComponents(peaks)


def split_blob(image, blob):
    dist = cv2.distanceTransform(blob, cv2.DIST_L2, 5)
    half = cv2.resize(dist, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_NEAREST) / 2
    n, centres = find_centres(half, max(1.5, 0.12 * float(half.max())))
    if n <= 2:                                    # a single item
        return [blob]
    centres = cv2.resize(centres, dist.shape[::-1], interpolation=cv2.INTER_NEAREST)

    # grow each centre into a disc to seed the watershed
    seeds = np.zeros_like(centres)
    for i in range(1, n):
        ys, xs = np.nonzero(centres == i)
        best = np.argmax(dist[ys, xs])
        y, x = ys[best], xs[best]
        cv2.circle(seeds, (int(x), int(y)), int(0.6 * dist[y, x]), i + 1, -1)
    labels = cv2.watershed(image, seeds.astype(np.int32))

    trim = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    parts = []
    for i in range(2, n + 1):
        part = ((labels == i) & (blob > 0)).astype(np.uint8)
        parts.append(cv2.morphologyEx(part, cv2.MORPH_OPEN, trim))
    return parts


def find_regions(bgr, mask):
    smooth = cv2.bilateralFilter(bgr, 7, 40, 7)   # smooths texture, keeps edges
    min_area = MIN_AREA_FRAC * mask.size
    n, labels = cv2.connectedComponents(mask)

    regions = []
    for i in range(1, n):
        blob = (labels == i).astype(np.uint8)
        if blob.sum() >= min_area:
            regions += [p for p in split_blob(smooth, blob) if p.sum() >= min_area]
    return regions


def colour_histogram(bgr, region):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], region, [36, 8], [0, 180, 0, 256])
    hist = np.vstack([hist[-2:], hist, hist[:2]])     # hue wraps around
    hist = cv2.GaussianBlur(hist, (3, 5), 1.0)[2:-2]
    return (hist / (hist.sum() + 1e-9)).astype(np.float32)


def describe(bgr, region):
    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    area = max(cv2.contourArea(contour), 1.0)
    _, (w, h), _ = cv2.minAreaRect(contour)

    shape = np.array([
        4 * np.pi * area / cv2.arcLength(contour, True) ** 2,        # circularity
        min(w, h) / max(w, h, 1),                                    # aspect ratio
        area / max(cv2.contourArea(cv2.convexHull(contour)), 1),     # solidity
        area / max(w * h, 1),                                        # box fill
    ])

    inner = cv2.erode(region, np.ones((5, 5), np.uint8))             # skip edge pixels
    if inner.sum() == 0:
        inner = region
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gradient = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))

    return {"hist": colour_histogram(bgr, inner), "shape": shape, "area": area,
            "texture": float(np.median(gradient[inner > 0])),
            "contour": contour, "box": cv2.boundingRect(contour)}


def distance(a, b):
    colour = 1 - cv2.compareHist(a["hist"], b["hist"], cv2.HISTCMP_BHATTACHARYYA)
    size_ratio = a["area"] / b["area"]
    shape_diff = np.abs(a["shape"] - b["shape"])

    # clearly different colour, size or outline
    if colour < 0.45 or not 0.55 < size_ratio < 1.8 or shape_diff[3] > 0.15:
        return 1.0

    shape = np.exp(-3 * shape_diff.mean())
    size = np.exp(-abs(np.log(size_ratio)))
    texture = np.exp(-abs(np.log((a["texture"] + 1) / (b["texture"] + 1))))
    return float(1 - (0.6 * colour + 0.2 * shape + 0.1 * size + 0.1 * texture))


def group_distance(g1, g2):
    return np.mean([distance(a, b) for a in g1 for b in g2])


def cluster(items):
    groups = [[item] for item in items]
    while len(groups) > 1:
        d, i, j = min((group_distance(groups[i], groups[j]), i, j)
                      for i in range(len(groups)) for j in range(i + 1, len(groups)))
        if d > SAME_OBJECT:
            break
        groups[i] += groups.pop(j)
    return groups


def assign_names(groups, gallery):
    """Reuse the name of a known object, otherwise create a new one."""
    used = set()
    for group in groups:
        matches = sorted((group_distance(group, ref), name)
                         for name, ref in gallery.items() if name not in used)
        if matches and matches[0][0] <= SAME_OBJECT:
            name = matches[0][1]
        else:
            name = f"object{len(gallery) + 1}"
            gallery[name] = group[:5]
        used.add(name)
        for item in group:
            item["name"] = name


def analyse(bgr, gallery):
    scale = WORK_WIDTH / bgr.shape[1]
    small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    regions = find_regions(small, foreground_mask(small))
    items = [describe(small, region) for region in regions]
    items.sort(key=lambda d: (d["box"][1] // 60, d["box"][0]))       # reading order

    # number the groups in reading order too
    order = {id(item): i for i, item in enumerate(items)}
    groups = sorted(cluster(items), key=lambda g: min(order[id(d)] for d in g))
    assign_names(groups, gallery)

    for item in items:                                               # back to full size
        item["contour"] = (item["contour"] / scale).astype(np.int32)
        item["box"] = cv2.boundingRect(item["contour"])
    return items


COLOURS = [(60, 180, 0), (220, 90, 0), (180, 0, 180), (0, 140, 220), (180, 140, 0), (40, 40, 220)]

def draw(bgr, items):
    out = bgr.copy()
    k = max(1.0, bgr.shape[1] / 1000)             # thicker lines on large photos
    for item in items:
        colour = COLOURS[(int(item["name"][6:]) - 1) % len(COLOURS)]
        x, y, w, h = item["box"]
        cv2.drawContours(out, [item["contour"]], -1, colour, round(2 * k))
        cv2.rectangle(out, (x, y), (x + w, y + h), colour, round(2 * k))
        cv2.putText(out, item["name"], (x, max(int(20 * k), y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6 * k, colour, round(2 * k), cv2.LINE_AA)
    return out


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    paths = sorted(p for p in INPUT_DIR.glob("*") if p.suffix.lower() in EXTENSIONS)
    if not paths:
        print(f"No images found in {INPUT_DIR.resolve()}")

    gallery = {}
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            print(f"Skipped {path.name}: could not read it")
            continue
        if not SHARED_NAMES:
            gallery = {}

        start = time.perf_counter()
        items = analyse(image, gallery)
        ms = 1000 * (time.perf_counter() - start)

        result = draw(image, items)
        cv2.imwrite(str(OUTPUT_DIR / f"result_{path.name}"), result)

        names = [item["name"] for item in items]
        counts = {name: names.count(name) for name in sorted(set(names))}

        print(f"{path.name}: {counts} ({ms:.0f} ms)")

        if SHOW_RESULTS:
            plt.figure(figsize=(10, 7))
            plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
            plt.title(f"{path.name}  |  {counts}  |  {ms:.0f} ms")
            plt.axis("off")
            plt.show()                  # close the window to continue


if __name__ == "__main__":
    main()