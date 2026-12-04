#!/usr/bin/env python3
"""Finds vessels and glomeruli by MORPHOLOGY, with color out of the criterion.

How the candidate regions of data/anchors/regions.csv were proposed, kept here
for provenance. Color does not enter the detection. The work is done on the
tissue mask and on the geometry of the holes in it, so that the regions it
returns can serve as anchors without making the separability test circular.

  - vascular lumina and Bowman's spaces: approximately circular holes inside
    the tissue
  - glomerular tufts: round blobs of dense tissue surrounded by a clear space

The output is a contact sheet of crops. Which candidates became anchors was
decided by eye afterwards, and that decision is what regions.csv records.

Usage
-----
    python find_structures.py [slide] [--src DIR] [--out DIR]

`slide` is an ANHIR folder name, kidney_5 by default.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

# Defaults are this repository's own layout, resolved from where this file
# sits, as in the scripts under code/.
_ROOT = Path(__file__).resolve().parents[2]

ap = argparse.ArgumentParser(description=__doc__,
                             formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("slide", nargs="?", default="kidney_5",
                help="ANHIR folder name (default: kidney_5)")
ap.add_argument("--src", default=str(_ROOT / "ANHIR" / "dataset_medium"),
                help="ANHIR medium-size release")
ap.add_argument("--out", default=".", help="where to write the contact sheet")
_a = ap.parse_args()
SRC, OUT, PAT = _a.src, _a.out, _a.slide
DS = 4                      # trabajo a 1/4 para velocidad

ruta = f"{SRC}/{PAT}/scale-25pc/MAS.jpg"
print(f"reading {ruta}")
img = cv2.imread(ruta)
if img is None:
    sys.exit(f"Cannot read {ruta}\n"
             f"  download ANHIR's medium-size release from "
             f"https://anhir.grand-challenge.org/ or pass --src")
H, W = img.shape[:2]
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
g = cv2.resize(gray, (W // DS, H // DS), interpolation=cv2.INTER_AREA)
thr, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
tissue = (g < thr).astype(np.uint8)

# tejido "solido": rellena los huecos internos para poder aislarlos despues
ff = tissue.copy()
h2, w2 = ff.shape
cv2.floodFill(ff, np.zeros((h2 + 2, w2 + 2), np.uint8), (0, 0), 1)
solid = (tissue | (1 - ff)).astype(np.uint8)
solid = cv2.morphologyEx(solid, cv2.MORPH_CLOSE,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

holes = (solid & (1 - tissue)).astype(np.uint8)

def circularity(cnt, area):
    per = cv2.arcLength(cnt, True)
    if per <= 0:
        return 0.0
    return min(4 * np.pi * area / (per * per), 1.0)

# ---- A. huecos circulares = luces vasculares / espacios de Bowman ----------
cands = []
n, lab, stats, cent = cv2.connectedComponentsWithStats(holes, connectivity=8)
for i in range(1, n):
    a = stats[i, cv2.CC_STAT_AREA]
    if not (60 <= a <= 4000):            # >= ~35 px de diametro real
        continue
    m = (lab == i).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        continue
    circ = circularity(cs[0], a)
    if circ < 0.55:                      # descarta grietas y espacios irregulares
        continue
    bw, bh = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
    if max(bw, bh) / max(min(bw, bh), 1) > 2.0:    # descarta alargados
        continue
    cy, cx = cent[i][1] * DS, cent[i][0] * DS
    diam = int(np.sqrt(4 * a / np.pi) * DS)
    cands.append({"tipo": "hueco", "y": int(cy), "x": int(cx),
                  "diam": diam, "circ": float(circ), "area": int(a * DS * DS)})

# ---- B. blobs densos y redondos = ovillos glomerulares ---------------------
# "denso" = mas oscuro que la mediana del tejido, sin mirar el tono
med = float(np.median(g[tissue > 0]))
dense = ((g < med - 6) & (tissue > 0)).astype(np.uint8)
dense = cv2.morphologyEx(dense, cv2.MORPH_OPEN,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
dense = cv2.morphologyEx(dense, cv2.MORPH_CLOSE,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
n2, lab2, st2, ce2 = cv2.connectedComponentsWithStats(dense, connectivity=8)
for i in range(1, n2):
    a = st2[i, cv2.CC_STAT_AREA]
    if not (150 <= a <= 6000):
        continue
    m = (lab2 == i).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        continue
    circ = circularity(cs[0], a)
    if circ < 0.60:
        continue
    bw, bh = st2[i, cv2.CC_STAT_WIDTH], st2[i, cv2.CC_STAT_HEIGHT]
    if max(bw, bh) / max(min(bw, bh), 1) > 1.6:
        continue
    cy, cx = ce2[i][1] * DS, ce2[i][0] * DS
    diam = int(np.sqrt(4 * a / np.pi) * DS)
    cands.append({"tipo": "ovillo", "y": int(cy), "x": int(cx),
                  "diam": diam, "circ": float(circ), "area": int(a * DS * DS)})

cands.sort(key=lambda c: -(c["circ"] * c["diam"]))
# separar candidatos muy proximos para no repetir la misma estructura
keep = []
for c in cands:
    if all((c["y"] - k["y"]) ** 2 + (c["x"] - k["x"]) ** 2 > 200 ** 2 for k in keep):
        keep.append(c)
keep = keep[:24]

print(f"\n{PAT}: {len(keep)} candidates\n")
print(f"{'#':>3} {'type':>7} {'y':>6} {'x':>6} {'diam':>5} {'circ':>5}")
tiles = []
for i, c in enumerate(keep):
    print(f"{i:>3} {c['tipo']:>7} {c['y']:>6} {c['x']:>6} {c['diam']:>5} {c['circ']:>5.2f}")
    win = max(c["diam"] * 3, 96)
    y0 = max(0, min(c["y"] - win // 2, H - win))
    x0 = max(0, min(c["x"] - win // 2, W - win))
    crop = img[y0:y0 + win, x0:x0 + win]
    crop = cv2.resize(crop, (200, 200), interpolation=cv2.INTER_NEAREST)
    cv2.rectangle(crop, (0, 0), (199, 199), (0, 180, 0), 1)
    bar = np.full((30, 200, 3), 255, np.uint8)
    cv2.putText(bar, f"{i} {c['tipo'][:4]} y{c['y']} x{c['x']}", (3, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1)
    tiles.append(np.vstack([bar, crop]))

cols = 6
rows = []
for r in range(0, len(tiles), cols):
    row = tiles[r:r + cols]
    while len(row) < cols:
        row.append(np.full_like(tiles[0], 255))
    rows.append(np.hstack(row))
if rows:
    destino = f"{OUT}/contact_sheet_{PAT}.png"
    cv2.imwrite(destino, np.vstack(rows))
    print(f"\ncontact sheet -> {destino}")
