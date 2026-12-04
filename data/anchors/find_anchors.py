#!/usr/bin/env python3
"""Anchor candidates by MORPHOLOGY, with hue out of the criterion.

How the candidate regions of data/anchors/regions.csv were proposed, kept here
for provenance.

Collagen  -> WIDE interstitial septa. The dense structures (tubular epithelium
             and nuclei, by luminance) are segmented and a distance transform
             measures how much room is left between them. Where the distance to
             the nearest tubule exceeds the radius of the window, a clean anchor
             fits.
Cytoplasm -> the interior of dense bodies, away from the edge and the nucleus.

Luminance and geometry are what decide, never hue. Were the regions chosen for
being brown, the separability test would be circular. Hue is only REPORTED at
the end, so that the human review is quick, and that review is what regions.csv
records.

Usage
-----
    python find_anchors.py [slide ...] [--src DIR] [--out DIR]

Each `slide` is an ANHIR folder name, kidney_5 by default.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

# Defaults are this repository's own layout, resolved from where this file
# sits, as in the scripts under code/.
_ROOT = Path(__file__).resolve().parents[2]
SRC = str(_ROOT / "ANHIR" / "dataset_medium")
OUT = "."
WIN = 9                    # lado de la ventana de ancla
NEED = WIN // 2 + 1        # radio libre necesario
N_PER_CLASS = 8            # candidatos por clase y lamina
MIN_SEP = 400              # separacion minima entre candidatos, en px


def analiza(pat, stain="MAS"):
    img = cv2.imread(f"{SRC}/{pat}/scale-25pc/{stain}.jpg")
    if img is None:
        return None, None, None
    H, W = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    s = cv2.resize(gray, (W // 8, H // 8), interpolation=cv2.INTER_AREA)
    thr, _ = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    tissue = cv2.resize((s < thr).astype(np.uint8), (W, H),
                        interpolation=cv2.INTER_NEAREST)

    # "denso" = mas oscuro que la mediana del tejido. Es luminancia, no matiz:
    # el epitelio tubular y los nucleos absorben mas que el intersticio laxo.
    med = float(np.median(gray[tissue > 0]))
    dense = ((gray < med) & (tissue > 0)).astype(np.uint8)
    dense = cv2.morphologyEx(dense, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    # espacio entre estructuras densas, dentro del tejido
    entre = ((tissue > 0) & (dense == 0)).astype(np.uint8)
    dist_int = cv2.distanceTransform(entre, cv2.DIST_L2, 5)
    # interior de los cuerpos densos, lejos del borde
    dist_den = cv2.distanceTransform(dense, cv2.DIST_L2, 5)

    return img, dist_int, dist_den


def picos(dist, need, n, min_sep, H, W):
    """Maximos locales de la transformada de distancia, bien separados."""
    ys, xs = np.where(dist >= need)
    if ys.size == 0:
        return []
    vals = dist[ys, xs]
    orden = np.argsort(-vals)
    out = []
    for i in orden:
        y, x = int(ys[i]), int(xs[i])
        if y - WIN // 2 < 0 or x - WIN // 2 < 0 or y + WIN > H or x + WIN > W:
            continue
        if all((y - oy) ** 2 + (x - ox) ** 2 > min_sep ** 2 for oy, ox, _ in out):
            out.append((y - WIN // 2, x - WIN // 2, float(vals[i])))
        if len(out) >= n:
            break
    return out


def medir(img, y, x):
    c = img[y:y + WIN, x:x + WIN]
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    return (float(np.median(hsv[:, :, 0])), float(np.median(hsv[:, :, 1])),
            float(np.median(hsv[:, :, 2])), float(hsv[:, :, 2].std()))


def main():
    global SRC, OUT
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("slides", nargs="*", default=["kidney_5"],
                    help="ANHIR folder names (default: kidney_5)")
    ap.add_argument("--src", default=SRC, help="ANHIR medium-size release")
    ap.add_argument("--out", default=OUT,
                    help="where to write the contact sheet")
    a = ap.parse_args()
    SRC, OUT = a.src, a.out
    pats = a.slides or ["kidney_5"]
    print(f"ANHIR: {SRC}")
    filas = []
    tiles = []
    for pat in pats:
        img, di, dd = analiza(pat)
        if img is None:
            print(f"  [missing] {pat}/scale-25pc/MAS.jpg", file=sys.stderr)
            continue
        H, W = img.shape[:2]
        print(f"\n=== {pat} ({W}x{H}) ===")
        print(f"{'class':11} {'y':>6} {'x':>6} {'room':>7}   H   S   V  V_std")
        for clase, dist in (("colageno", di), ("citoplasma", dd)):
            for y, x, d in picos(dist, NEED, N_PER_CLASS, MIN_SEP, H, W):
                h, s, v, vs = medir(img, y, x)
                print(f"{clase:11} {y:6} {x:6} {d:7.1f} {h:3.0f} {s:3.0f} {v:3.0f} {vs:6.1f}")
                filas.append((pat, clase, y, x, h, vs))
                crop = cv2.resize(img[max(y - 20, 0):y + 29, max(x - 20, 0):x + 29],
                                  (140, 140), interpolation=cv2.INTER_NEAREST)
                cv2.rectangle(crop, (int(20 * 140 / 49), int(20 * 140 / 49)),
                              (int(29 * 140 / 49), int(29 * 140 / 49)), (0, 255, 0), 2)
                bar = np.full((30, 140, 3), 255, np.uint8)
                cv2.putText(bar, f"{pat[-1]} {clase[:4]} H{h:.0f}", (3, 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 0, 0), 1)
                cv2.putText(bar, f"y{y} x{x}", (3, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 0, 0), 1)
                tiles.append(np.vstack([bar, crop]))
        del img

    cols = 8
    rows = []
    for i in range(0, len(tiles), cols):
        r = tiles[i:i + cols]
        while len(r) < cols:
            r.append(np.full_like(tiles[0], 255))
        rows.append(np.hstack(r))
    if rows:
        destino = f"{OUT}/anchor_candidates.png"
        cv2.imwrite(destino, np.vstack(rows))
        print(f"\ncontact sheet -> {destino} ({len(tiles)} crops)")
    else:
        sys.exit("\nNo slides read. Download ANHIR's medium-size release from "
                 "https://anhir.grand-challenge.org/ or pass --src.")


if __name__ == "__main__":
    main()
