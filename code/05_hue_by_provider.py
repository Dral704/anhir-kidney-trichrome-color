#!/usr/bin/env python3
"""
Chromatic rendition of every ANHIR slide, by tissue and provider. (Sec. 4.5)

One CSV row per slide:

  - median tissue hue (H of HSV, OpenCV scale 0-179, i.e. degrees/2)
  - median tissue saturation and value
  - background color (median RGB of the non-tissue pixels)
  - tissue fraction and Otsu threshold

Hue is used because it is independent of how saturated or how light a slide
is, so it compares tone without staining intensity getting in the way.

The background is measured over the whole slide, never inside a crop: in a
tissue-filled crop the light pixels are tubular lumina, not background, and
the estimate comes out wrong.

Reading the output
------------------
Grouping by tissue mixes stains. The breast collection includes ER, HER2 and
PR, which are immunohistochemistry with brown DAB and a hue near 7, so only
comparisons within one stain mean anything.

Usage
-----
    python 05_hue_by_provider.py                       # all stains
    python 05_hue_by_provider.py --stains HE
    python 05_hue_by_provider.py --stains HE MAS --out hue.csv

Output: the CSV, plus a summary grouped by tissue on screen.
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

# --- default paths: this repository's own layout -------------------------
_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SRC = _ROOT / "ANHIR" / "dataset_medium"   # not shipped; see README
DEFAULT_OUT = _ROOT / "data" / "measurements" / "hue_anhir.csv"

# Provider groups, per the ANHIR documentation. Used only to group the
# summary; a prefix that is not listed here shows up as "(unassigned)".
PROVEEDOR = {
    "lung-lesion":   "CIMA, U. de Navarra",
    "lung-lobes":    "CIMA, U. de Navarra",
    "mammary-gland": "CIMA, U. de Navarra",
    "mice-kidney":   "Inst. of Pathology, RWTH Aachen",
    "COAD":          "Nenutil / Budinska / Popovici",
    "gastric":       "Lomonosov Moscow State U.",
    "breast":        "VISILAB, UCLM",
    "kidney":        "VISILAB, UCLM",
}

OTSU_DOWNSCALE = 8
MAX_LADO = 4000          # downscale before measuring: the hue does not move


def proveedor_de(tejido: str) -> str:
    for k, v in PROVEEDOR.items():
        if tejido.startswith(k):
            return v
    return "(sin asignar)"


def medir(path: Path):
    """Chromatic measurements for one slide, or None if it could not be read."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return None

    h, w = img.shape[:2]
    # Downscaling purely for speed: averaging pixels does not move the median
    # hue, which is a rank statistic over a tone that is locally uniform.
    if max(h, w) > MAX_LADO:
        f = MAX_LADO / max(h, w)
        img = cv2.resize(img, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)

    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gh, gw = gris.shape
    chico = cv2.resize(gris, (max(gw // OTSU_DOWNSCALE, 1), max(gh // OTSU_DOWNSCALE, 1)),
                       interpolation=cv2.INTER_AREA)
    thr, _ = cv2.threshold(chico, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    tejido = gris < thr                      # tissue is darker than background
    fondo = ~tejido

    if tejido.sum() < 1000:
        return None

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Hue is circular, so a plain median fails when the mass straddles 0/179 -
    # which is exactly where the reds sit. The mean direction of the angles is
    # taken instead and converted back.
    ang = H[tejido].astype(np.float64) * 2 * np.pi / 180.0
    matiz = (np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) % 360) / 2

    b, g, r = (np.median(img[:, :, k][fondo]) if fondo.sum() > 1000 else np.nan
               for k in range(3))

    return {
        "matiz_tejido": round(float(matiz), 1),
        "sat_tejido": round(float(np.median(S[tejido])), 1),
        "val_tejido": round(float(np.median(V[tejido])), 1),
        "fondo_R": None if np.isnan(r) else int(r),
        "fondo_G": None if np.isnan(g) else int(g),
        "fondo_B": None if np.isnan(b) else int(b),
        "frac_tejido": round(float(tejido.mean()), 3),
        "otsu": int(thr),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(DEFAULT_SRC),
                    help=f"folder containing the tissue collections (default: {DEFAULT_SRC})")
    # ANHIR's tissues do not share a scale folder: COAD and kidney are in
    # scale-25pc, breast in scale-20pc, gastric in scale-15pc, and there are
    # 50 and 100 pc ones. Fixing a single scale drops whole tissue collections
    # and breaks the cross-provider control - in particular the breast, which
    # is the control from the same provider as the kidney. By default all are
    # walked and the one used is recorded per slide.
    ap.add_argument("--scale", default="*",
                    help="scale folder; '*' walks whichever each tissue has (default)")
    ap.add_argument("--stains", nargs="+", default=None,
                    help="restrict to these stains, e.g. --stains HE MAS")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    raiz = Path(args.src)
    if not raiz.is_dir():
        sys.exit(f"Does not exist: {raiz}")

    # ANHIR mixes formats: 225 slides are .jpg and 20 are .png (lung-lobes at
    # scale-100pc, H&E among them). Searching only for .jpg silently left four
    # H&E slides of the control out. One of two bugs of omission found when
    # this script was first run; the other was fixing the scale folder.
    imgs = sorted(q for ext in ("jpg", "jpeg", "png", "tif", "tiff")
                  for q in raiz.glob(f"*/{args.scale}/*.{ext}"))
    if args.stains:
        quiere = {s.upper() for s in args.stains}
        # The name may be plain "HE" or carry prefixes: "...-1-HE"
        imgs = [p for p in imgs
                if p.stem.upper() in quiere
                or p.stem.upper().rsplit("-", 1)[-1] in quiere]
    if not imgs:
        sys.exit(f"No images found in {raiz}/*/{args.scale}/*")

    escalas = sorted({p.parts[-2] for p in imgs})
    print(f"{len(imgs)} slides | scales: {', '.join(escalas)}\n")
    print(f"{'tissue':22} {'stain':7} {'hue':>6} {'sat':>5} {'val':>5} "
          f"{'background (R,G,B)':>19}  provider")
    print("-" * 104)

    filas = []
    for p in imgs:
        tejido = p.parts[-3]
        # Normalizes "29-039-U-35W-Izd1-1-HE" -> "HE" so slides can be grouped
        tincion = p.stem.rsplit("-", 1)[-1] if "-" in p.stem else p.stem
        m = medir(p)
        if m is None:
            print(f"{tejido:22} {tincion:7}  [unreadable or no tissue]", file=sys.stderr)
            continue
        prov = proveedor_de(tejido)
        fondo = ("—" if m["fondo_R"] is None
                 else f"({m['fondo_R']},{m['fondo_G']},{m['fondo_B']})")
        print(f"{tejido:22} {tincion:7} {m['matiz_tejido']:6.1f} {m['sat_tejido']:5.0f} "
              f"{m['val_tejido']:5.0f} {fondo:>17}  {prov}")
        filas.append({"tejido": tejido, "tincion": tincion, "proveedor": prov,
                      "escala": p.parts[-2], "archivo": str(p), **m})

    if not filas:
        sys.exit("No slide was measured.")

    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(filas)

    # ---------- summary by stain and provider ----------
    for tin in sorted({f["tincion"] for f in filas}):
        sub = [f for f in filas if f["tincion"] == tin]
        if len(sub) < 2:
            continue
        v = np.array([f["matiz_tejido"] for f in sub])
        print(f"\n=== {tin}: tissue hue, {len(sub)} slides ===")
        print(f"  median over the set {np.median(v):.1f} | "
              f"p10 {np.percentile(v,10):.1f} | p90 {np.percentile(v,90):.1f}")
        print(f"\n  {'provider':34} {'n':>3} {'median':>8} {'min':>7} {'max':>7}")
        for prov in sorted({f["proveedor"] for f in sub}):
            s = np.array([f["matiz_tejido"] for f in sub if f["proveedor"] == prov])
            print(f"  {prov:34} {len(s):3} {np.median(s):8.1f} {s.min():7.1f} {s.max():7.1f}")

        # Outliers by median absolute deviation: robust, and it assumes no
        # normality - which matters with four slides in one group.
        mad = np.median(np.abs(v - np.median(v)))
        if mad > 0:
            z = 0.6745 * (v - np.median(v)) / mad
            at = [(sub[i]["tejido"], v[i], z[i]) for i in range(len(sub)) if abs(z[i]) > 3.5]
            if at:
                print("\n  outliers (|robust z| > 3.5):")
                for t, val, zz in sorted(at, key=lambda x: -abs(x[2])):
                    print(f"    {t:24} hue {val:6.1f}   z = {zz:+.1f}")
            else:
                print("\n  no outliers under the robust criterion")

    print(f"\nCSV written to {args.out}")
    print("Hue reference (OpenCV, degrees/2): 0-10 red | 10-25 orange | "
          "25-35 yellow\n  35-85 green | 85-130 blue | 130-160 magenta | "
          "160-179 pink-red")


if __name__ == "__main__":
    main()
