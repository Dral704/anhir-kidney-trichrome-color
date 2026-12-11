#!/usr/bin/env python3
"""
Angular separation of the two stain directions in MAS, by Macenko. (Sec. 3.3, Sec. 4.2)

In optical density a stain is a fixed direction and concentration only moves
the pixel along it, so one stain gives a line in OD space and two give a
plane. The plane is estimated by SVD and the angular percentiles (--alpha) are
taken as the two stain vectors.

Two numbers per slide:

  1. Angle between the two estimated vectors.
  2. sigma2/sigma1 from the SVD: how much width the cloud has out of its first
     axis.

They are read together. The percentiles always return two distinct vectors,
including from a line with noise, so a wide angle with a very small ratio is
dispersion and not separation.

Usage
-----
    python 03_separability_macenko.py
    python 03_separability_macenko.py --patients kidney_5
    python 03_separability_macenko.py --stain PASM

Output
------
  evidence/macenko_validation/<patient>_channels.png
                                        original | stain 1 | stain 2
  evidence/macenko_validation/report.txt
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

# --- default paths: this repository's own layout -------------------------
_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SRC = _ROOT / "ANHIR" / "dataset_medium"   # not shipped; see README
DEFAULT_OUT = _ROOT / "evidence" / "macenko_validation"
SCALE_DIR = "scale-25pc"

PATIENTS = ["kidney_1", "kidney_2", "kidney_3", "kidney_4", "kidney_5"]

BETA = 0.15          # minimum OD: discards near-transparent background
ALPHA = 1.0          # angular percentile for the extreme vectors
SAMPLE = 400_000     # tissue pixels fed to the SVD
OTSU_DOWNSCALE = 8
CROP = 512           # side of the crop deconvolved for inspection

# Thresholds: Angular percentiles return two extremes for any cloud with
# angular spread, so a nonzero angle is not evidence of a second stain and the
# ratio is what decides. ANG_B is deliberately well above the angle that
# scanning noise alone can produce.

ANG_A, ANG_B = 20.0, 10.0
RATIO_MIN = 0.03     # below this the cloud is essentially a line


def tissue_pixels(img_bgr, sample=SAMPLE, seed=0):

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    small = cv2.resize(gray, (max(w // OTSU_DOWNSCALE, 1), max(h // OTSU_DOWNSCALE, 1)),
                       interpolation=cv2.INTER_AREA)
    thr, _ = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.resize((small < thr).astype(np.uint8), (w, h),
                      interpolation=cv2.INTER_NEAREST).astype(bool)

    px = img_bgr[mask][:, ::-1]          # BGR -> RGB
    if px.shape[0] > sample:
        rng = np.random.default_rng(seed)
        px = px[rng.choice(px.shape[0], sample, replace=False)]
    return px, float(thr), int(mask.sum())


def to_od(rgb):
    return -np.log10(np.clip(rgb.astype(np.float64), 1, 255) / 255.0)


def macenko(od, beta=BETA, alpha=ALPHA):
    """Stain vectors by Macenko's method.

    Returns (v1, v2, ratio, plane_var, n_used).
      ratio     = sigma2/sigma1, the cloud's width relative to its length
      plane_var = variance explained by the first two components
    """
    od = od[(od > beta).any(axis=1)]
    if od.shape[0] < 1000:
        return None

    _, S, Vt = np.linalg.svd(od, full_matrices=False)
    ratio = float(S[1] / S[0]) if S[0] > 0 else 0.0
    var_plano = float((S[:2] ** 2).sum() / (S ** 2).sum())

    plane = Vt[:2].T.copy()               # 3x2
    # The SVD fixes the axes only up to sign. If the first one points against
    # the cloud (all ODs are positive), the projections land near +-pi, right on
    # the discontinuity of arctan2: percentiles 1 and 99 then fall on opposite
    # sides of the cut and the estimated angle collapses to ~0 even when the
    # stains are very different. Orienting it toward the data prevents that.
    if plane[:, 0].sum() < 0:
        plane[:, 0] = -plane[:, 0]

    proj = od @ plane
    phi = np.arctan2(proj[:, 1], proj[:, 0])

    lo, hi = np.percentile(phi, alpha), np.percentile(phi, 100 - alpha)
    v1 = plane @ np.array([np.cos(lo), np.sin(lo)])
    v2 = plane @ np.array([np.cos(hi), np.sin(hi)])

    # OD is absorption, so by convention the vectors are taken with a
    # positive sum.
    v1 = v1 if v1.sum() > 0 else -v1
    v2 = v2 if v2.sum() > 0 else -v2
    v1 /= np.linalg.norm(v1)
    v2 /= np.linalg.norm(v2)

    # The order is anchored by blue absorption: the interstitial component
    # (brown-orange on screen) absorbs blue, while the magenta cytoplasm
    # absorbs green.
    if v1[2] < v2[2]:
        v1, v2 = v2, v1
    return v1, v2, ratio, var_plano, int(od.shape[0])


def angle(v1, v2):
    return float(np.degrees(np.arccos(np.clip(abs(np.dot(v1, v2)), -1, 1))))


def deconvolve(img_bgr, v1, v2):
    """Concentration maps of each stain for one crop.

    C = pinv([v1 v2]) @ OD, the two-stain form of Ruifrok and Johnston's color
    deconvolution; their own formulation is a square 3x3 matrix and its inverse,
    so the pseudoinverse is a standard later extension, not part of the cited
    method. Returned inverted on 0-255, so darker = more concentration, the way
    a real stain looks.
    """
    rgb = img_bgr[:, :, ::-1]
    od = to_od(rgb).reshape(-1, 3)
    M = np.stack([v1, v2], axis=1)                  # 3x2
    C = np.linalg.pinv(M) @ od.T                    # 2xN
    C = np.clip(C, 0, None)
    out = []
    for k in range(2):
        c = C[k].reshape(img_bgr.shape[:2])
        hi = np.percentile(c, 99.5)
        c = np.clip(c / hi, 0, 1) if hi > 0 else c * 0
        out.append((255 * (1 - c)).astype(np.uint8))
    return out


def pick_crop(img_bgr, size=CROP):

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    small = cv2.resize(gray, (max(w // OTSU_DOWNSCALE, 1), max(h // OTSU_DOWNSCALE, 1)),
                       interpolation=cv2.INTER_AREA)
    thr, _ = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = (small < thr).astype(np.float32)
    step = max(size // OTSU_DOWNSCALE, 1)
    integral = cv2.integral(m)
    best, by, bx = -1, 0, 0
    for y in range(0, m.shape[0] - step, max(step // 2, 1)):
        for x in range(0, m.shape[1] - step, max(step // 2, 1)):
            s = (integral[y + step, x + step] - integral[y, x + step]
                 - integral[y + step, x] + integral[y, x])
            if s > best:
                best, by, bx = s, y, x
    y0 = min(by * OTSU_DOWNSCALE, max(h - size, 0))
    x0 = min(bx * OTSU_DOWNSCALE, max(w - size, 0))
    return img_bgr[y0:y0 + size, x0:x0 + size]


def verdict(ang, ratio):
    if ratio < RATIO_MIN:
        return ("B", "NOT SEPARABLE",
                f"The optical density cloud is essentially a line "
                f"(sigma2/sigma1 = {ratio:.3f}). There is one stain, more or "
                f"less concentrated. No color-based method separates collagen "
                f"from cytoplasm on these slides.")
    if ang >= ANG_A:
        return ("A", "SEPARABLE",
                "Two clearly distinct spectral directions. Collagen is "
                "separable by color: use the vectors below to deconvolve, and "
                "confirm in the channel images which of the two marks the "
                "interstitium.")
    if ang >= ANG_B:
        return ("A-", "PARTIALLY SEPARABLE",
                "The directions differ, but not by much. Deconvolution will "
                "give a noisy measurement. Decide from the channel images "
                "before building anything on top of it.")
    return ("B", "NOT SEPARABLE",
            "The two vectors are nearly collinear: the stains share a "
            "spectrum. No color-based method will separate them.")


def fmt(v):
    return "[" + ", ".join(f"{x:5.3f}" for x in v) + "]"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(DEFAULT_SRC),
                    help=f"ANHIR root, the folder holding kidney_1..5 "
                         f"(default: {DEFAULT_SRC})")
    ap.add_argument("--out", default=str(DEFAULT_OUT),
                    help=f"output folder (default: {DEFAULT_OUT})")
    ap.add_argument("--patients", nargs="+", default=PATIENTS,
                    help="slides to measure")
    ap.add_argument("--stain", default="MAS",
                    help="stain to measure (default MAS)")
    ap.add_argument("--beta", type=float, default=BETA,
                    help=f"minimum OD per channel for a pixel to count as "
                         f"stained tissue (default {BETA})")
    ap.add_argument("--alpha", type=float, default=ALPHA,
                    help=f"angular percentile; alpha=1 means percentiles 1 and "
                         f"99, so one odd pixel cannot set the direction "
                         f"(default {ALPHA})")
    ap.add_argument("--no-crops", dest="crops", action="store_false",
                    default=True,
                    help="skip the deconvolved channel images and the report")
    args = ap.parse_args()

    out_dir = Path(args.out)
    results = []
    lines = []

    def emit(s=""):
        print(s)
        lines.append(s)

    emit(f"Spectral separability in {args.stain} - Macenko's method")
    emit("No anatomical anchor: decided from the shape of the OD cloud\n")

    for pat in args.patients:
        p = Path(args.src) / pat / SCALE_DIR / f"{args.stain}.jpg"
        if not p.exists():
            print(f"  [missing] {p}", file=sys.stderr)
            continue
        print(f"  {pat} ... ", end="", flush=True)
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            print("could not be read", file=sys.stderr)
            continue

        px, thr, n_tissue = tissue_pixels(img)
        r = macenko(to_od(px), args.beta, args.alpha)
        if r is None:
            print("not enough pixels")
            del img
            continue
        v1, v2, ratio, var_plano, n_used = r
        ang = angle(v1, v2)
        print(f"angle {ang:5.1f} deg  |  sigma2/sigma1 {ratio:.3f}")

        if args.crops:
            crop = pick_crop(img)
            c1, c2 = deconvolve(crop, v1, v2)
            out_dir.mkdir(parents=True, exist_ok=True)
            lab = np.full((28, crop.shape[1], 3), 255, np.uint8)
            trio = []
            for name, im in (("original", crop),
                             ("stain 1", cv2.cvtColor(c1, cv2.COLOR_GRAY2BGR)),
                             ("stain 2", cv2.cvtColor(c2, cv2.COLOR_GRAY2BGR))):
                l = lab.copy()
                cv2.putText(l, name, (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
                trio.append(np.vstack([l, im]))
            cv2.imwrite(str(out_dir / f"{pat}_channels.png"), np.hstack(trio))

        del img
        results.append({"patient": pat, "v1": v1, "v2": v2, "angle": ang,
                        "ratio": ratio, "var": var_plano, "otsu": thr,
                        "n_tissue": n_tissue, "n_used": n_used})

    if not results:
        sys.exit("\nNo results.")

    emit("\n" + "=" * 72)
    emit("Per-slide detail")
    emit("=" * 72)
    for r in results:
        emit(f"\n{r['patient']}   (tissue {r['n_tissue']:,} px | "
             f"used {r['n_used']:,} | otsu {r['otsu']:.0f})")
        emit(f"  stain 1, absorbs blue  (interstitium) {fmt(r['v1'])}")
        emit(f"  stain 2, absorbs green (cytoplasm)    {fmt(r['v2'])}")
        emit(f"  angle between vectors      {r['angle']:5.1f} deg")
        emit(f"  sigma2/sigma1              {r['ratio']:.3f}"
             f"   <- the cloud's real width")
        emit(f"  variance in the plane      {r['var']:.3f}")

    angs = np.array([r["angle"] for r in results])
    ratios = np.array([r["ratio"] for r in results])
    code, label, advice = verdict(float(np.median(angs)), float(np.median(ratios)))

    emit("\n" + "=" * 72)
    emit(f"VERDICT:  hypothesis {code}  -  {label}")
    emit("=" * 72)
    emit(f"  Median angle   {np.median(angs):5.1f} deg  "
         f"(range {angs.min():.1f}-{angs.max():.1f})")
    emit(f"  Median ratio   {np.median(ratios):.3f}  "
         f"(range {ratios.min():.3f}-{ratios.max():.3f})")
    emit("")
    for s in advice.split(". "):
        if s.strip():
            emit("  " + s.strip().rstrip(".") + ".")

    emit("")
    emit("  The angle alone is not enough: the angular percentiles always")
    emit("  return two distinct vectors, even over a line with noise. That is")
    emit("  why sigma2/sigma1 decides, and why the channels must be looked at.")

    if args.crops:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "report.txt").write_text("\n".join(lines), encoding="utf-8")
        emit(f"\n  Images and report in: {out_dir}")


if __name__ == "__main__":
    main()
