#!/usr/bin/env python3
"""
The collagen direction in MAS, measured over anatomical anchors.
(Sec. 3.5, Sec. 4.7)

Macenko returns two spectral directions but does not say which is collagen.
This script measures the direction over regions of known identity, marked by
hand in data/anchors/regions.csv:

  - collagen: vessel walls and Bowman's capsule, wide interstitial septa, and
    the dense connective tissue of the renal capsule
  - cytoplasm: the interior of tubular epithelium, as the negative reference

and reports, for each slide, the OD angle between the two classes and which of
Macenko's channels the collagen anchors load on.

An OD angle below 5 degrees is reported as not separable regardless of how the
color AUC looks, since an AUC can be driven by intensity alone.

Candidates were located by morphology, not color, with
data/anchors/find_structures.py and find_anchors.py, or chosen by eye, and
every one was verified by eye.

Workflow (written for SSH, with no interactive viewer)
------------------------------------------------------
1. Overview with a coordinate grid:

       python 04_collagen_anchors.py --overview --patients kidney_5

   Writes data/anchors/overview_kidney_5.png: the downscaled slide with a grid
   labeled in full-resolution pixel coordinates. Vessels are round profiles
   with a thick wall; glomeruli are round tufts.

2. Inspect at full resolution before committing:

       python 04_collagen_anchors.py --peek 4096 2048 --patients kidney_5

   Writes data/anchors/peek_kidney_5_y4096_x2048.png (512x512 by default).

3. Write the regions into a CSV (template with --make-template):

       patient,label,y,x,h,w
       kidney_5,colageno,4130,2090,48,48      # arterial wall
       kidney_5,colageno,7700,1500,40,40      # Bowman's capsule
       kidney_5,citoplasma,3000,1800,64,64    # tubules


4. Analyze:

       python 04_collagen_anchors.py --regions ../data/anchors/regions.csv

5. The anchor basis by anatomical type, and how much it moves when the
   anchors are resampled (Sec. 4.4 and 4.7):

       python 04_collagen_anchors.py --regions ../data/anchors/regions.csv \
           --by-type

Output
------
  data/anchors/overview_<patient>.png            overview with grid
  data/anchors/peek_<patient>_y#_x#.png          full-resolution crop
  data/anchors/region_<patient>_<label>_<n>.png  each marked region
  data/anchors/canales_<patient>.png             original | channel 1 | channel 2
  data/anchors/reporte.txt
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

# --- default paths: this repository's own layout -------------------------
_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SRC = _ROOT / "ANHIR" / "dataset_medium"   # not shipped; see README
DEFAULT_OUT = _ROOT / "data" / "anchors"
REF_KPMP = _ROOT / "data" / "kpmp" / "reference_kpmp.json"
# The basis 06_correct_mas.py deconvolves with: the mean optical density of
# the pixels of all the anchors of each class, pooled over the five slides.
V_COLLAGEN = np.array([0.307, 0.645, 0.700])
V_CYTO = np.array([0.488, 0.818, 0.305])
SCALE_DIR = "scale-25pc"

PATIENTS = ["kidney_1", "kidney_2", "kidney_3", "kidney_4", "kidney_5"]

BETA = 0.15
ALPHA = 1.0
SAMPLE = 400_000
OTSU_DOWNSCALE = 8
GRID_STEP = 1024          # overview grid, in full-resolution px
PEEK = 512                # side of the --peek crop, in px
PEEK_GRID = 64            # grid inside the crop, in full-resolution px

# Recognized labels. These are the values in the published regions.csv,
POS = "colageno"          # structures of known collagen identity
NEG = "citoplasma"        # referencia negativa


# ---------------------------------------------------------------------------
# Optical density and Macenko (the minimum needed, self-contained)
# ---------------------------------------------------------------------------
def to_od(rgb):
    return -np.log10(np.clip(rgb.astype(np.float64), 1, 255) / 255.0)


def od_vector(bgr_px):
    """Unit OD vector (RGB) for a set of BGR pixels."""
    v = to_od(bgr_px[:, ::-1]).mean(axis=0)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def angle(v1, v2):
    return float(np.degrees(np.arccos(np.clip(abs(np.dot(v1, v2)), -1, 1))))


def tissue_mask_small(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    small = cv2.resize(gray, (max(w // OTSU_DOWNSCALE, 1), max(h // OTSU_DOWNSCALE, 1)),
                       interpolation=cv2.INTER_AREA)
    thr, _ = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return (small < thr).astype(np.uint8), float(thr)


def macenko(img_bgr, beta=BETA, alpha=ALPHA, seed=0):
    """Stain vectors for the whole slide. Returns (v1, v2, ratio)."""
    small, _ = tissue_mask_small(img_bgr)
    mask = cv2.resize(small, (img_bgr.shape[1], img_bgr.shape[0]),
                      interpolation=cv2.INTER_NEAREST).astype(bool)
    px = img_bgr[mask][:, ::-1]
    if px.shape[0] > SAMPLE:
        rng = np.random.default_rng(seed)
        px = px[rng.choice(px.shape[0], SAMPLE, replace=False)]
    od = to_od(px)
    od = od[(od > beta).any(axis=1)]
    if od.shape[0] < 1000:
        return None

    _, S, Vt = np.linalg.svd(od, full_matrices=False)
    ratio = float(S[1] / S[0]) if S[0] > 0 else 0.0
    plane = Vt[:2].T.copy()
    # Orient toward the data: otherwise arctan2 cuts exactly where the
    # percentiles fall and the angle collapses. Checked on the real projection.
    if float((od @ plane[:, 0]).mean()) < 0:
        plane[:, 0] = -plane[:, 0]

    proj = od @ plane
    phi = np.arctan2(proj[:, 1], proj[:, 0])
    lo, hi = np.percentile(phi, alpha), np.percentile(phi, 100 - alpha)
    v1 = plane @ np.array([np.cos(lo), np.sin(lo)])
    v2 = plane @ np.array([np.cos(hi), np.sin(hi)])
    v1 = (v1 if v1.sum() > 0 else -v1) / np.linalg.norm(v1)
    v2 = (v2 if v2.sum() > 0 else -v2) / np.linalg.norm(v2)
    if v1[2] < v2[2]:                       # deterministic order, by blue absorption
        v1, v2 = v2, v1
    return v1, v2, ratio


def concentrations(bgr_px, v1, v2):
    """Per-pixel concentration of each stain: C = pinv([v1 v2]) @ OD.

    The pseudoinverse is the least-squares solution of OD = c1*v1 + c2*v2.
    Its residual is exactly the out-of-plane component of the pixel.
    """
    od = to_od(bgr_px[:, ::-1])
    M = np.stack([v1, v2], axis=1)
    C = np.linalg.pinv(M) @ od.T
    return np.clip(C, 0, None)              # 2 x N


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def auc(a, b):
    """Mann-Whitney AUC, always >= 0.5 since the direction is irrelevant."""
    if a.size == 0 or b.size == 0:
        return float("nan")
    both = np.concatenate([a, b]).astype(np.float64)
    order = both.argsort()
    ranks = np.empty(both.size, dtype=np.float64)
    ranks[order] = np.arange(1, both.size + 1)
    _, inv, counts = np.unique(both, return_inverse=True, return_counts=True)
    sums = np.zeros(counts.size)
    np.add.at(sums, inv, ranks)
    ranks = (sums / counts)[inv]
    u = ranks[:a.size].sum() - a.size * (a.size + 1) / 2
    val = u / (a.size * b.size)
    return max(val, 1 - val)


def auc_hue(a_h, b_h):
    """Hue AUC corrected for circularity: H is an angle, so 179 and 0 adjoin."""
    shift = 90 - float(np.median(b_h))
    return auc((a_h.astype(float) + shift) % 180, (b_h.astype(float) + shift) % 180)


# ---------------------------------------------------------------------------
# Navigation helpers
# ---------------------------------------------------------------------------
def load(src, patient, stain):
    p = Path(src) / patient / SCALE_DIR / f"{stain}.jpg"
    if not p.exists():
        print(f"  [falta] {p}", file=sys.stderr)
        return None
    return cv2.imread(str(p), cv2.IMREAD_COLOR)


def overview(img, patient, out_dir, step=GRID_STEP, max_side=1600):
    """Downscaled slide with a grid labeled in full-resolution coordinates."""
    h, w = img.shape[:2]
    sc = min(max_side / max(h, w), 1.0)
    thumb = cv2.resize(img, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
    for y in range(0, h, step):
        yy = int(y * sc)
        cv2.line(thumb, (0, yy), (thumb.shape[1], yy), (0, 200, 0), 1)
        cv2.putText(thumb, str(y), (2, max(yy - 3, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 120, 0), 1)
    for x in range(0, w, step):
        xx = int(x * sc)
        cv2.line(thumb, (xx, 0), (xx, thumb.shape[0]), (0, 200, 0), 1)
        cv2.putText(thumb, str(x), (xx + 2, 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 120, 0), 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"overview_{patient}.png"
    cv2.imwrite(str(p), thumb)
    print(f"  {p}   ({w}x{h} px, grid every {step} px)")


def peek(img, patient, y, x, size, out_dir, grid=PEEK_GRID, zoom=1):
    """Full-resolution crop with a grid in absolute coordinates."""
    h, w = img.shape[:2]
    y = max(0, min(y, h - size))
    x = max(0, min(x, w - size))
    crop = img[y:y + size, x:x + size].copy()

    if zoom > 1:
        crop = cv2.resize(crop, (crop.shape[1] * zoom, crop.shape[0] * zoom),
                          interpolation=cv2.INTER_NEAREST)

    if grid > 0:
        for gy in range(0, size + 1, grid):
            yy = gy * zoom
            cv2.line(crop, (0, yy), (crop.shape[1], yy), (0, 200, 0), 1)
            cv2.putText(crop, str(y + gy), (2, max(yy - 3, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 140, 0), 1)
        for gx in range(0, size + 1, grid):
            xx = gx * zoom
            cv2.line(crop, (xx, 0), (xx, crop.shape[0]), (0, 200, 0), 1)
            cv2.putText(crop, str(x + gx), (xx + 2, 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 140, 0), 1)

    # Warn when the crop is almost all background
    g = cv2.cvtColor(img[y:y + size, x:x + size], cv2.COLOR_BGR2GRAY)
    if float((g < 200).mean()) < 0.05:
        print(f"  [warning] (y={y}, x={x}) is almost all background. "
              f"Use --tissue-map to see where the tissue is.", file=sys.stderr)

    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"peek_{patient}_y{y}_x{x}.png"
    cv2.imwrite(str(p), crop)
    print(f"  {p}   ({size}x{size} px from y={y} x={x}, grid {grid} px)")


def tissue_map(img, patient, step=1024):
    """Range of x containing tissue per band of y: where to aim with --peek."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    s = cv2.resize(g, (max(w // OTSU_DOWNSCALE, 1), max(h // OTSU_DOWNSCALE, 1)),
                   interpolation=cv2.INTER_AREA)
    thr, _ = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = s < thr
    print(f"\n  {patient}: slide {w}x{h}")
    print("    y band              x with tissue       centre")
    for y0 in range(0, h, step):
        band = m[y0 // OTSU_DOWNSCALE:min((y0 + step) // OTSU_DOWNSCALE, m.shape[0])]
        y1 = min(y0 + step, h)
        if not band.any():
            print(f"    {y0:6}-{y1:6}      (no tissue)")
            continue
        xs = np.where(band.any(axis=0))[0] * OTSU_DOWNSCALE
        print(f"    {y0:6}-{y1:6}      {xs.min():5}-{xs.max():5}"
              f"          x≈{int(xs.mean())}")


def read_regions(path):
    """Read the regions CSV, tolerating comments and blank lines."""
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        limpio = [ln for ln in f
                  if ln.strip() and not ln.lstrip().startswith("#")]
    for n, r in enumerate(csv.DictReader(limpio), start=2):
        if not r.get("patient"):
            continue
        faltan = [k for k in ("label", "y", "x", "h", "w") if not r.get(k)]
        if faltan:
            print(f"  [warning] row {n} is incomplete, skipped "
                  f"(missing: {', '.join(faltan)})", file=sys.stderr)
            continue
        try:
            rows.append({"patient": r["patient"].strip(),
                         "label": r["label"].strip().lower(),
                         "y": int(r["y"]), "x": int(r["x"]),
                         "h": int(r["h"]), "w": int(r["w"]),
                         "type": (r.get("type") or "").strip()})
        except ValueError:
            print(f"  [warning] row {n} has non-numeric values, skipped",
                  file=sys.stderr)
    return rows


TEMPLATE = """patient,label,y,x,h,w
# label: colageno (arterial wall, Bowman capsule) or citoplasma (tubules)
# coordinates in full-resolution pixels; use --overview and --peek to find them
kidney_5,colageno,0,0,48,48
kidney_5,colageno,0,0,48,48
kidney_5,citoplasma,0,0,64,64
kidney_5,citoplasma,0,0,64,64
"""


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def analyze_patient(img, patient, regs, out_dir, save):
    px_by_label = defaultdict(list)
    for i, r in enumerate(regs):
        crop = img[r["y"]:r["y"] + r["h"], r["x"]:r["x"] + r["w"]]
        if crop.size == 0:
            print(f"  [warning] region outside the slide: {r}", file=sys.stderr)
            continue
        # numpy clips silently when a region runs off the bottom or the right
        # edge: without a warning an anchor ends up half-sized unnoticed.
        if crop.shape[0] != r["h"] or crop.shape[1] != r["w"]:
            print(f"  [warning] region clipped by the edge: requested "
                  f"{r['h']}x{r['w']} en (y={r['y']}, x={r['x']}), "
                  f"obtenida {crop.shape[0]}x{crop.shape[1]}", file=sys.stderr)
        px_by_label[r["label"]].append(crop.reshape(-1, 3))
        if save:
            out_dir.mkdir(parents=True, exist_ok=True)
            big = cv2.resize(crop, (crop.shape[1] * 4, crop.shape[0] * 4),
                             interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(str(out_dir / f"region_{patient}_{r['label']}_{i}.png"), big)

    if POS not in px_by_label or NEG not in px_by_label:
        return {"patient": patient,
                "error": f"faltan regiones de '{POS}' y/o '{NEG}'"}

    pos = np.concatenate(px_by_label[POS])
    neg = np.concatenate(px_by_label[NEG])

    # Guard against regions that fall on background, which is optical
    # density near 0.
    sospechosas = []
    for etiqueta, px in ((POS, pos), (NEG, neg)):
        od_media = float(to_od(px[:, ::-1]).mean())
        if od_media < BETA:
            sospechosas.append(f"{etiqueta} (OD media {od_media:.3f})")
    if sospechosas:
        return {"patient": patient,
                "error": ("regions on background, not on tissue: "
                          + "; ".join(sospechosas)
                          + ". Did you edit the template? Use --overview and "
                            "--peek to locate the structures")}

    hsv_p = cv2.cvtColor(pos.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    hsv_n = cv2.cvtColor(neg.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    lab_p = cv2.cvtColor(pos.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
    lab_n = cv2.cvtColor(neg.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)

    res = {
        "patient": patient, "error": None,
        "n_pos": len(pos), "n_neg": len(neg),
        "hsv_pos": np.median(hsv_p, axis=0), "hsv_neg": np.median(hsv_n, axis=0),
        "od_pos": od_vector(pos), "od_neg": od_vector(neg),
        "auc_h": auc_hue(hsv_p[:, 0], hsv_n[:, 0]),
        "auc_a": auc(lab_p[:, 1].astype(float), lab_n[:, 1].astype(float)),
        "auc_b": auc(lab_p[:, 2].astype(float), lab_n[:, 2].astype(float)),
    }
    res["od_angle"] = angle(res["od_pos"], res["od_neg"])
    res["auc_color"] = float(np.nanmax([res["auc_h"], res["auc_a"], res["auc_b"]]))

    # --- identifying which Macenko channel is which ---
    mk = macenko(img)
    if mk:
        v1, v2, ratio = mk
        res["v1"], res["v2"], res["ratio"] = v1, v2, ratio
        res["mk_angle"] = angle(v1, v2)
        cp = concentrations(pos, v1, v2)
        cn = concentrations(neg, v1, v2)
        res["c_pos"] = cp.mean(axis=1)
        res["c_neg"] = cn.mean(axis=1)
        res["auc_c1"] = auc(cp[0], cn[0])
        res["auc_c2"] = auc(cp[1], cn[1])
        # The collagen channel is the one most enriched in the anchor regions
        enrich = [(res["c_pos"][k] + 1e-9) / (res["c_neg"][k] + 1e-9) for k in (0, 1)]
        res["enrich"] = enrich
        res["collagen_channel"] = 1 if enrich[0] >= enrich[1] else 2
        res["auc_channel"] = (res["auc_c1"] if res["collagen_channel"] == 1
                              else res["auc_c2"])
    return res


def by_type(regions, src, stain, n_boot=2000, seed=0):
    """The anchor directions by anatomical type, and the basis resampled.

    Each anchor is reduced to the sum of its pixels' optical density and its
    pixel count, the direction of any set of anchors is the normalized sum,
    the same pooled mean that gives the basis of 06_correct_mas.py. Three
    angles are then recomputed with the anchors resampled within each class,
    and leaving out the anchors of one slide at a time: collagen against
    cytoplasm, and collagen against the KPMP cytoplasm and collagen.
    """
    import json
    if not REF_KPMP.exists():
        sys.exit(f"Missing {REF_KPMP}; run 02_reference_kpmp.py")
    with open(REF_KPMP, encoding="utf-8") as fh:
        ref = json.load(fh)["referencia"]["TRI"]
    k_cyt = np.asarray(ref["citoplasma"]["od"], float)
    k_col = np.asarray(ref["colageno"]["od"], float)

    anclas = []                    # (patient, label, type, OD sum, px)
    by_pat = defaultdict(list)
    for r in regions:
        by_pat[r["patient"]].append(r)
    for pat, regs in by_pat.items():
        img = load(src, pat, stain)
        if img is None:
            continue
        for r in regs:
            crop = img[r["y"]:r["y"] + r["h"], r["x"]:r["x"] + r["w"]]
            if crop.size == 0:
                continue
            od = to_od(crop.reshape(-1, 3)[:, ::-1])
            anclas.append((pat, r["label"], r["type"] or "?", od.sum(axis=0),
                           od.shape[0]))
        del img
    if not anclas:
        sys.exit("No anchor could be read.")

    def unit(v):
        return v / np.linalg.norm(v)

    def direc(sel):
        return unit(np.sum([a[3] for a in sel], axis=0))

    col = [a for a in anclas if a[1] == POS]
    cyt = [a for a in anclas if a[1] == NEG]
    v_col, v_cyt = direc(col), direc(cyt)
    print("\n" + "=" * 72)
    print("Anchor basis by anatomical type")
    print("=" * 72)
    print(f"  pooled collagen {fmt(v_col)}, {angle(v_col, V_COLLAGEN):.2f} deg "
          f"from the basis of 06_correct_mas.py")
    print(f"  pooled cytoplasm {fmt(v_cyt)}, {angle(v_cyt, V_CYTO):.2f} deg "
          f"from the basis of 06_correct_mas.py")
    print(f"\n  {'type':14} {'anchors':>7} {'px':>7}  {'vs pooled':>9} "
          f"{'vs KPMP cyt':>11} {'vs KPMP col':>11}")
    tipos = sorted({a[2] for a in anclas},
                   key=lambda s: (s == "tubule", s))
    for tp in tipos:
        sel = [a for a in anclas if a[2] == tp]
        v = direc(sel)
        base = v_cyt if sel[0][1] == NEG else v_col
        print(f"  {tp:14} {len(sel):7d} {sum(a[4] for a in sel):7d}  "
              f"{angle(v, base):8.1f}d {angle(v, k_cyt):10.1f}d "
              f"{angle(v, k_col):10.1f}d")

    def tres(c, y):
        a, b = direc(c), direc(y)
        return angle(a, b), angle(a, k_cyt), angle(a, k_col)

    nombres = ("collagen vs cytoplasm", "collagen vs KPMP cytoplasm",
               "collagen vs KPMP collagen")
    obs = tres(col, cyt)
    rng = np.random.default_rng(seed)
    boot = np.array([tres([col[i] for i in rng.integers(0, len(col), len(col))],
                          [cyt[i] for i in rng.integers(0, len(cyt), len(cyt))])
                     for _ in range(n_boot)])
    pats = sorted({a[0] for a in anclas})
    loo = np.array([tres([a for a in col if a[0] != p] or col,
                         [a for a in cyt if a[0] != p] or cyt) for p in pats])
    print(f"\n  resampling the anchors within each class, {n_boot} times, "
          f"and leaving out one slide's anchors")
    print(f"  {'angle':28} {'observed':>9} {'95% interval':>16} {'one slide out':>16}")
    for j, nm in enumerate(nombres):
        lo, hi = np.percentile(boot[:, j], [2.5, 97.5])
        print(f"  {nm:28} {obs[j]:8.1f}d {lo:7.1f} - {hi:5.1f}d "
              f"{loo[:, j].min():7.1f} - {loo[:, j].max():5.1f}d")
    return {"obs": obs, "boot": boot, "loo": dict(zip(pats, loo.tolist()))}


def verdict(od_angle, auc_color, auc_channel):
    if od_angle < 5:
        return ("B", "NOT SEPARABLE",
                "The known-collagen regions and the cytoplasm have nearly "
                "collinear optical density vectors: they share a spectrum. "
                "The stain differentiation failed. No color-based method will "
                "separate them, deconvolution included.")
    if auc_color >= 0.85 and auc_channel >= 0.85:
        return ("A", "SEPARABLE AND IDENTIFIED",
                "Collagen of known identity differs from cytoplasm, and the "
                "channel named below is enriched in it. You can quantify "
                "with that channel.")
    if auc_color >= 0.70 or auc_channel >= 0.70:
        return ("A-", "PARTIAL",
                "There is a difference, but with overlap. The measurement "
                "will be noisy: "
                "review the region crops and consider separating three "
                "use components to get the nuclei out of the collagen channel.")
    return ("B", "NOT SEPARABLE",
            "The known-collagen regions are distinguishable from cytoplasm "
            "neither by color nor by the deconvolution channels.")


def fmt(v, w=6, p=3):
    return "[" + ", ".join(f"{x:{w}.{p}f}" for x in v) + "]"


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(DEFAULT_SRC))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--patients", nargs="+", default=PATIENTS)
    ap.add_argument("--stain", default="MAS")
    ap.add_argument("--overview", action="store_true",
                    help="save the downscaled slide with a coordinate grid")
    ap.add_argument("--grid-step", type=int, default=GRID_STEP)
    ap.add_argument("--peek", nargs=2, type=int, metavar=("Y", "X"),
                    help="save a full-resolution crop at (Y, X)")
    ap.add_argument("--peek-size", type=int, default=PEEK,
                    help=f"side of the --peek crop in px (def: {PEEK}). "
                         f"Lower it to narrow the area, not to see more "
                         f"detail: the crop is already at full resolution")
    ap.add_argument("--peek-grid", type=int, default=PEEK_GRID,
                    help=f"grid inside the crop, 0 removes it (def: {PEEK_GRID})")
    ap.add_argument("--zoom", type=int, default=1,
                    help="enlarge the crop N times by nearest neighbor; "
                         "useful for marking small regions such as an "
                         "arteriolar wall")
    ap.add_argument("--tissue-map", action="store_true",
                    help="print which x ranges hold tissue per band of y, to "
                         "know where to aim --peek")
    ap.add_argument("--regions", help="CSV of hand-marked regions")
    ap.add_argument("--make-template", action="store_true",
                    help="write a template regions CSV and exit")
    ap.add_argument("--no-crops", dest="save", action="store_false", default=True)
    ap.add_argument("--by-type", action="store_true",
                    help="with --regions: the anchor directions by anatomical "
                         "type, and the basis with the anchors resampled")
    ap.add_argument("--boot", type=int, default=2000,
                    help="resamples for --by-type (default 2000)")
    args = ap.parse_args()

    out_dir = Path(args.out)

    if args.make_template:
        out_dir.mkdir(parents=True, exist_ok=True)
        p = out_dir / "regiones.csv"
        p.write_text(TEMPLATE, encoding="utf-8")
        print(f"Template at {p}")
        return

    if args.overview or args.peek or args.tissue_map:
        for pat in args.patients:
            img = load(args.src, pat, args.stain)
            if img is None:
                continue
            if args.overview:
                overview(img, pat, out_dir, args.grid_step)
            if args.tissue_map:
                tissue_map(img, pat, args.grid_step)
            if args.peek:
                peek(img, pat, args.peek[0], args.peek[1], args.peek_size,
                     out_dir, args.peek_grid, max(args.zoom, 1))
            del img
        return

    if not args.regions:
        sys.exit("Nothing to do. Use --overview / --tissue-map / --peek / "
                 "--make-template / --regions.")

    regions = read_regions(args.regions)
    if not regions:
        sys.exit(f"{args.regions} has no valid regions.")

    if args.by_type:
        by_type([r for r in regions if r["patient"] in args.patients],
                args.src, args.stain, args.boot)
        return

    by_pat = defaultdict(list)
    for r in regions:
        by_pat[r["patient"]].append(r)

    lines = []
    def emit(s=""):
        print(s)
        lines.append(s)

    emit("Identifying the collagen channel from internal anatomical anchors")
    emit(f"Anchors '{POS}' (vessel wall, Bowman capsule) "
         f"vs '{NEG}' (tubules)\n")

    results = []
    for pat, regs in by_pat.items():
        img = load(args.src, pat, args.stain)
        if img is None:
            continue
        print(f"  {pat} ... ", end="", flush=True)
        r = analyze_patient(img, pat, regs, out_dir, args.save)
        del img
        if r.get("error"):
            print(r["error"])
            continue
        print(f"color AUC {r['auc_color']:.3f} | OD angle {r['od_angle']:.1f}")
        results.append(r)

    if not results:
        sys.exit("\nNo results.")

    emit("\n" + "=" * 72)
    emit("Per-slide detail")
    emit("=" * 72)
    for r in results:
        emit(f"\n{r['patient']}   ({POS} {r['n_pos']:,} px | {NEG} {r['n_neg']:,} px)")
        emit(f"  median HSV    {POS:<11}{fmt(r['hsv_pos'], 6, 0)}   "
             f"{NEG:<11}{fmt(r['hsv_neg'], 6, 0)}")
        emit(f"  OD vector     {POS:<11}{fmt(r['od_pos'])}")
        emit(f"                {NEG:<11}{fmt(r['od_neg'])}")
        emit(f"  OD angle between them      {r['od_angle']:5.1f}")
        emit(f"  color AUC: hue {r['auc_h']:.3f} | a* {r['auc_a']:.3f} | "
             f"b* {r['auc_b']:.3f}  -> {r['auc_color']:.3f}")
        if "v1" in r:
            emit(f"  Macenko: v1 {fmt(r['v1'])}  v2 {fmt(r['v2'])}  "
                 f"angle {r['mk_angle']:.1f}  ratio {r['ratio']:.3f}")
            emit(f"  mean concentration    chan1  {POS} {r['c_pos'][0]:.3f} / "
                 f"{NEG} {r['c_neg'][0]:.3f}   (x{r['enrich'][0]:.2f})")
            emit(f"                        chan2  {POS} {r['c_pos'][1]:.3f} / "
                 f"{NEG} {r['c_neg'][1]:.3f}   (x{r['enrich'][1]:.2f})")
            emit(f"  AUC per channel: c1 {r['auc_c1']:.3f} | c2 {r['auc_c2']:.3f}")
            emit(f"  >> Collagen channel: channel {r['collagen_channel']}")

    a_od = float(np.median([r["od_angle"] for r in results]))
    a_col = float(np.median([r["auc_color"] for r in results]))
    a_ch = float(np.median([r.get("auc_channel", np.nan) for r in results]))
    code, label, advice = verdict(a_od, a_col, a_ch if not np.isnan(a_ch) else 0.0)

    emit("\n" + "=" * 72)
    emit(f"VERDICT:  hypothesis {code}  -  {label}")
    emit("=" * 72)
    emit(f"  Median OD angle        {a_od:5.1f}")
    emit(f"  Median color AUC      {a_col:.3f}")
    emit(f"  Median channel AUC     {a_ch:.3f}")
    emit("")
    for s in advice.split(". "):
        if s.strip():
            emit("  " + s.strip().rstrip(".") + ".")

    if code == "A":
        chs = [r["collagen_channel"] for r in results if "collagen_channel" in r]
        if chs and len(set(chs)) == 1:
            emit(f"\n  Quantify with channel {chs[0]} of the deconvolution.")
        elif chs:
            emit(f"\n  WARNING: the identified channel is not the same on all "
                 f"slides ({chs}). Check the regions before automating anything.")

    emit("")
    emit("  Reminder: look at the region_*.png crops and confirm that the ones")
    emit("  marked as collagen really are vessel wall or Bowman capsule. This")
    emit("  script trusts your coordinates: if an anchor is wrong, the verdict")
    emit("  is wrong.")
    emit("")
    emit("  Standing limitation: the collagen of vessel walls and Bowman")
    emit("  capsule is normal collagen. It serves to identify the channel, not")
    emit("  as a measure of fibrosis. For severity one must restrict to the")
    emit("  interstitium inside the parenchyma.")

    if args.save:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "reporte.txt").write_text("\n".join(lines), encoding="utf-8")
        emit(f"\n  Report at: {out_dir / 'reporte.txt'}")


if __name__ == "__main__":
    main()