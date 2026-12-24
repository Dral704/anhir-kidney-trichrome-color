#!/usr/bin/env python3
"""
ANHIR kidney slides -> 256 px patches, following the UMDST protocol. (Sec. 3.1)

The de facto protocol for this subset comes from UMDST (Lin et al., AAAI 2022):
25 % downscaling, 256 x 256 patches with 192 px overlap. This script follows
that protocol, with the modifications noted below.

Processing steps
----------------
1. Walks kidney_1..kidney_5 / scale-25pc / {HE,MAS}.jpg
2. Cuts 256x256 patches with 192 px overlap (stride = 64)
3. Discards background patches (per-slide Otsu threshold; see --filter)
4. Leaves out the renal-capsule patches listed in
   data/anchors/removed_patches_*.csv (531 in MAS, 460 in H&E)
5. Names the patches with the label convention UMDST expects:
      <base>_<label>.png   with label 0=HE, 1=MAS, 2=PAS, 3=PASM

Modifications
-------------
The original protocol splits by patient, kidney_1..4 for training and kidney_5
for testing, and excludes kidney_1/HE because it "differs in color" from the
rest. Neither applies here. Nothing in this repository trains a model: every
figure in the article is measured over all five slides. And the exclusion
drops kidney_1 for differing in color when it is the only well-stained H&E of
the batch, the other four being the ones shifted to lavender.

Main departure from the original protocol
-----------------------------------------
Background rejection by mean saturation assumes a white background. ANHIR's
PASM slides have a gray background with a faint tint (BGR about 122,129,128,
saturation about 16), which clears a fixed threshold of 15 almost everywhere:
the filter let the entire background through and kidney_1/PASM yielded 99.9 %
of its patches. A per-slide Otsu threshold adapts to each slide's actual
background. The article uses only the H&E and MAS slides, but the rejection
method is kept for PASM in case it is needed later.

Notes
-----
- At a 64 px stride, neighboring patches share about 75 % of their content:
  they are not independent samples, which is why p-values over these patches
  mean little.
- The article uses 11,532 MAS and 10,880 H&E patches, the counts after the
  capsule patches are left out. --keep-capsule keeps them, for 12,063 and
  11,340.

Usage
-----
    python 01_patch_anhir.py                 # default paths
    python 01_patch_anhir.py --dry-run       # count only, write nothing
    python 01_patch_anhir.py --workers 8

Output: patches/<patient>/<stain>/*.png

Memory warning: with --workers 6 each process holds the slide plus its gray,
mask and int32 integral image; for kidney_1/HE that is about 900 MB per worker,
5-6 GB in total. Drop to 3-4 workers on memory-constrained machines.
"""

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

# ----------------------------------------------------------------------------
# Defaults (the UMDST recipe)
# ----------------------------------------------------------------------------
# --- default paths: this repository's own layout -------------------------
_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SRC = _ROOT / "ANHIR" / "dataset_medium"   # not shipped; see README
DEFAULT_DST = _ROOT / "patches" / "original"
ANCHORS = _ROOT / "data" / "anchors"               # capsule-patch registry

PATCH = 256
OVERLAP = 192           # -> stride = PATCH - OVERLAP = 64
SAT_THRESHOLD = 15      # minimum mean saturation (only for --filter sat)
MIN_TISSUE = 0.60       # minimum fraction of tissue pixels in a patch (otsu)
OTSU_DOWNSCALE = 8      # downscaling used to estimate the threshold
SCALE_DIR = "scale-25pc"

# Domain labels the UMDST code expects. Verified against the
# example patches in their repository.
STAIN_LABELS = {"HE": 0, "MAS": 1, "PAS": 2, "PASM": 3}

PATIENTS = ["kidney_1", "kidney_2", "kidney_3", "kidney_4", "kidney_5"]

# The stains the article measures. PAS and PASM are in the release and are
# kept in STAIN_LABELS, because the label suffix in the filenames comes from
# that mapping, but they are not patched by default.
STAINS = ["HE", "MAS"]


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def is_tissue(patch_bgr, sat_threshold=SAT_THRESHOLD):
    """True when the patch contains tissue rather than white background.

    The protocol's criterion: mean saturation >= threshold. A slide's
    background is nearly white, so its saturation is very low. Kept for
    comparison via --filter sat, but the paper's figures are based on
    --filter otsu, which adapts to the slide's actual background. The
    fixed-saturation criterion fails on PASM.
    """
    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    return float(hsv[:, :, 1].mean()) >= sat_threshold


def otsu_tissue_mask(img_bgr):
    """Tissue mask for a whole slide, by Otsu threshold.

    The fixed-saturation criterion assumes a white background. ANHIR's PASM
    slides have a dark gray background (BGR about 122,129,128, saturation about
    16) that clears the threshold of 15. The filter lets the whole background
    through and the slide yields about 100 % of its patches. Otsu computes the
    cut point on each slide, so it adapts to the real background.

    Returns (uint8 mask in {0,1}, threshold).
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    small = cv2.resize(gray, (max(w // OTSU_DOWNSCALE, 1), max(h // OTSU_DOWNSCALE, 1)),
                       interpolation=cv2.INTER_AREA)
    thr, _ = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Tissue is darker than background in all four stains.
    return (gray < thr).astype(np.uint8), thr


def capsule_patches(stain):
    """Names of the capsule patches left out of a stain, from the registry."""
    path = ANCHORS / f"removed_patches_{stain.lower()}_capsule.csv"
    if not path.exists():
        return frozenset()
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return frozenset(r["parche"] for r in csv.DictReader(fh))


def iter_patch_coords(h, w, patch=PATCH, stride=PATCH - OVERLAP):
    """(y, x) coordinates of the patch grid."""
    for y in range(0, h - patch + 1, stride):
        for x in range(0, w - patch + 1, stride):
            yield y, x


# ----------------------------------------------------------------------------
# Processing one slide
# ----------------------------------------------------------------------------
def process_slide(args):
    (src_path, out_dir, patient, stain, label, patch, stride,
     sat_threshold, dry_run, filter_mode, min_tissue, capsule) = args

    img = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
    if img is None:
        return {"slide": str(src_path), "error": "no se pudo leer", "kept": 0,
                "total": 0, "capsule": 0, "thr": None}

    h, w = img.shape[:2]
    kept = 0
    total = 0
    n_capsule = 0
    thr = None
    integral = None

    if filter_mode == "otsu":
        mask, thr = otsu_tissue_mask(img)
        # Integral image: each patch's tissue fraction in O(1) instead of
        # walking its 65k pixels. Faster compute.
        integral = cv2.integral(mask, sdepth=cv2.CV_32S)

    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    area = patch * patch
    for y, x in iter_patch_coords(h, w, patch, stride):
        total += 1

        if integral is not None:
            n = (integral[y + patch, x + patch] - integral[y, x + patch]
                 - integral[y + patch, x] + integral[y, x])
            if n / area < min_tissue:
                continue
            patch_img = img[y:y + patch, x:x + patch]
        else:
            patch_img = img[y:y + patch, x:x + patch]
            if not is_tissue(patch_img, sat_threshold):
                continue

        name = f"{patient}_{stain}_y{y:06d}_x{x:06d}_{label}.png"
        if name in capsule:
            n_capsule += 1
            if not dry_run:                # left over from an earlier run
                (out_dir / name).unlink(missing_ok=True)
            continue
        kept += 1

        if not dry_run:
            cv2.imwrite(str(out_dir / name), patch_img)

    return {"slide": f"{patient}/{stain}", "error": None,
            "kept": kept, "total": total, "capsule": n_capsule, "thr": thr}


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def build_jobs(src, dst, patch, stride, sat_threshold, dry_run,
               filter_mode, min_tissue, only_patients=None, only_stains=None,
               keep_capsule=False):
    jobs = []
    for patient in PATIENTS:
        if only_patients and patient not in only_patients:
            continue
        for stain, label in STAIN_LABELS.items():
            if stain not in (only_stains or STAINS):
                continue

            src_path = Path(src) / patient / SCALE_DIR / f"{stain}.jpg"
            if not src_path.exists():
                print(f"  [missing]  {src_path}", file=sys.stderr)
                continue

            out_dir = Path(dst) / patient / stain
            jobs.append((src_path, out_dir, patient, stain, label, patch,
                         stride, sat_threshold, dry_run,
                         filter_mode, min_tissue,
                         frozenset() if keep_capsule else capsule_patches(stain)))
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(DEFAULT_SRC),
                    help=f"ANHIR root, the folder holding kidney_1..5 (default: {DEFAULT_SRC})")
    ap.add_argument("--dst", default=str(DEFAULT_DST),
                    help=f"output folder for the patches (default: {DEFAULT_DST})")
    ap.add_argument("--patch", type=int, default=PATCH)
    ap.add_argument("--overlap", type=int, default=OVERLAP)
    ap.add_argument("--filter", choices=("otsu", "sat"), default="otsu",
                    dest="filter_mode",
                    help="otsu: per-slide threshold (default). sat: fixed "
                         "saturation, the original recipe, which does not "
                         "separate background in PASM")
    ap.add_argument("--min-tissue", type=float, default=MIN_TISSUE,
                    help=f"minimum tissue fraction per patch, otsu mode (default: {MIN_TISSUE})")
    ap.add_argument("--patients", nargs="+", default=None,
                    help="restrict to these patients, e.g. --patients kidney_5")
    ap.add_argument("--stains", nargs="+", default=None, choices=list(STAIN_LABELS),
                    help=f"stains to patch (default: {' '.join(STAINS)}, the "
                         f"ones the article measures). PASM is what the fixed "
                         f"saturation filter fails on, so --stains PASM "
                         f"--filter sat reproduces that")
    ap.add_argument("--sat-threshold", type=float, default=SAT_THRESHOLD)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--keep-capsule", action="store_true",
                    help="keep the capsule patches the article leaves out")
    ap.add_argument("--dry-run", action="store_true",
                    help="count patches without writing any files")
    args = ap.parse_args()

    stride = args.patch - args.overlap
    if stride <= 0:
        sys.exit("ERROR: overlap must be smaller than patch")

    crit = (f"per-slide Otsu, tissue >= {args.min_tissue:.0%} of the patch"
            if args.filter_mode == "otsu"
            else f"saturation >= {args.sat_threshold} (original recipe)")
    print(f"Patch {args.patch}x{args.patch} | overlap {args.overlap} "
          f"| stride {stride} px\nFilter: {crit}")
    print(f"Source: {args.src}\nTarget: {args.dst}"
          f"{'  (DRY RUN)' if args.dry_run else ''}\n")

    jobs = build_jobs(args.src, args.dst, args.patch, stride,
                      args.sat_threshold, args.dry_run,
                      args.filter_mode, args.min_tissue, args.patients, args.stains,
                      args.keep_capsule)
    if not jobs:
        sys.exit("No slides found. Check --src.")

    print(f"\nProcessing {len(jobs)} slides with {args.workers} workers...\n")

    totals = {"kept": 0, "total": 0, "capsule": 0}
    per_stain = {}

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(process_slide, j): j for j in jobs}
        for fut in as_completed(futures):
            r = fut.result()
            if r["error"]:
                print(f"  [ERROR] {r['slide']}: {r['error']}", file=sys.stderr)
                continue
            pct = 100.0 * r["kept"] / r["total"] if r["total"] else 0
            thr = f" | otsu={r['thr']:.0f}" if r.get("thr") is not None else ""
            print(f"  {r['slide']:>22} : {r['kept']:>7,} / {r['total']:>7,} "
                  f"patches with tissue ({pct:.1f}%){thr}")
            totals["kept"] += r["kept"]
            totals["total"] += r["total"]
            totals["capsule"] += r["capsule"]
            stain = r["slide"].split("/")[-1]
            per_stain[stain] = per_stain.get(stain, 0) + r["kept"]

    print("\n" + "=" * 62)
    print(f"TOTAL: {totals['kept']:,} patches with tissue "
          f"out of {totals['total']:,} raw "
          f"({100.0 * totals['kept'] / max(totals['total'], 1):.1f}%)")
    print(f"  capsule patches left out: {totals['capsule']:,}")
    for stain in STAIN_LABELS:
        if stain in per_stain:
            print(f"  {stain:>5}: {per_stain[stain]:,}")


if __name__ == "__main__":
    main()
