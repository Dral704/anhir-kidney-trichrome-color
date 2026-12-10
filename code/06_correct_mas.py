#!/usr/bin/env python3
"""
ANHIR's MAS patches re-expressed as a conventional Masson trichrome, and the
collagen concentration measured. (Sec. 3.7, Sec. 4.8)

Each patch is deconvolved with the measured slide directions and recomposed
with conventional trichrome targets:

  collagen   -> aniline blue
  cytoplasm  -> Biebrich scarlet
  nuclei     -> dark violet

The two compartments are separated by different mechanisms. Collagen has a
spectral direction of its own and is separated by deconvolution. Nuclei share
a direction with cytoplasm and differ only in magnitude, so a third vector
would drive the condition number to 80-140; they are separated instead by a
concentration threshold, applied with a sigmoid transition rather than a
binary cut, to avoid hard edges and haloes.

The threshold is computed once per slide over the pooled histogram of all its
patches. Per patch it would impose a fixed nuclear fraction whatever the
content and darken the dense cytoplasm of tubule-rich patches.

Magnitudes are rescaled per slide to a common high percentile (--pct), which
is the magnitude half of a full Macenko normalization. --no-rescale skips it.

Reading the output
------------------
Quantify from the concentration map, the collagen_mean column of the CSV, and
never from the recolored image.

The recoloring adds no information. Where the separation fails, the error is
shown in a different color and looks more certain than it is, so reviewing
the QC images the script writes is part of running it.

Usage
-----
    # estimate vectors and thresholds, write no images
    python 06_correct_mas.py --dry-run

    # measure only, no recoloring
    python 06_correct_mas.py --only-quantify

    # correct
    python 06_correct_mas.py

    # with vectors estimated per slide instead of the reference ones
    python 06_correct_mas.py --estimate-vectors

Output
------
  patches/corrected/<patient>/MAS/*.png            corrected patches
  patches/corrected/qc/<patient>_qc.png            visual control, before/after
  data/measurements/collagen_concentration.csv     concentration per patch
  data/measurements/vectors_mas.json               vectors and thresholds used
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

# --- default paths: this repository's own layout -------------------------
# Resolved from where this file sits, so a clone works wherever it is put
# and nothing outside the repository is searched for. Every one of them is
# also a flag: point the script anywhere else without editing it.
_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SRC = _ROOT / "patches" / "original"
DEFAULT_DST = _ROOT / "patches" / "corrected"
# The chromatic reference, measured on KPMP. See 02_reference_kpmp.py.
REF_KPMP = _ROOT / "data" / "kpmp" / "reference_kpmp.json"
# Where the measurements go. Both ship with the repository.
VECTORS_JSON = _ROOT / "data" / "measurements" / "vectors_mas.json"
CONCENTRATIONS_CSV = _ROOT / "data" / "measurements" / "collagen_concentration.csv"

# Source vectors, measured on ANHIR's slides (optical density, RGB order),
# over the 46 anchors of data/anchors/regions.csv. See 04_collagen_anchors.py.
#
# Do not replace them with KPMP's: these describe ANHIR's staining, which is a
# different batch. Only the target comes from KPMP.
V_COLLAGEN = np.array([0.307, 0.645, 0.700])
V_CYTO     = np.array([0.488, 0.818, 0.305])

TISSUE_OD = 0.25        # minimum total OD for a pixel to count as tissue
NUC_PCT   = 88.0        # concentration percentile that separates nuclei
PCT_ESC   = 99.0        # concentration percentile equalized across slides when rescaling
SOFT      = 0.15        # width of the sigmoid transition, relative to the threshold
BETA      = 0.15        # minimum OD for vector estimation
ALPHA     = 1.0         # percentil angular (Macenko)


# ---------------------------------------------------------------------------
# The target is always the measured KPMP reference: 30 clinical trichromes at
# the same effective resolution as the source vectors.
def cargar_referencia_kpmp(ruta=REF_KPMP):
    """Target vectors measured on KPMP's TRI slides.

    02_reference_kpmp.py produces them. If the file is missing, this says how
    to generate it instead of falling back silently to the invented colors,
    which would produce a different output without warning.
    """
    ruta = Path(ruta)
    if not ruta.exists():
        sys.exit(f"{ruta} does not exist.\n"
                 f"Generate it with:\n"
                 f"  python code/02_reference_kpmp.py")
    d = json.loads(ruta.read_text(encoding="utf-8"))
    b = d["referencia"].get("TRI")
    if not b:
        sys.exit(f"{ruta} does not contain the TRI reference")
    t_col = np.array(b["colageno"]["od"], float)
    t_cyt = np.array(b["citoplasma"]["od"], float)
    t_nuc = np.array(b["nucleos"]["od"], float) if "nucleos" in b else t_cyt
    return (t_col / np.linalg.norm(t_col), t_cyt / np.linalg.norm(t_cyt),
            t_nuc / np.linalg.norm(t_nuc), b)


def to_od(bgr):
    rgb = bgr[:, :, ::-1].astype(np.float64)
    return -np.log10(np.clip(rgb, 1, 255) / 255.0)


def spread_od(files, n_patches=200, seed=0):
    """Singular value ratios of a slide's tissue OD cloud, after centring.

    Returns (sigma2/sigma1, sigma3/sigma1, pixels used), or (None, None, 0)
    when no patch could be read.
    """
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(files), min(len(files), n_patches), replace=False)
    px = []
    for i in sorted(idx):
        im = cv2.imread(str(files[i]), cv2.IMREAD_COLOR)
        if im is None:
            continue
        o = to_od(im)
        px.append(o[o.sum(axis=2) > TISSUE_OD].reshape(-1, 3))
    if not px:
        return None, None, 0
    X = np.concatenate(px)
    if len(X) < 3:
        return None, None, len(X)
    s = np.linalg.svd(X - X.mean(axis=0), compute_uv=False)
    return float(s[1] / s[0]), float(s[2] / s[0]), int(len(X))


def concentrations(od, v1, v2):
    """C = pinv([v1 v2]) @ OD. Returns (C_collagen, C_cytoplasm).

    The two-stain least-squares form; the residual is exactly the pixel's
    out-of-plane component.
    """
    H, W, _ = od.shape
    M = np.stack([v1, v2], axis=1)
    C = np.clip(np.linalg.pinv(M) @ od.reshape(-1, 3).T, 0, None)
    return C[0].reshape(H, W), C[1].reshape(H, W)


def angle(v1, v2):
    return float(np.degrees(np.arccos(np.clip(abs(np.dot(v1, v2)), -1, 1))))


def macenko(od_px, beta=BETA, alpha=ALPHA):
    """Estimate two stain vectors from a set of pixels in OD."""
    od = od_px[(od_px > beta).any(axis=1)]
    if od.shape[0] < 1000:
        return None
    _, S, Vt = np.linalg.svd(od, full_matrices=False)
    plane = Vt[:2].T.copy()
    if float((od @ plane[:, 0]).mean()) < 0:
        plane[:, 0] = -plane[:, 0]
    proj = od @ plane
    phi = np.arctan2(proj[:, 1], proj[:, 0])
    lo, hi = np.percentile(phi, alpha), np.percentile(phi, 100 - alpha)
    v1 = plane @ np.array([np.cos(lo), np.sin(lo)])
    v2 = plane @ np.array([np.cos(hi), np.sin(hi)])
    v1 = (v1 if v1.sum() > 0 else -v1) / np.linalg.norm(v1)
    v2 = (v2 if v2.sum() > 0 else -v2) / np.linalg.norm(v2)
    if v1[2] < v2[2]:                    # collagen absorbs more blue
        v1, v2 = v2, v1
    return v1, v2, float(S[1] / S[0])


# ---------------------------------------------------------------------------
def collect(src):
    """{patient: [paths of MAS patches]}"""
    groups = {}
    for d in sorted(Path(src).glob("*/MAS")):
        files = sorted(d.glob("*.png"))
        if files:
            groups[d.parts[-2]] = files
    return groups


def pass1(files, v_col, v_cyt, nuc_pct=NUC_PCT, sample_max=400, seed=0):
    """First pass: the per-slide nuclear threshold.

    Pools the cytoplasm concentrations of a sample of patches and takes
    the NUC_PCT percentile. Doing it per slide rather than per patch avoids
    imposing a constant nuclear fraction on patches of very different content.
    """
    rng = np.random.default_rng(seed)
    idx = (rng.choice(len(files), sample_max, replace=False)
           if len(files) > sample_max else np.arange(len(files)))
    acc = []
    for i in sorted(idx):
        img = cv2.imread(str(files[i]), cv2.IMREAD_COLOR)
        if img is None:
            continue
        od = to_od(img)
        tissue = od.sum(axis=2) > TISSUE_OD
        if tissue.sum() < 100:
            continue
        _, ccyt = concentrations(od, v_col, v_cyt)
        acc.append(ccyt[tissue].astype(np.float32))
    if not acc:
        return None
    return float(np.percentile(np.concatenate(acc), nuc_pct))


def percentiles_conc(files, v_col, v_cyt, pct=PCT_ESC, sample_max=200, seed=1):
    """High percentile of collagen and cytoplasm concentration, over tissue.

    The magnitude of the staining on each slide, equalized across slides by
    --pct. Note that rescaling erases real severity differences between
    patients along with the staining ones; the two cannot be separated here.
    """
    rng = np.random.default_rng(seed)
    idx = (rng.choice(len(files), sample_max, replace=False)
           if len(files) > sample_max else np.arange(len(files)))
    acc = [[], []]
    for i in sorted(idx):
        img = cv2.imread(str(files[i]), cv2.IMREAD_COLOR)
        if img is None:
            continue
        od = to_od(img)
        tissue = od.sum(axis=2) > TISSUE_OD
        if tissue.sum() < 100:
            continue
        ccol, ccyt = concentrations(od, v_col, v_cyt)
        acc[0].append(ccol[tissue].astype(np.float32))
        acc[1].append(ccyt[tissue].astype(np.float32))
    if not acc[0]:
        return None
    return np.array([np.percentile(np.concatenate(a), pct) for a in acc])


def recolor(img, v_col, v_cyt, thr, t_col=None, t_cyt=None, t_nuc=None, esc=None):
    """Returns (recolored image, collagen map, tissue, nuclear fraction).

    esc = factors (collagen, cytoplasm) to equalize magnitude across slides.
    They are applied after separating the nuclei: the threshold `thr` was
    measured on unscaled concentrations, so what counts as a nucleus does not
    change. The collagen map returned is the unscaled one, the raw measurement.
    """
    od = to_od(img)
    ccol, ccyt = concentrations(od, v_col, v_cyt)
    w = 1.0 / (1.0 + np.exp(-(ccyt - thr) / (SOFT * thr)))     # nuclear weight
    tgt = (1 - w)[..., None] * t_cyt + w[..., None] * t_nuc
    tgt /= np.linalg.norm(tgt, axis=2, keepdims=True)
    ecol, ecyt = (1.0, 1.0) if esc is None else (float(esc[0]), float(esc[1]))
    od2 = (ecol * ccol)[..., None] * t_col + (ecyt * ccyt)[..., None] * tgt
    out = np.clip(255 * 10 ** (-od2), 0, 255).astype(np.uint8)[:, :, ::-1]
    tissue = od.sum(axis=2) > TISSUE_OD
    frac = float((w > 0.5)[tissue].mean()) if tissue.any() else 0.0
    return out, ccol, tissue, frac


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(DEFAULT_SRC))
    ap.add_argument("--dst", default=str(DEFAULT_DST))
    ap.add_argument("--nuc-pct", type=float, default=NUC_PCT,
                    help=f"percentile that separates nuclei (default: {NUC_PCT})")
    ap.add_argument("--estimate-vectors", action="store_true",
                    help="estimate the vectors per slide instead of using the reference ones")
    ap.add_argument("--reference-json", default=str(REF_KPMP),
                    help="the measured KPMP reference, which is the target")
    ap.add_argument("--only-quantify", action="store_true",
                    help="only the concentration CSV, without recoloring")
    ap.add_argument("--dry-run", action="store_true",
                    help="compute vectors and thresholds, write no images")
    ap.add_argument("--qc", type=int, default=3, help="visual-control patches per slide")
    ap.add_argument("--no-rescale", dest="rescale", action="store_false", default=True,
                    help="normalize direction only, without equalizing magnitude across slides")
    ap.add_argument("--rescale-ref", default="pooled",
                    help="target magnitude: 'pooled' = median of all slides "
                         "(default; in MAS no slide is well stained), or a patient id")
    ap.add_argument("--pct", type=float, default=PCT_ESC,
                    help=f"concentration percentile that gets equalized (default: {PCT_ESC})")
    args = ap.parse_args()

    nuc_pct = args.nuc_pct

    groups = collect(args.src)
    if not groups:
        sys.exit(f"No MAS patches found in {args.src}")

    # --- target vectors ---
    t_col, t_cyt, t_nuc, b = cargar_referencia_kpmp(args.reference_json)
    print(f"KPMP reference: {b['n_laminas']} TRI slides, separation "
          f"{b['separacion_grados']:.1f}, cond {b['cond']:.2f}")
    print(f"  between-slide dispersion: collagen {b['colageno']['desv_media_grados']:.1f} "
          f"(max {b['colageno']['desv_max_grados']:.1f}), "
          f"cytoplasm {b['citoplasma']['desv_media_grados']:.1f} "
          f"(max {b['citoplasma']['desv_max_grados']:.1f})")
    print(f"Target vectors: collagen {t_col.round(3)} | "
          f"cytoplasm {t_cyt.round(3)} | nuclei {t_nuc.round(3)}\n")

    dst = Path(args.dst)
    meta, rows = {}, []

    # ---- PASS 1: vectors, threshold and magnitude of each slide -------------
    # All slides must be seen before any is written, because the target
    # magnitude ('pooled') depends on the whole set.
    prep = {}
    for pat, files in groups.items():
        print(f"{pat}: {len(files):,} patches")
        v_col, v_cyt, ratio = V_COLLAGEN, V_CYTO, None

        # Measured from the OD cloud, so it does not depend on which basis the
        # deconvolution below uses.
        s_ratio, s3_ratio, n_px = spread_od(files)
        if s_ratio is not None:
            print(f"  OD cloud: sigma2/sigma1 {s_ratio:.4f}, "
                  f"sigma3/sigma1 {s3_ratio:.4f}, over {n_px:,} tissue pixels")

        if args.estimate_vectors:
            rng = np.random.default_rng(0)
            idx = rng.choice(len(files), min(len(files), 200), replace=False)
            px = []
            for i in sorted(idx):
                im = cv2.imread(str(files[i]), cv2.IMREAD_COLOR)
                if im is None:
                    continue
                o = to_od(im)
                px.append(o[o.sum(axis=2) > TISSUE_OD].reshape(-1, 3))
            est = macenko(np.concatenate(px)) if px else None
            if est:
                v_col, v_cyt, ratio = est
                print(f"  estimated vectors: collagen {v_col.round(3)} "
                      f"cytoplasm {v_cyt.round(3)}")
            else:
                print("  [warning] estimation failed; the reference vectors are used",
                      file=sys.stderr)

        print(f"  collagen-cytoplasm angle: {angle(v_col, v_cyt):.1f}"
              + (f" | sigma2/sigma1 {ratio:.3f}" if ratio else ""))

        thr = pass1(files, v_col, v_cyt, nuc_pct)
        if thr is None:
            print("  [warning] not enough tissue, skipped", file=sys.stderr)
            continue
        print(f"  nuclear threshold (p{nuc_pct:g} per slide): {thr:.3f}")
        pc = percentiles_conc(files, v_col, v_cyt, args.pct) if args.rescale else None
        if pc is not None:
            print(f"  concentration percentile {args.pct:g}: collagen {pc[0]:.3f} | cytoplasm {pc[1]:.3f}")
        prep[pat] = (files, v_col, v_cyt, ratio, thr, pc)

    # ---- target magnitude ---------------------------------------------------
    pc_ref = None
    if args.rescale:
        pcs = {pat: v[5] for pat, v in prep.items() if v[5] is not None}
        if args.rescale_ref == "pooled":
            pc_ref = np.median(np.stack(list(pcs.values())), axis=0)
        elif args.rescale_ref in pcs:
            pc_ref = pcs[args.rescale_ref]
        else:
            sys.exit(f"--rescale-ref '{args.rescale_ref}' is neither 'pooled' nor a patient with patches")
        print(f"\nTarget magnitude ({args.rescale_ref}): collagen {pc_ref[0]:.3f} | "
              f"cytoplasm {pc_ref[1]:.3f}")
        for pat, v in prep.items():
            if v[5] is not None:
                e = pc_ref / np.clip(v[5], 1e-6, None)
                print(f"  {pat}: factors collagen x{e[0]:.3f} | cytoplasm x{e[1]:.3f}")
        print()

    # ---- PASS 2: recolor and measure ---------------------------------------
    for pat, (files, v_col, v_cyt, ratio, thr, pc) in prep.items():
        esc = (pc_ref / np.clip(pc, 1e-6, None)) if (pc_ref is not None and pc is not None) else None
        if not args.dry_run:
            print(f"{pat}: writing {len(files):,} patches")

        meta[pat] = {
            "v_collagen": list(map(float, v_col)),
            "v_cytoplasm": list(map(float, v_cyt)),
            "angle_deg": angle(v_col, v_cyt),
            "sigma_ratio": ratio,
            # from spread_od, not from the deconvolution basis
            "sigma2_sigma1": s_ratio,
            "sigma3_sigma1": s3_ratio,
            "n_px_cloud": n_px,
            "nuclei_threshold": thr,
            "nuclei_percentile": nuc_pct,
            "target_collagen": list(map(float, t_col)),
            "target_cytoplasm": list(map(float, t_cyt)),
            "n_patches": len(files),
            "rescale_percentile": args.pct if args.rescale else None,
            "percentiles": None if pc is None else list(map(float, pc)),
            "rescale_target": None if pc_ref is None else list(map(float, pc_ref)),
            "rescale_ref": args.rescale_ref if args.rescale else None,
            "scale_factors": None if esc is None else list(map(float, esc)),
        }
        if args.dry_run:
            continue

        escribe = not (args.dry_run or args.only_quantify)
        out_dir = dst / pat / "MAS"
        if escribe:
            out_dir.mkdir(parents=True, exist_ok=True)

        qc, fracs = [], []
        for k, f in enumerate(files):
            img = cv2.imread(str(f), cv2.IMREAD_COLOR)
            if img is None:
                continue
            out, ccol, tissue, frac = recolor(img, v_col, v_cyt, thr,
                                              t_col, t_cyt, t_nuc, esc)
            fracs.append(frac)
            n_t = int(tissue.sum())
            rows.append({
                "patch": f.name, "patient": pat,
                "tissue_px": n_t,
                # Mean over tissue: a patch with a lot of background does not
                # dilute the measurement. Unlike an area fraction, this needs
                # no threshold.
                "collagen_mean": round(float(ccol[tissue].mean()) if n_t else 0.0, 6),
                "collagen_p90": round(float(np.percentile(ccol[tissue], 90)) if n_t else 0.0, 6),
                # Same measurement after equalizing magnitude across slides.
                # The factor is constant within a slide, so the order inside a
                # slide does not change - which is why both columns give the
                # same within-slide percentile rank.
                "collagen_mean_rescaled": round(float(ccol[tissue].mean()) * (1.0 if esc is None else float(esc[0])) if n_t else 0.0, 6),
                "nuclei_frac": round(frac, 4),
            })
            if escribe:
                cv2.imwrite(str(out_dir / f.name), out)
                if len(qc) < args.qc and n_t > 0.5 * img.shape[0] * img.shape[1]:
                    qc.append(np.hstack([img, out]))
            if (k + 1) % 2000 == 0:
                print(f"    {k+1:,}/{len(files):,}")

        if fracs:
            print(f"  nuclei: {100*np.mean(fracs):.1f}% of tissue (mean)")
        if qc and escribe:
            (dst / "qc").mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dst / "qc" / f"{pat}_qc.png"), np.vstack(qc))

    if args.dry_run:
        print("\n(DRY RUN: nothing was written)")
        return

    dst.mkdir(parents=True, exist_ok=True)
    # The measurements go where the repository keeps measurements, not beside
    # the images: one location, so the two copies cannot drift apart.
    VECTORS_JSON.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if rows:
        with open(CONCENTRATIONS_CSV, "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
        c = np.array([r["collagen_mean"] for r in rows])
        print(f"\nCollagen concentration (n={len(c):,})")
        print(f"  media {c.mean():.4f} | mediana {np.median(c):.4f} "
              f"| min {c.min():.4f} | max {c.max():.4f}")
        for p in (10, 25, 50, 75, 90):
            print(f"  p{p:<2} = {np.percentile(c, p):.4f}")
        print(f"  range p10-p90 = {np.percentile(c,90)-np.percentile(c,10):.4f}"
              "   <- the gradient available for grading severity")

    print(f"\nOutput in {dst}")


if __name__ == "__main__":
    main()