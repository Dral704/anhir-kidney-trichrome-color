#!/usr/bin/env python3
"""
Macenko normalization of ANHIR's H&E patches against the KPMP reference, and
the per-slide stain directions. (Sec. 4.3)

Two parts:

  1. Direction: deconvolve each slide with its own estimated vectors and
     recompose with the reference's.
  2. Magnitude: rescale the concentrations so a high percentile (--pct)
     matches the reference's. --no-rescale skips this part.

Which component is which
------------------------
Macenko returns two directions with no labels, and getting them the wrong way
round normalizes hematoxylin against eosin, which produces a plausible-looking
image that is wrong. The assignment here is not chromatic: hematoxylin
concentrates in the darkest 3 % of pixels and eosin does not, whatever the hue,
so nuclear enrichment assigns. The angle to the tabulated vectors is reported
as a diagnostic, not used to decide, and the blue-absorption rule is used only
to break ties, when the two enrichments are within 1.2x of each other.

One function makes that decision and both passes call it; the magnitude
pre-pass and the writing loop must not label components separately.

Usage
-----
    python 07_normalize_he.py --dry-run     # vectors and assignment, no writing
    python 07_normalize_he.py
    python 07_normalize_he.py --no-rescale  # direction only, no magnitude

Output
------
  patches/normalized_he/<patient>/HE/*.png      normalized patches
  patches/normalized_he/qc/<patient>_qc.png     original | normalized
  data/measurements/vectors_he.json             vectors, percentiles, angles
"""

import argparse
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
DEFAULT_DST = _ROOT / "patches" / "normalized_he"
# The chromatic reference, measured on KPMP. See 02_reference_kpmp.py.
REF_KPMP = _ROOT / "data" / "kpmp" / "reference_kpmp.json"
# Where the measurement goes. It ships with the repository.
VECTORS_JSON = _ROOT / "data" / "measurements" / "vectors_he.json"

# Tabulated H&E vectors (Ruifrok and Johnston, 2001), RGB order.
# Used only to propose which of the two estimates is which, never as
# normalization vectors: these slides do not match them. And see the module
# docstring: proposing by tabulated values FAILED on the real data, so the
# nuclei decide and these are kept as a diagnostic.
REF_HEMA = np.array([0.650, 0.704, 0.286])
REF_EOSI = np.array([0.072, 0.990, 0.105])

TISSUE_OD = 0.25      # minimum total OD for a pixel to count as tissue
BETA = 0.15           # minimum OD for vector estimation
ALPHA = 1.0           # percentil angular (Macenko)
PCT = 99.0            # concentration percentile equalized when rescaling
SAMPLE_SLIDES = 200   # patches sampled per slide for the estimate
ANG_WARN = 35.0       # warn if the assignment lands far from the tabulated values


def to_od(bgr):
    rgb = bgr[:, :, ::-1].astype(np.float64)
    return -np.log10(np.clip(rgb, 1, 255) / 255.0)


def angle(v1, v2):
    return float(np.degrees(np.arccos(np.clip(abs(np.dot(v1, v2)), -1, 1))))


def macenko(od_px, beta=BETA, alpha=ALPHA):
    """Two stain directions, unlabelled. Who is who is decided elsewhere."""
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
    return v1, v2, float(S[1] / S[0])


def cargar_referencia_kpmp(ruta=REF_KPMP):
    """Hematoxylin and eosin measured on KPMP's H&E slides.

    Produced by 02_reference_kpmp.py, averaging 26 clinical-pathology slides out
    of 30: three have no locatable stained tissue once the achromatic-tile
    filter has run, and one fails the nuclear test. Which is which comes already
    verified there, by the same physical criterion this script uses: the densest
    pixels must
    que cargar en hematoxilina.
    """
    ruta = Path(ruta)
    if not ruta.exists():
        sys.exit(f"{ruta} does not exist.\n"
                 f"Generate it with:\n"
                 f"  python 02_reference_kpmp.py")
    b = json.loads(ruta.read_text(encoding="utf-8"))["referencia"].get("HE")
    if not b:
        sys.exit(f"{ruta} does not contain the HE reference")
    h = np.array(b["hematoxilina"]["od"], float)
    e = np.array(b["eosina"]["od"], float)
    return h / np.linalg.norm(h), e / np.linalg.norm(e), b


def asignar_por_nucleos(files, v1, v2):
    """Label the two components by the nuclear test, not by color.

    Returns (hematoxylin, eosin, enrichments, swapped), or None when it could
    not be measured. The only place that decides who is who: the magnitude
    pre-pass and the writing loop must share this one decision, or the
    magnitude is measured on one component and applied to the other.
    """
    en01 = enriquecimiento_nuclear(files, np.stack([v1, v2], axis=1))
    if en01 is None:
        return None
    invertido = bool(en01[1] > en01[0])
    h, e = (v2, v1) if invertido else (v1, v2)
    en = en01[::-1] if invertido else en01
    return h, e, en, invertido


def asignar_a_ref(v1, v2, h_ref, e_ref):
    """Label a slide's components against the reference's, not against
    Ruifrok's tabulated values: a slide shifted to lavender resembles those so
    little that the minimum-angle permutation comes out backwards.

    Returns (hematoxylin, eosin, ang_h, ang_e, swapped).
    """
    directa = angle(v1, h_ref) + angle(v2, e_ref)
    cruzada = angle(v2, h_ref) + angle(v1, e_ref)
    if directa <= cruzada:
        return v1, v2, angle(v1, h_ref), angle(v2, e_ref), False
    return v2, v1, angle(v2, h_ref), angle(v1, e_ref), True


def enriquecimiento_nuclear(files, M, n=60):
    """Test of the assignment that does not depend on color.

    Nucleus = the 3 % darkest pixels of each patch. Returns the median
    enrichment of each component, its concentration in nuclei over its
    concentration in tissue. Hematoxylin concentrates there and eosin does
    not, so if the "eosin" one is the larger, the assignment is crossed.
    """
    step = max(len(files) // n, 1)
    ratios = []
    for f in files[::step]:
        im = cv2.imread(str(f), cv2.IMREAD_COLOR)
        if im is None:
            continue
        C = concentraciones(to_od(im), M).reshape(2, -1)
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).ravel()
        nuc, tej = g <= np.percentile(g, 3), g < 220
        if nuc.sum() < 50 or tej.sum() < 500:
            continue
        ratios.append([C[k][nuc].mean() / max(C[k][tej].mean(), 1e-6) for k in (0, 1)])
    if not ratios:
        return None
    return np.median(np.array(ratios), axis=0)


def concentraciones(od, M):
    H, W, _ = od.shape
    C = np.linalg.pinv(M) @ od.reshape(-1, 3).T
    return np.clip(C, 0, None).reshape(2, H, W)


def collect(src, stain):
    """{patient: [paths of patches of that stain]}"""
    grupos = {}
    for d in sorted(Path(src).glob(f"*/{stain}")):
        fs = sorted(d.glob("*.png"))
        if fs:
            grupos[d.parts[-2]] = fs
    return grupos


def muestrear_od(files, n=SAMPLE_SLIDES, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(files), min(len(files), n), replace=False)
    px = []
    for i in sorted(idx):
        im = cv2.imread(str(files[i]), cv2.IMREAD_COLOR)
        if im is None:
            continue
        o = to_od(im)
        px.append(o[o.sum(axis=2) > TISSUE_OD].reshape(-1, 3))
    return np.concatenate(px) if px else None


def percentiles_conc(files, M, pct=PCT, n=SAMPLE_SLIDES, seed=1):
    """High percentile of each channel's concentration, over tissue."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(files), min(len(files), n), replace=False)
    acc = [[], []]
    for i in sorted(idx):
        im = cv2.imread(str(files[i]), cv2.IMREAD_COLOR)
        if im is None:
            continue
        od = to_od(im)
        t = od.sum(axis=2) > TISSUE_OD
        if t.sum() < 100:
            continue
        C = concentraciones(od, M)
        for kk in (0, 1):
            acc[kk].append(C[kk][t].astype(np.float32))
    if not acc[0]:
        return None
    return np.array([np.percentile(np.concatenate(a), pct) for a in acc])


def normalizar(img, M_src, M_ref, esc=None):
    od = to_od(img)
    C = concentraciones(od, M_src)
    if esc is not None:
        C = C * esc[:, None, None]
    od2 = (M_ref @ C.reshape(2, -1)).T.reshape(img.shape)
    return np.clip(255 * 10 ** (-od2), 0, 255).astype(np.uint8)[:, :, ::-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(DEFAULT_SRC))
    ap.add_argument("--dst", default=str(DEFAULT_DST))
    ap.add_argument("--stain", default="HE")
    ap.add_argument("--reference-json", default=str(REF_KPMP),
                    help="the measured KPMP reference, which is the target")
    ap.add_argument("--rescale-ref", default="pooled",
                    help="target magnitude: 'pooled' = median of ANHIR's "
                         "slides (default), or the name of one slide")
    ap.add_argument("--pct", type=float, default=PCT)
    ap.add_argument("--no-rescale", dest="rescale", action="store_false", default=True,
                    help="normalize direction only, not magnitude")
    ap.add_argument("--qc", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    grupos = collect(args.src, args.stain)
    if not grupos:
        sys.exit(f"No {args.stain} patches found in {args.src}")

    # --- the reference ---
    # It is always the external one. Normalizing to an ANHIR slide was the
    # earlier behavior and it is gone: the best slide of the batch still
    # carries the batch's defects, and it was also what made the assignment
    # fail, since matching by angle against a reference that shares the defect
    # cannot detect a crossed assignment. The article normalizes to KPMP.
    h_ref, e_ref, b = cargar_referencia_kpmp(args.reference_json)
    M_ref = np.stack([h_ref, e_ref], axis=1)
    ah, ae = angle(h_ref, REF_HEMA), angle(e_ref, REF_EOSI)
    print(f"KPMP reference ({b['n_laminas']} clinical-pathology H&E slides)")
    print(f"  hematoxylin {h_ref.round(3)}   angle to tabulated {ah:5.1f}"
          f"   between-slide dispersion {b['hematoxilina']['desv_media_grados']:.1f}"
          f" (max {b['hematoxilina']['desv_max_grados']:.1f})")
    print(f"  eosin        {e_ref.round(3)}   angle to tabulated {ae:5.1f}"
          f"   between-slide dispersion {b['eosina']['desv_media_grados']:.1f}"
          f" (max {b['eosina']['desv_max_grados']:.1f})")
    print(f"  separation between components: {angle(h_ref, e_ref):.1f}   cond {b['cond']:.2f}")
    print("  assignment verified at source: dense pixels load on hematoxylin")
    if max(ah, ae) > ANG_WARN:
        print(f"  [WARNING] the assignment lands far from the tabulated vectors "
              f"({max(ah, ae):.1f}°): check that the hematoxylin channel "
              f"marks the nuclei", file=sys.stderr)
    # --- target magnitude ---
    # The direction is set by the reference; the magnitude cannot come from
    # KPMP, because its concentrations are expressed in its own vector basis
    # and are not comparable with ANHIR's. What does make sense is to equalize
    # magnitude between ANHIR's slides, which is where the batch effect shows.
    # With an internal reference the earlier behavior is preserved: the
    # magnitude is that slide's.
    pc_ref = None
    if args.rescale:
        pcs = {}
        for pat, fs in grupos.items():
            od_p = muestrear_od(fs)
            est_p = macenko(od_p) if od_p is not None else None
            if not est_p:
                continue
            asg = asignar_por_nucleos(fs, est_p[0], est_p[1])
            if asg is None:
                continue
            h_p, e_p = asg[0], asg[1]
            pc = percentiles_conc(fs, np.stack([h_p, e_p], axis=1), args.pct)
            if pc is not None:
                pcs[pat] = pc
        if not pcs:
            sys.exit("Could not measure the magnitude of any slide")
        if args.rescale_ref == "pooled":
            pc_ref = np.median(np.stack(list(pcs.values())), axis=0)
        elif args.rescale_ref in pcs:
            pc_ref = pcs[args.rescale_ref]
        else:
            sys.exit(f"--rescale-ref '{args.rescale_ref}' is neither 'pooled' "
                     f"nor a measured slide ({', '.join(sorted(pcs))})")
        print(f"  target magnitude ({args.rescale_ref}), percentile "
              f"{args.pct:g}: {pc_ref.round(3)}")
    print()

    dst = Path(args.dst)
    meta = {"referencia": "kpmp", "stain": args.stain,
            "pct": args.pct, "rescale": args.rescale,
            "hematoxilina_ref": list(map(float, h_ref)),
            "eosina_ref": list(map(float, e_ref)),
            "percentiles_ref": None if pc_ref is None else list(map(float, pc_ref)),
            "rescale_ref": args.rescale_ref if args.rescale else None,
            "laminas": {}}

    for pat, files in grupos.items():
        od = muestrear_od(files)
        est = macenko(od) if od is not None else None
        if not est:
            print(f"  [warning] {pat}: estimation failed, skipped", file=sys.stderr)
            continue
        # The nuclei assign, not the angle: angular proximity to an external
        # reference picks the wrong component on a slide whose basis is
        # rotated, which is every slide this script is for.
        asg = asignar_por_nucleos(files, est[0], est[1])
        print(f"{pat}: {len(files):,} patches")
        if asg is None:
            print(f"  [ERROR] {pat}: could not measure the nuclear enrichment. "
                  f"The slide is SKIPPED.", file=sys.stderr)
            continue
        h, e, en, invertido = asg
        M = np.stack([h, e], axis=1)
        a1, a2 = angle(h, h_ref), angle(e, e_ref)
        print(f"  hematoxylin {h.round(3)} ({a1:4.1f} to ref) | "
              f"eosin {e.round(3)} ({a2:4.1f} to ref)"
              f"{'  [Macenko order swapped]' if invertido else ''}")
        if en[0] <= en[1] * 1.2:
            # Tie: both components are equally enriched in the nuclei, so
            # there is nothing to decide with, and a crossed slide produces
            # plausible but incorrect images. Nothing is written.
            print(f"  [ERROR] {pat}: the nuclear test does not distinguish the "
                  f"components (x{en[0]:.2f} vs x{en[1]:.2f}). The slide is SKIPPED.",
                  file=sys.stderr)
            continue
        print(f"  nuclei: hematoxylin x{en[0]:.2f} | eosin x{en[1]:.2f}  (this assigns)")
        if max(a1, a2) > ANG_WARN:
            print(f"  [WARNING] {pat} departs {max(a1,a2):.1f}° from the reference", file=sys.stderr)

        esc = None
        if args.rescale:
            pc = percentiles_conc(files, M, args.pct)
            if pc is not None:
                esc = pc_ref / np.clip(pc, 1e-6, None)
                print(f"  percentiles {pc.round(3)}  ->  factors {esc.round(3)}")

        meta["laminas"][pat] = {
            "hematoxilina": list(map(float, h)), "eosina": list(map(float, e)),
            "ang_hematoxilina_a_ref": a1, "ang_eosina_a_ref": a2,
            "orden_invertido": bool(invertido),
            "enriquecimiento_nuclear": list(map(float, en)),
            "separacion_deg": angle(h, e), "sigma_ratio": est[2],
            "factores_escala": None if esc is None else list(map(float, esc)),
            "n_parches": len(files),
        }

        if args.dry_run:
            continue

        out_dir = dst / pat / args.stain
        out_dir.mkdir(parents=True, exist_ok=True)
        qc = []
        for j, f in enumerate(files):
            im = cv2.imread(str(f), cv2.IMREAD_COLOR)
            if im is None:
                continue
            out = normalizar(im, M, M_ref, esc)
            cv2.imwrite(str(out_dir / f.name), out)
            if len(qc) < args.qc:
                qc.append(np.hstack([im, out]))
            if (j + 1) % 2000 == 0:
                print(f"    {j+1:,}/{len(files):,}")
        if qc:
            (dst / "qc").mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dst / "qc" / f"{pat}_qc.png"), np.vstack(qc))

    if args.dry_run:
        print("\n(DRY RUN: nothing was written)")
        return

    dst.mkdir(parents=True, exist_ok=True)
    VECTORS_JSON.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nOutput in {dst}")


if __name__ == "__main__":
    main()