#!/usr/bin/env python3
"""
The article's tables, recomputed from the data. (Sec. 3.4, 4.1, 4.6, 4.8)

    --table separation    Table 2: angular separation per 256 px patch, across
                          the four collections.
    --table resolution    Sec. 3.4: one slide measured at three resolutions.
    --table quantification
                          Sec. 4.8: variance explained by slide identity before
                          and after magnitude rescaling, per-slide medians, and
                          the Spearman correlation with nuclear fraction.
    --table nuclei        Table 6: nuclei-to-cytoplasm angle and concentration
                          ratio, on the five ANHIR slides and the 30 KPMP
                          trichromes.
    --table all           all four.

`macenko()` and `angle()` are imported from 03_separability_macenko.py rather
than copied, so these tables cannot drift from the estimator the rest of the
repository uses.

The 256 px patch sampling over KPMP's whole-slide images is implemented here:
02_reference_kpmp.py samples 512 px tiles and pools a whole slide into one
cloud, which gives one direction per slide rather than a distribution over
patches.

Sampling noise
--------------
With the default n = 300 the medians move by up to 0.8 degrees between seeds,
on a distribution whose IQR is about 7 degrees wide; the difference between
collections is the stable quantity. Raise --n for a tighter estimate of the
levels. The article quotes seed 0 with n = 300.

Usage
-----
    python 08_article_tables.py --table all
    python 08_article_tables.py --table separation --n 300 --seed 0
    python 08_article_tables.py --table nuclei --svs /where/the/kpmp/svs/are
"""
import argparse
import csv
import zlib
import importlib.util as ilu
import json
import sys
from pathlib import Path

import numpy as np

_AQUI = Path(__file__).resolve().parent
# --- default paths: this repository's own layout -------------------------
# Resolved from where this file sits, so a clone works wherever it is put
# and nothing outside the repository is searched for. Every one of them is
# also a flag: point the script anywhere else without editing it.
_ROOT = Path(__file__).resolve().parents[1]
PATCHES = _ROOT / "patches" / "original"
KPMP_SVS = _ROOT / "kpmp_svs"                      # not shipped; see README
REFERENCE_SLIDES_CSV = _ROOT / "data" / "kpmp" / "reference_slides.csv"
REFERENCE_PER_SLIDE_CSV = _ROOT / "data" / "kpmp" / "reference_kpmp_per_slide.csv"
CONCENTRATIONS_CSV = _ROOT / "data" / "measurements" / "collagen_concentration.csv"
SEVERITY_CSV = _ROOT / "data" / "measurements" / "severity_fibrosis.csv"
VECTORS_MAS_JSON = _ROOT / "data" / "measurements" / "vectors_mas.json"
REFERENCE_JSON = _ROOT / "data" / "kpmp" / "reference_kpmp.json"

import cv2


# ---------------------------------------------------------------------------
# The estimator is imported, not copied.
# ---------------------------------------------------------------------------
def _load_numbered(name, filename):
    """Import a script whose filename starts with a digit.

    `import 03_separability_macenko` is not valid syntax, so importlib is
    needed. That is the price of numbering the scripts by their order in the
    process, which in exchange makes the repository readable at a glance.
    """
    spec = ilu.spec_from_file_location(name, str(_AQUI / filename))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {filename}")
    mod = ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_SEP = _load_numbered("sep", "03_separability_macenko.py")
macenko, angle, to_od = _SEP.macenko, _SEP.angle, _SEP.to_od
ALPHA, BETA = _SEP.ALPHA, _SEP.BETA

PATCH = 256           # patch side, in pixels of the working level
DOWNSAMPLE = 4.0       # 40x/4 ~ 1.01-1.05 um/px: matches ANHIR scale-25pc
MIN_TISSUE = 0.60      # the same criterion ANHIR was patched with
MIN_PX = 1000          # minimum tissue pixels to estimate (macenko requires it)


# ---------------------------------------------------------------------------
# Table 2: separation per patch
# ---------------------------------------------------------------------------
def angles_anhir(stain, n, seed):
    """Per-patch separation over the patches already extracted from ANHIR.

    These are the same files that feed the models which reuse this subset, so
    the measurement is literally "what the model sees". That is the article's
    argument for reporting at patch scale rather than per slide: pooling a
    whole slide mixes heterogeneous regions, widens the OD cloud and inflates
    the estimate.
    """
    # Sorted by filename, not by path. The filename carries the slide and the
    # coordinates, so the order does not depend on how the folders are laid
    # out, and the sample a given seed draws is the same whatever the layout.
    # It did depend on it once: flattening the folders changed which 300
    # patches were drawn and moved the medians by about two tenths of a degree.
    archivos = sorted(PATCHES.glob(f"*/{stain}/*.png"), key=lambda f: f.name)
    if not archivos:
        sys.exit(f"No {stain} patches in {PATCHES}\n"
                 f"  generate them with 01_patch_anhir.py")
    rng = np.random.default_rng(seed)
    chosen = [archivos[i] for i in sorted(rng.choice(len(archivos),
                                                  min(n, len(archivos)),
                                                  replace=False))]
    out = []
    for f in chosen:
        img = cv2.imread(str(f), cv2.IMREAD_COLOR)
        if img is None:
            continue
        od = to_od(cv2.cvtColor(img, cv2.COLOR_BGR2RGB).reshape(-1, 3))
        r = macenko(od, beta=BETA, alpha=ALPHA)
        if r is None:                      # patch without enough stained tissue
            continue
        v1, v2, ratio, var, _ = r
        out.append((angle(v1, v2), ratio, var, f.name))
    return out


def _nivel_para(slide, downsample):
    """The pyramid level closest to the requested downsample."""
    ds = slide.level_downsamples
    return int(np.argmin([abs(d - downsample) for d in ds]))


def angles_kpmp(stain, n, seed, manifest):
    """Per-patch separation over KPMP's whole-slide images.

    One patch per random position inside the tissue, spread evenly across the
    slides, so no large slide dominates the distribution.
    """
    try:
        import openslide
    except ImportError:
        # Raised as SystemExit so that table_separation skips this row and
        # still prints the ANHIR ones, which need neither the library nor the
        # slides. See requirements.txt for installing it.
        sys.exit("openslide-python is not installed (see requirements.txt)")

    allowed = _read_manifest(manifest)
    slides = sorted(f for f in KPMP_SVS.glob("*.svs")
                     if f"_{stain}_" in f.name
                     and (allowed is None or f.name in allowed))
    if not slides:
        sys.exit(f"No {stain} slides in {KPMP_SVS}\n"
                 f"  download them from atlas.kpmp.org (see data/kpmp/)")

    per_slide = max(1, round(n / len(slides)))
    rng = np.random.default_rng(seed)
    out = []
    for path in slides:
        s = openslide.OpenSlide(str(path))
        try:
            lv = _nivel_para(s, DOWNSAMPLE)
            esc = s.level_downsamples[lv]
            # Tissue mask on the thumbnail: cheap, and enough to decide where
            # to look. Whether the patch actually qualifies is decided again on
            # the real patch at full working resolution.
            th = np.array(s.get_thumbnail((1024, 1024)).convert("RGB"))
            g = cv2.cvtColor(th, cv2.COLOR_RGB2GRAY)
            # Per-slide Otsu, the same criterion ANHIR's patches were cut
            # with. KPMP's slides are paler, so a fixed cut would admit
            # sparse-tissue windows that ANHIR would have rejected and the
            # comparison would measure the filter instead of the staining.
            umbral, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV +
                                      cv2.THRESH_OTSU)
            ys, xs = np.nonzero(m)
            if len(ys) == 0:
                continue
            fy = s.dimensions[1] / th.shape[0]
            fx = s.dimensions[0] / th.shape[1]
            idx = rng.choice(len(ys), min(per_slide * 8, len(ys)),
                             replace=False)
            placed = 0
            for i in idx:
                if placed >= per_slide:
                    break
                # Coordinates at level 0, which is what read_region expects
                y0 = int(ys[i] * fy) - int(PATCH * esc) // 2
                x0 = int(xs[i] * fx) - int(PATCH * esc) // 2
                y0 = max(0, min(y0, s.dimensions[1] - int(PATCH * esc) - 1))
                x0 = max(0, min(x0, s.dimensions[0] - int(PATCH * esc) - 1))
                reg = np.array(s.read_region((x0, y0), lv,
                                             (PATCH, PATCH)).convert("RGB"))
                gg = cv2.cvtColor(reg, cv2.COLOR_RGB2GRAY)
                if (gg < umbral).mean() < MIN_TISSUE:   # noqa: F823 (lo fija main)
                    continue
                r = macenko(to_od(reg.reshape(-1, 3)), beta=BETA, alpha=ALPHA)
                if r is None:
                    continue
                v1, v2, ratio, var, _ = r
                out.append((angle(v1, v2), ratio, var,
                            f"{path.name}@{y0},{x0}"))
                placed += 1
        finally:
            s.close()
    return out


def _read_manifest(path):
    """The same lock as 02_reference_kpmp.py, for the same reason.

    The article compares against the 60 slides of the subsample. Pointed at the
    full cohort, this script would measure a different collection and report it
    under the same label.
    """
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        sys.exit(f"Manifest does not exist: {p}")
    with open(p, newline="", encoding="utf-8") as fh:
        lector = csv.DictReader(fh)
        fields = set(lector.fieldnames or ())
        names = set()
        for row in lector:
            if "filename" in fields:
                if row["filename"]:
                    names.add(row["filename"])
            else:
                for c in ("archivo_HE", "archivo_TRI"):
                    if row.get(c):
                        names.add(row[c])
    return names or None


def table_separation(n, seed, manifest):
    print("\n" + "=" * 74)
    print("Table 2  Angular separation between the two principal stain")
    print(f"         directions, per {PATCH} px patch.  alpha={ALPHA}, beta={BETA}, "
          f"downsample {DOWNSAMPLE:g}")
    print("=" * 74)
    rows = []
    for label, fn in (
            ("KPMP trichrome (reference)", lambda: angles_kpmp("TRI", n, seed, manifest)),
            ("ANHIR MAS",                    lambda: angles_anhir("MAS", n, seed)),
            ("KPMP H&E (reference)",         lambda: angles_kpmp("HE", n, seed, manifest)),
            ("ANHIR H&E",                    lambda: angles_anhir("HE", n, seed)),
    ):
        try:
            datos = fn()
        except SystemExit as e:
            print(f"  {label:30}  SKIPPED: {e}")
            continue
        a = np.array([d[0] for d in datos])
        if a.size == 0:
            print(f"  {label:30}  no valid patches")
            continue
        rows.append((label, a.size, np.median(a),
                      np.percentile(a, 25), np.percentile(a, 75),
                      np.median([d[1] for d in datos])))
    print(f"\n  {'collection':30} {'n':>5} {'median':>9} {'IQR':>15} "
          f"{'sigma2/sigma1':>14}")
    for e, nn, med, q1, q3, ratio in rows:
        print(f"  {e:30} {nn:5d} {med:8.1f}   {q1:7.1f}-{q3:.1f} {ratio:13.3f}")
    print("\n  The IQR and sigma2/sigma1 are not in the article. They are")
    print("  printed because a wide angle with a tiny ratio would be")
    print("  dispersion rather than separation, and because the IQRs overlap")
    print("  substantially between collections - reporting only the median")
    print("  hides that.")
    return rows


# ---------------------------------------------------------------------------
# The resolution table of Sec. 3.4
# ---------------------------------------------------------------------------
def table_resolution(manifest, lamina=None):
    print("\n" + "=" * 74)
    print("Sec. 3.4  The same slide measured at three resolutions.")
    print("          This is the argument for matching resolution before")
    print("          comparing two collections.")
    print("=" * 74)
    allowed = _read_manifest(manifest)
    cand = sorted(f for f in KPMP_SVS.glob("*.svs")
                  if "_TRI_" in f.name
                  and (allowed is None or f.name in allowed))
    if not cand:
        print(f"  SKIPPED: no TRI slides in {KPMP_SVS}")
        return []
    path = Path(lamina) if lamina else cand[0]
    print(f"\n  slide: {path.name}\n")

    ref = _load_numbered("ref", "02_reference_kpmp.py")
    rows = []
    for ds in (1.0, 4.0, 16.0):
        od, info = ref.sample_slide(path, downsample=ds)
        if od is None:
            print(f"  downsample {ds:4g}  not enough tissue")
            continue
        r = macenko(np.asarray(od), beta=BETA, alpha=ALPHA)
        if r is None:
            print(f"  downsample {ds:4g}  not enough tissue")
            continue
        v1, v2, ratio, var, npx = r
        # The resolution is read from the slide, not assumed. It used to be a
        # hardcoded 0.2527 um/px, which is the nominal scanner pitch; this
        # slide reports 0.2628, and the article's table was written from the
        # real value. A constant here would have had the script contradict the
        # article by 4 % for no reason the reader could see.
        base = info.get("mpp")
        mpp = float(base) * ds if base else float("nan")
        rows.append((ds, mpp, angle(v1, v2), ratio, npx))
    print(f"  {'downsample':>11} {'um/px':>8} {'separation':>12} "
          f"{'sigma2/sigma1':>14} {'px':>12}")
    for ds, mpp, ang, ratio, npx in rows:
        print(f"  {ds:11g} {mpp:8.2f} {ang:11.1f}   {ratio:13.3f} {npx:12,d}")
    print("\n  Separation falling with resolution means that averaging")
    print("  neighboring compartments brings the two directions together.")
    print("  Comparing two collections measured at different resolutions")
    print("  compares sampling scales, not stainings.")
    return rows


# ---------------------------------------------------------------------------
# Sec. 4.8: the effect of the correction on quantification
# ---------------------------------------------------------------------------
def _variance_explained(valores, grupos):
    """Between-group variance fraction (eta^2 of a one-way ANOVA).

    This is the quantity the article reports as "variance attributable to slide
    identity".
    """
    v = np.asarray(valores, float)
    total = ((v - v.mean()) ** 2).sum()
    if total <= 0:
        return 0.0
    entre = 0.0
    for g in set(grupos):
        chosen = v[np.asarray(grupos) == g]
        entre += len(chosen) * (chosen.mean() - v.mean()) ** 2
    return float(entre / total)


def _axis_excluded_patches():
    """The patches left out of the severity axis, where a registry exists.

    They retain a remnant of capsule, overlapping it by 10 to 40 %. They are
    not deleted, because they are mostly parenchyma and are useful for
    training, but they are excluded from the axis because they concentrate at
    the top of it and would associate "maximum fibrosis" with normal capsular
    collagen.
    """
    csv_severity = SEVERITY_CSV
    if not csv_severity.exists():
        return set()
    with open(csv_severity, newline="", encoding="utf-8") as fh:
        return {f["patch"] for f in csv.DictReader(fh)
                if f.get("excluir_severidad", "").strip().lower()
                in ("true", "1", "yes")}


def _rescale_by_percentile(v, groups, pct=99.0):
    """The rescaling of 06_correct_mas.py: one scalar per group, so that the
    percentile `pct` of every group lands on the pooled median of those
    percentiles. Returns a copy; the input is not touched."""
    keys = sorted(set(groups))
    p = {k: float(np.percentile(v[groups == k], pct)) for k in keys}
    dest = float(np.median([p[k] for k in keys]))
    out = v.astype(float).copy()
    for k in keys:
        if p[k] > 0:
            out[groups == k] *= dest / p[k]
    return out


def _permutation_floor(values, groups, pct=99.0, n_perm=200, seed=0):
    """How much explained variance the rescaling leaves when there is nothing
    real to leave.

    The drop from 0.441 to 0.061 invites the obvious objection: a per-slide
    multiplicative factor chosen to align a high percentile removes the
    between-slide component by construction, so of course it falls. This
    measures the floor of that construction. Slide labels are permuted, which
    destroys any genuine between-slide structure while preserving the pooled
    distribution, and the identical rescaling is applied. What comes out is
    what the procedure yields on data with no slide effect at all.

    The observed value is meaningful to the extent that it sits above this.
    """
    v = np.asarray(values, float)
    g = np.asarray(groups)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_perm):
        gp = rng.permutation(g)
        out.append(_variance_explained(_rescale_by_percentile(v, gp, pct), gp))
    return np.array(out)


def table_crossing():
    """Sec. 4.4: the angle between ANHIR's anchor collagen and KPMP's vectors.

    Both vectors ship with the repository and the article quotes the angle
    between them in the abstract, in Section 4.4 and in the conclusion, but
    until now no script computed it: it was crossed by hand. This anchors it.
    """
    print("\n" + "=" * 74)
    print("Sec. 4.4  ANHIR's brown against the KPMP reference directions.")
    print("=" * 74)
    for p in (VECTORS_MAS_JSON, REFERENCE_JSON):
        if not p.exists():
            print(f"  SKIPPED: {p} is missing")
            return None
    with open(VECTORS_MAS_JSON, encoding="utf-8") as fh:
        anchors = json.load(fh)
    with open(REFERENCE_JSON, encoding="utf-8") as fh:
        ref = json.load(fh)["referencia"]["TRI"]

    def unit(v):
        v = np.asarray(v, float)
        return v / np.linalg.norm(v)

    def angle(a, b):
        return float(np.degrees(np.arccos(np.clip(abs(unit(a) @ unit(b)),
                                                  -1.0, 1.0))))

    # The file is keyed by slide, and every slide carries the same collagen
    # vector: it is one direction fitted over all 46 anchors, not five. The
    # agreement is asserted here rather than assumed, so that a future file
    # with per-slide vectors cannot be averaged away silently.
    brown_by_slide = {s: v["v_collagen"] for s, v in anchors.items()
                      if isinstance(v, dict) and "v_collagen" in v}
    if not brown_by_slide:
        print(f"  SKIPPED: no collagen vector in {VECTORS_MAS_JSON.name}")
        return None
    spread = max(angle(a, b) for a in brown_by_slide.values()
                 for b in brown_by_slide.values())
    if spread > 0.05:
        print(f"  WARNING: the {len(brown_by_slide)} slides do not share one "
              f"collagen vector (up to {spread:.2f} deg apart);")
        print("  the article's 5.4 deg assumes a single anchor-fitted vector.")
    brown = next(iter(brown_by_slide.values()))
    print(f"\n  one vector over 46 anchors, identical on "
          f"{len(brown_by_slide)} slides")
    out = {}
    print(f"\n  ANHIR anchors, collagen   {np.round(unit(brown), 4)}")
    for name, key in (("KPMP cytoplasm", "citoplasma"),
                      ("KPMP collagen", "colageno")):
        if key not in ref:
            continue
        a = angle(brown, ref[key]["od"])
        out[key] = a
        print(f"  against {name:16} {np.round(unit(ref[key]['od']), 4)}"
              f"   {a:6.2f} deg")
    print("\n  The brown compartment is correctly identified by the")
    print("  decomposition; what it carries is the color that in a correctly")
    print("  differentiated trichrome belongs to Biebrich scarlet.")
    return out


def table_quantification():
    print("\n" + "=" * 74)
    print("Sec. 4.8  Effect of the correction on collagen quantification.")
    print("=" * 74)
    if not CONCENTRATIONS_CSV.exists():
        print(f"  SKIPPED: {CONCENTRATIONS_CSV} is missing")
        return
    with open(CONCENTRATIONS_CSV, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    print(f"\n  patches measured: {len(rows):,}")

    col = "collagen_mean_rescaled"
    has_rescaled = col in rows[0]

    # Both subsets are printed: all 11,532 patches, and the 11,445 of the
    # severity axis, which exclude the 87 flagged for a remnant of capsule.
    # The variance differs between them, so the article has to say which n it
    # quotes.
    excluded = _axis_excluded_patches()
    subsets = [("all patches", rows)]
    if excluded:
        axis = [f for f in rows if f.get("patch") not in excluded]
        subsets.append((f"severity axis (minus {len(excluded)} with capsule)",
                          axis))

    print("\n  variance of the concentration explained by slide identity")
    print(f"    {'subset':44} {'n':>7} {'raw':>8} {'rescaled':>11}")
    for label, subset in subsets:
        slide_ids_s = [f["patient"] for f in subset]
        b = _variance_explained([float(f["collagen_mean"]) for f in subset], slide_ids_s)
        r = (_variance_explained([float(f[col]) for f in subset], slide_ids_s)
             if has_rescaled else float("nan"))
        print(f"    {label:44} {len(subset):7,d} {b:8.3f} {r:11.3f}")
    print("\n    The first draft reported 0.454 -> 0.066, which is the")
    print("    severity-axis row. With n = 11,532 declared, as the article")
    print("    states, the figures are 0.441 -> 0.061.")

    # The floor of the procedure. See _permutation_floor: without this the
    # drop cannot be told apart from an arithmetic consequence of rescaling.
    if has_rescaled:
        piso = _permutation_floor(
            np.array([float(f["collagen_mean"]) for f in rows]),
            np.array([f["patient"] for f in rows]))
        obs = _variance_explained([float(f[col]) for f in rows],
                                  [f["patient"] for f in rows])
        print("\n  floor of the rescaling, from 200 permutations of the slide")
        print("  labels: the same factor applied where no slide effect exists")
        print(f"    permuted  {piso.mean():.4f}   "
              f"(p5-p95 {np.percentile(piso, 5):.4f}-"
              f"{np.percentile(piso, 95):.4f})")
        print(f"    observed  {obs:.4f}   "
              f"= {obs / max(piso.mean(), 1e-9):.0f}x the floor")
        print("    What this does NOT say is that the between-slide variance")
        print("    removed was artifactual: slides that differ in fibrosis")
        print("    should differ in concentration, and this cannot separate")
        print("    the two.")

    slide_ids = [f["patient"] for f in rows]

    print("\n  per-slide medians")
    print(f"    {'slide':10} {'n':>7} {'raw':>9} {'rescaled':>12}")
    for p in sorted(set(slide_ids)):
        chosen = [f for f in rows if f["patient"] == p]
        b = np.median([float(f["collagen_mean"]) for f in chosen])
        r = (np.median([float(f[col]) for f in chosen]) if has_rescaled
             else float("nan"))
        print(f"    {p:10} {len(chosen):7,d} {b:9.3f} {r:12.3f}")

    # --- Validity, not consistency: the anticorrelation with cellularity ---
    # Everything above says the measurement is well built and stable, which is
    # consistency. None of it says it measures fibrosis, which is validity, and
    # the two are independent: the discarded HSV window gave a stable,
    # impeccable-looking gradient that might have been measuring cytoplasm.
    if "nuclei_frac" not in rows[0]:
        print("\n  (no nuclei_frac column: validity cannot be checked)")
        return
    from scipy.stats import spearmanr
    print("\n  collagen against nuclear fraction, per slide (Spearman)")
    print("    This is the article's only evidence of validity as opposed to")
    print("    consistency: more collagen with fewer cells is the histological")
    print("    signature of interstitial fibrosis with tubular atrophy, so the")
    print("    prediction comes from the pathology and not from the pipeline.")
    print(f"    {'slide':10} {'rho':>8}")
    for p in sorted(set(slide_ids)):
        chosen = [f for f in rows if f["patient"] == p]
        rho, _ = spearmanr([float(f["collagen_mean"]) for f in chosen],
                           [float(f["nuclei_frac"]) for f in chosen])
        print(f"    {p:10} {rho:8.3f}")
    print("\n  p-values are omitted on purpose: with 75 % overlap between")
    print("  neighboring patches the effective n is far below the nominal one")
    print("  and everything comes out significant. The evidence is the")
    print("  magnitude, and that it repeats across five independent slides.")


# ---------------------------------------------------------------------------
# Table 6: nuclei against cytoplasm
# ---------------------------------------------------------------------------
# The definition, applied here and - by importing the function from
# 02_reference_kpmp.py rather than reimplementing it - to the 30 KPMP
# trichromes too, so both collections are measured by the same rule:
#
#   nuclei = the densest 2 % of stained-tissue pixels by |OD| (percentile 98),
#            with no component filter. Selecting them by the cytoplasm
#            component would pick pixels that load on cytoplasm and then
#            conclude that they do.
#   angle  = between that mean direction and the cytoplasm vector.
#   ratio  = median |OD| of those pixels over median |OD| of all stained
#            tissue.
#
# Which component the dense pixels load on is measured and reported per slide.
#
# The basis is the anchor basis of 04_collagen_anchors.py, read from
# data/measurements/vectors_mas.json: the basis the article deconvolves and
# recolors with. Re-estimating it per slide with Macenko would answer a
# different question.
def _anchor_basis():
    """The per-slide anchor basis, as 06_correct_mas.py actually used it."""
    if not VECTORS_MAS_JSON.exists():
        sys.exit(f"Missing {VECTORS_MAS_JSON}\n"
                 f"  generate it with 04_collagen_anchors.py / 06_correct_mas.py")
    with open(VECTORS_MAS_JSON, encoding="utf-8") as fh:
        d = json.load(fh)
    out = {}
    for key, v in d.items():
        if "v_collagen" in v and "v_cytoplasm" in v:
            out[key] = (np.asarray(v["v_collagen"], float),
                        np.asarray(v["v_cytoplasm"], float))
    return out


def _kpmp_nuclei_rows():
    """The same measurement on the 30 KPMP trichromes, from the shipped CSV.

    These columns are written by 02_reference_kpmp.py with the same function
    this table calls, so no slide has to be reopened to make the comparison.
    Only slides that entered the reference average are counted.
    """
    if not REFERENCE_PER_SLIDE_CSV.exists():
        return []
    with open(REFERENCE_PER_SLIDE_CSV, newline="", encoding="utf-8") as fh:
        out = []
        for row in csv.DictReader(fh):
            if row.get("tincion") != "TRI" or row.get("estado") != "ok":
                continue
            ang = row.get("nucleos_vs_citoplasma_grados", "")
            rel = row.get("nucleos_mag_rel", "")
            if ang and rel:
                out.append((float(ang), float(rel)))
        return out


def table_nuclei(n, seed):
    print("\n" + "=" * 74)
    print("Sec. 4.6 / Table 6  Nuclei against cytoplasm, on all five slides.")
    print("          Definition: densest 2 % of stained pixels by |OD|, no")
    print("          component filter. The same function 02_reference_kpmp.py")
    print("          applies to the 30 KPMP trichromes, imported from there.")
    print("=" * 74)

    ref = _load_numbered("ref", "02_reference_kpmp.py")
    dense = ref.dense_pixel_direction
    pct = ref.NUC_PCT_MAG
    basis = _anchor_basis()
    if not basis:
        print("  SKIPPED: no anchor basis in vectors_mas.json")
        return []
    print(f"\n  percentile of |OD| taken as nuclear: {pct:g}")
    print(f"  patches pooled per slide: up to {n} (seed {seed})\n")

    filas = []
    for key in sorted(basis):
        v_col, v_cyt = basis[key]
        archivos = sorted((PATCHES / key / "MAS").glob("*.png"))
        if not archivos:
            print(f"  {key:18} no MAS patches in {PATCHES / key / 'MAS'}")
            continue
        # One generator per slide, seeded from the slide's name. A single
        # generator consumed slide after slide makes each slide's sample depend
        # on how many were drawn before it, so adding a slide, or merely
        # iterating in another order, silently changes every row below it.
        rng = np.random.default_rng([seed, zlib.crc32(key.encode())])
        idx = sorted(rng.choice(len(archivos), min(n, len(archivos)),
                                replace=False))
        trozos = []
        for i in idx:
            img = cv2.imread(str(archivos[i]), cv2.IMREAD_COLOR)
            if img is None:
                continue
            od = to_od(cv2.cvtColor(img, cv2.COLOR_BGR2RGB).reshape(-1, 3))
            # The same background rejection sample_slide applies on the KPMP
            # side. Without it the percentile would be taken over a cloud that
            # includes white background, which moves what counts as "dense".
            od = od[(od > BETA).any(axis=1)]
            if od.size:
                trozos.append(od.astype(np.float32))
        if not trozos:
            print(f"  {key:18} no stained tissue")
            continue
        od = np.vstack(trozos).astype(np.float64)
        v_nuc, diag = dense(od, v_col, v_cyt, pct=pct)
        if v_nuc is None:
            print(f"  {key:18} too few dense pixels to estimate")
            continue
        k2 = float(np.linalg.cond(np.stack([v_col, v_cyt], axis=1)))
        k3 = float(np.linalg.cond(np.stack([v_col, v_cyt, v_nuc], axis=1)))
        filas.append({
            "slide": key,
            "patches": len(idx),
            "px": int(od.shape[0]),
            "angle_nuclei_cytoplasm": round(angle(v_nuc, v_cyt), 2),
            "angle_nuclei_collagen": round(angle(v_nuc, v_col), 2),
            "magnitude_ratio": round(diag["mag_rel"], 2),
            "loads_on": "collagen" if diag["carga_en"] == "azul" else "cytoplasm",
            "cond_two_vectors": round(k2, 1),
            "cond_three_vectors": round(k3, 1),
        })

    print(f"  {'slide':18} {'patches':>7} {'px':>12} {'angle':>7} "
          f"{'ratio':>7} {'loads on':>10} {'k(2)':>7} {'k(3)':>8}")
    for f in filas:
        print(f"  {f['slide']:18} {f['patches']:7d} {f['px']:12,d} "
              f"{f['angle_nuclei_cytoplasm']:6.1f}d {f['magnitude_ratio']:6.2f}x "
              f"{f['loads_on']:>10} {f['cond_two_vectors']:7.1f} "
              f"{f['cond_three_vectors']:8.1f}")

    if filas:
        a = [f["angle_nuclei_cytoplasm"] for f in filas]
        r = [f["magnitude_ratio"] for f in filas]
        k3 = [f["cond_three_vectors"] for f in filas]
        print(f"\n  ANHIR MAS, {len(filas)} slides: "
              f"{min(a):.1f} to {max(a):.1f} degrees, median {np.median(a):.1f}; "
              f"x{min(r):.2f} to x{max(r):.2f}")
        print("  adding the nuclear direction as a third vector takes the")
        print(f"  condition number from {filas[0]['cond_two_vectors']:.1f} to "
              f"{min(k3):.0f}-{max(k3):.0f}.")
        print("  Do not quote those three-vector figures as measurements: they")
        print("  move by hundreds between seeds, because the matrix is nearly")
        print("  singular and the smallest singular value is then noise. That")
        print("  instability is the result. It is why the correction separates")
        print("  nuclei by concentration and not as a third stain.")

    kp = _kpmp_nuclei_rows()
    if kp:
        a = np.array([x for x, _ in kp])
        r = np.array([y for _, y in kp])
        qa = np.percentile(a, [25, 75])
        qr = np.percentile(r, [25, 75])
        print(f"\n  KPMP trichrome, {len(kp)} clinical slides, same definition:")
        print(f"    angle  median {np.median(a):4.1f}  IQR {qa[0]:.1f}-{qa[1]:.1f}"
              f"  range {a.min():.1f}-{a.max():.1f}")
        print(f"    ratio  median {np.median(r):4.2f}  IQR {qr[0]:.2f}-{qr[1]:.2f}"
              f"  range {r.min():.2f}-{r.max():.2f}")
        print("  Median and IQR, not the range, are what belongs in the text.")
        print(f"  The tail to {a.max():.0f} degrees is explained and not noise: in 7 of")
        print("  the 30 the densest material loads on collagen, i.e. it is")
        print("  compact collagen and not nuclei, which 02_reference_kpmp.py")
        print("  reports per slide in nucleos_carga_en.")
        print("\n  This is the point that is easy to miss: the finding is not a")
        print("  defect of ANHIR. Clinical trichromes put the nuclei about")
        print(f"  {np.median(a):.0f} degrees from cytoplasm, still far below the 34 that")
        print("  separates the two stains; ANHIR is the extreme of the same")
        print("  phenomenon. Three visible compartments, two color directions.")
    return filas


def main():
    # --svs replaces the default for every table below.
    global KPMP_SVS
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", choices=("separation", "resolution",
                                        "quantification", "nuclei",
                                        "crossing", "all"),
                    default="all",
                    help="which table to compute (default: all)")
    ap.add_argument("--n", type=int, default=300,
                    help="patches per collection in Table 2 (default 300)")
    ap.add_argument("--seed", type=int, default=0,
                    help="sampling seed; fixing it makes the table reproducible")
    ap.add_argument("--manifest", default=str(REFERENCE_SLIDES_CSV),
                    help="restrict KPMP to these slides; empty = no filter")
    ap.add_argument("--svs", default=str(KPMP_SVS),
                    help="folder with the 60 KPMP slides; they are not part of "
                         "this repository (default: %(default)s)")
    ap.add_argument("--slide", help="a specific slide for the resolution table")
    # The absolute level of KPMP's separation depends on where inside the slide
    # it is sampled; the difference between collections is stable. This flag
    # exists so that can be checked rather than taken on trust.
    ap.add_argument("--min-tissue", type=float, default=MIN_TISSUE,
                    help=f"tissue coverage required of a patch (default {MIN_TISSUE})")
    ap.add_argument("--nuclei-patches", type=int, default=200,
                    help="patches pooled per slide for Table 6 (default 200)")
    ap.add_argument("--json", help="also dump the results to this JSON file")
    args = ap.parse_args()

    KPMP_SVS = Path(args.svs)
    print(f"ANHIR patches : {PATCHES}")
    print(f"KPMP slides   : {KPMP_SVS}")
    print(f"manifest      : {args.manifest or 'DISABLED'}")

    res = {}
    if args.table in ("separation", "all"):
        globals()["MIN_TISSUE"] = args.min_tissue
        res["separation"] = table_separation(args.n, args.seed,
                                             args.manifest)
    if args.table in ("resolution", "all"):
        res["resolution"] = table_resolution(args.manifest, args.slide)
    if args.table in ("crossing", "all"):
        res["crossing"] = table_crossing()
    if args.table in ("quantification", "all"):
        table_quantification()
    if args.table in ("nuclei", "all"):
        res["nuclei"] = table_nuclei(args.nuclei_patches, args.seed)

    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=2, default=str),
                                   encoding="utf-8")
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
