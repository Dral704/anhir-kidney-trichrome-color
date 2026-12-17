#!/usr/bin/env python3
"""
The article's tables.

    --table reference     Sec. 3.1 and Table 2: the reference collection by
                          fibrosis band, by recruitment site and against
                          fibrosis; slide-to-slide spread of its directions,
                          resampling error of their mean, and the shift from
                          reweighting to the frame's band frequencies.
    --table fit           Table 3: negative least-squares coefficients and
                          reconstruction residuals of the two-stain model.
    --table separation    Table 4: angular separation per 256 px patch, across
                          the four collections.
    --table per-slide     Table 5: the same comparison with the slide, not the
                          patch, as the unit of analysis, with a bootstrap
                          interval clustered by slide, the Hodges-Lehmann shift
                          with its exact interval, and the difference leaving
                          one slide out at a time. --per-slide-csv writes the
                          slide medians (Supplementary Table S2).
    --table seeds         Table 5 repeated over seeds 0 to --seeds - 1. Not
                          part of "all".
    --table resolution    Sec. 3.4: one slide measured at three resolutions.
    --table crossing      Sec. 4.4: the anchor collagen direction against the
                          KPMP directions.
    --table nuclei        Table 8: nuclei-to-cytoplasm angle and concentration
                          ratio, on the five ANHIR slides and the 30 KPMP
                          trichromes.
    --table quantification
                          Sec. 4.8: variance explained by slide identity before
                          and after magnitude rescaling, per-slide medians, and
                          the Spearman correlation with nuclear fraction, raw
                          and adjusted for tissue content.
    --table all           all of the above.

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
    python 08_article_tables.py --table per-slide --per-slide-csv s2.csv
    python 08_article_tables.py --table seeds --seeds 10
"""
import argparse
import csv
import zlib
import importlib.util as ilu
import json
import re
import sys
from pathlib import Path
from typing import cast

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
# Table 4: separation per patch
# ---------------------------------------------------------------------------
def angles_anhir(stain, n, seed, by_slide=False, no_overlap=False):
    """Per-patch separation over the patches already extracted from ANHIR.

    These are the same files that feed the models which reuse this subset, so
    the measurement is literally "what the model sees". That is the article's
    argument for reporting at patch scale instead of per slide, pooling a
    whole slide mixes heterogeneous regions, widens the OD cloud and inflates
    the estimate.

    by_slide draws the same number of patches from every slide, as
    angles_kpmp does. The default pools the patches of all slides, which
    weights each slide by how many it has.
    """
    # Sorted by filename, not by path. The filename carries the slide and the
    # coordinates, so the order does not depend on how the folders are laid
    # out, and the sample a given seed draws is the same whatever the layout.
    archivos = sorted(PATCHES.glob(f"*/{stain}/*.png"), key=lambda f: f.name)
    if not archivos:
        sys.exit(f"No {stain} patches in {PATCHES}\n"
                 f"  generate them with 01_patch_anhir.py")
    if no_overlap:
        antes = len(archivos)
        archivos = _sin_traslape(archivos)
        if not archivos:
            sys.exit(f"No non-overlapping {stain} patches among {antes}")
        print(f"  --no-overlap: {len(archivos):,} of {antes:,} {stain} patches")
    rng = np.random.default_rng(seed)
    if by_slide:
        por = {}
        for f in archivos:
            por.setdefault(_slide_anhir(f), []).append(f)
        cada = max(1, round(n / len(por)))
        chosen = []
        for k in sorted(por):
            fs = por[k]
            idx = rng.choice(len(fs), min(cada, len(fs)), replace=False)
            chosen += [fs[i] for i in sorted(idx)]
    else:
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
        out.append((angle(v1, v2), ratio, var, f.name, _slide_anhir(f)))
    return out


def _sin_traslape(archivos, patch=256):
    """Keeps only patches that cannot overlap each other.

    01_patch_anhir.py cuts with a 64 px stride. File names carry the
    coordinates as patient_stain_y######_x######_label.png, so the
    non-overlapping subset is the one whose y and x are both multiples of the
    patch size.
    """
    pat = re.compile(r"_y(\d+)_x(\d+)_")
    fuera, out = 0, []
    for f in archivos:
        m = pat.search(f.name)
        if not m:
            fuera += 1
            continue
        if int(m.group(1)) % patch == 0 and int(m.group(2)) % patch == 0:
            out.append(f)
    if fuera:
        print(f"  note: {fuera} file names carry no coordinates and were "
              f"dropped by --no-overlap")
    return out


def _slide_anhir(f):
    """The slide a patch belongs to, from PATCHES/<slide>/<stain>/<file>.png.

    Falls back to the file name up to the first underscore, so a flattened
    layout still groups correctly.
    """
    try:
        rel = f.relative_to(PATCHES)
        if len(rel.parts) >= 3:
            return rel.parts[0]
    except ValueError:
        pass
    return f.name.split("_")[0]


def _nivel_para(slide, downsample):
    """The pyramid level closest to the requested downsample."""
    ds = slide.level_downsamples
    return int(np.argmin([abs(d - downsample) for d in ds]))


def angles_kpmp(stain, n, seed, manifest, all_slides=False):
    """Per-patch separation over KPMP's whole-slide images.

    One patch per random position inside the tissue, spread evenly across the
    slides, so no large slide dominates the distribution.

    Slides that supplied no reference direction are dropped, which is 4 of the
    30 H&E ones and none of the trichrome. They carry a non-ok state in
    data/kpmp/reference_kpmp_per_slide.csv. all_slides keeps them, as a
    sensitivity check.
    """
    try:
        import openslide
    except ImportError:
        # Raised as SystemExit so that table_separation skips this row and
        # still prints the ANHIR ones, which need neither the library nor the
        # slides. See requirements.txt for installing it.
        sys.exit("openslide-python is not installed (see requirements.txt)")

    allowed = _read_manifest(manifest)
    candidatas = sorted(f for f in KPMP_SVS.glob("*.svs")
                        if f"_{stain}_" in f.name
                        and (allowed is None or f.name in allowed))
    fuera = {f.name for f in candidatas} & _sin_referencia()
    slides = candidatas if all_slides else [f for f in candidatas
                                            if f.name not in fuera]
    if fuera:
        print(f"  {stain}: {len(fuera)} slide(s) without a reference direction "
              f"{'kept (--all-reference-slides)' if all_slides else 'dropped'}")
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
                            f"{path.name}@{y0},{x0}", path.name))
                placed += 1
        finally:
            s.close()
    return out


def _sin_referencia():
    """File names with a non-ok estado in reference_kpmp_per_slide.csv."""
    p = _ROOT / "data" / "kpmp" / "reference_kpmp_per_slide.csv"
    if not p.exists():
        print(f"  note: {p.name} is missing; no slide is dropped")
        return set()
    with open(p, newline="", encoding="utf-8") as fh:
        return {r["lamina"] for r in csv.DictReader(fh)
                if r.get("estado", "ok") != "ok"}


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


def _por_lamina(datos):
    """Median angle and patch count for every slide in a sample."""
    por = {}
    for a, _ratio, _var, _tag, lam in datos:
        por.setdefault(lam, []).append(a)
    return {k: (float(np.median(v)), len(v)) for k, v in sorted(por.items())}


def _boot_diff(a, b, n_boot, seed):
    """Bootstrap of the difference between two collections, clustered by slide.

    The unit resampled is the slide, not the patch. Each argument is one
    median per slide.
    """
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = np.empty(n_boot)
    for i in range(n_boot):
        d[i] = (np.median(rng.choice(b, len(b), replace=True))
                - np.median(rng.choice(a, len(a), replace=True)))
    return float(np.median(b) - np.median(a)), np.percentile(d, [2.5, 97.5])


def _u_null(m, n):
    """Exact null distribution of the Mann-Whitney count U for sizes m and n."""
    from functools import lru_cache

    @lru_cache(None)
    def f(m, n):
        if m == 0 or n == 0:
            return np.ones(1)
        c = np.zeros(m * n + 1)
        x = f(m - 1, n)          # the largest value belongs to the first sample
        c[n:n + len(x)] += x
        y = f(m, n - 1)          # or to the second
        c[:len(y)] += y
        return c
    c = f(m, n)
    return c / c.sum()


def _hodges_lehmann(a, b, level=0.95):
    """Shift b - a as the median of all pairwise differences, with the exact
    distribution-free interval from the Mann-Whitney null.

    Returns the shift, the interval and its achieved coverage.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = np.sort((b[:, None] - a[None, :]).ravel())
    cdf = np.cumsum(_u_null(len(a), len(b)))
    k = int(np.sum(cdf <= (1 - level) / 2))     # P(U <= k - 1) <= alpha / 2
    k = max(k, 1)
    cobertura = 1 - 2 * cdf[k - 1]
    return float(np.median(d)), [float(d[k - 1]), float(d[len(d) - k])], float(cobertura)


def _manifest_rows(path):
    """filename -> (participant, fibrosis band) from the reference manifest."""
    if not path or not Path(path).exists():
        return {}
    with open(path, newline="", encoding="utf-8") as fh:
        return {r["filename"]: (r.get("participant_id", ""),
                                r.get("fibrosis_band", ""))
                for r in csv.DictReader(fh) if r.get("filename")}


def table_fit(n, seed, no_overlap=False):
    """Two measures of how well a two-stain model fits the measured OD.

      negative coefficients - share of tissue pixels where c = pinv([v1 v2])
        . OD returns a negative value, which no absorbing species can have.
        The least-squares solution is unconstrained, so this can happen.

      reconstruction residual - ||OD - [v1 v2] . c|| / ||OD||, the share of
        the measured OD that no combination of the two vectors reproduces.

    Both per slide and pooled.
    """
    print("\n" + "=" * 74)
    print("Table 3  Fit of the two-stain model, Masson trichrome patches.")
    print("=" * 74)
    try:
        m6 = _load_numbered("corr", "06_correct_mas.py")
    except SystemExit as e:
        print(f"  SKIPPED: {e}")
        return None
    v_col = np.asarray(m6.V_COLLAGEN, float)
    v_cyt = np.asarray(m6.V_CYTO, float)
    V = np.column_stack([v_col / np.linalg.norm(v_col),
                         v_cyt / np.linalg.norm(v_cyt)])
    P = np.linalg.pinv(V)

    archivos = sorted(PATCHES.glob("*/MAS/*.png"), key=lambda f: f.name)
    if not archivos:
        print(f"  SKIPPED: no MAS patches in {PATCHES}")
        return None
    if no_overlap:
        archivos = _sin_traslape(archivos)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(archivos), min(n, len(archivos)), replace=False)

    por = {}
    for i in sorted(idx):
        f = archivos[i]
        img = cv2.imread(str(f), cv2.IMREAD_COLOR)
        if img is None:
            continue
        od = to_od(cv2.cvtColor(img, cv2.COLOR_BGR2RGB).reshape(-1, 3))
        tej = od.sum(axis=1) > m6.TISSUE_OD
        od = od[tej]
        if od.size == 0:
            continue
        c = od @ P.T                       # (px, 2)
        rec = c @ V.T
        nrm = np.linalg.norm(od, axis=1)
        res = np.linalg.norm(od - rec, axis=1) / np.maximum(nrm, 1e-9)
        d = por.setdefault(_slide_anhir(f), {"neg_col": 0, "neg_cyt": 0,
                                             "px": 0, "res": []})
        d["neg_col"] += int((c[:, 0] < 0).sum())
        d["neg_cyt"] += int((c[:, 1] < 0).sum())
        d["px"] += int(len(od))
        d["res"].append(res)

    if not por:
        print("  SKIPPED: no tissue pixels")
        return None
    print(f"\n  {'slide':12}{'tissue px':>12}{'neg. collagen':>15}"
          f"{'neg. cytoplasm':>16}{'residual (med/p95)':>22}")
    out = {}
    for k in sorted(por):
        d = por[k]
        r = np.concatenate(d["res"])
        fila = {"n_px": d["px"],
                "neg_collagen_pct": 100 * d["neg_col"] / d["px"],
                "neg_cytoplasm_pct": 100 * d["neg_cyt"] / d["px"],
                "residual_median": float(np.median(r)),
                "residual_p95": float(np.percentile(r, 95))}
        out[k] = fila
        print(f"  {k:12}{d['px']:12,}{fila['neg_collagen_pct']:14.2f}%"
              f"{fila['neg_cytoplasm_pct']:15.2f}%"
              f"{fila['residual_median']:14.3f} /{fila['residual_p95']:6.3f}")
    todos = np.concatenate([np.concatenate(d["res"]) for d in por.values()])
    tpx = sum(d["px"] for d in por.values())
    print(f"  {'pooled':12}{tpx:12,}"
          f"{100 * sum(d['neg_col'] for d in por.values()) / tpx:14.2f}%"
          f"{100 * sum(d['neg_cyt'] for d in por.values()) / tpx:15.2f}%"
          f"{np.median(todos):14.3f} /{np.percentile(todos, 95):6.3f}")
    return out


def table_per_slide(n, seed, manifest, n_boot=5000, by_slide=True,
                    no_overlap=False, all_slides=False, csv_out=None,
                    quiet=False):
    """Table 4 with the slide as the unit of analysis.

    One median per slide, the collections compared through those medians, and
    the interval from resampling slides. The difference is reference - ANHIR.
    """
    print_ = (lambda *a, **k: None) if quiet else print
    print_("\n" + "=" * 74)
    print_("Table 5  Separation with the slide as the unit of analysis.")
    print_(f"          Patches per slide drawn {'equally' if by_slide else 'from the pooled set'}"
           f", seed {seed}, {n_boot} bootstrap resamples.")
    print_("=" * 74)

    pares = (("trichrome", lambda: angles_kpmp("TRI", n, seed, manifest,
                                               all_slides),
                           lambda: angles_anhir("MAS", n, seed, by_slide,
                                                no_overlap)),
             ("H&E",       lambda: angles_kpmp("HE", n, seed, manifest,
                                               all_slides),
                           lambda: angles_anhir("HE", n, seed, by_slide,
                                                no_overlap)))
    out, filas = {}, []
    meta = _manifest_rows(manifest)
    for nombre, f_ref, f_anhir in pares:
        try:
            ref, anh = f_ref(), f_anhir()
        except SystemExit as e:
            print(f"\n  {nombre}: SKIPPED: {e}")
            continue
        pr, pa = _por_lamina(ref), _por_lamina(anh)
        if not pr or not pa:
            print(f"\n  {nombre}: no valid patches")
            continue
        print_(f"\n  {nombre}: ANHIR, one row per slide")
        for k, (med, cnt) in pa.items():
            print_(f"    {k:28} {med:6.2f} deg   {cnt:4d} valid patches")
        mr = [v[0] for v in pr.values()]
        ma = [v[0] for v in pa.values()]
        print_(f"    {'KPMP reference':28} {np.median(mr):6.2f} deg   "
               f"{len(mr)} slides, {sum(v[1] for v in pr.values())} valid patches")
        dif, ic = _boot_diff(ma, mr, n_boot, seed)
        print_(f"    difference (reference - ANHIR): {dif:+.2f} deg, "
               f"95% CI {ic[0]:+.2f} to {ic[1]:+.2f} (slide bootstrap)")
        if ic[0] <= 0 <= ic[1]:
            print_("    The interval includes zero.")
        hl, hl_ic, cob = _hodges_lehmann(ma, mr)
        print_(f"    Hodges-Lehmann shift: {hl:+.2f} deg, exact "
               f"{100 * cob:.1f}% CI {hl_ic[0]:+.2f} to {hl_ic[1]:+.2f}")
        sin_a = {k: float(np.median(mr) - np.median([v[0] for j, v in pa.items()
                                                      if j != k]))
                 for k in pa}
        sin_r = [float(np.median(np.delete(mr, i)) - np.median(ma))
                 for i in range(len(mr))]
        print_(f"    leaving one ANHIR slide out: {min(sin_a.values()):+.2f} to "
               f"{max(sin_a.values()):+.2f} deg")
        for k, d in sin_a.items():
            print_(f"      without {k:24} {d:+.2f}")
        print_(f"    leaving one reference slide out: {min(sin_r):+.2f} to "
               f"{max(sin_r):+.2f} deg")
        out[nombre] = {"anhir": pa, "ref": pr, "diff": dif, "ci": list(ic),
                       "hl": hl, "hl_ci": hl_ic, "hl_coverage": cob,
                       "loo_anhir": sin_a, "loo_ref": [min(sin_r), max(sin_r)]}
        for k, (med, cnt) in pa.items():
            filas.append((nombre, "ANHIR", k, "", "", med, cnt))
        for k, (med, cnt) in pr.items():
            part, banda = meta.get(k, ("", ""))
            filas.append((nombre, "KPMP", k, part, banda, med, cnt))
    print_("\n  Patch-level medians are in Table 4; these are per slide.")
    if csv_out and filas:
        with open(csv_out, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(("stain", "collection", "slide", "participant_id",
                        "fibrosis_band", "median_deg", "patches"))
            for r in filas:
                w.writerow(r[:5] + (f"{r[5]:.2f}", r[6]))
        print_(f"  wrote {csv_out}")
    return out


def table_seeds(n, seeds, manifest, n_boot, by_slide, no_overlap, all_slides):
    """Table 5 over seeds 0 to seeds - 1: how much the slide-level difference
    and its intervals depend on which patches were drawn."""
    print("\n" + "=" * 74)
    print(f"Table 5 over {seeds} seeds"
          f"{', non-overlapping ANHIR patches' if no_overlap else ''}.")
    print("=" * 74)
    por = {}
    for s in range(seeds):
        r = table_per_slide(n, s, manifest, n_boot, by_slide, no_overlap,
                            all_slides, quiet=True)
        for nombre, v in r.items():
            por.setdefault(nombre, []).append((s, v))
    for nombre, filas in por.items():
        print(f"\n  {nombre}: reference - ANHIR, deg")
        print(f"    {'seed':>4} {'diff':>7} {'bootstrap 95% CI':>18} "
              f"{'HL':>7} {'exact CI':>16}")
        for s, v in filas:
            print(f"    {s:4d} {v['diff']:+7.2f} {v['ci'][0]:+8.2f} {v['ci'][1]:+8.2f} "
                  f"{v['hl']:+7.2f} {v['hl_ci'][0]:+7.2f} {v['hl_ci'][1]:+7.2f}")
        d = [v["diff"] for _, v in filas]
        fuera = lambda ic: ic[0] > 0 or ic[1] < 0
        nb = sum(fuera(v["ci"]) for _, v in filas)
        nh = sum(fuera(v["hl_ci"]) for _, v in filas)
        print(f"    difference: median {np.median(d):+.2f}, range "
              f"{min(d):+.2f} to {max(d):+.2f}")
        print(f"    interval excludes zero: bootstrap {nb} of {len(filas)}, "
              f"Hodges-Lehmann {nh} of {len(filas)}")
    return {k: [v for _, v in f] for k, f in por.items()}


def table_separation(n, seed, manifest, no_overlap=False, all_slides=False):
    print("\n" + "=" * 74)
    print("Table 4  Angular separation between the two principal stain")
    print(f"         directions, per {PATCH} px patch.  alpha={ALPHA}, beta={BETA}, "
          f"downsample {DOWNSAMPLE:g}")
    print("=" * 74)
    rows, reparto = [], []
    for label, fn in (
            ("KPMP trichrome (reference)", lambda: angles_kpmp("TRI", n, seed, manifest,
                                                              all_slides)),
            ("ANHIR MAS",                    lambda: angles_anhir("MAS", n, seed,
                                                                 False, no_overlap)),
            ("KPMP H&E (reference)",         lambda: angles_kpmp("HE", n, seed, manifest,
                                                                 all_slides)),
            ("ANHIR H&E",                    lambda: angles_anhir("HE", n, seed,
                                                                 False, no_overlap)),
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
        reparto.append((label, datos))
        rows.append((label, a.size, np.median(a),
                      np.percentile(a, 25), np.percentile(a, 75),
                      np.median([d[1] for d in datos])))
    print(f"\n  {'collection':30} {'n':>5} {'median':>9} {'IQR':>15}")
    for e, nn, med, q1, q3, _ in rows:
        print(f"  {e:30} {nn:5d} {med:8.1f}   {q1:7.1f}-{q3:.1f}")
    print(f"\n  seed {seed}, target n {n} per collection. Valid patches per slide:")
    for e, datos in reparto:
        cuenta = _por_lamina(datos)
        detalle = ", ".join(f"{k}: {v[1]}" for k, v in cuenta.items())
        print(f"    {e}: {detalle}")
    print("  These counts are the sampling weights of each row. Use")
    print("  --table per-slide to weight every slide alike instead.")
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
        # Read from the slide. The nominal scanner pitch is
        # 0.2527 um/px and this slide reports 0.2628, a 4 % difference.
        base = info.get("mpp")
        mpp = float(base) * ds if base else float("nan")
        rows.append((ds, mpp, angle(v1, v2), ratio, npx))
    print(f"  {'downsample':>11} {'um/px':>8} {'separation':>12} "
          f"{'sigma2/sigma1':>14} {'px':>12}")
    for ds, mpp, ang, ratio, npx in rows:
        print(f"  {ds:11g} {mpp:8.2f} {ang:11.1f}   {ratio:13.3f} {npx:12,d}")
    return rows


# ---------------------------------------------------------------------------
# Sec. 3.1 and Table 2: the reference collection
# ---------------------------------------------------------------------------
BANDS = [(0, 4), (5, 9), (10, 24), (25, 49), (50, 74), (75, 100)]
KPMP_COHORT_CSV = _ROOT / "data" / "kpmp" / "kpmp_cohort.csv"
# Column prefixes of reference_kpmp_per_slide.csv, as 02_reference_kpmp.py
# writes them.
REFERENCE_DIRECTIONS = {"TRI": ("collagen", "cytoplasm"),
                        "HE": ("hematoxylin", "eosin")}


def _band(pct):
    for lo, hi in BANDS:
        if lo <= pct <= hi:
            return f"{lo}-{hi}"
    return None


def _unit_rows(m):
    m = np.asarray(m, float)
    return m / np.linalg.norm(m, axis=-1, keepdims=True)


def _deg(a, b):
    return np.degrees(np.arccos(np.clip((_unit_rows(a) * _unit_rows(b)).sum(-1),
                                        -1.0, 1.0)))


def table_reference(n_boot=5000, seed=0):
    """Whole-slide separation of the reference slides, one value per slide.

    Reads the per-slide output of 02_reference_kpmp.py and the manifest; no
    slide image is needed. Only slides that supplied a reference direction
    (30 trichrome, 26 H&E) are used.
    """
    from scipy.stats import spearmanr
    print("\n" + "=" * 74)
    print("Sec. 3.1 / Table 2  The reference collection, one value per slide.")
    print("=" * 74)
    for p in (REFERENCE_PER_SLIDE_CSV, REFERENCE_SLIDES_CSV, KPMP_COHORT_CSV):
        if not p.exists():
            print(f"  SKIPPED: {p} is missing")
            return None
    with open(REFERENCE_SLIDES_CSV, newline="", encoding="utf-8") as fh:
        man = {r["filename"]: r for r in csv.DictReader(fh)}
    with open(REFERENCE_PER_SLIDE_CSV, newline="", encoding="utf-8") as fh:
        slides = [r for r in csv.DictReader(fh) if r["estado"] == "ok"]
    with open(KPMP_COHORT_CSV, newline="", encoding="utf-8") as fh:
        frame = {r["participant_id"]: float(r["fibrosis_pct"])
                 for r in csv.DictReader(fh)}
    freq = {}
    for pct in frame.values():
        freq[_band(pct)] = freq.get(_band(pct), 0) + 1
    freq = {k: v / len(frame) for k, v in freq.items()}

    out = {}
    rng = np.random.default_rng(seed)    # one stream, all four directions
    for stain, label in (("TRI", "Trichrome"), ("HE", "H&E")):
        s = [r for r in slides if r["tincion"] == stain]
        sep = np.array([float(r["separacion_grados"]) for r in s])
        fib = np.array([float(man[r["lamina"]]["fibrosis_pct"]) for r in s])
        band = [_band(x) for x in fib]
        site = [man[r["lamina"]]["recruitment_site"] for r in s]
        print(f"\n  {label}: {len(s)} slides")
        print(f"    {'band':8} {'n':>3} {'median':>8} {'range':>14}")
        for lo, hi in BANDS + [(None, None)]:
            k = f"{lo}-{hi}" if lo is not None else None
            sel = sep if k is None else sep[[b == k for b in band]]
            print(f"    {k or 'All':8} {sel.size:3d} {np.median(sel):8.1f} "
                  f"{sel.min():7.1f}-{sel.max():.1f}")
        rho, pv = cast(tuple[float, float], spearmanr(sep, fib))
        print(f"    against fibrosis: Spearman rho = {rho:.2f}, p = {pv:.2f}")
        by_site = {}
        for x, g in zip(sep, site):
            by_site.setdefault(g, []).append(x)
        big = {g: v for g, v in by_site.items() if len(v) >= 4}
        meds = [np.median(v) for v in big.values()]
        allv = [x for v in big.values() for x in v]
        print(f"    sites with 4 or more slides: {len(big)} of {len(by_site)}; "
              f"medians {min(meds):.1f}-{max(meds):.1f}, "
              f"slides {min(allv):.1f}-{max(allv):.1f}")

        w = np.array([freq[b] / band.count(b) for b in band])
        for name in REFERENCE_DIRECTIONS[stain]:
            V = _unit_rows([[float(r[f"{name}_{c}"]) for c in "rgb"] for r in s])
            m = _unit_rows(V.mean(0))
            dev = _deg(V, m)
            boot = np.array([_deg(V[rng.integers(0, len(V), len(V))].mean(0), m)
                             for _ in range(n_boot)])
            shift = float(_deg((V * w[:, None]).sum(0), m))
            print(f"    {name:12} slide spread mean {dev.mean():.2f}, "
                  f"max {dev.max():.2f} deg; mean direction resampled "
                  f"{n_boot}x: mean {boot.mean():.2f}, p95 "
                  f"{np.percentile(boot, 95):.2f} deg; reweighted to the "
                  f"frame's bands: {shift:.2f} deg")
        out[stain] = {"n": len(s), "median": float(np.median(sep)),
                      "spearman": [float(rho), float(pv)]}
    return out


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
    """One scalar per group, so that the percentile `pct` of every group lands
    on the pooled median of those percentiles. 06_correct_mas.py does the same
    on pixel concentrations; here it acts on patch means. Returns a copy; the input is not touched."""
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
    distribution, and the same rescaling is applied to patch means. What comes out is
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

    Both vectors ship with the repository; the article quotes the angle
    between them in the abstract, in Section 4.4 and in the conclusion.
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
    print("\n    With n = 11,532, as the article declares, the figures are")
    print("    0.441 -> 0.061; the severity-axis row gives 0.454 -> 0.066.")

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

    if "nuclei_frac" not in rows[0]:
        print("\n  (no nuclei_frac column: the correlation cannot be computed)")
        return
    from scipy.stats import spearmanr
    has_tissue = "tissue_px" in rows[0]
    print("\n  collagen against nuclear fraction, per slide (Spearman);")
    print("  adjusted: both regressed on tissue pixels, Spearman of residuals")
    print(f"    {'slide':10} {'rho':>8} {'adjusted':>10}")
    for p in sorted(set(slide_ids)):
        chosen = [f for f in rows if f["patient"] == p]
        col_v = np.array([float(f["collagen_mean"]) for f in chosen])
        nuc_v = np.array([float(f["nuclei_frac"]) for f in chosen])
        rho, _ = spearmanr(col_v, nuc_v)
        adj = float("nan")
        if has_tissue:
            t = np.array([float(f["tissue_px"]) for f in chosen])
            X = np.column_stack([np.ones_like(t), t])

            def resid(y):
                return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
            adj, _ = spearmanr(resid(col_v), resid(nuc_v))
        print(f"    {p:10} {rho:8.3f} {adj:10.3f}")


# ---------------------------------------------------------------------------
# Table 8: nuclei against cytoplasm
# ---------------------------------------------------------------------------
# The measurement function is imported from 02_reference_kpmp.py and applied
# to the 30 KPMP trichromes too, so both collections are measured by the same
# rule:
#
#   nuclei = the densest 2 % of stained-tissue pixels by |OD| (percentile 98),
#            with no component filter. Selecting them by the cytoplasm
#            component would pick pixels that load on cytoplasm.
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
    print("Sec. 4.6 / Table 8  Nuclei against cytoplasm, on all five slides.")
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
    return filas


def main():
    # --svs replaces the default for every table below.
    global KPMP_SVS
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", choices=("reference", "separation", "per-slide",
                                        "seeds", "resolution",
                                        "quantification", "nuclei",
                                        "crossing", "fit", "all"),
                    default="all",
                    help="which table to compute (default: all)")
    ap.add_argument("--n", type=int, default=300,
                    help="patches per collection in Tables 4 and 5 (default 300)")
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
                    help="patches pooled per slide for Table 8 (default 200)")
    ap.add_argument("--boot", type=int, default=5000,
                    help="bootstrap resamples for the slide-level table "
                         "(default 5000)")
    ap.add_argument("--all-reference-slides", action="store_true",
                    help="keep the KPMP slides that supplied no reference "
                         "direction, 4 of the 30 H&E ones; they are dropped by "
                         "default so every table covers the same slides")
    ap.add_argument("--no-overlap", action="store_true",
                    help="use only ANHIR patches that cannot overlap: the "
                         "subset whose y and x are multiples of the patch size")
    ap.add_argument("--pooled-anhir", dest="by_slide", action="store_false",
                    default=True,
                    help="in the slide-level table, draw ANHIR patches from "
                         "the pooled set instead of equally per slide")
    ap.add_argument("--seeds", type=int, default=10,
                    help="seeds for --table seeds, 0 to N - 1 (default 10)")
    ap.add_argument("--per-slide-csv",
                    help="write the slide medians of --table per-slide here")
    ap.add_argument("--json", help="also dump the results to this JSON file")
    args = ap.parse_args()

    KPMP_SVS = Path(args.svs)
    print(f"ANHIR patches : {PATCHES}")
    print(f"KPMP slides   : {KPMP_SVS}")
    print(f"manifest      : {args.manifest or 'DISABLED'}")

    res = {}
    if args.table in ("reference", "all"):
        res["reference"] = table_reference(args.boot, args.seed)
    if args.table in ("separation", "all"):
        globals()["MIN_TISSUE"] = args.min_tissue
        res["separation"] = table_separation(args.n, args.seed, args.manifest,
                                             args.no_overlap,
                                             args.all_reference_slides)
    if args.table in ("per-slide", "all"):
        globals()["MIN_TISSUE"] = args.min_tissue
        res["per_slide"] = table_per_slide(args.n, args.seed, args.manifest,
                                           args.boot, args.by_slide,
                                           args.no_overlap,
                                           args.all_reference_slides,
                                           args.per_slide_csv)
    if args.table == "seeds":
        globals()["MIN_TISSUE"] = args.min_tissue
        res["seeds"] = table_seeds(args.n, args.seeds, args.manifest, args.boot,
                                   args.by_slide, args.no_overlap,
                                   args.all_reference_slides)
    if args.table in ("fit", "all"):
        res["fit"] = table_fit(args.n, args.seed, args.no_overlap)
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
