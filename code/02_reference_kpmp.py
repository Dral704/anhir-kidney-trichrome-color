#!/usr/bin/env python3
"""
The chromatic reference, measured on KPMP slides. (Sec. 3.4, Sec. 4.2)

KPMP (Kidney Precision Medicine Project) publishes renal biopsies scanned at
40x, with Masson trichrome and H&E prepared in clinical pathology
laboratories. This script measures the stain directions on them and averages
those.

Measurements
------------
Per slide, by Macenko's method in optical density:

  TRI  -> collagen (aniline blue), cytoplasm (scarlet), nuclei (dark brown)
  HE   -> hematoxylin, eosin

Output
------
  data/kpmp/reference_kpmp.json          averaged vectors, dispersion,
                                         provenance
  data/kpmp/reference_kpmp_per_slide.csv one row per slide, with its metrics

Usage
-----
    python 02_reference_kpmp.py --svs /where/the/kpmp/svs/are
    python 02_reference_kpmp.py --stain TRI
    python 02_reference_kpmp.py --max-slides 5
"""

import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    import openslide
except ImportError:
    # Only the paths that open a whole-slide image need it, and those also
    # need the slides, which are not in this repository. The colorimetric
    # functions here are imported by 08_article_tables.py and run on the data
    # that is. See requirements.txt: this wheel is a binding to the OpenSlide
    # C library, which pip does not install.
    openslide = None

# --- default paths: this repository's own layout -------------------------
_ROOT = Path(__file__).resolve().parents[1]
# The paper measures the reference over the 60 slides of the stratified
# subsample listed in data/kpmp/reference_slides.csv.
DEFAULT_SVS = _ROOT / "kpmp_svs"                   # not shipped; see README
OUT_JSON = _ROOT / "data" / "kpmp" / "reference_kpmp.json"
OUT_CSV = _ROOT / "data" / "kpmp" / "reference_kpmp_per_slide.csv"
MANIFEST_CSV = _ROOT / "data" / "kpmp" / "reference_slides.csv"

BETA = 0.15            # minimum OD for the estimate
ALPHA = 1.0            # Macenko's angular percentile
DOWNSAMPLE = 4.0       # working level: 40x/4 ~ 10x, ~1 um/px. See the docstring
TILE = 512             # tile side, in pixels of the working level
MIN_TISSUE = 0.50      # tissue fraction required of a tile
MAX_TILES = 40
TARGET_PX = 2_000_000
OD_MAX = 2.0           # At this value the stain is so saturated and the pixel is probably dirt or ink, not tissue.
NUC_PCT_MAG = 98.0     # percentile of |OD| defining "the densest" (diagnostic)
NUC_PCT_OP = 88.0      # concentration percentile that 06_correct_mas.py considers as a nuclear region

# --- how a whole slide is sampled ------------------------------------------
# A KPMP .svs holds on the order of 1e10 px at level 0 (the largest one here is
# 165,000 x 88,000), so it is never decoded whole: it does not fit in memory.
# Only two things are read from it.
#
#   1. The thumbnail: the entire slide at a downsampled pyramid level, cheap to
#      read, used only to find where the tissue is. Otsu on it gives a tissue
#      mask, and an integral image over that mask gives the tissue fraction of
#      every candidate. The squares clearing MIN_TISSUE are the candidates; 
#      the rest is background or empty glass.
#
#   2. The tiles: up to MAX_TILES of those candidates, drawn at random with a
#      fixed seed, read at the working level with read_region() and measured
#      until TARGET_PX stained pixels are in hand. At random and not by tissue
#      fraction: the fullest squares of a needle core are not a sample of the
#      core, they sit wherever it happens to be widest, and the measured
#      direction would follow that choice.
#
# K_THUMBNAIL is how many thumbnail pixels one tile should span, and that is
# what sets the size of the thumbnail (`side`, below): the search resolution
# then scales with the slide instead of being fixed. At a fixed thumbnail size
# a 165,000 px wide slide shrinks a needle core to a couple of pixels and every
# candidate square straddles its edge.
K_THUMBNAIL = 16

# A tile whose mean OD direction lies within this angle of the achromatic axis
# (1,1,1) absorbs all three channels equally: an opaque or out-of-focus region
# that Otsu takes for tissue because it is dark too. On KPMP, artifact tiles
# land at 2-4 degrees and tissue tiles at 10-21, so the threshold sits in the
# gap. Slides that lose every tile this way are skipped and reported.
CHROMA_MIN = 6.0
ACHROMATIC = np.ones(3) / np.sqrt(3)

# Thresholds for admitting a slide into the average: minimum angle between
# stains, and minimum SVD ratio. Same values and same rationale as
# 03_separability_macenko.py, which carries the long comment. On this data
# neither threshold binds: of the 30 trichromes none was excluded, and of the
# H&E slides the one excluded failed the nuclei check, not these.
ANG_MIN = 10.0
RATIO_MIN = 0.03


# ---------------------------------------------------------------------------
def to_od(rgb):
    return -np.log10(np.clip(rgb.astype(np.float64), 1, 255) / 255.0)


def angle(a, b):
    return float(np.degrees(np.arccos(np.clip(abs(np.dot(a, b)), -1, 1))))


def sample_slide(path, downsample=DOWNSAMPLE, tile=TILE, max_tiles=MAX_TILES,
                 target=TARGET_PX, seed=0
                 ) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Tissue pixels of one whole slide, in optical density.

    The slide is not read in full. The tissue is located on the thumbnail with
    Otsu and tiles are read at random from among those clearing MIN_TISSUE,
    which is low because these are needle biopsies: in a narrow core few
    square windows are almost entirely tissue.
    """
    if openslide is None:
        sys.exit("openslide-python is not installed, and reading a whole-slide "
                 "image needs it.\n"
                 "  pip install openslide-python, and install the OpenSlide C "
                 "library it binds to\n"
                 "  (apt-get install openslide-tools, or brew install "
                 "openslide). See requirements.txt.")
    s = openslide.OpenSlide(str(path))
    try:
        lv = int(np.argmin([abs(d - downsample) for d in s.level_downsamples]))
        ds = s.level_downsamples[lv]

        side = int(np.clip(K_THUMBNAIL * s.dimensions[0] / (tile * ds), 400, 4000))
        th = np.array(s.get_thumbnail((side, side)).convert("RGB"))
        gray = cv2.cvtColor(th, cv2.COLOR_RGB2GRAY)
        thr, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        m = (gray < thr).astype(np.float32)

        fx = s.dimensions[0] / th.shape[1]          # level-0 px per thumbnail px
        fy = s.dimensions[1] / th.shape[0]
        k = max(int(round(tile * ds / fx)), 1)      # tile side on the thumbnail
        if k >= min(m.shape):
            return None, {"reason": "thumbnail smaller than one tile"}

        ii = cv2.integral(m)
        windows = []
        step = max(k // 2, 1)
        for y in range(0, m.shape[0] - k, step):
            for x in range(0, m.shape[1] - k, step):
                v = ii[y + k, x + k] - ii[y, x + k] - ii[y + k, x] + ii[y, x]
                if v / (k * k) >= MIN_TISSUE:
                    windows.append((int(x * fx), int(y * fy)))
        if not windows:
            return None, {"reason": f"no tile with >={MIN_TISSUE:.0%} tissue"}

        rng = np.random.default_rng(seed)
        if len(windows) > max_tiles:
            windows = [windows[i] for i in sorted(rng.choice(len(windows), max_tiles, replace=False))]

        chunks, n_clean, n_odmax, n_achromatic = [], 0, 0, 0
        for (x0, y0) in windows:
            r = np.array(s.read_region((x0, y0), lv, (tile, tile)).convert("RGB"))
            od = to_od(r.reshape(-1, 3))
            od = od[(od > BETA).any(axis=1)]
            if od.shape[0] < 1000:
                continue
            before = od.shape[0]
            od = od[np.linalg.norm(od, axis=1) <= OD_MAX]   # drop ink and dirt
            n_odmax += before - od.shape[0]
            if od.shape[0] < 1000:
                continue

            # Is this tile stained tissue, or an opaque artifact?
            d = od / np.linalg.norm(od, axis=1, keepdims=True)
            v = d.mean(axis=0)
            if angle(v / np.linalg.norm(v), ACHROMATIC) < CHROMA_MIN:
                n_achromatic += 1
                continue

            n_clean += od.shape[0]
            chunks.append(od)
            if n_clean >= target:
                break

        px = np.vstack(chunks) if chunks else None
        if px is None or px.shape[0] < 50_000:
            return None, {"reason": f"only {0 if px is None else px.shape[0]} px of stained tissue "
                                    f"({n_achromatic} tiles discarded as achromatic)"}
        return px, {"nivel": lv, "downsample": float(ds), "mosaicos": len(chunks),
                    "mosaicos_acromaticos": n_achromatic,
                    "px_tejido": int(px.shape[0]),
                    "px_artefacto": int(n_odmax),
                    "dims": list(s.dimensions),
                    "mpp": s.properties.get("openslide.mpp-x")}
    finally:
        s.close()


def macenko(od, alpha=ALPHA):
    """The two angular extremes of the OD cloud, plus the diagnostics.

    Uncentered SVD: in optical density the origin is "no absorption" and the
    stain directions start from there, so centering on the mean would move the
    origin to a point with no physical meaning.
    """
    _, S, Vt = np.linalg.svd(od, full_matrices=False)
    plane = Vt[:2].T.copy()
    # The SVD fixes the axes up to sign. If the first one points against the
    # cloud (all OD is positive), the projections land around +-pi, right on
    # the arctan2 discontinuity: percentiles 1 and 99 then fall on opposite
    # sides of the cut and the estimated angle collapses to ~0 even when the
    # two directions are in fact far apart.
    if plane[:, 0].sum() < 0:
        plane[:, 0] = -plane[:, 0]

    proj = od @ plane
    phi = np.arctan2(proj[:, 1], proj[:, 0])
    vs = []
    for a in (np.percentile(phi, alpha), np.percentile(phi, 100 - alpha)):
        v = plane @ np.array([np.cos(a), np.sin(a)])
        v = v if v.sum() > 0 else -v               # OD is absorption: positive sum
        vs.append(v / np.linalg.norm(v))

    # Assign direction by the red/blue ratio: a blue stain absorbs red. Note this is
    # the opposite anchor to 03_separability_macenko.py, which works on ANHIR
    # where the collagen is brown and absorbs blue. See the module docstring.
    blue, red = vs
    if blue[0] / max(blue[2], 1e-6) < red[0] / max(red[2], 1e-6):
        blue, red = red, blue

    diag = {"sigma2_sigma1": float(S[1] / S[0]) if S[0] > 0 else 0.0,
            "sigma3_sigma1": float(S[2] / S[0]) if S[0] > 0 else 0.0,
            "var_plano": float((S[:2] ** 2).sum() / (S ** 2).sum())}
    return blue, red, diag


def dense_pixel_direction(od, v_blue, v_red, pct=NUC_PCT_MAG
                          ) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Direction of the densest pixels, and which component they load on.

    The densest pixels are taken with no component filter, and which component
    they load on is reported rather than assumed: it differs between the two
    stains, and filtering by the wrong one would select for the answer. In
    H&E the report also checks the labeling, since there the nuclei must load
    on hematoxylin.
    """
    M = np.stack([v_blue, v_red], axis=1)
    C = np.clip(np.linalg.pinv(M) @ od.T, 0, None)
    mag = np.linalg.norm(od, axis=1)
    sel = mag >= np.percentile(mag, pct)
    if sel.sum() < 1000:
        return None, {}
    d = od[sel] / np.linalg.norm(od[sel], axis=1, keepdims=True)
    v = d.mean(axis=0)
    v /= np.linalg.norm(v)
    disp = np.degrees(np.arccos(np.clip(d @ v, -1, 1)))

    # Enrichment of each component in the dense pixels relative to all tissue
    enr_blue = float(np.median(C[0][sel]) / max(np.median(C[0]), 1e-9))
    enr_red = float(np.median(C[1][sel]) / max(np.median(C[1]), 1e-9))
    return v, {"n_px": int(sel.sum()),
               "dispersion_p50": float(np.median(disp)),
               "carga_en": "azul" if enr_blue > enr_red else "rojo",
               "enr_azul": round(enr_blue, 2), "enr_rojo": round(enr_red, 2),
               "mag_rel": float(np.median(mag[sel]) / max(np.median(mag), 1e-9))}


def nuclear_target_color(od, v_blue, v_red, pct=NUC_PCT_OP):
    """Color of the most concentrated material in the red channel, on KPMP.

    This is the `t_nuc` target of 06_correct_mas.py, which treats as nuclear
    whatever exceeds the 88th percentile of cytoplasm concentration (NUC_PCT_OP
    here). It is measured by that same rule, so the color belongs to the class
    the recoloring will actually apply it to. Whether nuclei have a direction
    of their own is a different question, answered by dense_pixel_direction().
    """
    M = np.stack([v_blue, v_red], axis=1)
    C = np.clip(np.linalg.pinv(M) @ od.T, 0, None)
    sel = C[1] >= np.percentile(C[1], pct)
    if sel.sum() < 1000:
        return None
    d = od[sel] / np.linalg.norm(od[sel], axis=1, keepdims=True)
    v = d.mean(axis=0)
    return v / np.linalg.norm(v)


def average_directions(vectors):
    """Mean of unit directions, renormalized, with its dispersion.

    One slide, one vote. Averaging pixels instead would let large or heavily
    stained slides outvote the rest.
    """
    V = np.stack(vectors)
    V = V * np.sign(V.sum(axis=1, keepdims=True))   # same hemisphere
    m = V.mean(axis=0)
    m /= np.linalg.norm(m)
    d = [angle(v, m) for v in V]
    return m, {"n_laminas": len(V), "desv_media": float(np.mean(d)),
               "desv_max": float(np.max(d))}


# ---------------------------------------------------------------------------
def read_manifest(path):
    """Admissible filenames, read from a CSV in any of three shapes.

    Published manifest (reference_slides.csv): one row per slide, column
    `filename`. This is the default and the one to cite.
    Long (kpmp_cohort.csv): one row per file, column `archivo` (the data
    files keep their Spanish column names; renaming them would break every
    CSV already measured).
    Wide (the original selection CSV): one row per participant, columns
    `archivo_HE` and `archivo_TRI`.

    The shape is detected from the headers, not from the filename, so renaming
    the CSV cannot change what gets measured.

    Returns None when `path` is empty, which disables the filter on purpose.
    """
    import csv as _csv
    if not path:
        return None
    path = Path(path)
    if not path.exists():
        sys.exit(f"Manifest does not exist: {path}\n"
                 f"  pass --manifest \"\" to measure without a filter.")
    with open(path, newline="", encoding="utf-8") as fh:
        reader = _csv.DictReader(fh)
        fields = set(reader.fieldnames or ())
        names = set()
        for row in reader:
            # Three accepted shapes, so the lock works whichever CSV is
            # passed: `filename` (the published manifest, one row per slide),
            # `archivo` (the long cohort CSV) or the wide pair of columns.
            for col in ("filename", "archivo", "archivo_HE", "archivo_TRI"):
                if row.get(col):
                    names.add(row[col])
    if not names:
        sys.exit(f"{path} lists no file. Columns: "
                 f"{', '.join(sorted(fields))}")
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--svs", default=str(DEFAULT_SVS),
                    help=f"folder holding the .svs files (default: {DEFAULT_SVS})")
    # The manifest restricts the measurement to the 60 slides of the
    # subsample, whatever --svs points at: aimed at a full-cohort download
    # (833 slides) this would otherwise measure something else and report it
    # under the same name.  --manifest ""  disables it.
    ap.add_argument("--manifest", default=str(MANIFEST_CSV),
                    help="CSV listing the admissible slides; empty = no filter")
    ap.add_argument("--stain", choices=("TRI", "HE", "both"), default="both",
                    help="which stain to measure (default: both)")
    ap.add_argument("--max-slides", type=int, default=0,
                    help="use only the first N of each stain (for testing)")
    ap.add_argument("--max-tiles", type=int, default=MAX_TILES)
    ap.add_argument("--json", default=str(OUT_JSON))
    ap.add_argument("--csv", default=str(OUT_CSV))
    args = ap.parse_args()

    folder = Path(args.svs)
    if not folder.is_dir():
        sys.exit(f"Slide folder does not exist: {folder}")

    # Read the manifest before opening a single slide, so that a missing or
    # malformed CSV fails now and not halfway through a measurement that takes
    # hours.
    allowed = read_manifest(args.manifest)
    if allowed is not None:
        print(f"manifest: {len(allowed)} admissible slides "
              f"({Path(args.manifest).name})")
    else:
        print("manifest: DISABLED, the whole folder is measured")

    stains = ["TRI", "HE"] if args.stain == "both" else [args.stain]
    rows, reference = [], {}

    for stain in stains:
        files = sorted(f for f in folder.glob("*.svs") if f"_{stain}_" in f.name)
        if allowed is not None:
            before = len(files)
            files = [f for f in files if f.name in allowed]
            print(f"  {stain}: {len(files)} of {before} slides in the folder "
                  f"are in the manifest")
        if args.max_slides:
            files = files[:args.max_slides]
        if not files:
            print(f"[WARNING] no {stain} slide in {folder}", file=sys.stderr)
            continue

        print(f"\n{'='*78}\n{stain}: {len(files)} slides\n{'='*78}")
        blues, reds, nuclei, dense = [], [], [], []

        for f in files:
            px, info = sample_slide(f, max_tiles=args.max_tiles)
            name = f.name
            if px is None:
                print(f"  [SKIPPED] {name[37:62]}  {info.get('reason')}", file=sys.stderr)
                rows.append({"tincion": stain, "lamina": name, "estado": info.get("reason")})
                continue

            v_blue, v_red, diag = macenko(px)
            v_nu, dnu = dense_pixel_direction(px, v_blue, v_red)
            v_op = nuclear_target_color(px, v_blue, v_red)
            sep = angle(v_blue, v_red)
            cond = float(np.linalg.cond(np.stack([v_blue, v_red], axis=1)))

            # Does it enter the average? A slide whose OD cloud is nearly a
            # line has no two stains to estimate: what the percentiles return
            # is dispersion, and averaging that drags the reference with it.
            admitted = sep >= ANG_MIN and diag["sigma2_sigma1"] >= RATIO_MIN
            # Second criterion, H&E only: the nuclei must load on
            # hematoxylin, or the components cannot be labeled with
            # confidence and the slide does not vote. Not applied to Masson,
            # where the densest material may be compact collagen.
            reason_out = "" if admitted else "cloud is nearly a line"
            if admitted and stain == "HE" and dnu.get("carga_en") == "rojo":
                admitted = False
                reason_out = "nuclei do not load on hematoxylin"
            if admitted:
                blues.append(v_blue)
                reds.append(v_red)
                if v_nu is not None:
                    dense.append(v_nu)
                if v_op is not None:
                    nuclei.append(v_op)

            lbl_blue, lbl_red = ("collagen", "cytoplasm") if stain == "TRI" else ("hematoxylin", "eosin")
            mark = "" if admitted else f"   <- not in the Average ({reason_out})"
            print(f"  {name[37:62]}  {info['mosaicos']:2d} tiles  "
                  f"{info['px_tejido']/1e6:4.2f} Mpx{mark}")
            print(f"      {lbl_blue:12} {np.round(v_blue,3)}   {lbl_red:12} {np.round(v_red,3)}")
            print(f"      separation {sep:5.1f}  cond {cond:4.1f}  "
                  f"s2/s1 {diag['sigma2_sigma1']:.3f}  s3/s1 {diag['sigma3_sigma1']:.3f}"
                  + (f"  dense at {angle(v_nu, v_red):4.1f} from {lbl_red}, "
                     f"loading on {dnu['carga_en']} (x{max(dnu['enr_azul'], dnu['enr_rojo']):.1f})"
                     if v_nu is not None else ""))

            rows.append({
                "tincion": stain, "lamina": name,
                "estado": "ok" if admitted else f"excluida: {reason_out}",
                "nivel": info["nivel"], "downsample": round(info["downsample"], 2),
                "mpp": info["mpp"], "mosaicos": info["mosaicos"],
                "mosaicos_acromaticos": info["mosaicos_acromaticos"],
                "px_tejido": info["px_tejido"], "px_artefacto": info["px_artefacto"],
                **{f"{lbl_blue}_{c}": round(float(v_blue[i]), 4) for i, c in enumerate("rgb")},
                **{f"{lbl_red}_{c}": round(float(v_red[i]), 4) for i, c in enumerate("rgb")},
                **({f"nucleos_{c}": round(float(v_op[i]), 4) for i, c in enumerate("rgb")}
                   if v_op is not None else {}),
                **({f"densos_{c}": round(float(v_nu[i]), 4) for i, c in enumerate("rgb")}
                   if v_nu is not None else {}),
                "separacion_grados": round(sep, 2),
                "cond": round(cond, 3),
                "sigma2_sigma1": round(diag["sigma2_sigma1"], 4),
                "sigma3_sigma1": round(diag["sigma3_sigma1"], 4),
                "var_plano": round(diag["var_plano"], 5),
                "nucleos_vs_citoplasma_grados": (round(angle(v_nu, v_red), 2)
                                                 if v_nu is not None else ""),
                "nucleos_mag_rel": round(dnu.get("mag_rel", 0), 3) if v_nu is not None else "",
                "nucleos_carga_en": dnu.get("carga_en", "") if v_nu is not None else "",
                "nucleos_enr_azul": dnu.get("enr_azul", "") if v_nu is not None else "",
                "nucleos_enr_rojo": dnu.get("enr_rojo", "") if v_nu is not None else "",
            })

        if not blues:
            continue

        m_blue, d_blue = average_directions(blues)
        m_red, d_red = average_directions(reds)
        n_measured = sum(1 for r in rows if r["tincion"] == stain
                         and r.get("estado", "").startswith(("ok", "excluida")))
        block = {
            "n_laminas": d_blue["n_laminas"],
            "n_laminas_medidas": n_measured,
            "n_laminas_excluidas": n_measured - d_blue["n_laminas"],
            ("colageno" if stain == "TRI" else "hematoxilina"): {
                "od": [round(float(x), 4) for x in m_blue],
                "desv_media_grados": round(d_blue["desv_media"], 2),
                "desv_max_grados": round(d_blue["desv_max"], 2)},
            ("citoplasma" if stain == "TRI" else "eosina"): {
                "od": [round(float(x), 4) for x in m_red],
                "desv_media_grados": round(d_red["desv_media"], 2),
                "desv_max_grados": round(d_red["desv_max"], 2)},
            "separacion_grados": round(angle(m_blue, m_red), 2),
            "cond": round(float(np.linalg.cond(np.stack([m_blue, m_red], axis=1))), 3),
        }
        if nuclei:
            m_nu, d_nu = average_directions(nuclei)
            block["nucleos"] = {
                "od": [round(float(x), 4) for x in m_nu],
                "definicion": f"percentile {NUC_PCT_OP:g} of red-channel "
                              f"concentration, the rule 06_correct_mas.py applies",
                "desv_media_grados": round(d_nu["desv_media"], 2),
                "desv_max_grados": round(d_nu["desv_max"], 2),
                "vs_rojo_grados": round(angle(m_nu, m_red), 2)}
        if dense:
            m_de, d_de = average_directions(dense)
            block["diagnostico_mas_densos"] = {
                "od": [round(float(x), 4) for x in m_de],
                "nota": "percentile 98 of |OD| with no component filter; checks "
                        "that nuclei have no direction of their own. "
                        "Not a target color",
                "desv_media_grados": round(d_de["desv_media"], 2),
                "vs_azul_grados": round(angle(m_de, m_blue), 2),
                "vs_rojo_grados": round(angle(m_de, m_red), 2)}
        reference[stain] = block

        print(f"\n  Average {stain} ({d_blue['n_laminas']} slides, one slide one vote)")
        for k, v in block.items():
            if not isinstance(v, dict):
                continue
            line = f"    {k:22} {np.round(v['od'],4)}  between-slide deviation: " \
                   f"mean {v['desv_media_grados']:.1f}"
            if "desv_max_grados" in v:
                line += f" max {v['desv_max_grados']:.1f}"
            print(line)
        print(f"    separation {block['separacion_grados']:.1f}  cond {block['cond']:.2f}")

    if not reference:
        sys.exit("No slide was measured")

    # --- outputs -----------------------------------------------------------
    # The keys of the JSON and the CSV stay in Spanish: they are a data
    # contract with the shipped files and with the readers in 06_correct_mas.py
    # and 07_normalize_he.py. Renaming them is a coupled change across three
    # scripts and two data files.
    doc = {
        "procedencia": "KPMP (Kidney Precision Medicine Project), renal biopsies at 40x",
        "medido": str(date.today()),
        "metodo": f"Macenko alpha={ALPHA} beta={BETA} at level ~{DOWNSAMPLE}x "
                  f"(~1 um/px), {TILE}px tiles with >={MIN_TISSUE:.0%} tissue; "
                  f"mean of unit directions, one slide one vote",
        "orden": "RGB, optical density, unit norm",
        "referencia": reference,
    }
    Path(args.json).write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")

    fields = []
    for r in rows:
        for c in r:
            if c not in fields:
                fields.append(c)
    tmp = Path(args.csv).with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(args.csv)        # atomic: the record is never left half written

    print(f"\nReference written to {args.json}")
    print(f"Per-slide detail in {args.csv}")


if __name__ == "__main__":
    main()
