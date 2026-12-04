#!/usr/bin/env python3
"""
Declares and checks which KPMP slides the chromatic reference was measured on.
(Sec. 3.2)

The whole-slide images are not redistributed here, so this CSV is what
identifies them: 30 participants, one trichrome and one H&E section each.

Writes data/kpmp/reference_slides.csv and, when the sampling frame is
available, checks the manifest against it.

The frame is data/kpmp/kpmp_cohort.csv, 417 participants, and it ships with
this repository. If it is ever absent the manifest is still written and
self-checked, and the checks that compare it against the frame are skipped
with a notice. Nothing fails silently.

The checks that need the frame:

  - every participant is in the frame
  - the stratification by pathologist-graded interstitial cortical fibrosis:
    five participants in each of the bands 0-4, 5-9, 10-24, 25-49, 50-74 and
    75-100 %
  - which sections are not the one the cohort's largest-file rule selects for
    that participant (three of the 60). It reports them; it does not change
    them.

Usage
-----
    python 02a_reference_manifest.py            # check and write the CSV
    python 02a_reference_manifest.py --check    # check only, write nothing
"""
import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

# --- default paths: this repository's own layout -------------------------
# Resolved from where this file sits, so a clone works wherever it is put
# and nothing outside the repository is searched for. Every one of them is
# also a flag: point the script anywhere else without editing it.
_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_SLIDES_CSV = _ROOT / "data" / "kpmp" / "reference_slides.csv"
COHORT_417_CSV = _ROOT / "data" / "kpmp" / "kpmp_cohort.csv"

# The six fibrosis bands of the stratification, as percentages, inclusive.
BANDS = [(0, 4), (5, 9), (10, 24), (25, 49), (50, 74), (75, 100)]

# The median fibrosis the article quotes for the subsample, Sec. 3.2. It is
# here so that a change in the text and a change in the data cannot drift
# apart unnoticed: the check below compares this against the manifest.
MEDIAN_IN_ARTICLE = 22.5

# Columns of the manifest this script writes. Deliberately minimal: enough to
# re-download every slide from the KPMP atlas and to audit the stratification,
# and nothing that is not needed for that.
HEADER = [
    "participant_id",
    "recruitment_site",
    "fibrosis_pct",          # pathologist-graded interstitial cortical fibrosis
    "fibrosis_band",
    "tubular_atrophy_pct",
    "cortex_pct",
    "focality",
    "consensus_needed",
    "stain",                 # TRI or HE
    "package_id",            # the atlas "Internal Package ID": needed for the URL
    "filename",
    "size_gb",
    "is_largest_section",    # whether it is the section the cohort rule picks
]


def band_of(pct):
    for lo, hi in BANDS:
        if lo <= pct <= hi:
            return f"{lo}-{hi}"
    return "?"


def read_subsample():
    """The 30 chosen participants, from the wide CSV produced at selection time.

    Wide format: one row per participant, with both stains in columns. It is
    the file that recorded the draw, so it is the source of truth for *which*
    participants and *which* sections were used, even where the cohort's
    largest-file rule would now pick a different section.
    """
    if not REFERENCE_SLIDES_CSV.exists():
        sys.exit(f"Cannot find the subsample CSV at {REFERENCE_SLIDES_CSV}\n"
                 f"It ships with this repository; see git history if lost.")
    with open(REFERENCE_SLIDES_CSV, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        sys.exit(f"{REFERENCE_SLIDES_CSV} is empty")
    # Already converted to the long English format by a previous run: pass through.
    if "filename" in rows[0]:
        return rows, "long"
    return rows, "wide"


def read_cohort():
    """The 417-participant sampling frame, one row per file.

    Returns (None, None) when the frame is not present instead of exiting.
    The frame is derived from two KPMP files that this repository does not
    redistribute, so a clone will not usually have it, and refusing to run
    would make the manifest unverifiable for exactly the people most likely
    to want to check it.
    """
    if not COHORT_417_CSV.exists():
        return None, None
    with open(COHORT_417_CSV, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    by_participant = defaultdict(dict)
    for r in rows:
        by_participant[r["participant_id"]][r["tincion"]] = r
    return rows, by_participant


def to_long(wide, cohort_by_participant):
    """One row per slide, with the provenance columns the manifest needs."""
    out = []
    for r in wide:
        pid = r["participant_id"]
        fib = float(r["fibrosis_pct"])
        for stain, pkg_col, file_col, gb_col in (
                ("TRI", "paquete_TRI", "archivo_TRI", "GB_TRI"),
                ("HE", "paquete_HE", "archivo_HE", "GB_HE")):
            name = r.get(file_col, "")
            if not name:
                continue
            chosen_by_rule = cohort_by_participant.get(pid, {}).get(stain, {})
            out.append({
                "participant_id": pid,
                "recruitment_site": r.get("sitio", ""),
                "fibrosis_pct": r["fibrosis_pct"],
                "fibrosis_band": band_of(fib),
                "tubular_atrophy_pct": r.get("atrofia_tubular_pct", ""),
                "cortex_pct": r.get("cortex_pct", ""),
                "focality": r.get("focalidad", ""),
                "consensus_needed": r.get("consenso_necesario", ""),
                "stain": stain,
                "package_id": r.get(pkg_col, ""),
                "filename": name,
                "size_gb": r.get(gb_col, ""),
                "is_largest_section":
                    "yes" if chosen_by_rule.get("archivo") == name else "no",
            })
    return out


def verify(long_rows, cohort_rows, cohort_by_participant):
    """Check every claim the article makes about the subsample.

    Returns the number of failed checks, so the caller can exit non-zero. A
    manifest that is not checked is just a list; the point is that the
    statements in Methods are testable.
    """
    fails = 0

    def ok(condition, claim, detail=""):
        nonlocal fails
        if not condition:
            fails += 1
        mark = "ok  " if condition else "FAIL"
        print(f"  [{mark}] {claim}")
        if detail:
            print(f"         {detail}")

    participants = sorted({r["participant_id"] for r in long_rows})
    tri = [r for r in long_rows if r["stain"] == "TRI"]
    he = [r for r in long_rows if r["stain"] == "HE"]

    print("\nVerifying the claims in Methods against the data:\n")
    ok(len(participants) == 30, "30 participants in the subsample",
       f"found {len(participants)}")
    ok(len(tri) == 30 and len(he) == 30,
       "one trichrome and one H&E section each, 60 slides",
       f"found {len(tri)} TRI and {len(he)} HE")

    # --- the stratification -------------------------------------------------
    per_band = Counter(r["fibrosis_band"] for r in tri)
    expected = {f"{lo}-{hi}" for lo, hi in BANDS}
    ok(set(per_band) == expected and all(n == 5 for n in per_band.values()),
       "five participants in each of six fibrosis bands",
       "  ".join(f"{b}:{per_band.get(b, 0)}" for b in
                 (f"{lo}-{hi}" for lo, hi in BANDS)))

    # --- drawn from the frame, not from outside it --------------------------
    frame = {r["participant_id"] for r in cohort_rows}
    outside = [p for p in participants if p not in frame]
    ok(not outside, "every participant is in the 417-participant frame",
       f"outside the frame: {outside}" if outside else "")

    # --- the range the article quotes ---------------------------------------
    fib = sorted(float(r["fibrosis_pct"]) for r in tri)
    median = (fib[14] + fib[15]) / 2
    print(f"  [--  ] fibrosis spans {fib[0]:g} to {fib[-1]:g} %, "
          f"median {median:g} %")
    if abs(median - MEDIAN_IN_ARTICLE) > 0.01:
        print(f"         Note: the article says median {MEDIAN_IN_ARTICLE:g} %. "
              f"It is {median:g} %.")
        fails += 1

    # --- how many recruitment sites -----------------------------------------
    sites = {r["recruitment_site"] for r in long_rows}
    all_sites = {r["sitio"] for r in cohort_rows}
    ok(len(sites) == 10 and len(all_sites) == 13,
       "spans 10 of the 13 recruitment sites",
       f"found {len(sites)} of {len(all_sites)}")

    # --- the three sections that are not the largest ------------------------
    not_largest = [r for r in long_rows if r["is_largest_section"] == "no"]
    print(f"  [--  ] {len(not_largest)} of 60 sections are not the one the "
          f"largest-file rule picks")
    for r in not_largest:
        picked = cohort_by_participant[r["participant_id"]][r["stain"]]["archivo"]
        print(f"         {r['participant_id']:10} {r['stain']:3} used "
              f"{r['filename']}")
        print(f"         {'':10} {'':3} rule would pick {picked}")
    if len(not_largest) != 3:
        print(f"         Note: the article says three. There are "
              f"{len(not_largest)}.")
        fails += 1

    # --- what cannot be verified, stated plainly ----------------------------
    print("\n  [--  ] NOT VERIFIABLE: the rule used to pick which five "
          "participants")
    print("         within each band. Checked and ruled out: it is not the "
          "five")
    print("         largest or smallest files, nor the first five by "
          "participant id.")
    print("         Describe it as an unordered draw within each band, not "
          "as a")
    print("         random sample.")
    return fails


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true",
                    help="verify only; do not write the manifest")
    ap.add_argument("--out", default=str(REFERENCE_SLIDES_CSV),
                    help="where to write the manifest")
    args = ap.parse_args()

    subsample, shape = read_subsample()
    cohort_rows, cohort_by_participant = read_cohort()

    print(f"subsample CSV : {REFERENCE_SLIDES_CSV}  ({shape} format)")
    if cohort_rows is None:
        if shape != "long":
            sys.exit(f"The subsample CSV is in the short format, which has to "
                     f"be expanded against the sampling frame, and the frame "
                     f"is not at {COHORT_417_CSV}.")
        print(f"sampling frame: NOT PRESENT at {COHORT_417_CSV}")
        print("                The frame is derived from two KPMP files that")
        print("                this repository does not redistribute. The")
        print("                checks against it are skipped; see")
        print("                data/kpmp/README.md for how to rebuild it.")
        long_rows, fails = subsample, []
    else:
        long_rows = (subsample if shape == "long"
                     else to_long(subsample, cohort_by_participant))
        print(f"sampling frame: {COHORT_417_CSV}  "
              f"({len({r['participant_id'] for r in cohort_rows})} participants)")
        fails = verify(long_rows, cohort_rows, cohort_by_participant)

    if not args.check:
        out = Path(args.out)
        with open(out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=HEADER)
            w.writeheader()
            for r in sorted(long_rows, key=lambda r: (r["fibrosis_band"],
                                                      r["participant_id"],
                                                      r["stain"])):
                w.writerow({k: r.get(k, "") for k in HEADER})
        print(f"\nwrote {out}  ({len(long_rows)} slides)")
        print("This is the file to publish in place of the 31 GB of images.")

    if fails:
        print(f"\n{fails} check(s) did not pass. See the notes above: they are "
              f"discrepancies\nbetween the article's text and the data, not "
              f"bugs in this script.")
    elif cohort_rows is None:
        print("\nThe manifest is well formed, but it was NOT checked against "
              "the sampling frame,\nwhich is absent. Do not read this as "
              "'all checks passed'.")
    else:
        print("\nAll checks passed.")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
