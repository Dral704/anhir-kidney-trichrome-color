# The KPMP reference slides

`slide_list.txt` is the same list written out for a person to read and
work through, grouped by participant and ordered by fibrosis grade.
`reference_slides.csv` lists the **60 whole-slide images** that the chromatic
reference of the article was measured on: 30 participants, one Masson
trichrome and one H&E section each, 32.0 GB in total.

The images themselves are not in this repository. They are open access and
need no application, but they have to be downloaded from KPMP, and this file
is what makes that an exact, auditable operation rather than an approximate
one.

## Downloading them by hand

1. Go to the KPMP Atlas repository, <https://atlas.kpmp.org/repository>.
2. Filter by **Participant ID**, taking the value from the `participant_id`
   column. Each participant has several files.
3. Pick the file whose name matches the `filename` column exactly. The name
   begins with the file's own identifier, so it is unambiguous; `package_id`
   is the enclosing package, shown by the repository as *Internal Package ID*,
   and is there as a second check.
4. Repeat for all 60 rows. Both stains of a participant are needed: the
   trichrome for the reference itself, the H&E for the convergent measurement
   in Section 4.3 of the article.

No single-file download URL is published by KPMP, and their own file listing
carries no checksums, so step 3 is the only identification there is. This is
why the file name is reproduced in full rather than being reconstructed from
the identifier.

## What each column is for

| column | what it is |
|---|---|
| `participant_id` | KPMP participant, the key for searching the repository |
| `recruitment_site` | the first two digits of the participant id; 10 of KPMP's 13 sites are represented |
| `fibrosis_pct`, `fibrosis_band` | interstitial cortical fibrosis as graded by the KPMP pathologists, and the band it falls in |
| `cortex_pct` | share of the biopsy that is cortex; the five of each band were drawn from participants with at least 50 % |
| `tubular_atrophy_pct`, `focality`, `consensus_needed` | descriptors retained as extra metadata; not used to select, and no analysis is conditioned on them |
| `stain` | `TRI` for Masson trichrome, `HE` for hematoxylin and eosin |
| `package_id` | KPMP's *Internal Package ID* |
| `filename` | the exact file name in the repository |
| `size_gb` | downloaded size, so the total can be planned |

## How these 60 were chosen

They are a subsample of a 417-participant frame, stratified by fibrosis grade:
**five participants in each of six bands** (0--4, 5--9, 10--24, 25--49, 50--74
and 75--100 %), drawn at random within each band from the participants whose
biopsy is at least half cortex. The realized subsample spans 10 of the 13 recruitment sites
and fibrosis grades from 0 to 90 %, median 22.5 %.

The frame itself is `kpmp_cohort.csv`, here, so the selection can be audited
without rebuilding anything: the 417 participants, their descriptors and their
available sections are all in it. `02a_reference_manifest.py` checks the
manifest against it, and says plainly when the frame is absent rather than
reporting that all checks passed.

The frame was built from two KPMP sources, and only one of them is here:

- `atlas_repository_filelist-20261104.csv` is the repository listing, filtered
  to open-access pathology whole-slide images, exported on 4 November 2026 and
  **frozen on purpose**. The KPMP repository is updated, so the same rule over
  a listing downloaded today can produce a different cohort; without the
  frozen copy the 417 would not be reproducible at all.
- The pathologist descriptor table, which KPMP distributes separately from the
  repository listing, is **not** redistributed here. It is their own curated
  product, with its own readme, data dictionary and authorship sheet, so
  republishing it is their decision rather than ours. It is available from
  <https://atlas.kpmp.org>. The columns of it that this work actually uses are
  already carried in `kpmp_cohort.csv`, so nothing in this repository depends
  on having it in hand.

The inclusion rule, stated in Section 3.1 of the article: a participant enters
the frame if the descriptor table reports an interstitial cortical fibrosis
percentage parseable as a number and at least one trichrome section is listed
for them. Of 426 participants with a descriptor row, 7 were excluded for a
non-numeric fibrosis field and 2 more because no whole-slide image of any kind
was listed, leaving 417.

This manifest lists what was measured, section by section. Each participant
contributes the largest section of each stain, the same rule as in the frame,
and `02a_reference_manifest.py` checks it.

## Citing these data

KPMP asks for a specific acknowledgement, at
<https://www.kpmp.org/help-docs/citing-kpmp-data>. The wording used in the
article is reproduced in its own section before the references. Anyone reusing
these slides should include it, with their own access date.
