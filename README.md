# Digital rendition of the ANHIR kidney trichrome slides

Code and data for *"Digital color rendition of the kidney trichrome slides in the ANHIR dataset departs from standard Masson staining: measurement, implications, and recoloring."*

The Masson trichrome of the kidney subset of
[ANHIR](https://anhir.grand-challenge.org/) does not render color the way a
correctly differentiated trichrome does. Putative collagen-rich regions come out
brown-orange instead of blue, and in optical density space their direction lies
close to the cytoplasm direction of the reference. This repo measures that
departure, using 30 renal trichromes from [KPMP](https://atlas.kpmp.org/) as a
reference measured with the same estimator and at a matched effective
resolution, and describes a deconvolution-based recoloring for it.

If you arrived here without the article, the one thing worth knowing is that 
everything here is a measurement of stain color, not a model, nothing trains and nothing
predicts.

---

## Directory structure

```
code/
  00_image_metadata.py          EXIF, ICC and chroma subsampling of the ANHIR files
  01_patch_anhir.py             ANHIR -> 256 px patches
  02_reference_kpmp.py          60 KPMP slides -> the chromatic reference
  02a_reference_manifest.py     declares and checks the 60 reference images
  03_separability_macenko.py    are there two spectral directions?
  04_collagen_anchors.py        which one is collagen?
  05_hue_by_provider.py         the cross-provider comparison
  06_correct_mas.py             the correction, and the measurement
  07_normalize_he.py            the eosin diagnosis
  08_article_tables.py          data tables
  09_figures.py                 the article's figures

data/anchors/       the 46 hand-marked anchors, the capsule masks, the lists of
                    capsule patches left out, and the two scripts that
                    proposed the candidate regions
data/kpmp/          the sampling frame, the 60-slide manifest, the same list
                    written out for a person to download by hand, and the
                    measured reference (see data/kpmp/README.md)
data/measurements/  concentrations, vectors, hues and image metadata already
                    computed. Every file here is written by one of the scripts
                    in code/; to save a run's tables, pass --json to
                    08_article_tables.py
figures/            the paper's figures
evidence/           the Macenko separability report and its channel images
patches/            ANHIR's patches: original, corrected and normalized.
                    Empty here; 01_patch_anhir.py fills it
```

Each script does **one** thing, runs on its own, and names in its header the
section of the paper it feeds.

```bash
python code/08_article_tables.py --table nuclei      # one table
python code/01_patch_anhir.py --src /where/ANHIR/is --dry-run
```

Every script takes its paths as flags, prints what it is about to read before
reading it, and answers `--help`. The defaults are the layout of this
repository, resolved from where each script sits, so a clone runs wherever it
is put.

## Reproducing the article

Every number and figure in the article comes from one of these commands. The
seed is 0 unless stated. "Needs" says which source images must be in place
(see below); rows that need neither run on the data committed here.

| Article | Command | Needs |
|---|---|---|
| Sec. 3.1, cohort and Table 1 | `python code/02a_reference_manifest.py --check` | – |
| Sec. 3.1, reference statistics and Table 2 | `python code/08_article_tables.py --table reference` | – |
| Reference directions (`data/kpmp/reference_kpmp*.{json,csv}`) | `python code/02_reference_kpmp.py` | KPMP |
| ANHIR patches, 11,532 MAS and 10,880 H&E | `python code/01_patch_anhir.py` | ANHIR |
| Sec. 3.3, sigma ratios; Sec. 3.6, correction; Sec. 4.8 data | `python code/06_correct_mas.py` | ANHIR patches |
| Table 3 | `python code/08_article_tables.py --table fit` | ANHIR patches |
| Sec. 3.4, resolution | `python code/08_article_tables.py --table resolution` | KPMP |
| Table 4 | `python code/08_article_tables.py --table separation` | both |
| Table 5, Sec. 4.2 slide level, Supplementary Table S2 | `python code/08_article_tables.py --table per-slide --per-slide-csv data/kpmp/per_slide_medians.csv` | both |
| Sec. 4.2, robustness over 20 draws | `python code/08_article_tables.py --table seeds`, with and without `--no-overlap` | both |
| Sec. 4.2, 60 patches per reference slide | `python code/08_article_tables.py --table per-slide --n 1800` | both |
| Sec. 4.2, patch level under other draws | `python code/08_article_tables.py --table separation`, with `--seed 1` and with `--no-overlap` | both |
| Sec. 4.2, whole-slide separation | `python code/03_separability_macenko.py` | ANHIR |
| Table 6, Sec. 4.3 metadata | `python code/00_image_metadata.py --csv data/measurements/anhir_metadata.csv` and `python code/05_hue_by_provider.py --stains HE --out data/measurements/hue_anhir_he.csv` | ANHIR |
| Sec. 4.3, H&E directions | `python code/07_normalize_he.py` | ANHIR patches |
| Sec. 4.4 | `python code/08_article_tables.py --table crossing` | – |
| Table 7 | `python code/05_hue_by_provider.py --out data/measurements/hue_anhir_all.csv` | ANHIR |
| Table 8 | `python code/08_article_tables.py --table nuclei` | ANHIR patches |
| Table 9, anchor vectors | `python code/04_collagen_anchors.py --regions data/anchors/regions.csv` | ANHIR |
| Sec. 4.4 and 4.7, anchors by type and resampled basis | the row above with `--by-type` | ANHIR |
| Sec. 4.8 | `python code/08_article_tables.py --table quantification` | – |
| Figures and Supplementary Figure S1 | `python code/09_figures.py` | ANHIR, patches |

## Source images not included

ANHIR is 12 GB and the 60 KPMP slides are 31 GB. Both are public, each from its
own source, and whoever runs a script says where they are with `--src`,
`--svs` or `--anhir`.

- **ANHIR**, medium-size release: https://anhir.grand-challenge.org/ —
  expects `kidney_1..5/scale-25pc/{HE,MAS}.jpg`.
- **KPMP**, open-access tier, no application needed: https://atlas.kpmp.org/ —
  the 60 slides listed in `data/kpmp/reference_slides.csv`.

The one datum that cannot be regenerated from anything is
`data/anchors/regions.csv`: 46 regions of known anatomical identity marked by
hand over the five slides. The collagen and cytoplasm directions come from
there, and with them every concentration in the article.

## Environment

Python 3.14 with `numpy`, `opencv-python-headless`, `matplotlib`, `scipy` and
`pillow`. See `requirements.txt`. ANHIR's images exceed Pillow's limit, and the
scripts already set `Image.MAX_IMAGE_PIXELS = None`.

Reading KPMP's `.svs` slides additionally needs `openslide-python`, and that
wheel is a binding to the OpenSlide C library. `pip install -r requirements.txt`
installs it from `openslide-bin`, a self-contained build for Linux, macOS and
Windows that `openslide-python` 1.4 or later finds by itself. Without pip, use
`apt-get install openslide-tools` or `brew install openslide`. Only
`02_reference_kpmp.py` and the KPMP rows of `08_article_tables.py` use it.
Without it they say so and skip those rows, and everything that runs on the
data committed here keeps working.

## License

Code is MIT, in `LICENSE`. The data files produced by this work, the
measurements, the manifests, the hand-marked anchors and the figures, are
CC BY 4.0. Neither covers ANHIR's or KPMP's own images, which are not
redistributed here and stay under their own terms.

## Citing this work

Please cite the article. Until it has a DOI, cite this repository and the
commit you used.

---

