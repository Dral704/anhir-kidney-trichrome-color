#!/usr/bin/env python3
"""Reports what the ANHIR image files declare about their color. (Sec. 4.3)

Per image: embedded ICC profile, EXIF maker, model and software, JPEG chroma
subsampling and quality, and pixel dimensions. Then a summary of how many
images declare no color space, which scanner models appear, and whether the
chroma is subsampled.

No pixel size is inferred: ANHIR publishes no single value for it.

Usage
-----
    python 00_image_metadata.py
    python 00_image_metadata.py --anhir PATH
    python 00_image_metadata.py --csv out.csv

Needs pillow (see requirements.txt).
"""
import argparse
import csv
import sys
from pathlib import Path

try:
    from PIL import Image, ExifTags, JpegImagePlugin
except ImportError:
    sys.exit("pillow is not installed. pip install pillow (see requirements.txt)")

Image.MAX_IMAGE_PIXELS = None          # ANHIR's images exceed Pillow's limit

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent

CAMPOS = ["file", "slide", "stain", "format", "mode", "width", "height",
          "icc_profile", "icc_desc", "exif_make", "exif_model",
          "exif_software", "jpeg_subsampling", "jpeg_quality"]


def perfil(im):
    """Size and description of the embedded ICC profile, or "none"."""
    raw = im.info.get("icc_profile")
    if not raw:
        return "none", ""
    try:
        from PIL import ImageCms
        import io
        p = ImageCms.getOpenProfile(io.BytesIO(raw))
        return f"{len(raw)} bytes", ImageCms.getProfileDescription(p).strip()
    except Exception as e:                                  # noqa: BLE001
        return f"{len(raw)} bytes", f"unreadable ({e.__class__.__name__})"


def exif_de(im):
    out = {}
    try:
        ex = im.getexif()
    except Exception:                                       # noqa: BLE001
        return out
    nombres = {v: k for k, v in ExifTags.TAGS.items()}
    for clave in ("Make", "Model", "Software"):
        t = nombres.get(clave)
        if t is not None and t in ex:
            out[clave] = str(ex[t]).strip()
    return out


def submuestreo(im):
    """JPEG chroma subsampling, as 4:4:4, 4:2:2 or 4:2:0."""
    if im.format != "JPEG":
        return ""
    try:
        s = JpegImagePlugin.get_sampling(im)
    except Exception:                                       # noqa: BLE001
        return "unknown"
    return {0: "4:4:4", 1: "4:2:2", 2: "4:2:0"}.get(s, f"code {s}")


def una(p, raiz):
    rel = p.relative_to(raiz)
    fila = dict.fromkeys(CAMPOS, "")
    fila["file"] = str(rel)
    fila["slide"] = rel.parts[0] if rel.parts else ""
    fila["stain"] = p.stem
    with Image.open(p) as im:
        fila["format"], fila["mode"] = im.format or "", im.mode
        fila["width"], fila["height"] = str(im.size[0]), str(im.size[1])
        fila["icc_profile"], fila["icc_desc"] = perfil(im)
        for k, v in exif_de(im).items():
            fila[f"exif_{k.lower()}"] = v
        fila["jpeg_subsampling"] = submuestreo(im)
        q = im.info.get("quality")
        fila["jpeg_quality"] = q if q is not None else ""
    return fila


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--anhir", default=str(_ROOT / "ANHIR" / "dataset_medium"),
                    help="ANHIR root, the folder holding kidney_1..5 "
                         "(default: %(default)s)")
    ap.add_argument("--csv", default="", help="also write a CSV here")
    a = ap.parse_args()

    raiz = Path(a.anhir)
    if not raiz.exists():
        sys.exit(f"Cannot find ANHIR's slides at {raiz}\n"
                 f"  download the medium-size release from "
                 f"https://anhir.grand-challenge.org/ or pass --anhir")
    print(f"ANHIR: {raiz}")

    imgs = sorted(p for p in raiz.glob("kidney_*/**/*")
                  if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff"))
    if not imgs:
        sys.exit(f"No images under {raiz}/kidney_*")

    filas = []
    for p in imgs:
        try:
            filas.append(una(p, raiz))
        except Exception as e:                              # noqa: BLE001
            print(f"  [skipped] {p.relative_to(raiz)}: "
                  f"{e.__class__.__name__}: {e}", file=sys.stderr)

    print(f"\n{'file':34}{'format':8}{'size':14}{'ICC':12}"
          f"{'subsampling':13}{'model':20}")
    for f in filas:
        print(f"{f['file'][:33]:34}{f['format']:8}"
              f"{f['width']}x{f['height']:<7}{str(f['icc_profile'])[:11]:12}"
              f"{f['jpeg_subsampling']:13}{str(f['exif_model'])[:19]:20}")

    sin = [f for f in filas if f["icc_profile"] == "none"]
    print(f"\n  {len(filas)} images, {len(sin)} without an embedded ICC profile.")
    if len(sin) == len(filas):
        print("  No image declares a color space, so the 8-bit values are")
        print("  device-dependent and sRGB by convention only.")
    mods = sorted({f["exif_model"] for f in filas if f["exif_model"]})
    print(f"  scanner models declared: {', '.join(mods) if mods else 'none'}")
    subs = sorted({f["jpeg_subsampling"] for f in filas if f["jpeg_subsampling"]})
    print(f"  chroma subsampling: {', '.join(subs) if subs else 'n/a'}")
    if any(s in ("4:2:0", "4:2:2") for s in subs):
        print("  Chroma is subsampled, so color is already averaged across")
        print("  neighboring pixels in the release itself.")

    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=CAMPOS)
            w.writeheader()
            w.writerows(filas)
        print(f"\nwritten {a.csv}")


if __name__ == "__main__":
    main()
