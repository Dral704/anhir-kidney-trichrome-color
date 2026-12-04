#!/usr/bin/env python3
"""Figures of the article, from measured pixels.

  fig1_rgb_vs_od.png     The trajectory I = 255*10^(-c*v) as the concentration
                         c varies along a fixed vector: a curve in RGB, a
                         straight line through the origin in OD.
                         Caption: "Vector direction differences in RGB space
                         and OD space."

  fig2_angulo_vectores.png   The collagen and cytoplasm vectors with the angle
                         between them, projected onto the plane they span so
                         the drawn angle is the real one, over the anchor
                         pixel clouds.
                         Caption: "Spectral separation."

  fig3_he_angulo_vectores.png  The same for H&E on the reference slide.
  fig4_he_viraje.png     Per-slide angle of each H&E component to the
                         reference. Not in the current draft.
  fig5_he_comparacion_laminas.png  The five H&E slides with their measured
                         tissue hue.
                         Caption: "Color comparison between H&E slides."

  fig6_mas_original_vs_corregido.png  Ten MAS patches spanning the collagen
                         range, original above and corrected below.
                         Caption: "Top row: Original MAS patches. Bottom row:
                         recolored."

  anchors_examples.png   The 46 anchors, each in a window of its slide with
                         the marked region boxed in green.
                         Caption: "Some of the anchors used to measure
                         spectral directions."

Figures 3 to 6 import the estimation code of 07_normalize_he.py rather than
reimplementing it, so a figure cannot drift from the measurement it shows. The
angle may differ by a tenth of a degree from the one 06_correct_mas.py prints,
which rounds its vectors to three decimals.

Palette validated for color blindness (dE 21.5 protan, 22.8 normal vision),
with distinct markers as a secondary encoding.

Editing the drawn text means replacing the PNGs staged for the article in the
same pass; Docs/figuras_tex/LEEME.md maps these names to the fig1..fig5 the
.tex asks for.

Usage:  python 09_figures.py --anhir /where/ANHIR/is
        python 09_figures.py --help

fig6 needs the corrected patches, so 06_correct_mas.py has to have run or
their shipped copy has to be in place; it is skipped with a message if not.
"""
import argparse
import numpy as np, cv2, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc
from collections import defaultdict

from pathlib import Path
# --- default paths: this repository's own layout -------------------------
# Resolved from where this file sits, so a clone works wherever it is put and
# nothing outside the repository is searched for. ANHIR's slides are not part
# of the repository: --anhir points at wherever they were downloaded.
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_ap = argparse.ArgumentParser(description=__doc__,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--anhir", default=str(_ROOT / "ANHIR" / "dataset_medium"),
                 help="ANHIR root, the folder holding kidney_1..5 "
                      "(default: %(default)s)")
_ap.add_argument("--patches", default=str(_ROOT / "patches" / "original"),
                 help="the H&E patches, for figures 3 to 5 (default: %(default)s)")
_ap.add_argument("--corrected", default=str(_ROOT / "patches" / "corrected"),
                 help="the corrected MAS patches, for figure 6 "
                      "(default: %(default)s)")
_ap.add_argument("--out", default=str(_ROOT / "figures"),
                 help="where to write the PNGs (default: %(default)s)")
_args = _ap.parse_args()
REGIONS_CSV = _ROOT / "data" / "anchors" / "regions.csv"
CONCENTRATIONS_CSV = _ROOT / "data" / "measurements" / "collagen_concentration.csv"
ANHIR = Path(_args.anhir)
if not ANHIR.exists():
    # Better than failing on the first imread, and much better than carrying on
    # and drawing a figure from an empty folder.
    raise SystemExit(f"Cannot find ANHIR's slides at {ANHIR}\n"
                     f"Download the medium-size release from "
                     f"https://anhir.grand-challenge.org/ or pass --anhir.")
PATCHES = Path(_args.patches)
CORRECTED = Path(_args.corrected)
OUT = _args.out
Path(OUT).mkdir(parents=True, exist_ok=True)
C_COL="#B2542B"     # collagen   (validated: dE 21.5 protan)
C_CYT="#6E4BA8"     # cytoplasm
INK="#1c1c1c"; MUTED="#6b6b6b"; GRID="#e2e2e0"; SURF="#fcfcfb"

def to_od(rgb): return -np.log10(np.clip(rgb.astype(float),1,255)/255.0)

def imread(ruta):
    """cv2.imread that says which file it could not read.

    imread returns None for a file that is missing or not an image, and the
    failure then surfaces much later as an error about None having no shape.
    Naming the file here costs one line and saves the hunt.
    """
    im = cv2.imread(str(ruta))
    if im is None:
        raise SystemExit(f"Cannot read the image: {ruta}")
    return im

# --- load the anchor pixels -------------------------------------------------
regs=defaultdict(list)
for ln in open(REGIONS_CSV):
    if ln.startswith(("#","patient")) or not ln.strip(): continue
    p,l,y,x,h,w=ln.strip().split(","); regs[(p,l)].append((int(y),int(x),int(h),int(w)))
px=defaultdict(list)
# A window around every anchor is kept while the slide is open, for the anchor
# mosaic at the end. Cropping here costs nothing; reopening five slides of
# ~14000x7000 px later would cost a minute.
VENTANA=140                      # side of the window shown around each anchor
anclas=[]                        # (patient, label, y, x, crop, offset)
for pat in sorted({k[0] for k in regs}):
    img=imread(ANHIR / pat / "scale-25pc" / "MAS.jpg")
    H,W=img.shape[:2]
    for lab in ("colageno","citoplasma"):
        for y,x,h,w in regs.get((pat,lab),[]):
            px[lab].append(img[y:y+h,x:x+w].reshape(-1,3)[:, ::-1])
            y0=int(np.clip(y+h//2-VENTANA//2,0,max(H-VENTANA,0)))
            x0=int(np.clip(x+w//2-VENTANA//2,0,max(W-VENTANA,0)))
            anclas.append((pat,lab,y,x,
                           img[y0:y0+VENTANA,x0:x0+VENTANA].copy(),
                           (x-x0,y-y0,w,h)))
    del img
rng=np.random.default_rng(0)
def muestra(lab,n=2500):
    a=np.concatenate(px[lab]); return a[rng.choice(len(a),min(n,len(a)),replace=False)]
rgb_col, rgb_cyt = muestra("colageno"), muestra("citoplasma")
od_col,  od_cyt  = to_od(rgb_col), to_od(rgb_cyt)
def vdir(od): v=od.mean(axis=0); return v/np.linalg.norm(v)
v_col, v_cyt = vdir(od_col), vdir(od_cyt)
ang=np.degrees(np.arccos(np.clip(v_col@v_cyt,-1,1)))

def base_ax(ax):
    ax.set_facecolor(SURF)
    for s in ("top","right"): ax.spines[s].set_visible(False)
    for s in ("left","bottom"): ax.spines[s].set_color(GRID); ax.spines[s].set_linewidth(1.2)
    ax.grid(True,color=GRID,lw=0.8,zorder=0); ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED,labelsize=9)

# ===== Figure 1: RGB vs OD ==================================================
fig,axes=plt.subplots(1,2,figsize=(13,6.6),facecolor=SURF)
# Theoretical trajectory: varying the concentration c along a fixed vector v.
# This is the Beer-Lambert relation, not a fit to the points.
conc=np.linspace(0,2.2,120)
tray={nm:(255*10**(-np.outer(conc,v))) for nm,v in (("col",v_col),("cyt",v_cyt))}

ax=axes[0]; base_ax(ax)
ax.scatter(rgb_col[:,0],rgb_col[:,2],s=5,c=C_COL,alpha=.22,marker="o",lw=0,label="collagen",zorder=3)
ax.scatter(rgb_cyt[:,0],rgb_cyt[:,2],s=5,c=C_CYT,alpha=.22,marker="^",lw=0,label="cytoplasm",zorder=3)
for nm,c in (("col",C_COL),("cyt",C_CYT)):
    t=tray[nm]; ax.plot(t[:,0],t[:,2],color=c,lw=2.6,zorder=5)
ax.scatter([255],[255],s=80,facecolor=SURF,edgecolor=INK,lw=1.8,zorder=6)
ax.annotate("white (255,255)\nno stain",(255,255),textcoords="offset points",
            xytext=(-10,-34),ha="right",fontsize=9.5,color=INK,zorder=7)
ax.set_xlim(0,278); ax.set_ylim(0,278)
ax.set_xlabel("channel R (0–255)",color=INK,fontsize=10.5)
ax.set_ylabel("channel B (0–255)",color=INK,fontsize=10.5)
ax.set_title("RGB — curved trajectories",color=INK,fontsize=12.5,pad=12,loc="left")
leg=ax.legend(loc="lower right",frameon=False,fontsize=9.5,markerscale=2.4)
for t in leg.get_texts(): t.set_color(INK)

ax=axes[1]; base_ax(ax)
ax.scatter(od_col[:,0],od_col[:,2],s=5,c=C_COL,alpha=.22,marker="o",lw=0,label="collagen",zorder=3)
ax.scatter(od_cyt[:,0],od_cyt[:,2],s=5,c=C_CYT,alpha=.22,marker="^",lw=0,label="cytoplasm",zorder=3)
mx=1.85
for v,c in ((v_col,C_COL),(v_cyt,C_CYT)):
    k=mx/max(v[0],v[2]); ax.plot([0,v[0]*k],[0,v[2]*k],color=c,lw=2.6,zorder=5)
ax.scatter([0],[0],s=80,facecolor=SURF,edgecolor=INK,lw=1.8,zorder=6)
ax.annotate("origin\nno stain",(0,0),textcoords="offset points",xytext=(16,10),
            fontsize=9.5,color=INK,zorder=7)
ax.set_xlim(-.06,mx); ax.set_ylim(-.06,mx)
ax.set_xlabel("optical density R",color=INK,fontsize=10.5)
ax.set_ylabel("optical density B",color=INK,fontsize=10.5)
ax.set_title("Optical density — straight trajectories",color=INK,fontsize=12.5,pad=12,loc="left")
leg=ax.legend(loc="lower right",frameon=False,fontsize=9.5,markerscale=2.4)
for t in leg.get_texts(): t.set_color(INK)

fig.suptitle("Why deconvolution operates in optical density and not in RGB",
             fontsize=14.5,color=INK,x=.012,ha="left",y=.985)
fig.text(.012,.145,
 "Left  In RGB, varying the concentration of the same stain traces a curve that starts from white: the direction changes point "
 "by point, so there is no single vector that\n"
 "represents the stain.    Right  In optical density that same variation runs along a straight line through the origin. Concentration moves the point along\n"
 "the line; the direction is fixed, and it is what identifies the stain. Deconvolution rests on that property.",
 fontsize=9.6,color=INK,va="top",linespacing=1.55)
fig.text(.012,.022,"Thick lines: theoretical trajectory I = 255·10^(−c·v) as c varies. Points: pixels of the 46 anchors of kidney_1..5 (MAS). "
                   "OD = −log₁₀(I/255), Beer–Lambert law.",fontsize=8.5,color=MUTED)
fig.tight_layout(rect=(0,.20,1,.955)); fig.savefig(f"{OUT}/fig1_rgb_vs_od.png",dpi=200,facecolor=SURF)
print(f"fig1 -> {OUT}/fig1_rgb_vs_od.png")

# ===== Figure 2: the two vectors and the angle between them =================
# Projected onto the plane the two vectors span, so the angle on the page is
# the true angle in 3-D and not a projection artifact.
e1=v_col.copy()
e2=v_cyt-(v_cyt@e1)*e1; e2/=np.linalg.norm(e2)
P=lambda a:(a@e1,a@e2)
fig,ax=plt.subplots(figsize=(7.6,7.0),facecolor=SURF); base_ax(ax)
pc=np.array([P(a) for a in od_col]); py=np.array([P(a) for a in od_cyt])
ax.scatter(pc[:,0],pc[:,1],s=4,c=C_COL,alpha=.16,marker="o",lw=0,zorder=2)
ax.scatter(py[:,0],py[:,1],s=4,c=C_CYT,alpha=.16,marker="^",lw=0,zorder=2)
L=1.0
for v,c,_nm in ((v_col,C_COL,"collagen"),(v_cyt,C_CYT,"cytoplasm")):
    x,y=P(v)
    ax.annotate("",xy=(x*L,y*L),xytext=(0,0),
                arrowprops=dict(arrowstyle="-|>",color=c,lw=2.6,mutation_scale=20),zorder=6)
ax.add_patch(Arc((0,0),.62,.62,angle=0,theta1=0,theta2=ang,color=INK,lw=1.6,zorder=6))
am=np.radians(ang/2)
ax.text(.40*np.cos(am),.40*np.sin(am),f"{ang:.1f}°",fontsize=15,color=INK,fontweight="bold",ha="center")
x,y=P(v_col); ax.text(x*1.03,y-.055,f"collagen (brown)\n[{v_col[0]:.3f}, {v_col[1]:.3f}, {v_col[2]:.3f}]",
                      color=C_COL,fontsize=10.5,fontweight="bold",va="top",ha="left")
x,y=P(v_cyt); ax.text(x*1.02,y*1.06,f"cytoplasm (purple)\n[{v_cyt[0]:.3f}, {v_cyt[1]:.3f}, {v_cyt[2]:.3f}]",
                      color=C_CYT,fontsize=10,fontweight="bold",va="bottom")
ax.scatter([0],[0],s=60,facecolor="none",edgecolor=INK,lw=1.6,zorder=7)
ax.set_xlim(-.12,1.42); ax.set_ylim(-.20,1.02); ax.set_aspect("equal")
ax.set_xlabel("plane spanned by the two vectors  →",color=MUTED,fontsize=9)
ax.set_ylabel("(perpendicular component)",color=MUTED,fontsize=9)
ax.set_title("Two distinguishable stains: the angle between their vectors",
             color=INK,fontsize=13,pad=14,loc="left")
ax.text(.03,.97,"Normalized optical-density vectors.\n"
                "Each pixel cloud aligns with its own vector:\n"
                "concentration moves the points along the\n"
                "direction without changing it.\n\n"
                "The wider the angle, the more separable the two\n"
                "compartments are by deconvolution. Below ~5°\n"
                "they share spectrum, and no method based on\n"
                "color can separate them.",
        transform=ax.transAxes,fontsize=9.5,color=INK,ha="left",va="top",linespacing=1.5)
fig.text(.02,.015,"Measured over the 46 anchors of kidney_1..5 (ANHIR's MAS). "
                  "Pixel cloud projected onto the plane of the two vectors.",
         fontsize=8.5,color=MUTED)
fig.tight_layout(rect=(0,.045,1,1)); fig.savefig(f"{OUT}/fig2_angulo_vectores.png",dpi=200,facecolor=SURF)
print(f"fig2 -> {OUT}/fig2_angulo_vectores.png   angle = {ang:.1f}")


# =============================================================================
# H&E figures (the input domain)
# =============================================================================
# There are no hand-marked anchors in H&E, so the vectors are estimated from the
# patches using the functions of 07_normalize_he.py, including its component
# assignment verified by nuclear enrichment. Importing that module rather than
# reimplementing the estimate is deliberate: the figure cannot then drift away
# from the measurement it illustrates.
import importlib.util as _ilu
_ruta_nh = _HERE / "07_normalize_he.py"
_spec = _ilu.spec_from_file_location("nh", _ruta_nh)
if _spec is None or _spec.loader is None:
    raise SystemExit(f"Cannot load {_ruta_nh}; it must sit next to this script.")
nh = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(nh)

C_HEM = "#3F4FA0"     # hematoxylin (validated: dE 8.9 protan, 23.8 normal vision)
C_EOS = "#C23B78"     # eosin

grupos = nh.collect(str(PATCHES), "HE")
ref_files = grupos["kidney_1"]
od_ref = nh.muestrear_od(ref_files)
e1v, e2v, _ = nh.macenko(od_ref)
# The nuclei decide which component is hematoxylin, by the same function
# 07_normalize_he.py uses. It used to be labeled by proximity to the tabulated
# vectors and then flipped if the nuclei disagreed, which is the same answer
# reached in two steps; the two-step version was a leftover.
h_ref, e_ref, en, _ = nh.asignar_por_nucleos(ref_files, e1v, e2v)
M_ref = np.stack([h_ref, e_ref], axis=1)
vec_he = {"kidney_1": (h_ref, e_ref)}
for pat, fs in grupos.items():
    if pat == "kidney_1":
        continue
    a, b, _ = nh.macenko(nh.muestrear_od(fs))
    h, e, *_ = nh.asignar_a_ref(a, b, h_ref, e_ref)
    vec_he[pat] = (h, e)

# ===== Figure 3: hematoxylin and eosin on the reference slide ==============
ang_he = np.degrees(np.arccos(np.clip(h_ref @ e_ref, -1, 1)))
b1 = h_ref.copy()
b2 = e_ref - (e_ref @ b1) * b1; b2 /= np.linalg.norm(b2)
Q = lambda a: (a @ b1, a @ b2)
rng3 = np.random.default_rng(3)
od = od_ref[(od_ref > 0.15).any(axis=1)]
od = od[rng3.choice(len(od), min(6000, len(od)), replace=False)]
Cc = np.clip(np.linalg.pinv(M_ref) @ od.T, 0, None)
dom_h = Cc[0] >= Cc[1]
pq = np.stack([od @ b1, od @ b2], axis=1)

fig, ax = plt.subplots(figsize=(8.2, 6.2), facecolor=SURF); base_ax(ax)
ax.scatter(pq[dom_h, 0], pq[dom_h, 1], s=4, c=C_HEM, alpha=.16, marker="o", lw=0, zorder=2)
ax.scatter(pq[~dom_h, 0], pq[~dom_h, 1], s=4, c=C_EOS, alpha=.16, marker="^", lw=0, zorder=2)
for v, c in ((h_ref, C_HEM), (e_ref, C_EOS)):
    x, y = Q(v)
    ax.annotate("", xy=(x, y), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=c, lw=2.6, mutation_scale=20), zorder=6)
ax.add_patch(Arc((0, 0), .62, .62, angle=0, theta1=0, theta2=ang_he, color=INK, lw=1.6, zorder=6))
am = np.radians(ang_he / 2)
ax.text(.42 * np.cos(am), .42 * np.sin(am), f"{ang_he:.1f}°", fontsize=15, color=INK,
        fontweight="bold", ha="center")
x, y = Q(h_ref); ax.text(x * 1.03, y - .055, f"hematoxylin (nuclei)\n[{h_ref[0]:.3f}, {h_ref[1]:.3f}, {h_ref[2]:.3f}]",
                         color=C_HEM, fontsize=10.5, fontweight="bold", va="top", ha="left")
x, y = Q(e_ref); ax.text(x * 1.02, y * 1.06, f"eosin (cytoplasm)\n[{e_ref[0]:.3f}, {e_ref[1]:.3f}, {e_ref[2]:.3f}]",
                         color=C_EOS, fontsize=10.5, fontweight="bold", va="bottom")
ax.scatter([0], [0], s=60, facecolor="none", edgecolor=INK, lw=1.6, zorder=7)
ax.set_aspect("equal")
ax.set_xlim(-.12, 1.45); ax.set_ylim(-.22, .78)
ax.set_xlabel("plane spanned by the two vectors  →", color=MUTED, fontsize=9)
ax.set_ylabel("(perpendicular component)", color=MUTED, fontsize=9)
ax.set_title("Reference H&E (kidney_1): the angle between its stains",
             color=INK, fontsize=13, pad=14, loc="left")
ax.text(.03, .97, "Normalized optical-density vectors, estimated by\n"
                  "Macenko over the patches of kidney_1.\n\n"
                  "Assignment verified with the nuclei: hematoxylin\n"
                  f"concentrates in them (×{en.max():.1f}), eosin does not.",
        transform=ax.transAxes, fontsize=9.5, color=INK, ha="left", va="top", linespacing=1.5)
fig.text(.02, .015, "Pixels of kidney_1 (ANHIR's H&E) projected onto the plane of the two vectors,\n"
                    "colored by the stain that dominates their concentration.",
         fontsize=8.5, color=MUTED)
fig.tight_layout(rect=(0, .07, 1, 1)); fig.savefig(f"{OUT}/fig3_he_angulo_vectores.png", dpi=200, facecolor=SURF)
print(f"fig3 -> {OUT}/fig3_he_angulo_vectores.png   angle = {ang_he:.1f}")

# ===== Figure 4: the shift, slide by slide ==================================
# The measurement behind Section 4.3: what departs is the eosin, not the
# hematoxylin, so the color basis is rotated rather than collapsed.
orden = ["kidney_1", "kidney_2", "kidney_3", "kidney_4", "kidney_5"]
dh = [np.degrees(np.arccos(np.clip(vec_he[p][0] @ h_ref, -1, 1))) for p in orden]
de = [np.degrees(np.arccos(np.clip(vec_he[p][1] @ e_ref, -1, 1))) for p in orden]
fig, ax = plt.subplots(figsize=(9.4, 5.2), facecolor=SURF); base_ax(ax)
ys = np.arange(len(orden))[::-1]
for y, a, b in zip(ys, dh, de):
    ax.plot([a, b], [y, y], color=GRID, lw=2, zorder=1)
ax.scatter(dh, ys, s=90, c=C_HEM, marker="o", edgecolor=SURF, lw=2, zorder=3, label="hematoxylin")
ax.scatter(de, ys, s=90, c=C_EOS, marker="^", edgecolor=SURF, lw=2, zorder=3, label="eosin")
for y, a, b in zip(ys, dh, de):
    ax.text(b + 1.2, y, f"{b:.1f}°", va="center", fontsize=9.5, color=INK)
    if a > .05:
        ax.text(a + 1.2, y + .22, f"{a:.1f}°", va="center", fontsize=8.5, color=MUTED)
ax.set_yticks(ys); ax.set_yticklabels([p + ("  (reference)" if p == "kidney_1" else "") for p in orden],
                                      color=INK, fontsize=10)
ax.set_xlim(-1, max(de) * 1.18)
ax.set_xlabel("angle to the same stain in kidney_1 (degrees)", color=INK, fontsize=10)
ax.set_title("The lavender shift: eosin departs, hematoxylin does not",
             color=INK, fontsize=13, pad=12, loc="left")
leg = ax.legend(loc="upper right", frameon=False, fontsize=9.5, ncol=2)
for t in leg.get_texts(): t.set_color(INK)
fig.text(.012, .02, "Hematoxylin in all five slides agrees with the reference to within ~1–2°; eosin in "
                    "kidney_2..5 departs by ~38°.\nThat departure is what 07_normalize_he.py corrects.",
         fontsize=8.8, color=MUTED)
fig.tight_layout(rect=(0, .09, 1, 1)); fig.savefig(f"{OUT}/fig4_he_viraje.png", dpi=200, facecolor=SURF)
print(f"fig4 -> {OUT}/fig4_he_viraje.png   haem {[round(float(x),1) for x in dh]}  eosin {[round(float(x),1) for x in de]}")


# =============================================================================
# Figure 5: chromatic comparison of the five H&E slides
# =============================================================================
# kidney_1 is the only well-stained one; the other four are shifted to lavender.
# The figure shows that at a glance and backs it with the hue measured over the
# tissue, so the claim does not rest on the reader's monitor.
LAMS = ["kidney_1", "kidney_2", "kidney_3", "kidney_4", "kidney_5"]
ALTO = 1000                      # height of each thumbnail, in px

def _mide(img):
    """Median hue and color of the tissue, plus the background color.

    The background is measured over the whole slide, never inside a crop: in a
    tissue-filled crop the light pixels are tubular lumina and the estimate
    comes out false.
    """
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thr, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    tej = g < thr
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return (float(np.median(hsv[:, :, 0][tej])),
            np.median(img[tej], axis=0),          # median BGR of the tissue
            np.median(img[~tej], axis=0))         # median BGR of the background

paneles, datos = [], []
for pat in LAMS:
    im = imread(ANHIR / pat / "scale-25pc" / "HE.jpg")
    h, w = im.shape[:2]
    sm = cv2.resize(im, (max(w * ALTO // h, 1), ALTO), interpolation=cv2.INTER_AREA)
    hue, c_tej, c_fon = _mide(cv2.resize(im, (w // 8, h // 8), interpolation=cv2.INTER_AREA))
    datos.append((pat, hue, c_tej, c_fon))
    paneles.append(sm)
    del im

ancho = max(p.shape[1] for p in paneles) + 24
fig_w = ancho * len(paneles)
lienzo = np.full((ALTO + 150, fig_w, 3), 255, np.uint8)
for i, (sm, (pat, hue, c_tej, _c_fon)) in enumerate(zip(paneles, datos)):
    x0 = i * ancho + (ancho - sm.shape[1]) // 2
    lienzo[92:92 + ALTO, x0:x0 + sm.shape[1]] = sm
    ok = abs(hue - 166) < 12                       # 166 = correct H&E pink
    col = (40, 40, 40)
    cv2.putText(lienzo, pat, (i * ancho + 14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.95, col, 2)
    cv2.putText(lienzo, f"tissue hue = {hue:.0f}", (i * ancho + 14, 66),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (90, 90, 90), 1)
    # A swatch of the median tissue color, so slides can be compared without
    # the comparison depending on how much tissue each one happens to show.
    sw = i * ancho + 14
    cv2.rectangle(lienzo, (sw, ALTO + 104), (sw + 110, ALTO + 140),
                  tuple(int(v) for v in c_tej), -1)
    cv2.rectangle(lienzo, (sw, ALTO + 104), (sw + 110, ALTO + 140), (210, 210, 210), 1)
    cv2.putText(lienzo, "pink (correct)" if ok else "lavender (shifted)",
                (sw + 122, ALTO + 130), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                (60, 60, 60) if ok else (120, 120, 120), 1 if not ok else 2)

barra = np.full((76, fig_w, 3), 255, np.uint8)
cv2.putText(barra, "H&E of the five kidney slides (ANHIR): only kidney_1 is correctly stained",
            (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (25, 25, 25), 2)
cv2.putText(barra, "Median tissue hue in OpenCV units (0-179). The background is neutral in all five, "
                   "and all were scanned on the same equipment: the shift is from the preparation.",
            (14, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (110, 110, 110), 1)
cv2.imwrite(f"{OUT}/fig5_he_comparacion_laminas.png", np.vstack([barra, lienzo]))
print(f"fig5 -> {OUT}/fig5_he_comparacion_laminas.png")
for pat, hue, c_tej, c_fon in datos:
    print(f"   {pat}: hue {hue:5.1f} | tissue BGR {c_tej.round(0)} | background BGR {c_fon.round(0)}")


# ===== Figure 6: ten MAS patches, original above and corrected below =======
# The ten are listed rather than computed. They were picked by hand, spanning
# the collagen range (percentiles 2 to 99 of the 11,532 patches), and no
# quantile rule reproduces that choice, so computing one here would draw a
# different figure from the article's. Everything downstream of the list is
# measured, and the labels come from collagen_concentration.csv. Replace the
# list to show other patches.
DEMO = [
    "kidney_2_MAS_y006592_x004224_1.png",   # col 0.059
    "kidney_2_MAS_y008128_x004800_1.png",   # col 0.080
    "kidney_1_MAS_y002112_x004288_1.png",   # col 0.093
    "kidney_3_MAS_y012992_x001664_1.png",   # col 0.108
    "kidney_2_MAS_y007872_x003136_1.png",   # col 0.124
    "kidney_3_MAS_y006912_x002112_1.png",   # col 0.142
    "kidney_4_MAS_y005696_x001728_1.png",   # col 0.165
    "kidney_5_MAS_y007296_x001024_1.png",   # col 0.196
    "kidney_5_MAS_y007040_x000960_1.png",   # col 0.233
    "kidney_4_MAS_y001024_x001856_1.png",   # col 0.292
]
LADO = 190          # side of each panel on the figure, in px
CABEZA, MEDIO = 34, 30     # height of the label band and of the middle caption

import csv as _csv
_conc = {}
for _r in _csv.DictReader(open(CONCENTRATIONS_CSV, encoding="utf-8")):
    _conc[_r["patch"]] = (float(_r["collagen_mean"]), float(_r["nuclei_frac"]))

_falta = [n for n in DEMO
          if not (CORRECTED / n.split("_MAS_")[0] / "MAS" / n).exists()]
if _falta:
    print(f"fig6 -> SKIPPED: {len(_falta)} corrected patches are missing under "
          f"{CORRECTED}\n        run 06_correct_mas.py first, or pass --corrected")
else:
    W = LADO * len(DEMO)
    tira = np.full((CABEZA + LADO + MEDIO + LADO, W, 3), 255, np.uint8)
    y_sup = CABEZA
    y_inf = CABEZA + LADO + MEDIO
    for i, nombre in enumerate(DEMO):
        lam = nombre.split("_MAS_")[0]
        orig = imread(PATCHES / lam / "MAS" / nombre)
        corr = imread(CORRECTED / lam / "MAS" / nombre)
        x0 = i * LADO
        for y, im in ((y_sup, orig), (y_inf, corr)):
            tira[y:y + LADO, x0:x0 + LADO] = cv2.resize(
                im, (LADO, LADO), interpolation=cv2.INTER_AREA)
        col, nuc = _conc[nombre]
        cv2.putText(tira, f"{lam}  col={col:.3f}", (x0 + 4, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.37, (25, 25, 25), 1, cv2.LINE_AA)
        cv2.putText(tira, f"nuclei={nuc * 100:.0f}%", (x0 + 4, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.37, (110, 110, 110), 1, cv2.LINE_AA)
    cv2.putText(tira, "Below: recolored to conventional Masson "
                      "(collagen blue, cytoplasm red, nuclei violet)",
                (4, CABEZA + LADO + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                (25, 25, 25), 1, cv2.LINE_AA)
    cv2.imwrite(f"{OUT}/fig6_mas_original_vs_corregido.png", tira)
    print(f"fig6 -> {OUT}/fig6_mas_original_vs_corregido.png   "
          f"{len(DEMO)} patches, collagen {_conc[DEMO[0]][0]:.3f}..{_conc[DEMO[-1]][0]:.3f}, "
          f"{tira.shape[1]}x{tira.shape[0]} px")


# ===== Figure 7: the 46 anchors ============================================
# One window per anchor, read from data/anchors/regions.csv, with the marked
# region boxed in green and its surroundings left in as context.
#
# No hue is printed under each panel: OpenCV's hue wraps at 180, so the same
# collagen brown reads as 6 on one anchor and 171 on the next.
#
# Twelve columns because the figure spans both columns of the article: at
# \textwidth each panel is ~1.45 cm, against ~0.93 cm in one column.
COLS = 12
CAB, BANDA = 19, 34        # label band above each panel, section title band
VERDE = (60, 200, 60)

def _banda(texto, ancho, alto=BANDA, escala=0.6, grosor=1, color=(25, 25, 25)):
    b = np.full((alto, ancho, 3), 255, np.uint8)
    cv2.putText(b, texto, (6, alto - 11), cv2.FONT_HERSHEY_SIMPLEX, escala,
                color, grosor, cv2.LINE_AA)
    return b

ANCHO = COLS * VENTANA
bloques = []
for lab, titulo in (("colageno", "Collagen"), ("citoplasma", "Cytoplasm")):
    grupo = [a for a in anclas if a[1] == lab]
    grupo.sort(key=lambda a: (a[0], a[2]))          # by slide, then by y
    bloques.append(_banda(f"{titulo}  --  {len(grupo)} anchors, "
                          f"{VENTANA}x{VENTANA} px window, marked region in green",
                          ANCHO))
    for i0 in range(0, len(grupo), COLS):
        fila = np.full((CAB + VENTANA, ANCHO, 3), 255, np.uint8)
        for j, (pat, _l, y, x, crop, (dx, dy, w, h)) in enumerate(grupo[i0:i0 + COLS]):
            x0 = j * VENTANA
            panel = crop.copy()
            cv2.rectangle(panel, (dx, dy), (dx + w, dy + h), VERDE, 2)
            fila[CAB:CAB + VENTANA, x0:x0 + VENTANA] = panel
            cv2.putText(fila, f"{pat.replace('kidney_', 'k')}  y{y} x{x}",
                        (x0 + 4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                        (60, 60, 60), 1, cv2.LINE_AA)
        bloques.append(fila)

cv2.imwrite(f"{OUT}/anchors_examples.png", np.vstack(bloques))
print(f"anchors -> {OUT}/anchors_examples.png   {len(anclas)} anchors "
      f"({sum(a[1] == 'colageno' for a in anclas)} collagen, "
      f"{sum(a[1] == 'citoplasma' for a in anclas)} cytoplasm)")
