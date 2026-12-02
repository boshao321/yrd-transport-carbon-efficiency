"""Step 6. Figures and spatio-temporal tables.

Figures (output/figures): vector PDF for LaTeX, 600 dpi PNG for upload and preview.
  Fig1 (research framework) is drawn in TikZ and kept in the manuscript folder.
  Fig2_study_area   location in China and the 26 cities
  Fig3_kde3d        kernel density of TCEE, TSE, TVE by year
  Fig4_malmquist    global Malmquist index and its EC and BPC components
  Fig5_maps         TCEE, TSE, TVE in 2009, 2013, 2016, 2019 on common class breaks
  Fig6_sde          efficiency weighted standard deviational ellipses and mean center path
  Fig7_dagum        Dagum Gini decomposition, within and between province coefficients
  FigS1_splicing    sample totals before and after splicing
Tables (output/tables_spatiotemporal.xlsx, output/tables_tex): SDE, Dagum Gini, Malmquist.

Base map: administrative division files in config.SRC_GS, used only to draw the maps.
The SDE uses the polygon centroids written by step 3 (data/city_centroids.csv), so the tables
can be rebuilt without the boundary files; the maps are drawn only when the boundary files exist.
Map projections: WGS 84 / UTM zone 50N for the Yangtze River Delta and an Albers equal area
projection for China. Text font: Palatino (TeX Gyre Pagella), as in the MDPI text.
"""
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import matplotlib.font_manager as fm
from matplotlib.patches import Ellipse, Patch, Rectangle, ConnectionPatch, Polygon as MplPolygon
from matplotlib.lines import Line2D
from matplotlib.colors import BoundaryNorm, ListedColormap
from pathlib import Path
from scipy.stats import gaussian_kde
import config as C

# ------------------------------------------------------------------ style
for f_ in ["regular", "italic", "bold", "bolditalic"]:
    p_ = Path(f"/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyrepagella-{f_}.otf")
    if p_.exists():
        fm.fontManager.addfont(str(p_))
SERIF = [n for n in ["Palatino Linotype", "Palatino", "TeX Gyre Pagella", "P052", "URW Palladio L"]
         if any(n == f_.name for f_ in fm.fontManager.ttflist)] + ["DejaVu Serif"]
LW = 0.8                                          # data line width
mpl.rcParams.update({
    "font.family": "serif", "font.serif": SERIF,
    "mathtext.fontset": "custom", "mathtext.rm": SERIF[0], "mathtext.it": f"{SERIF[0]}:italic",
    "mathtext.bf": f"{SERIF[0]}:bold",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "legend.frameon": False, "legend.handlelength": 2.2,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "lines.linewidth": 1.1, "lines.markersize": 3.6,
    "pdf.fonttype": 42, "savefig.dpi": 600, "figure.dpi": 150, "path.simplify": True,
})
MM = 1 / 25.4
FIG = C.OUT / "figures"; FIG.mkdir(parents=True, exist_ok=True)
(C.OUT / "tables_tex").mkdir(parents=True, exist_ok=True)
for f in FIG.glob("Fig*"):
    f.unlink()                                    # figures are regenerated on every run

# colors: low saturation sequential classes for maps, the series colors of Figure 7 elsewhere
INK = "#252525"
SEQ = ["#f4f1e6", "#dbe5d3", "#b7d0c4", "#8fb5b3", "#6b96a6", "#4d7592", "#34536f"]
LINE = ["#0072B2", "#009E73", "#D55E00", "#8E63A9", "#B87900", "#66717E"]
MARK = ["o", "s", "^", "D", "v", "P"]
DASH = ["-", "--", "-.", (0, (1, 1.2)), (0, (5, 1.5, 1, 1.5)), (0, (3, 1))]
DAGUM = {"Within": "#8EB5A2", "Between": "#647F9D", "Transvariation": "#D9B67C", "Overall": "#252525"}
PROV_FILL = {"Shanghai": "#d9b0a3", "Jiangsu": "#b7cfc3", "Zhejiang": "#b3c2d3", "Anhui": "#e5d3ad"}
LAND, EDGE = "#efeee9", "#bdbdb7"
HALO = [pe.withStroke(linewidth=1.5, foreground="white")]

YEARS_SHOW = [2009, 2013, 2016, 2019]
PROV = {31: "Shanghai", 32: "Jiangsu", 33: "Zhejiang", 34: "Anhui"}
EN = {"上海市": "Shanghai", "南京市": "Nanjing", "无锡市": "Wuxi", "常州市": "Changzhou", "苏州市": "Suzhou",
      "南通市": "Nantong", "盐城市": "Yancheng", "扬州市": "Yangzhou", "镇江市": "Zhenjiang", "泰州市": "Taizhou",
      "杭州市": "Hangzhou", "宁波市": "Ningbo", "嘉兴市": "Jiaxing", "湖州市": "Huzhou", "绍兴市": "Shaoxing",
      "金华市": "Jinhua", "舟山市": "Zhoushan", "台州市": "Taizhou", "合肥市": "Hefei", "芜湖市": "Wuhu",
      "马鞍山市": "Ma'anshan", "铜陵市": "Tongling", "安庆市": "Anqing", "滁州市": "Chuzhou", "池州市": "Chizhou",
      "宣城市": "Xuancheng"}


def export(fig, stem):
    fig.savefig(FIG / f"{stem}.pdf", facecolor="white", metadata={"CreationDate": None})
    fig.savefig(FIG / f"{stem}.png", dpi=600, facecolor="white")
    plt.close(fig)


def plabel(ax, k, text="", x=0.0, y=1.02, **kw):
    ax.text(x, y, f"({'abcdefghijklmnop'[k]}){' ' + text if text else ''}", transform=ax.transAxes,
            fontsize=8, ha="left", va="bottom", **kw)


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def scale_north(ax, x0, y0, km, fs=6.5, arrow_dx=None, unit=1000.0, arrow_xy=None, mid=True):
    """Alternating scale bar of km kilometers from (x0, y0) and a north arrow, in projected meters."""
    seg = km * unit / 2
    h = 0.012 * (ax.get_ylim()[1] - ax.get_ylim()[0])
    for i, fc in enumerate(["black", "white"]):
        ax.add_patch(Rectangle((x0 + i * seg, y0), seg, h, fc=fc, ec="black", lw=0.5, zorder=6))
    for v, t in [(0, "0")] + ([(km / 2, f"{km / 2:g}")] if mid else []) + [(km, f"{km:g} km")]:
        ax.text(x0 + v * unit, y0 - 1.2 * h, t, ha="center", va="top", fontsize=fs - 0.5, zorder=6)
    xa = x0 + km * unit + (arrow_dx if arrow_dx is not None else 0.35 * km * unit)
    H = 8 * h
    if arrow_xy is not None:
        xa, y0 = arrow_xy
    ax.add_patch(MplPolygon([[xa, y0 + H], [xa - 0.22 * H, y0], [xa, y0 + 0.3 * H]], closed=True, fc="black", ec="black", lw=0.4, zorder=6))
    ax.add_patch(MplPolygon([[xa, y0 + H], [xa + 0.22 * H, y0], [xa, y0 + 0.3 * H]], closed=True, fc="white", ec="black", lw=0.4, zorder=6))
    ax.text(xa, y0 + H * 1.05, "N", ha="center", va="bottom", fontsize=fs, zorder=6)


# ------------------------------------------------------------------ data
eff = pd.read_csv(C.DATA / "efficiency.csv")
cities = pd.read_csv(C.DATA / "cities.csv")
cent = pd.read_csv(C.DATA / "city_centroids.csv").set_index("city")
eff = eff.merge(cities, on="city")
eff["province"] = (eff["code"] // 10000).map(PROV)
cx, cy = cent["x"], cent["y"]

HAVE_MAPS = Path(C.SRC_MAP).exists()
if HAVE_MAPS:
    import geopandas as gpd
    gall = gpd.read_file(C.SRC_MAP, encoding=C.MAP_ENCODING).to_crs(32650)
    gall["prov"] = gall["gb"].astype(str).str[3:5].astype(int)
    reg = gall[gall["prov"].isin(PROV)].rename(columns={"name": "city"})[["city", "prov", "geometry"]]
    reg["province"] = reg["prov"].map(PROV)
    g = reg[reg["city"].isin(cities["city"])][["city", "province", "geometry"]].copy()
    prov26 = g.dissolve("province")
    xmin, ymin, xmax, ymax = g.total_bounds
    assert len(g) == 26
else:
    print("[06] boundary files not found; maps skipped, tables still written")


def yrd_frame(ax, pad=(12000, 70000, 12000, 12000)):
    ax.set_xlim(xmin - pad[0], xmax + pad[2]); ax.set_ylim(ymin - pad[1], ymax + pad[3])
    ax.set_aspect("equal"); ax.set_axis_off()


# ------------------------------------------------------------------ Fig 2 study area
if HAVE_MAPS:
    AEA = "+proj=aea +lat_1=25 +lat_2=47 +lat_0=0 +lon_0=105 +ellps=GRS80 +units=m +no_defs"
    pr = gpd.read_file(C.SRC_PROV, encoding=C.MAP_ENCODING).to_crs(AEA)
    ln = gpd.read_file(C.SRC_LINES, encoding=C.MAP_ENCODING).to_crs(AEA)
    pr["code"] = pr["gb"].astype(str).str[3:5].astype(int)
    nation = pr.dissolve()
    g_aea = g.to_crs(AEA)

    fig = plt.figure(figsize=(180 * MM, 96 * MM))
    axA = fig.add_axes([0.005, 0.02, 0.40, 0.90])
    axB = fig.add_axes([0.43, 0.02, 0.565, 0.90])
    pr.plot(ax=axA, color=LAND, edgecolor=EDGE, linewidth=0.25)
    pr[pr["code"].isin(PROV)].plot(ax=axA, color="#dfe3e8", edgecolor=EDGE, linewidth=0.25)
    g_aea.plot(ax=axA, color="#647F9D", edgecolor="none")
    nation.boundary.plot(ax=axA, color=INK, linewidth=0.55)
    ln.plot(ax=axA, color=INK, linewidth=0.7)
    X0, Y0, X1, Y1 = pr.total_bounds
    axA.set_xlim(X0 - 1e5, X1 + 1e5); axA.set_ylim(Y0 - 1.2e5, Y1 + 0.6e5)
    axA.set_aspect("equal"); axA.set_axis_off()
    bx0, by0, bx1, by1 = g_aea.total_bounds
    axA.add_patch(Rectangle((bx0 - 4e4, by0 - 4e4), bx1 - bx0 + 8e4, by1 - by0 + 8e4, fill=False, ec=INK, lw=0.7, zorder=5))
    scale_north(axA, X0 + 1.0e5, Y0 + 0.2e5, 1000, arrow_xy=(X0 + 2.5e5, Y1 - 6.5e5))
    axA.legend(handles=[Patch(fc="#647F9D", ec="none", label="Study area"),
                        Patch(fc="#dfe3e8", ec=EDGE, lw=0.4, label="Shanghai, Jiangsu,\nZhejiang, and Anhui"),
                        Line2D([], [], color=INK, lw=0.7, label="National boundary"),
                        Line2D([], [], color=EDGE, lw=0.7, label="Provincial boundary")],
               loc="lower left", bbox_to_anchor=(0.0, 0.10), fontsize=6.5, handlelength=1.6, labelspacing=0.5)
    plabel(axA, 0, "Location in China", x=0.02, y=1.01)

    others = reg[~reg["city"].isin(cities["city"])]
    others.plot(ax=axB, color=LAND, edgecolor="white", linewidth=0.35)
    for pv, col in PROV_FILL.items():
        g[g["province"] == pv].plot(ax=axB, color=col, edgecolor="white", linewidth=0.45)
    reg.dissolve("province").boundary.plot(ax=axB, color="#5f5f5a", linewidth=0.7)
    OFF = {"上海市": (14000, 4000), "舟山市": (30000, -16000), "南通市": (6000, 6000), "泰州市": (2000, -12000),
           "扬州市": (-6000, 14000), "无锡市": (-3000, 8000), "苏州市": (16000, -4000), "南京市": (-16000, 0),
           "镇江市": (6000, 2000), "马鞍山市": (-10000, 2000), "铜陵市": (-8000, 0), "嘉兴市": (4000, 4000),
           "常州市": (-2000, -6000), "湖州市": (-4000, 0), "宁波市": (-6000, -2000), "台州市": (0, 4000)}
    for c_, nm in EN.items():
        pt = g[g["city"] == c_].geometry.representative_point().iloc[0]
        dx, dy = OFF.get(c_, (0, 0))
        axB.text(pt.x + dx, pt.y + dy, nm, fontsize=6.2, ha="center", va="center", color=INK, path_effects=HALO, zorder=7)
    for pv, (px, py) in {"Jiangsu": (690000, 3712000), "Anhui": (598000, 3296000), "Zhejiang": (748000, 3128000)}.items():
        axB.text(px, py, pv, fontsize=8, style="italic", fontweight="bold", color="#4a4a46", ha="center",
                 path_effects=HALO, zorder=7)
    yrd_frame(axB, pad=(15000, 75000, 45000, 12000))
    scale_north(axB, xmin + 5000, ymin - 45000, 100, mid=False)
    axB.legend(handles=[Patch(fc=c, ec="none", label=p) for p, c in PROV_FILL.items()] +
               [Patch(fc=LAND, ec=EDGE, lw=0.4, label="Other cities")],
               loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=6.5, handlelength=1.4,
               frameon=True, framealpha=0.92, edgecolor="none", facecolor="white")
    plabel(axB, 1, "The 26 cities", y=1.01)
    for xy_b in [(0, 1), (0, 0)]:
        corner = (bx1 + 4e4, by1 + 4e4) if xy_b == (0, 1) else (bx1 + 4e4, by0 - 4e4)
        fig.add_artist(ConnectionPatch(xyA=corner, coordsA=axA.transData, xyB=xy_b, coordsB=axB.transAxes,
                                       color="#7a7a74", lw=0.5))
    for s_ in axB.spines.values():
        s_.set_visible(True)
    axB.add_patch(Rectangle((0, 0), 1, 1, transform=axB.transAxes, fill=False, ec=INK, lw=0.7, zorder=8))
    export(fig, "Fig2_study_area")

# ------------------------------------------------------------------ Fig 3 kernel density
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
years = sorted(eff["year"].unique())
fig = plt.figure(figsize=(180 * MM, 66 * MM))
cm_seq = mpl.colors.LinearSegmentedColormap.from_list("seq", SEQ[1:])
for k, v in enumerate(["TCEE", "TSE", "TVE"]):
    ax = fig.add_subplot(1, 3, k + 1, projection="3d")
    ax.set_box_aspect(None, zoom=0.88)
    hi = 1.05
    grid = np.linspace(0, hi, 200)
    Z = np.array([gaussian_kde(eff.loc[eff["year"] == yr, v].to_numpy(), bw_method="silverman")(grid) for yr in years])
    Xg, Yg = np.meshgrid(grid, years)
    ax.plot_surface(Xg, Yg, Z, cmap=cm_seq, rstride=1, cstride=4, linewidth=0.1, edgecolor="#8a8a8a",
                    antialiased=True, alpha=0.95)
    ax.set_xlabel(f"${v}$", labelpad=-4); ax.set_ylabel("Year", labelpad=-2); ax.text2D(1.075, 0.66, "Density", rotation=90, transform=ax.transAxes, ha="center", va="center")
    ax.tick_params(labelsize=6.5, pad=-2)
    ax.set_yticks([2009, 2012, 2015, 2018]); ax.set_xlim(0, hi); ax.set_ylim(2009, 2019)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.1f"))
    ax.zaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
    ax.zaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.1f"))
    ax.view_init(elev=28, azim=-58)
    for a_ in (ax.xaxis, ax.yaxis, ax.zaxis):
        a_.pane.set_facecolor("white"); a_.pane.set_edgecolor("#d9d9d4")
        a_._axinfo["grid"].update(color="#e3e3de", linewidth=0.4)
    ax.text2D(0.02, 0.92, f"({'abc'[k]})", transform=ax.transAxes, fontsize=8)
fig.subplots_adjust(left=0.0, right=0.955, bottom=0.03, top=0.99, wspace=0.10)
export(fig, "Fig3_kde3d")

# ------------------------------------------------------------------ Fig 4 Malmquist
mm = eff.dropna(subset=["GMI"]).groupby("year")[["GMI", "EC", "BPC"]].agg(lambda s: np.exp(np.log(s).mean()))
fig, ax = plt.subplots(figsize=(150 * MM, 62 * MM), layout="constrained")
xx = np.arange(len(mm)); wd = 0.36
ax.bar(xx - wd / 2, mm["EC"], wd, color=DAGUM["Within"], ec="white", lw=0.4, label="EC (efficiency change)")
ax.bar(xx + wd / 2, mm["BPC"], wd, color=DAGUM["Between"], ec="white", lw=0.4, label="BPC (best practice change)")
ax.plot(xx, mm["GMI"], color=INK, marker="o", ms=3.4, lw=LW, label="GMI")
for i, v in enumerate(mm["GMI"]):
    ax.text(i, max(v, mm["BPC"].iloc[i], mm["EC"].iloc[i]) + 0.025, f"{v:.3f}", ha="center", va="bottom", fontsize=6, color=INK)
ax.axhline(1, color="#7a7a74", lw=0.6, ls="--")
ax.set_xticks(xx); ax.set_xticklabels([f"{y - 1}–{str(y)[2:]}" for y in mm.index])
ax.set_ylim(0.6, mm.to_numpy().max() * 1.15); ax.set_ylabel("Geometric mean across 26 cities")
ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.1f"))
ax.legend(ncol=3, loc="upper left"); clean(ax)
export(fig, "Fig4_malmquist")

# ------------------------------------------------------------------ Fig 5 maps (3 x 4)
BREAKS = [0.0, 0.20, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00]
if HAVE_MAPS:
    cmap = ListedColormap(SEQ); norm = BoundaryNorm(BREAKS, cmap.N)
    fig, axes = plt.subplots(3, 4, figsize=(180 * MM, 146 * MM), gridspec_kw=dict(wspace=0.02, hspace=0.02))
    fig.subplots_adjust(left=0.05, right=0.995, top=0.965, bottom=0.085)
    for r_, v in enumerate(["TCEE", "TSE", "TVE"]):
        for c_, yr in enumerate(YEARS_SHOW):
            ax = axes[r_, c_]
            m = g.merge(eff[eff["year"] == yr][["city", v]], on="city")
            m.plot(column=v, cmap=cmap, norm=norm, edgecolor="white", linewidth=0.3, ax=ax)
            prov26.boundary.plot(ax=ax, color="#5f5f5a", linewidth=0.5)
            yrd_frame(ax, pad=(8000, 8000, 8000, 8000))
            if r_ == 0:
                ax.set_title(str(yr), fontsize=8.5, pad=3)
            ax.text(0.0, 0.97, f"({'abcdefghijkl'[4 * r_ + c_]})", transform=ax.transAxes, fontsize=8, ha="left", va="top")
            if c_ == 0:
                ax.text(-0.06, 0.5, f"${v}$", transform=ax.transAxes, rotation=90, ha="center", va="center", fontsize=9)
    scale_north(axes[2, 0], xmin + 2000, ymin + 2000, 100, fs=6, mid=False)
    labs = [f"{a:.1f}–{b:.1f}" for a, b in zip(BREAKS[:-1], BREAKS[1:])]
    fig.legend(handles=[Patch(fc=c, ec="#9a9a94", lw=0.3, label=l) for c, l in zip(SEQ, labs)], loc="lower center",
               ncol=7, bbox_to_anchor=(0.52, 0.005), fontsize=7, handlelength=1.6, columnspacing=1.2,
               title="Efficiency score", title_fontsize=7.5)
    export(fig, "Fig5_maps")


# ------------------------------------------------------------------ SDE and mean center
def sde(x, y, w):
    """Weighted standard deviational ellipse (Yuill, 1971), one standard deviation with the
    sqrt(2) correction used by ArcGIS. Axes from the eigenvectors of the weighted covariance."""
    W = w.sum(); mx = (w * x).sum() / W; my = (w * y).sum() / W
    dx, dy = x - mx, y - my
    S = np.array([[(w * dx * dx).sum(), (w * dx * dy).sum()], [(w * dx * dy).sum(), (w * dy * dy).sum()]]) / W
    val, vec = np.linalg.eigh(S)
    major = vec[:, 1]
    az = np.degrees(np.arctan2(major[0], major[1])) % 180       # azimuth of major axis, clockwise from north
    a, b = np.sqrt(2 * val[1]), np.sqrt(2 * val[0])             # semi-axes (m)
    return mx, my, a, b, az


rows = []
for yr, gg in eff.groupby("year"):
    x = cx.loc[gg["city"]].to_numpy(); y = cy.loc[gg["city"]].to_numpy(); w = gg["TCEE"].to_numpy()
    mx, my, a, b, az = sde(x, y, w)
    rows.append([yr, mx, my, a / 1000, b / 1000, az, np.pi * a * b / 1e6, b / a])
sd = pd.DataFrame(rows, columns=["year", "x", "y", "semi_major_km", "semi_minor_km", "azimuth_deg", "area_km2", "flattening_b_a"])
from pyproj import Transformer
lon, lat = Transformer.from_crs(32650, 4326, always_xy=True).transform(sd["x"].to_numpy(), sd["y"].to_numpy())
sd.insert(1, "lon", np.round(lon, 4)); sd.insert(2, "lat", np.round(lat, 4))
sd["centre_shift_km"] = np.hypot(sd["x"].diff(), sd["y"].diff()) / 1000
sd["shift_bearing_deg"] = np.degrees(np.arctan2(sd["x"].diff(), sd["y"].diff())) % 360


def place_labels(xs, ys, r, w, h):
    """Greedy placement of point labels. Each label (a box of width w and height h in data units)
    is tried at twelve positions around its point, and the position whose box lies farthest from
    the other points, the path segments, and the labels already placed is kept."""
    ang = np.radians(np.arange(0, 360, 30))
    pts = np.c_[xs, ys]
    segs = [(pts[j], pts[j + 1]) for j in range(len(pts) - 1)]

    def box_pts(cx_, cy_):
        gx, gy = np.meshgrid(np.linspace(cx_ - w / 2, cx_ + w / 2, 5), np.linspace(cy_ - h / 2, cy_ + h / 2, 3))
        return np.c_[gx.ravel(), gy.ravel()]

    def dist_seg(P, a, b):
        v = b - a; t = np.clip(((P - a) @ v) / max(v @ v, 1e-12), 0, 1)
        return np.hypot(*(a + t[:, None] * v - P).T)

    placed, out = [], []
    for i, (x, y) in enumerate(pts):
        best, bs = None, -np.inf
        for a, rr in [(a_, r_) for r_ in (r, 1.8 * r) for a_ in ang]:
            cx_, cy_ = x + np.cos(a) * (rr + w / 2), y + np.sin(a) * (rr + h / 2)
            B = box_pts(cx_, cy_)
            d = [np.min(np.hypot(B[:, 0] - px, B[:, 1] - py)) for k_, (px, py) in enumerate(pts)]
            d += [np.min(dist_seg(B, a_, b_)) for a_, b_ in segs]
            d += [np.min(np.hypot(B[:, 0] - qx, B[:, 1] - qy)) - 0.5 * w for qx, qy in placed]
            sc = min(d) - 0.15 * (rr - r)          # prefer the nearer ring when it is clear
            if sc > bs:
                best, bs = (cx_, cy_), sc
        placed.append(best); out.append(best)
    return out


if HAVE_MAPS:
    fig = plt.figure(figsize=(180 * MM, 82 * MM))
    axA = fig.add_axes([0.0, 0.03, 0.53, 0.90])
    axB = fig.add_axes([0.615, 0.13, 0.375, 0.79])
    g.plot(ax=axA, color=LAND, edgecolor="white", linewidth=0.4)
    prov26.boundary.plot(ax=axA, color="#9a9a94", linewidth=0.5)
    for i, yr in enumerate(YEARS_SHOW):
        r = sd[sd["year"] == yr].iloc[0]
        axA.add_patch(Ellipse((r.x, r.y), 2 * r.semi_major_km * 1000, 2 * r.semi_minor_km * 1000, angle=90 - r.azimuth_deg,
                              fill=False, ls=DASH[i], ec=LINE[i], lw=1.0, label=str(yr), zorder=4))
        axA.plot(r.x, r.y, marker=MARK[i], ms=3.2, color=LINE[i], mec="white", mew=0.3, ls="none", zorder=5)
    yrd_frame(axA, pad=(10000, 55000, 10000, 10000))
    axA.legend(loc="upper right", bbox_to_anchor=(1.0, 0.98), title="Ellipse and center", title_fontsize=7)
    scale_north(axA, xmin + 5000, ymin - 35000, 100, mid=False)
    plabel(axA, 0, "Standard deviational ellipses", y=0.97)

    ax = axB
    xs, ys = sd["x"].to_numpy() / 1000, sd["y"].to_numpy() / 1000
    yr_cols = mpl.colors.LinearSegmentedColormap.from_list("yr", ["#b8c7d6", "#34536f"])(np.linspace(0, 1, len(xs)))
    for i in range(len(xs) - 1):
        ax.annotate("", xy=(xs[i + 1], ys[i + 1]), xytext=(xs[i], ys[i]),
                    arrowprops=dict(arrowstyle="-|>", color=yr_cols[i + 1], lw=0.9, mutation_scale=6, shrinkA=2.5, shrinkB=2.5))
    ax.scatter(xs, ys, c=yr_cols, s=13, edgecolor=INK, linewidth=0.35, zorder=3)
    span = max(np.ptp(xs), np.ptp(ys))
    xc, yc = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    hx = np.ptp(xs) / 2 + 9; hy = max(np.ptp(ys) / 2 + 8, 0.78 * hx)
    ax.set_xlim(xc - hx, xc + hx); ax.set_ylim(yc - hy, yc + hy)
    # the 2012 and 2019 centers lie 2.5 km apart between crossing segments; 2012 gets a leader line
    MANUAL = {2012: (-10.0, 6.0), 2019: (3.6, 1.8), 2014: (-4.2, 0.9), 2015: (-4.4, -0.4)}
    for (lx, ly), yr, x_, y_ in zip(place_labels(xs, ys, 0.035 * span, 0.10 * span, 0.04 * span), sd["year"].astype(int), xs, ys):
        if yr in MANUAL:
            lx, ly = x_ + MANUAL[yr][0], y_ + MANUAL[yr][1]
            if yr == 2012:
                ax.plot([lx + 1.6, x_ - 0.5], [ly - 0.6, y_ + 0.3], color="#7a7a74", lw=0.4, zorder=2)
        ax.text(lx, ly, str(yr), fontsize=6.3, ha="center", va="center", color=INK)
    ax.set_xlabel("Easting (km)"); ax.set_ylabel("Northing (km)")
    ax.set_aspect("equal", adjustable="box"); clean(ax)
    plabel(ax, 1, "Path of the mean center", y=1.03)
    export(fig, "Fig6_sde")


# ------------------------------------------------------------------ Dagum Gini
def dagum(y, grp):
    y = np.asarray(y, float); grp = np.asarray(grp)
    n = len(y); mu = y.mean()
    G = np.abs(y[:, None] - y[None, :]).sum() / (2 * n * n * mu)
    labs = sorted(set(grp), key=lambda k: y[grp == k].mean())        # ascending group means
    p = {k: (grp == k).sum() / n for k in labs}
    s = {k: (grp == k).sum() * y[grp == k].mean() / (n * mu) for k in labs}
    Gjj = {k: np.abs(y[grp == k][:, None] - y[grp == k][None, :]).sum() /
              (2 * (grp == k).sum() ** 2 * y[grp == k].mean()) for k in labs}
    Gw = sum(Gjj[k] * p[k] * s[k] for k in labs)
    Gnb = Gt = 0.0; Gjh = {}
    for a in range(1, len(labs)):
        for b in range(a):
            j, h = labs[a], labs[b]
            yj, yh = y[grp == j], y[grp == h]
            diff = yj[:, None] - yh[None, :]
            gjh = np.abs(diff).sum() / (len(yj) * len(yh) * (yj.mean() + yh.mean()))
            d = np.clip(diff, 0, None).mean(); pp = np.clip(-diff, 0, None).mean()
            D = (d - pp) / (d + pp) if d + pp > 0 else 0.0
            wgt = p[j] * s[h] + p[h] * s[j]
            Gnb += gjh * wgt * D; Gt += gjh * wgt * (1 - D); Gjh[frozenset((h, j))] = gjh
    assert abs(G - (Gw + Gnb + Gt)) < 1e-10, "Dagum decomposition does not add up"
    return G, Gw, Gnb, Gt, Gjj, Gjh


PAIRS = [("Jiangsu", "Shanghai"), ("Zhejiang", "Shanghai"), ("Anhui", "Shanghai"),
         ("Jiangsu", "Zhejiang"), ("Jiangsu", "Anhui"), ("Zhejiang", "Anhui")]
rows = []
for yr, gg in eff.groupby("year"):
    G, Gw, Gnb, Gt, Gjj, Gjh = dagum(gg["TCEE"], gg["province"])
    r = {"year": yr, "G": G, "G_within": Gw, "G_between": Gnb, "G_transvariation": Gt,
         "share_within": Gw / G, "share_between": Gnb / G, "share_transvariation": Gt / G}
    r.update({f"Gjj_{k}": v for k, v in Gjj.items()})
    r.update({f"Gjh_{a_}-{b_}": Gjh[frozenset((a_, b_))] for a_, b_ in PAIRS})
    rows.append(r)
dg = pd.DataFrame(rows)

fig = plt.figure(figsize=(180 * MM, 98 * MM))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.12], hspace=0.72, wspace=0.26, left=0.075, right=0.925, top=0.895, bottom=0.095)
ax = fig.add_subplot(gs[0, :])
bot = np.zeros(len(dg))
for v, lab in [("share_within", "Within"), ("share_between", "Between"), ("share_transvariation", "Transvariation")]:
    ax.bar(dg["year"], 100 * dg[v], bottom=bot, color=DAGUM[lab], ec="white", lw=0.5, width=0.62, label=lab)
    bot += 100 * dg[v]
ax.set_ylabel("Contribution (%)"); ax.set_ylim(0, 100); ax.set_xlim(2008.4, 2019.6)
ax2 = ax.twinx()
ax2.plot(dg["year"], dg["G"], color=DAGUM["Overall"], marker="o", ms=3.4, lw=LW, label="Overall Gini")
ax2.set_ylim(0, 0.5); ax2.set_ylabel("Overall Gini coefficient")
ax2.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.1f"))
ax.spines["top"].set_visible(False); ax2.spines["top"].set_visible(False)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.01), handlelength=1.6)
ax.set_xticks(range(2009, 2020)); ax.set_xlabel("Year")
plabel(ax, 0, x=-0.06, y=1.04)
axb = fig.add_subplot(gs[1, 0]); axc = fig.add_subplot(gs[1, 1])
for i, kk in enumerate(["Jiangsu", "Zhejiang", "Anhui"]):
    axb.plot(dg["year"], dg[f"Gjj_{kk}"], color=LINE[i], marker=MARK[i], ls=DASH[i], lw=LW, ms=3.2, label=kk)
axb.set_ylabel("Within province Gini"); axb.set_ylim(0, 0.5)
axb.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01), handlelength=2.4)
for i, (a_, b_) in enumerate(PAIRS):
    axc.plot(dg["year"], dg[f"Gjh_{a_}-{b_}"], color=LINE[i], marker=MARK[i], ls=DASH[i], lw=LW, ms=3.0, label=f"{a_}–{b_}")
axc.set_ylabel("Between province Gini"); axc.set_ylim(0, 0.7)
axc.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01), handlelength=2.4, fontsize=6.5, columnspacing=1.0)
for k, a in enumerate([axb, axc]):
    a.set_xlabel("Year"); a.set_xticks([2009, 2011, 2013, 2015, 2017, 2019]); a.set_xlim(2008.5, 2019.5)
    a.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.1f")); clean(a)
    plabel(a, k + 1, x=-0.16, y=1.04)
export(fig, "Fig7_dagum")

# ------------------------------------------------------------------ Fig S1 sample totals before and after splicing
dd = pd.read_csv(C.DATA / "dea_inputs.csv")
SER = [("L", "Transport employment ($10^4$ persons)", 1), ("E", "Transport energy ($10^4$ t sce)", 100),
       ("Z3", "Freight volume ($10^8$ t)", 1e4), ("P", "Road passengers ($10^8$)", 1e4)]
fig, axes = plt.subplots(1, 4, figsize=(180 * MM, 50 * MM), layout="constrained")
for k, (v, ttl, sc) in enumerate(SER):
    a = axes[k]; tot = dd.groupby("year")[[v, f"{v}_alt"]].sum() / sc
    a.plot(tot.index, tot[f"{v}_alt"], color=LINE[5], lw=LW, ls="--", marker="o", ms=2.4, label="Before splicing")
    a.plot(tot.index, tot[v], color=LINE[0], lw=LW, marker="s", ms=2.4, label="After splicing")
    a.set_title(ttl, fontsize=7.5); a.set_xticks([2009, 2012, 2015, 2018]); a.set_xlabel("Year")
    plabel(a, k, x=-0.02, y=1.12); clean(a)
axes[0].legend(fontsize=6, loc="best")
export(fig, "FigS1_splicing")

# ------------------------------------------------------------------ tables
with pd.ExcelWriter(C.OUT / "tables_spatiotemporal.xlsx") as xw:
    sd.drop(columns=["x", "y"]).to_excel(xw, sheet_name="T7_sde", index=False)
    dg.to_excel(xw, sheet_name="T8_dagum_gini", index=False)
    mm.reset_index().to_excel(xw, sheet_name="T9_malmquist_geomean", index=False)
for nm, t in [("T7_sde", sd.drop(columns=["x", "y"])), ("T8_dagum_gini", dg[["year", "G", "G_within", "G_between",
              "G_transvariation", "share_within", "share_between", "share_transvariation"]])]:
    t2 = t.copy()
    for c in t2.columns[1:]:
        t2[c] = t2[c].map(lambda v: f"{v:.3f}" if pd.notna(v) else "")
    (C.OUT / "tables_tex" / f"{nm}.tex").write_text(t2.to_latex(index=False, escape=True), encoding="utf-8")
print(f"[06] figures: {len(list(FIG.glob('*.pdf')))}; Gini {dg.G.iloc[0]:.3f} -> {dg.G.iloc[-1]:.3f}; "
      f"centre moved {sd.centre_shift_km.sum():.1f} km in total")
