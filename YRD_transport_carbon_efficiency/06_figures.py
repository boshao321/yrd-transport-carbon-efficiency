"""Step 6. Figures and spatio-temporal tables for the manuscript (MDPI Land style).

Figures (output/figures; vector PDF for LaTeX, 600 dpi LZW TIFF for upload, 300 dpi PNG preview):
  (Fig1, the research framework, is drawn by hand and kept in the manuscript folder.)
  Fig2_study_area      the 26 cities within Shanghai, Jiangsu, Zhejiang, and Anhui
  Fig3_network         structure of the two-stage network SBM
  Fig4_kde3d           three-dimensional kernel density of TCEE, TSE, TVE, 2009-2019
  Fig5_malmquist       global Malmquist index and its EC / BPC components
  Fig6_maps            TCEE, TSE, TVE by city in 2009, 2013, 2016, 2019 (common class breaks)
  Fig7_sde             efficiency-weighted standard deviational ellipses and mean-center path
  Fig8_dagum           Dagum (1997) Gini decomposition, within- and between-province Gini
Tables (output/tables_spatiotemporal.xlsx and tables_tex/): SDE parameters, Dagum Gini, Malmquist.
Text font: Palatino, as in the MDPI text. Projection: WGS 84 / UTM zone 50N (EPSG:32650).
Colors: ColorBrewer YlGnBu (maps, densities) and a muted qualitative palette for lines; all are colorblind safe.
"""
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Ellipse, FancyArrow, FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import BoundaryNorm
from scipy.stats import gaussian_kde
import config as C

PAL = ["#1b4f72", "#d35400", "#1e8449", "#7d3c98", "#b9770e", "#2e86c1"]
# Palatino, the text font of MDPI journals (mathpazo); TeX Gyre Pagella or URW P052 where Palatino is absent.
import matplotlib.font_manager as fm
from pathlib import Path
for f_ in ["/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyrepagella-regular.otf",
           "/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyrepagella-italic.otf",
           "/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyrepagella-bold.otf",
           "/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyrepagella-bolditalic.otf"]:
    if Path(f_).exists():
        fm.fontManager.addfont(f_)
SERIF = [n for n in ["Palatino Linotype", "Palatino", "TeX Gyre Pagella", "P052", "URW Palladio L"]
         if any(n == f_.name for f_ in fm.fontManager.ttflist)] + ["DejaVu Serif"]
mpl.rcParams.update({
    "font.family": "serif", "font.serif": SERIF,
    "mathtext.fontset": "custom", "mathtext.rm": SERIF[0], "mathtext.it": f"{SERIF[0]}:italic",
    "mathtext.bf": f"{SERIF[0]}:bold", "mathtext.cal": SERIF[0], "mathtext.sf": SERIF[0], "mathtext.tt": SERIF[0],
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.prop_cycle": mpl.cycler(color=PAL), "axes.linewidth": 0.6,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "lines.linewidth": 1.2, "lines.markersize": 4,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600, "figure.dpi": 150,
    "svg.hashsalt": "tcee", "path.simplify": True,
})
MM = 1 / 25.4
FIG = C.OUT / "figures"; FIG.mkdir(parents=True, exist_ok=True)
for f in FIG.glob("Fig*"):
    f.unlink()                                   # figures are regenerated on every run
YEARS_SHOW = [2009, 2013, 2016, 2019]
PROV = {31: "Shanghai", 32: "Jiangsu", 33: "Zhejiang", 34: "Anhui"}
PROV_COL = {"Shanghai": "#c0392b", "Jiangsu": "#2874a6", "Zhejiang": "#239b56", "Anhui": "#b9770e"}
EN = {"上海市": "Shanghai", "南京市": "Nanjing", "无锡市": "Wuxi", "常州市": "Changzhou", "苏州市": "Suzhou",
      "南通市": "Nantong", "盐城市": "Yancheng", "扬州市": "Yangzhou", "镇江市": "Zhenjiang", "泰州市": "Taizhou (JS)",
      "杭州市": "Hangzhou", "宁波市": "Ningbo", "嘉兴市": "Jiaxing", "湖州市": "Huzhou", "绍兴市": "Shaoxing",
      "金华市": "Jinhua", "舟山市": "Zhoushan", "台州市": "Taizhou (ZJ)", "合肥市": "Hefei", "芜湖市": "Wuhu",
      "马鞍山市": "Ma'anshan", "铜陵市": "Tongling", "安庆市": "Anqing", "滁州市": "Chuzhou", "池州市": "Chizhou",
      "宣城市": "Xuancheng"}
YLGNBU = ["#ffffcc", "#c7e9b4", "#7fcdbb", "#41b6c4", "#1d91c0", "#225ea8", "#0c2c84"]
HALO = [pe.withStroke(linewidth=1.6, foreground="white")]


def export(fig, stem):
    fig.savefig(FIG / f"{stem}.pdf", facecolor="white", metadata={"CreationDate": None})
    fig.savefig(FIG / f"{stem}.png", dpi=300, facecolor="white")
    fig.savefig(FIG / f"{stem}.tif", dpi=600, facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def plabel(ax, k, text="", x=0.0, y=1.02, **kw):
    ax.text(x, y, f"({'abcdefghijklmnop'[k]}){' ' + text if text else ''}", transform=ax.transAxes,
            fontsize=8, ha="left", va="bottom", **kw)


eff = pd.read_csv(C.DATA / "efficiency.csv")
cities = pd.read_csv(C.DATA / "cities.csv")
eff = eff.merge(cities, on="city")
eff["province"] = (eff["code"] // 10000).map(PROV)
gall = gpd.read_file(C.SRC_SHP).to_crs(32650)
gall["prov"] = gall["gb"].astype(str).str[3:5].astype(int)
reg = gall[gall["prov"].isin(PROV)].rename(columns={"name": "city"})[["city", "prov", "geometry"]]
reg["province"] = reg["prov"].map(PROV)
g = reg[reg["city"].isin(cities["city"])][["city", "province", "geometry"]].copy()
prov_all = reg.dissolve("province")
prov26 = g.dissolve("province")
cent = g.set_index("city").geometry.centroid
cx, cy = cent.x, cent.y
xmin, ymin, xmax, ymax = g.total_bounds


def add_scale_north(ax, x0, y0, km=100, fs=6):
    ax.plot([x0, x0 + km * 1000], [y0, y0], color="black", lw=1.2, solid_capstyle="butt")
    ax.plot([x0, x0 + km * 500], [y0, y0], color="white", lw=0.6, solid_capstyle="butt")
    ax.text(x0, y0 - 9000, "0", ha="center", va="top", fontsize=fs - 1)
    ax.text(x0 + km * 1000, y0 - 9000, f"{km} km", ha="center", va="top", fontsize=fs - 1)
    ax.add_patch(FancyArrow(x0 + km * 1000 + 55000, y0 - 5000, 0, 40000, width=3500, head_width=14000,
                            head_length=14000, color="black"))
    ax.text(x0 + km * 1000 + 55000, y0 + 50000, "N", ha="center", va="bottom", fontsize=fs)


def box(ax, x, y, w, h, text, fc, ec, fs=6.6, bold=False, tc="black", r=0.012):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, x0, y0, x1, y1, col="#4d4d4d", lw=1.0, ms=7):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=ms, color=col, lw=lw,
                                 shrinkA=0, shrinkB=0))


# ------------------------------------------------------------------ Fig 2 study area
fig, axes = plt.subplots(1, 2, figsize=(180 * MM, 92 * MM), layout="constrained", gridspec_kw={"width_ratios": [1, 1.25]})
ax = axes[0]
reg.plot(ax=ax, color="#f2f3f4", edgecolor="#bfc9ca", linewidth=0.3)
for pv, col in PROV_COL.items():
    gg = g[g["province"] == pv]
    gg.plot(ax=ax, color=col, alpha=0.55, edgecolor="white", linewidth=0.3)
prov_all.boundary.plot(ax=ax, color="#2c3e50", linewidth=0.6)
for pv, dxy in {"Jiangsu": (0, 60000), "Zhejiang": (0, -60000), "Anhui": (-30000, 0), "Shanghai": (95000, 0)}.items():
    c_ = prov_all.loc[pv].geometry.representative_point()
    ax.text(c_.x + dxy[0], c_.y + dxy[1], pv, fontsize=7, ha="center", va="center", fontweight="bold",
            color="#2c3e50", path_effects=HALO)
X0, Y0, X1, Y1 = reg.total_bounds
ax.set_xlim(X0 - 20000, X1 + 140000); ax.set_ylim(Y0 - 60000, Y1 + 20000)
add_scale_north(ax, X0 + 10000, Y0 - 35000)
ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel("")
handles = [mpl.patches.Patch(fc=c, alpha=0.55, ec="none", label=f"Study cities, {p}") for p, c in PROV_COL.items()]
handles.append(mpl.patches.Patch(fc="#f2f3f4", ec="#bfc9ca", label="Other cities"))
ax.legend(handles=handles, loc="upper right", frameon=True, fontsize=6.5, framealpha=0.9, edgecolor="#bfc9ca")
plabel(ax, 0, "Location within the four provinces")
ax = axes[1]
for pv, col in PROV_COL.items():
    g[g["province"] == pv].plot(ax=ax, color=col, alpha=0.35, edgecolor="white", linewidth=0.5)
prov26.boundary.plot(ax=ax, color="#2c3e50", linewidth=0.6)
OFF = {"上海市": (25000, 0), "舟山市": (25000, -10000), "南通市": (0, 10000), "泰州市": (12000, -8000), "扬州市": (-12000, 10000),
       "无锡市": (-6000, 10000), "苏州市": (10000, -8000), "南京市": (-14000, -2000), "镇江市": (8000, 6000),
       "马鞍山市": (-8000, 0), "铜陵市": (-12000, -4000), "嘉兴市": (0, 6000), "常州市": (-4000, -6000)}
for c_, nm in EN.items():
    pt = g[g["city"] == c_].geometry.representative_point().iloc[0]
    dx, dy = OFF.get(c_, (0, 0))
    ax.text(pt.x + dx, pt.y + dy, nm, fontsize=6, ha="center", va="center", color="#17202a", path_effects=HALO)
ax.set_xlim(xmin - 10000, xmax + 40000); ax.set_ylim(ymin - 50000, ymax + 10000)
add_scale_north(ax, xmin + 10000, ymin - 30000)
ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel("")
plabel(ax, 1, "The 26 cities of the urban agglomeration")
export(fig, "Fig2_study_area")

# ------------------------------------------------------------------ Fig 3 network structure
fig = plt.figure(figsize=(180 * MM, 78 * MM))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
G1, G2, R1 = "#1e8449", "#2874a6", "#c0392b"
box(ax, 0.02, 0.38, 0.17, 0.42, "Stage 1 inputs\n\nTransport employment ($L$)\nFixed asset investment ($K$)\nHighway length ($H$)\nTransport energy ($E$)",
    "white", "#566573", fs=7)
box(ax, 0.25, 0.45, 0.18, 0.28, "Stage 1\nService production\n\nService stage efficiency\n$TSE$", "#d5f5e3", G1, fs=7.5, bold=True)
box(ax, 0.49, 0.40, 0.18, 0.38, "Links $z$\n(stage 1 outputs,\nstage 2 inputs)\n\nFreight turnover\nPostal business volume\nFreight volume",
    "white", "#566573", fs=7)
box(ax, 0.73, 0.45, 0.18, 0.28, "Stage 2\nValue creation\n\nValue stage efficiency\n$TVE$", "#d6eaf8", G2, fs=7.5, bold=True)
box(ax, 0.918, 0.48, 0.078, 0.22, "Value\nadded\n($y$)", "white", "#566573", fs=7)
box(ax, 0.25, 0.14, 0.18, 0.13, "Undesirable output\nTransport CO$_2$ ($b$)", "#fadbd8", R1, fs=7)
arrow(ax, 0.19, 0.59, 0.25, 0.59, ms=9); arrow(ax, 0.43, 0.59, 0.49, 0.59, ms=9)
arrow(ax, 0.67, 0.59, 0.73, 0.59, ms=9); arrow(ax, 0.91, 0.59, 0.918, 0.59, ms=6)
arrow(ax, 0.34, 0.45, 0.34, 0.27, ms=9)
ax.annotate("", xy=(0.82, 0.73), xytext=(0.105, 0.80),
            arrowprops=dict(arrowstyle="-|>", color="#566573", lw=0.9, ls="--", connectionstyle="arc3,rad=-0.18", mutation_scale=9))
ax.text(0.46, 0.935, "Shared inputs $L$ and $K$ also enter stage 2", fontsize=7, ha="center", color="#566573", style="italic")
ax.add_patch(FancyBboxPatch((0.23, 0.03), 0.70, 0.86, boxstyle="round,pad=0,rounding_size=0.015", fc="none",
                            ec="#7f8c8d", lw=0.8, ls=(0, (4, 3))))
ax.text(0.70, 0.17, "Overall efficiency $TCEE$\nnetwork SBM with stage weights 0.5 and 0.5,\nglobal frontier of all 286 city years",
        fontsize=7, ha="center", va="center", color="#2c3e50")
plt.close(fig)   # network structure is now part of Figure 1 (TikZ, manuscript folder)

# ------------------------------------------------------------------ Fig 4 3D kernel density
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
years = sorted(eff["year"].unique())
fig = plt.figure(figsize=(180 * MM, 66 * MM))
for k, v in enumerate(["TCEE", "TSE", "TVE"]):
    ax = fig.add_subplot(1, 3, k + 1, projection="3d")
    hi = 1.05
    grid = np.linspace(0, hi, 200)
    Z = np.array([gaussian_kde(eff.loc[eff["year"] == yr, v].to_numpy(), bw_method="silverman")(grid) for yr in years])
    Xg, Yg = np.meshgrid(grid, years)
    ax.plot_surface(Xg, Yg, Z, cmap=mpl.colors.LinearSegmentedColormap.from_list("ylgnbu", YLGNBU),
                    rstride=1, cstride=2, linewidth=0.15, edgecolor="#5d6d7e", antialiased=True, alpha=0.95)
    ax.set_xlabel(f"${v}$", labelpad=-4, fontsize=8); ax.set_ylabel("Year", labelpad=-2, fontsize=8)
    ax.tick_params(labelsize=6.5, pad=-2)
    ax.set_yticks([2009, 2012, 2015, 2018]); ax.set_xlim(0, hi); ax.set_ylim(2009, 2019)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.1f")); ax.zaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.1f"))
    ax.view_init(elev=28, azim=-58)
    for a_ in (ax.xaxis, ax.yaxis, ax.zaxis):
        a_.pane.set_facecolor("white"); a_.pane.set_edgecolor("#d5d8dc")
    ax.text2D(0.02, 0.92, f"({'abc'[k]})", transform=ax.transAxes, fontsize=8)
fig.subplots_adjust(left=0.0, right=0.98, bottom=0.04, top=0.98, wspace=0.05)
export(fig, "Fig3_kde3d")

# ------------------------------------------------------------------ Fig 5 Malmquist
mm = eff.dropna(subset=["GMI"]).groupby("year")[["GMI", "EC", "BPC"]].agg(lambda s: np.exp(np.log(s).mean()))
fig, ax = plt.subplots(figsize=(150 * MM, 62 * MM), layout="constrained")
xx = np.arange(len(mm)); wd = 0.36
ax.bar(xx - wd / 2, mm["EC"], wd, color="#7fcdbb", ec="#2c7f72", lw=0.5, label="EC (efficiency change)")
ax.bar(xx + wd / 2, mm["BPC"], wd, color="#225ea8", ec="#0c2c84", lw=0.5, label="BPC (best practice change)")
ax.plot(xx, mm["GMI"], color="#d35400", marker="o", ms=4, lw=1.4, label="GMI")
for i, v in enumerate(mm["GMI"]):
    ax.text(i, max(v, mm["BPC"].iloc[i], mm["EC"].iloc[i]) + 0.025, f"{v:.3f}", ha="center", va="bottom", fontsize=6, color="#a04000")
ax.axhline(1, color="black", lw=0.6, ls="--")
ax.set_xticks(xx); ax.set_xticklabels([f"{y - 1}–{str(y)[2:]}" for y in mm.index], fontsize=7)
ax.set_ylim(0.6, mm.to_numpy().max() * 1.15); ax.set_ylabel("Geometric mean across 26 cities")
ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=7.5)
export(fig, "Fig4_malmquist")

# ------------------------------------------------------------------ Fig 6 maps (3 x 4)
bounds = [0.0, 0.20, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00]
cmap = mpl.colors.ListedColormap(YLGNBU)
norm = BoundaryNorm(bounds, cmap.N)
fig, axes = plt.subplots(3, 4, figsize=(180 * MM, 150 * MM), layout="constrained")
k = 0
for r_, v in enumerate(["TCEE", "TSE", "TVE"]):
    for c_, yr in enumerate(YEARS_SHOW):
        ax = axes[r_, c_]
        m = g.merge(eff[eff["year"] == yr][["city", v]], on="city")
        m.plot(column=v, cmap=cmap, norm=norm, edgecolor="#9e9e9e", linewidth=0.25, ax=ax)
        prov26.boundary.plot(ax=ax, color="#3a3a3a", linewidth=0.55)
        ax.set_axis_off(); ax.set_aspect("equal")
        ax.set_xlim(xmin - 10000, xmax + 10000); ax.set_ylim(ymin - 60000, ymax + 10000)
        plabel(ax, k, f"${v}$, {yr}", y=0.97); k += 1
        if r_ == 0 and c_ == 0:
            add_scale_north(ax, xmin + 10000, ymin - 30000, fs=5.5)
sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
cb = fig.colorbar(sm, ax=axes, orientation="horizontal", fraction=0.03, shrink=0.6, aspect=50,
                  ticks=bounds, spacing="uniform", drawedges=True)
cb.outline.set_linewidth(0.4); cb.dividers.set_linewidth(0.4)
cb.ax.set_xticklabels([f"{b:.1f}" for b in bounds])
cb.set_label("Efficiency score", fontsize=8); cb.ax.tick_params(labelsize=7, length=2)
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
ll = gpd.GeoSeries(gpd.points_from_xy(sd["x"], sd["y"]), crs=32650).to_crs(4326)
sd.insert(1, "lon", ll.x.round(4)); sd.insert(2, "lat", ll.y.round(4))
sd["centre_shift_km"] = np.hypot(sd["x"].diff(), sd["y"].diff()) / 1000
sd["shift_bearing_deg"] = np.degrees(np.arctan2(sd["x"].diff(), sd["y"].diff())) % 360

fig, axes = plt.subplots(1, 2, figsize=(180 * MM, 82 * MM), layout="constrained", gridspec_kw={"width_ratios": [1.2, 1]})
ax = axes[0]
g.plot(ax=ax, color="#f2f3f4", edgecolor="white", linewidth=0.4)
prov26.boundary.plot(ax=ax, color="#7f8c8d", linewidth=0.5)
ecol = dict(zip(YEARS_SHOW, ["#7fcdbb", "#41b6c4", "#225ea8", "#0c2c84"]))
els = dict(zip(YEARS_SHOW, ["-", "--", "-.", "-"]))
for yr in YEARS_SHOW:
    r = sd[sd["year"] == yr].iloc[0]
    ax.add_patch(Ellipse((r.x, r.y), 2 * r.semi_major_km * 1000, 2 * r.semi_minor_km * 1000, angle=90 - r.azimuth_deg,
                         fill=False, ls=els[yr], ec=ecol[yr], lw=1.3 if yr == 2019 else 1.0, label=str(yr)))
    ax.plot(r.x, r.y, marker="o", ms=3, color=ecol[yr], mec="white", mew=0.4)
ax.set_aspect("equal"); ax.set_axis_off()
ax.legend(frameon=False, loc="upper right", title="SDE", title_fontsize=7.5, bbox_to_anchor=(1.02, 1.0))
ax.set_xlim(xmin - 10000, xmax + 10000); ax.set_ylim(ymin - 60000, ymax + 10000)
add_scale_north(ax, xmin + 10000, ymin - 30000)
plabel(ax, 0, "Standard deviational ellipses", y=0.97)
ax = axes[1]
xs, ys = sd["x"].to_numpy() / 1000, sd["y"].to_numpy() / 1000
for i in range(len(xs) - 1):
    ax.annotate("", xy=(xs[i + 1], ys[i + 1]), xytext=(xs[i], ys[i]),
                arrowprops=dict(arrowstyle="-|>", color=mpl.colormaps["YlGnBu"](0.35 + 0.6 * i / (len(xs) - 2)),
                                lw=1.0, mutation_scale=7, shrinkA=2, shrinkB=2))
ax.scatter(xs, ys, c=sd["year"], cmap="YlGnBu", vmin=2006, vmax=2019, s=14, edgecolor="#2c3e50", linewidth=0.4, zorder=3)
for _, r in sd.iterrows():
    ax.annotate(str(int(r.year)), (r.x / 1000, r.y / 1000), textcoords="offset points", xytext=(3, 3), fontsize=6.5)
ax.set_xlabel("Easting (km, UTM zone 50N)"); ax.set_ylabel("Northing (km, UTM zone 50N)")
plabel(ax, 1, "Path of the efficiency weighted mean center")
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

fig, axes = plt.subplots(1, 3, figsize=(180 * MM, 64 * MM), layout="constrained")
ax = axes[0]
bot = np.zeros(len(dg))
for v, col, lab in [("share_within", "#c7e9b4", "Within"), ("share_between", "#41b6c4", "Between"),
                    ("share_transvariation", "#225ea8", "Transvariation")]:
    ax.bar(dg["year"], 100 * dg[v], bottom=bot, color=col, ec="white", lw=0.4, width=0.7, label=lab); bot += 100 * dg[v]
ax.set_ylabel("Contribution to Gini (%)"); ax.set_ylim(0, 100)
ax2 = ax.twinx(); ax2.plot(dg["year"], dg["G"], color="#d35400", marker="o", ms=3, label="Overall Gini")
ax2.set_ylim(0, 0.6); ax2.set_ylabel("Overall Gini coefficient", color="#a04000"); ax2.tick_params(axis="y", colors="#a04000")
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=6.8)
ax = axes[1]
for (kk, mk) in zip(["Jiangsu", "Zhejiang", "Anhui"], ["o", "s", "^"]):
    ax.plot(dg["year"], dg[f"Gjj_{kk}"], marker=mk, ms=3, color=PROV_COL[kk], label=kk)
ax.set_ylabel("Within province Gini"); ax.set_ylim(0, 0.5)
ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=6.8)
ax = axes[2]
for (a_, b_), mk, col in zip(PAIRS, ["o", "s", "^", "D", "v", "P"], ["#c0392b", "#e67e22", "#7d3c98", "#2874a6", "#1e8449", "#7f8c8d"]):
    ax.plot(dg["year"], dg[f"Gjh_{a_}-{b_}"], marker=mk, ms=2.6, lw=1.0, color=col, label=f"{a_}–{b_}")
ax.set_ylabel("Between province Gini"); ax.set_ylim(0, 0.75)
ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=6.3)
for k, a in enumerate(axes):
    a.set_xlabel("Year"); a.set_xticks([2009, 2011, 2013, 2015, 2017, 2019])
    a.set_xlabel(f"Year\n({'abc'[k]})")
export(fig, "Fig7_dagum")

# ------------------------------------------------------------------ Fig A1 sample totals before and after splicing
dd = pd.read_csv(C.DATA / "dea_inputs.csv")
SER = [("L", "Transport employment ($10^4$ persons)", 1), ("E", "Transport energy ($10^4$ t sce)", 100),
       ("Z3", "Freight volume ($10^8$ t)", 1e4), ("P", "Road passengers ($10^8$)", 1e4)]
fig, axes = plt.subplots(1, 4, figsize=(180 * MM, 50 * MM), layout="constrained")
for k, (v, ttl, sc) in enumerate(SER):
    a = axes[k]; tot = dd.groupby("year")[[v, f"{v}_alt"]].sum() / sc
    a.plot(tot.index, tot[f"{v}_alt"], color="#9e9e9e", lw=1.0, ls="--", marker="o", ms=2.2, label="Before splicing")
    a.plot(tot.index, tot[v], color=PAL[0], lw=1.2, marker="o", ms=2.2, label="After splicing")
    a.set_title(ttl, fontsize=7.5); a.tick_params(labelsize=7); a.set_xticks([2009, 2012, 2015, 2018])
    a.set_xlabel(f"Year\n({'abcd'[k]})", fontsize=7.5)
    for sp_ in ("top", "right"):
        a.spines[sp_].set_visible(False)
axes[0].legend(fontsize=6, frameon=False, loc="best")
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
