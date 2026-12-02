"""Step 3. Spatial weight matrices built from the city boundary shapefile.
Robustness matrices: W_zhoushan (Zhoushan linked to Ningbo and Shanghai only) and W_knn4
(four nearest neighbours by centroid distance, an asymmetric matrix).

W_contiguity: rook contiguity of the 26 prefecture-level cities (shared boundary, including
boundaries across the Yangtze estuary and Hangzhou Bay), plus Zhoushan linked to
Shanghai, Jiaxing and Ningbo. W_invdist: 1/d between polygon centroids (km, UTM 50N).
Both are row standardised. City order = ascending administrative code (data/cities.csv),
which every later step uses.
"""
import numpy as np, pandas as pd, geopandas as gpd, libpysal
import config as C

eff = pd.read_csv(C.DATA / "efficiency.csv")
cities = sorted(eff["city"].unique())
g = gpd.read_file(C.SRC_SHP)
g = g[g["name"].isin(cities)].copy()
assert len(g) == 26, "not all 26 cities found in shapefile"
g["code"] = g["gb"].astype(str).str[-6:].astype(int)
g = g.sort_values("code").reset_index(drop=True)
g[["code", "name"]].rename(columns={"name": "city"}).to_csv(C.DATA / "cities.csv", index=False, encoding="utf-8-sig")
gp = g.to_crs(32650)

A = libpysal.weights.Rook.from_dataframe(gp, use_index=False, silence_warnings=True).full()[0]
names = list(g["name"])
z = names.index("舟山市")
for c in C.ZHOUSHAN_LINKS:
    j = names.index(c); A[z, j] = A[j, z] = 1
assert (A.sum(1) > 0).all() and np.allclose(A, A.T) and np.trace(A) == 0

cent = np.c_[gp.geometry.centroid.x, gp.geometry.centroid.y] / 1000.0
# polygon centroids (UTM 50N, m), used for the standard deviational ellipses in step 6
pd.DataFrame({"code": g["code"], "city": g["name"], "x": gp.geometry.centroid.x.round(4),
              "y": gp.geometry.centroid.y.round(4)}).to_csv(C.DATA / "city_centroids.csv", index=False, encoding="utf-8-sig")
D = np.sqrt(((cent[:, None, :] - cent[None, :, :]) ** 2).sum(-1))
Wd = np.where(D > 0, 1.0 / np.where(D > 0, D, 1), 0.0)

# alternatives for robustness: Zhoushan linked only through its fixed road connections
# (Zhoushan Island-Mainland bridges to Ningbo; Donghai Bridge from Shanghai to Yangshan in
# Shengsi county of Zhoushan), and the 4 nearest neighbours by centroid distance (no boundaries)
Az = A.copy(); j = names.index("嘉兴市"); Az[z, j] = Az[j, z] = 0
Ak = np.zeros_like(A)
for i in range(len(names)):
    nn = np.argsort(np.where(D[i] > 0, D[i], np.inf))[:4]; Ak[i, nn] = 1

for name, M in [("W_contiguity", A), ("W_invdist", Wd), ("W_zhoushan", Az), ("W_knn4", Ak)]:
    pd.DataFrame(M, index=names, columns=names).to_csv(C.DATA / f"{name}_raw.csv", encoding="utf-8-sig")
    R = M / M.sum(1, keepdims=True)
    pd.DataFrame(R, index=names, columns=names).to_csv(C.DATA / f"{name}.csv", encoding="utf-8-sig")
pd.DataFrame(D, index=names, columns=names).round(3).to_csv(C.DATA / "distance_km.csv", encoding="utf-8-sig")
print(f"[03] weights: {int(A.sum() / 2)} contiguity links; distance range {D[D > 0].min():.0f}-{D.max():.0f} km")
# Stata copies (ASCII variable names w1..w26, same row order as data/cities.csv)
for name in ["W_contiguity", "W_invdist"]:
    M = pd.read_csv(C.DATA / f"{name}.csv", index_col=0).to_numpy(float)
    pd.DataFrame(M, columns=[f"w{j + 1}" for j in range(M.shape[1])]).to_stata(C.DATA / f"{name}.dta", write_index=False, version=118)
