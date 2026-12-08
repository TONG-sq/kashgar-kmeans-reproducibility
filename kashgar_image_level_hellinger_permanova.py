"""
Image-level Hellinger PERMANOVA, PERMDISP, and stratified bootstrap
for the Kashgar Old City K=4 cluster-composition analysis.

Input:
  Kashgar_RGB_Dataset.xlsx
Required columns:
  图片编号, 类别名称, 色号序号, R, G, B

Analysis unit:
  One source photograph (n=60), with five color swatches per image.

Reproduction:
  python kashgar_image_level_hellinger_permanova.py

Dependencies:
  numpy, pandas, scikit-learn, scipy, openpyxl

The K=4 labels are re-fitted from the 300 RGB records using the documented
scikit-learn settings and deterministically relabeled by centroid color.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from scipy.spatial.distance import pdist, squareform
from scipy.stats import f_oneway

INPUT = Path("Kashgar_RGB_Dataset.xlsx")
OUTPUT = Path("kashgar_image_level_hellinger_results.xlsx")
CATEGORIES = ["门", "巷", "市", "食", "艺"]
CLUSTERS = ["C1", "C2", "C3", "C4"]
N_PERMUTATIONS = 200_000
N_BOOTSTRAPS = 10_000
SEED = 20261207

df = pd.read_excel(INPUT)
required = {"图片编号", "类别名称", "色号序号", "R", "G", "B"}
if not required.issubset(df.columns):
    raise ValueError(f"Missing columns: {sorted(required - set(df.columns))}")
if len(df) != 300 or df["图片编号"].nunique() != 60:
    raise ValueError("Expected 300 records from 60 photographs.")
if not (df.groupby("图片编号").size() == 5).all():
    raise ValueError("Each photograph must contain exactly five swatches.")

X = df[["R", "G", "B"]].to_numpy(dtype=float)
if not np.isfinite(X).all() or np.any((X < 0) | (X > 255)):
    raise ValueError("RGB values must be finite and within [0,255].")

km = KMeans(n_clusters=4, init="k-means++", n_init=10,
            max_iter=300, tol=1e-4, algorithm="lloyd",
            random_state=42).fit(X)
centers = km.cluster_centers_
meta = []
for i, (r, g, b) in enumerate(centers):
    meta.append({
        "raw": i,
        "blue_score": b - (r + g) / 2,
        "luminance": .2126*r + .7152*g + .0722*b
    })
blue_idx = max(meta, key=lambda z: z["blue_score"])["raw"]
warm = sorted([z for z in meta if z["raw"] != blue_idx],
              key=lambda z: z["luminance"], reverse=True)
label_map = {warm[0]["raw"]: "C1", warm[1]["raw"]: "C2",
             blue_idx: "C3", warm[2]["raw"]: "C4"}
df["Cluster"] = [label_map[int(x)] for x in km.labels_]

image = (df.pivot_table(index=["图片编号", "类别名称"], columns="Cluster",
                        values="色号序号", aggfunc="count", fill_value=0)
           .reindex(columns=CLUSTERS, fill_value=0).reset_index())
M = image[CLUSTERS].to_numpy(dtype=float)
labels = image["类别名称"].to_numpy()
if M.shape != (60, 4) or not np.all(M.sum(axis=1) == 5):
    raise ValueError("Expected a 60 x 4 image-level count matrix with row sums of five.")

# Hellinger transform of image-level relative cluster proportions.
H = np.sqrt(M / 5.0)
D2 = squareform(pdist(H, metric="euclidean")) ** 2
n, k = len(labels), len(CATEGORIES)
if any(np.sum(labels == c) != 12 for c in CATEGORIES):
    raise ValueError("Expected 12 photographs in each of the five categories.")

SS_total = D2.sum() / (2*n)

def permanova_stat(group_labels):
    ss_within = 0.0
    for category in CATEGORIES:
        idx = np.where(group_labels == category)[0]
        ss_within += D2[np.ix_(idx, idx)].sum() / (2*len(idx))
    ss_between = SS_total - ss_within
    pseudo_f = (ss_between/(k-1)) / (ss_within/(n-k))
    r_squared = ss_between / SS_total
    return pseudo_f, r_squared

observed_f, observed_r2 = permanova_stat(labels)
rng = np.random.default_rng(SEED)

# PERMANOVA: unrestricted permutation of image labels, preserving group sizes.
exceed = 0
batch = 5000
for start in range(0, N_PERMUTATIONS, batch):
    b = min(batch, N_PERMUTATIONS-start)
    permuted = np.stack([rng.permutation(labels) for _ in range(b)])
    A = (permuted[:, :, None] == np.array(CATEGORIES)[None, None, :])
    ss_within = np.einsum("bik,ij,bjk->bk", A, D2, A, optimize=True).sum(axis=1)/(2*12)
    ss_between = SS_total - ss_within
    f_perm = (ss_between/(k-1)) / (ss_within/(n-k))
    exceed += int(np.count_nonzero(f_perm >= observed_f - 1e-12))
permanova_p = (exceed + 1) / (N_PERMUTATIONS + 1)

# PERMDISP: Euclidean distances to category centroids in Hellinger space.
centroids = np.stack([H[labels == c].mean(axis=0) for c in CATEGORIES])
disp = np.linalg.norm(H - centroids[np.array([CATEGORIES.index(c) for c in labels])], axis=1)
observed_disp_f = f_oneway(*[disp[labels == c] for c in CATEGORIES]).statistic

disp_exceed = 0
for start in range(0, N_PERMUTATIONS, batch):
    b = min(batch, N_PERMUTATIONS-start)
    permuted = np.stack([rng.permutation(labels) for _ in range(b)])
    A = (permuted[:, :, None] == np.array(CATEGORIES)[None, None, :])
    centers_perm = np.einsum("bik,if->bkf", A, H, optimize=True) / 12
    d2 = np.sum((H[None, :, None, :] - centers_perm[:, None, :, :])**2, axis=3)
    group_idx = np.argmax(A, axis=2)
    dist = np.sqrt(np.take_along_axis(d2, group_idx[:, :, None], axis=2).squeeze(2))
    means = np.einsum("bik,bi->bk", A, dist) / 12
    grand = dist.mean(axis=1, keepdims=True)
    ss_between = 12 * ((means-grand)**2).sum(axis=1)
    deviations = dist[:, :, None] - means[:, None, :]
    ss_within = np.einsum("bik,bik->b", A, deviations**2)
    f_perm = (ss_between/(k-1)) / (ss_within/(n-k))
    disp_exceed += int(np.count_nonzero(f_perm >= observed_disp_f - 1e-12))
permdisp_p = (disp_exceed + 1) / (N_PERMUTATIONS + 1)

# Stratified image-level bootstrap: sample 12 photographs with replacement per category.
boot_rng = np.random.default_rng(SEED)
indices_by_category = {c: np.where(labels == c)[0] for c in CATEGORIES}
boot_r2 = np.empty(N_BOOTSTRAPS, dtype=float)
for b in range(N_BOOTSTRAPS):
    idx = np.concatenate([
        boot_rng.choice(indices_by_category[c], size=12, replace=True)
        for c in CATEGORIES
    ])
    boot_H = H[idx]
    boot_y = labels[idx]
    boot_D2 = squareform(pdist(boot_H, metric="euclidean")) ** 2
    total = boot_D2.sum()/(2*len(idx))
    within = 0.0
    for c in CATEGORIES:
        group = np.where(boot_y == c)[0]
        within += boot_D2[np.ix_(group, group)].sum()/(2*len(group))
    boot_r2[b] = (total-within)/total

ci_low, ci_high = np.quantile(boot_r2, [0.025, 0.975])
summary = pd.DataFrame([
    ["Images", n],
    ["Swatches", len(df)],
    ["PERMANOVA pseudo-F", observed_f],
    ["PERMANOVA R-squared", observed_r2],
    ["PERMANOVA permutations", N_PERMUTATIONS],
    ["PERMANOVA p-value", permanova_p],
    ["PERMDISP F", observed_disp_f],
    ["PERMDISP permutations", N_PERMUTATIONS],
    ["PERMDISP p-value", permdisp_p],
    ["Stratified bootstrap resamples", N_BOOTSTRAPS],
    ["R-squared 95% CI lower", ci_low],
    ["R-squared 95% CI upper", ci_high],
], columns=["Metric", "Value"])

with pd.ExcelWriter(OUTPUT, engine="openpyxl") as writer:
    image.to_excel(writer, sheet_name="Image_Level_Counts", index=False)
    summary.to_excel(writer, sheet_name="Summary", index=False)
    pd.DataFrame(boot_r2, columns=["Bootstrap_R2"]).to_excel(
        writer, sheet_name="Bootstrap_R2", index=False)

print(summary.to_string(index=False))
print("Saved:", OUTPUT)
