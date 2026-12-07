"""
Image-block permutation analysis for the Kashgar Old City K=4 color clusters.

Input:
  Kashgar_RGB_Dataset.xlsx
  Required columns: 图片编号, 类别名称, 色号序号, R, G, B

The script:
  1. Re-fits the reported K-means model (K=4; k-means++; n_init=10;
     max_iter=300; tol=1e-4; Lloyd; random_state=42).
  2. Relabels centroids as C1-C4 using the documented color rules.
  3. Builds the 5 x 4 category-cluster contingency table.
  4. Computes Pearson's chi-square and Cramer's V (reported descriptively).
  5. Permutes category labels across the 60 images, keeping each image's
     five color records together and preserving 12 images per category.
  6. Computes a global image-block permutation p-value and two-sided
     cell-wise permutation p-values, followed by Holm correction over 20 cells.

Run:
  python kashgar_association_validation.py

Dependencies:
  numpy, pandas, scikit-learn, scipy, openpyxl
"""
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from scipy.stats import chi2_contingency

INPUT = Path("Kashgar_RGB_Dataset.xlsx")
OUTPUT = Path("kashgar_association_validation_results.xlsx")
CATEGORY_ORDER = ["门", "巷", "市", "食", "艺"]
CLUSTER_ORDER = ["C1", "C2", "C3", "C4"]
N_PERMUTATIONS = 200_000
RANDOM_SEED = 20261207
BATCH_SIZE = 10_000

df = pd.read_excel(INPUT)
required = {"图片编号", "类别名称", "色号序号", "R", "G", "B"}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Missing required columns: {sorted(missing)}")
if len(df) != 300 or df["图片编号"].nunique() != 60:
    raise ValueError("Expected 300 color records from 60 images.")
if not (df.groupby("图片编号").size() == 5).all():
    raise ValueError("Each image must contain exactly five color records.")
if not np.isfinite(df[["R", "G", "B"]].to_numpy(float)).all():
    raise ValueError("RGB matrix contains non-finite values.")
X = df[["R", "G", "B"]].to_numpy(float)
if np.any((X < 0) | (X > 255)):
    raise ValueError("RGB values must lie in [0, 255].")

config = dict(init="k-means++", n_init=10, max_iter=300,
              tol=1e-4, algorithm="lloyd")
model = KMeans(n_clusters=4, random_state=42, **config).fit(X)
centers = model.cluster_centers_

# Deterministic descriptive relabeling: cyan-blue first, then luminance order.
meta = []
for idx, (r, g, b) in enumerate(centers):
    meta.append({
        "raw_label": idx,
        "blue_score": b - (r + g) / 2,
        "luminance": 0.2126 * r + 0.7152 * g + 0.0722 * b,
        "R": r, "G": g, "B": b
    })
blue_idx = max(meta, key=lambda x: x["blue_score"])["raw_label"]
remaining = sorted(
    [x for x in meta if x["raw_label"] != blue_idx],
    key=lambda x: x["luminance"], reverse=True
)
name_map = {
    remaining[0]["raw_label"]: "C1",
    remaining[1]["raw_label"]: "C2",
    blue_idx: "C3",
    remaining[2]["raw_label"]: "C4"
}
df["Cluster"] = [name_map[int(x)] for x in model.labels_]

observed = (
    pd.crosstab(df["类别名称"], df["Cluster"])
    .reindex(index=CATEGORY_ORDER, columns=CLUSTER_ORDER, fill_value=0)
    .to_numpy(dtype=int)
)
chi2_obs, asym_p, dof, expected = chi2_contingency(observed, correction=False)
n = observed.sum()
cramers_v = np.sqrt(chi2_obs / (n * min(observed.shape[0]-1, observed.shape[1]-1)))

# One row per image; preserve each image's four-cluster count vector.
image_level = (
    df.pivot_table(index=["图片编号", "类别名称"], columns="Cluster",
                   values="色号序号", aggfunc="count", fill_value=0)
      .reindex(columns=CLUSTER_ORDER, fill_value=0)
      .reset_index()
)
M = image_level[CLUSTER_ORDER].to_numpy(dtype=int)
image_categories = image_level["类别名称"].to_numpy()
if M.shape != (60, 4) or not np.all(M.sum(axis=1) == 5):
    raise ValueError("Image-level cluster counts must be a 60 x 4 matrix with row sums of 5.")

# Null expectation for each category x cluster cell under category-label permutation.
expected_cell = np.outer(np.repeat(60, 5), observed.sum(axis=0)) / 300.0
rng = np.random.default_rng(RANDOM_SEED)
permuted_tables = np.empty((N_PERMUTATIONS, 5, 4), dtype=np.int16)
global_stats = np.empty(N_PERMUTATIONS, dtype=float)

for start in range(0, N_PERMUTATIONS, BATCH_SIZE):
    b = min(BATCH_SIZE, N_PERMUTATIONS - start)
    perm_idx = np.argsort(rng.random((b, 60)), axis=1)
    tabs = M[perm_idx].reshape(b, 5, 12, 4).sum(axis=2)
    permuted_tables[start:start+b] = tabs
    global_stats[start:start+b] = (((tabs - expected_cell) ** 2) /
                                    expected_cell).sum(axis=(1, 2))

global_exceed = int(np.count_nonzero(global_stats >= chi2_obs - 1e-12))
global_p = (global_exceed + 1) / (N_PERMUTATIONS + 1)

# Two-sided cell-wise permutation tests around the permutation-null cell means.
null_mean = permuted_tables.mean(axis=0)
null_sd = permuted_tables.std(axis=0, ddof=1)
obs_dev = np.abs(observed - null_mean)
cell_exceed = (np.abs(permuted_tables - null_mean) >=
               (obs_dev - 1e-12)).sum(axis=0)
cell_p = (cell_exceed + 1) / (N_PERMUTATIONS + 1)

# Holm step-down adjustment across all 20 cells.
flat = cell_p.ravel()
order = np.argsort(flat)
m_tests = len(flat)
sorted_adj = np.maximum.accumulate((m_tests - np.arange(m_tests)) * flat[order])
sorted_adj = np.minimum(sorted_adj, 1.0)
holm = np.empty_like(sorted_adj)
holm[order] = sorted_adj
holm = holm.reshape(5, 4)

row_prop = observed.sum(axis=1) / n
col_prop = observed.sum(axis=0) / n
adj_resid = ((observed - expected) /
             np.sqrt(expected * (1-row_prop[:, None]) * (1-col_prop[None, :])))

summary = pd.DataFrame([
    ["Records", len(df)],
    ["Images", df["图片编号"].nunique()],
    ["Clusters", 4],
    ["Pearson chi-square", chi2_obs],
    ["Degrees of freedom", dof],
    ["Asymptotic p-value (descriptive)", asym_p],
    ["Cramer's V", cramers_v],
    ["Image-block permutation p-value", global_p],
    ["Permutations", N_PERMUTATIONS],
    ["Random seed", RANDOM_SEED],
    ["Permutation exceedances", global_exceed],
    ["Minimum Holm-adjusted cell p-value", holm.min()],
    ["Individually significant cells after Holm correction", int((holm < .05).sum())],
], columns=["Metric", "Value"])

with pd.ExcelWriter(OUTPUT, engine="openpyxl") as writer:
    pd.DataFrame(observed, index=CATEGORY_ORDER, columns=CLUSTER_ORDER).to_excel(
        writer, sheet_name="Observed_Counts")
    (pd.DataFrame(observed, index=CATEGORY_ORDER, columns=CLUSTER_ORDER)
       .div(pd.Series(observed.sum(axis=1), index=CATEGORY_ORDER), axis=0)
       .mul(100).round(2)).to_excel(writer, sheet_name="Row_Percentages")
    pd.DataFrame(adj_resid, index=CATEGORY_ORDER, columns=CLUSTER_ORDER).round(4).to_excel(
        writer, sheet_name="Adjusted_Residuals")
    pd.DataFrame(cell_p, index=CATEGORY_ORDER, columns=CLUSTER_ORDER).round(6).to_excel(
        writer, sheet_name="Cell_Permutation_p")
    pd.DataFrame(holm, index=CATEGORY_ORDER, columns=CLUSTER_ORDER).round(6).to_excel(
        writer, sheet_name="Holm_Adjusted_p")
    summary.to_excel(writer, index=False, sheet_name="Test_Summary")
    pd.DataFrame(meta).to_excel(writer, index=False, sheet_name="K4_Centroids")
    image_level.to_excel(writer, index=False, sheet_name="Image_Level_Counts")

print("Observed table:\n", pd.DataFrame(observed, index=CATEGORY_ORDER, columns=CLUSTER_ORDER))
print(f"Pearson chi-square={chi2_obs:.6f}, df={dof}, asymptotic p={asym_p:.6g}, Cramer's V={cramers_v:.6f}")
print(f"Image-block permutation p={global_p:.8f} ({global_exceed}/{N_PERMUTATIONS} exceedances)")
print(f"Minimum Holm-adjusted cell p={holm.min():.6f}; significant cells={(holm < .05).sum()}")
print("Saved:", OUTPUT)
