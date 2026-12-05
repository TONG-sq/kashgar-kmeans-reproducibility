"""Reproducible K-means analysis for the original Kashgar RGB Excel workbook.

Input:  Kashgar_RGB_Dataset.xlsx (or pass another .xlsx path as argv[1])
Outputs: k_value_metrics.csv, k4_cluster_assignments.csv,
         k4_cluster_centroids.csv, k4_category_distribution.csv,
         k4_stability_summary.txt
"""
import itertools
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score

input_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("Kashgar_RGB_Dataset.xlsx")
if not input_path.exists():
    raise FileNotFoundError(f"Input Excel file not found: {input_path}")

# 1. Read and validate the original workbook.
df = pd.read_excel(input_path)
required = ["R", "G", "B"]
missing = [col for col in required if col not in df.columns]
if missing:
    raise ValueError(f"Missing required RGB columns: {missing}")
X = df[required].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
if X.shape != (300, 3):
    raise ValueError(f"Expected a 300x3 RGB matrix, got {X.shape}.")
if not np.isfinite(X).all() or np.any((X < 0) | (X > 255)):
    raise ValueError("RGB values must be finite and within [0, 255].")
if not np.equal(X, np.floor(X)).all():
    raise ValueError("RGB channel values must be integers.")

# 2. Evaluate K=2..10 with the reported configuration.
config = dict(init="k-means++", n_init=10, max_iter=300,
              tol=1e-4, algorithm="lloyd")
k_rows = []
for k in range(2, 11):
    model = KMeans(n_clusters=k, random_state=42, **config)
    labels = model.fit_predict(X)
    k_rows.append({
        "K": k,
        "SSE": model.inertia_,
        "MeanSilhouette": silhouette_score(X, labels, metric="euclidean"),
    })
pd.DataFrame(k_rows).to_csv("k_value_metrics.csv", index=False)

# 3. Fit K=4 and assign descriptive cluster names consistently.
final_model = KMeans(n_clusters=4, random_state=42, **config).fit(X)
centers = final_model.cluster_centers_
blue_idx = int(np.argmax(centers[:, 2] - (centers[:, 0] + centers[:, 1]) / 2))
remaining = [i for i in range(4) if i != blue_idx]
luminance = lambda i: 0.2126 * centers[i, 0] + 0.7152 * centers[i, 1] + 0.0722 * centers[i, 2]
remaining = sorted(remaining, key=luminance, reverse=True)
name_by_old_label = {remaining[0]: "C1", remaining[1]: "C2",
                     blue_idx: "C3", remaining[2]: "C4"}
assigned_names = [name_by_old_label[int(label)] for label in final_model.labels_]
assignments = df.copy()
assignments["Cluster"] = assigned_names
assignments.to_csv("k4_cluster_assignments.csv", index=False)

# Export centroid coordinates, rounded display values, HEX and frequencies.
centroid_rows = []
for cluster in ["C1", "C2", "C3", "C4"]:
    rows = assignments[assignments["Cluster"] == cluster]
    rgb_mean = rows[["R", "G", "B"]].mean().to_numpy(dtype=float)
    rgb_round = np.rint(rgb_mean).astype(int)
    centroid_rows.append({
        "Cluster": cluster,
        "R_mean": rgb_mean[0], "G_mean": rgb_mean[1], "B_mean": rgb_mean[2],
        "R_rounded": rgb_round[0], "G_rounded": rgb_round[1], "B_rounded": rgb_round[2],
        "HEX": "#%02X%02X%02X" % tuple(rgb_round),
        "n": len(rows), "Percentage": len(rows) / len(assignments) * 100,
    })
pd.DataFrame(centroid_rows).to_csv("k4_cluster_centroids.csv", index=False)

# Export category-by-cluster counts and row-normalized percentages, if metadata exists.
category_col = "类别名称" if "类别名称" in assignments.columns else None
if category_col:
    counts = pd.crosstab(assignments[category_col], assignments["Cluster"])
    percentages = counts.div(counts.sum(axis=1), axis=0) * 100
    percentages.to_csv("k4_category_distribution.csv", encoding="utf-8-sig")

# 4. Repeat K=4 over 20 random seeds and compare all 190 pairs with ARI.
models = [KMeans(n_clusters=4, random_state=seed, **config).fit(X)
          for seed in range(20)]
sse_values = np.array([m.inertia_ for m in models])
sil_values = np.array([silhouette_score(X, m.labels_, metric="euclidean") for m in models])
ari_values = np.array([
    adjusted_rand_score(models[i].labels_, models[j].labels_)
    for i, j in itertools.combinations(range(20), 2)
])
summary = {
    "input_file": str(input_path),
    "rows": int(X.shape[0]),
    "python_packages": f"pandas={pd.__version__}; numpy={np.__version__}; scikit-learn={sklearn.__version__}",
    "runs": len(models),
    "pairwise_ARI_comparisons": len(ari_values),
    "mean_SSE": float(sse_values.mean()),
    "sd_SSE_sample": float(sse_values.std(ddof=1)),
    "mean_silhouette": float(sil_values.mean()),
    "sd_silhouette_sample": float(sil_values.std(ddof=1)),
    "mean_ARI": float(ari_values.mean()),
    "sd_ARI_sample": float(ari_values.std(ddof=1)),
    "min_ARI": float(ari_values.min()),
    "max_ARI": float(ari_values.max()),
}
with open("k4_stability_summary.txt", "w", encoding="utf-8") as f:
    for key, value in summary.items():
        f.write(f"{key}: {value}\n")

print("K evaluation:")
print(pd.DataFrame(k_rows).to_string(index=False))
print("\nK=4 cluster centroids and frequencies:")
print(pd.DataFrame(centroid_rows).to_string(index=False))
if category_col:
    print("\nCategory distribution (%):")
    print(percentages.round(4).to_string())
print("\nK=4 stability:")
for key, value in summary.items():
    print(f"{key}: {value}")
