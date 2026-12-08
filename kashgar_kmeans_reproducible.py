"""Reproducible K-means analysis for the 300 Kashgar RGB records.

This is a new reimplementation from the supplied spreadsheet, not recovered
historical source code. The parameters below are explicitly documented
reimplementation settings and must not be described as original settings.
"""
from pathlib import Path
from itertools import combinations
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from matplotlib.colors import rgb_to_hsv

INPUT = Path("Kashgar_RGB_Dataset.xlsx")
OUTPUT = Path("Kashgar_Kmeans_Reimplementation_Results_Verified.xlsx")
FEATURES = ["R", "G", "B"]
K_RANGE = range(2, 11)
PARAMS = dict(init="k-means++", n_init=10, max_iter=300,
              tol=1e-4, random_state=42, algorithm="lloyd")


def main():
    df = pd.read_excel(INPUT)
    required = ["图片编号", "类别名称", "色号序号", "HEX", *FEATURES]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if len(df) != 300 or df["图片编号"].nunique() != 60:
        raise ValueError("Expected 300 swatches from 60 source images.")
    if not (df.groupby("图片编号").size() == 5).all():
        raise ValueError("Each image must contain exactly five swatches.")
    if not (df.groupby("图片编号")["色号序号"].nunique() == 5).all():
        raise ValueError("Each image must contain five unique swatch indices.")
    if not (df.groupby("图片编号")["类别名称"].nunique() == 1).all():
        raise ValueError("Each image ID must belong to exactly one category.")
    category_image_counts = df.groupby("类别名称")["图片编号"].nunique()
    if len(category_image_counts) != 5 or not (category_image_counts == 12).all():
        raise ValueError("Expected 12 source images in each of five categories.")

    X = df[FEATURES].to_numpy(dtype=np.float64)
    if X.shape != (300, 3):
        raise ValueError(f"Expected 300 x 3 RGB matrix, got {X.shape}")
    if not np.isfinite(X).all() or (X < 0).any() or (X > 255).any():
        raise ValueError("RGB values must be finite and within [0,255].")

    # Check that HEX values encode the same RGB triplets.
    hex_calc = pd.Series(["{:02X}{:02X}{:02X}".format(*row.astype(int))
                          for row in X], index=df.index)
    hex_input = df["HEX"].astype(str).str.upper().str.replace("#", "", regex=False)
    if not hex_input.equals(hex_calc):
        raise ValueError("At least one HEX value does not match its RGB values.")

    # Evaluate K=2,...,10.
    k_rows, models = [], {}
    for k in K_RANGE:
        model = KMeans(n_clusters=k, **PARAMS)
        labels = model.fit_predict(X)
        models[k] = model
        k_rows.append({
            "K": k,
            "SSE": model.inertia_,
            "Mean_Silhouette": silhouette_score(X, labels, metric="euclidean")
        })
    k_table = pd.DataFrame(k_rows)

    # K=4 sensitivity analysis across 20 random seeds.
    stability_rows, stability_labels = [], []
    for seed in range(20):
        model = KMeans(n_clusters=4, init="k-means++", n_init=10,
                       max_iter=300, tol=1e-4, random_state=seed,
                       algorithm="lloyd")
        labels = model.fit_predict(X)
        stability_labels.append(labels)
        stability_rows.append({
            "Random_State": seed,
            "SSE": model.inertia_,
            "Mean_Silhouette": silhouette_score(X, labels, metric="euclidean"),
            "Sorted_Cluster_Sizes": "/".join(map(str, sorted(np.bincount(labels))))
        })
    stability = pd.DataFrame(stability_rows)

    ari_rows = []
    for (i, lab_i), (j, lab_j) in combinations(enumerate(stability_labels), 2):
        ari_rows.append({"Seed_A": i, "Seed_B": j,
                         "Adjusted_Rand_Index": adjusted_rand_score(lab_i, lab_j)})
    ari_pairs = pd.DataFrame(ari_rows)
    ari_summary = pd.DataFrame([{
        "Number_of_Runs": len(stability_labels),
        "Number_of_Pairs": len(ari_pairs),
        "Mean_ARI": ari_pairs["Adjusted_Rand_Index"].mean(),
        "SD_ARI_sample": ari_pairs["Adjusted_Rand_Index"].std(ddof=1),
        "Min_ARI": ari_pairs["Adjusted_Rand_Index"].min(),
        "Max_ARI": ari_pairs["Adjusted_Rand_Index"].max(),
        "Mean_SSE": stability["SSE"].mean(),
        "SD_SSE_sample": stability["SSE"].std(ddof=1),
        "Mean_Silhouette": stability["Mean_Silhouette"].mean(),
        "SD_Silhouette_sample": stability["Mean_Silhouette"].std(ddof=1)
    }])

    # Final K=4 solution at random_state=42.
    final_model = models[4]
    centers_raw, labels_raw = final_model.cluster_centers_, final_model.labels_
    cyan_idx = int(np.argmax(centers_raw[:, 2] -
                             (centers_raw[:, 0] + centers_raw[:, 1]) / 2))
    warm = [i for i in range(4) if i != cyan_idx]
    luminance = lambda c: 0.2126*c[0] + 0.7152*c[1] + 0.0722*c[2]
    warm_sorted = sorted(warm, key=lambda i: luminance(centers_raw[i]), reverse=True)
    mapping = {warm_sorted[0]: "C1", warm_sorted[1]: "C2",
               cyan_idx: "C3", warm_sorted[2]: "C4"}
    semantic = np.array([mapping[int(v)] for v in labels_raw])
    names = {"C1": "Light sandy beige", "C2": "Terracotta orange",
             "C3": "Cyan blue", "C4": "Dark ochre brown"}
    order = ["C1", "C2", "C3", "C4"]

    center_rows = []
    for cid in order:
        raw_id = next(i for i, name in mapping.items() if name == cid)
        center = centers_raw[raw_id]
        rgb = np.rint(center).astype(int)
        n = int((semantic == cid).sum())
        center_rows.append({
            "Cluster": cid, "Color_Name": names[cid],
            "R_Center": center[0], "G_Center": center[1], "B_Center": center[2],
            "HEX_from_rounded_center": "#{:02X}{:02X}{:02X}".format(*rgb),
            "N": n, "Share": n / len(df)
        })
    centers = pd.DataFrame(center_rows)

    labeled = df.copy()
    labeled["Cluster"] = semantic
    labeled["Cluster_Name"] = labeled["Cluster"].map(names)
    counts = pd.crosstab(labeled["类别名称"], labeled["Cluster"]).reindex(columns=order, fill_value=0)
    percentages = counts.div(counts.sum(axis=1), axis=0) * 100

    hsv = rgb_to_hsv(X / 255.0)
    hsv_data = df[["图片编号", "类别名称"]].copy()
    hsv_data[["H", "S", "V"]] = hsv
    image_hsv = hsv_data.groupby(["图片编号", "类别名称"], as_index=False)[["H", "S", "V"]].mean()
    category_hsv = image_hsv.groupby("类别名称")[["H", "S", "V"]].mean().reset_index()

    image_cluster = pd.crosstab(labeled["图片编号"], labeled["Cluster"]).reindex(columns=order, fill_value=0)
    presence = (image_cluster > 0).astype(int)
    cooccurrence = presence.T.dot(presence)

    validation = pd.DataFrame([
        ["Color records", len(df)], ["Unique images", df["图片编号"].nunique()],
        ["Categories", df["类别名称"].nunique()],
        ["Missing RGB values", int(df[FEATURES].isna().sum().sum())],
        ["RGB within [0,255]", bool(((df[FEATURES] >= 0) & (df[FEATURES] <= 255)).all().all())],
        ["Unique RGB triplets", df[FEATURES].drop_duplicates().shape[0]],
        ["HEX matches RGB", True]
    ], columns=["Check", "Result"])

    with pd.ExcelWriter(OUTPUT, engine="openpyxl") as writer:
        validation.to_excel(writer, sheet_name="Data_Check", index=False)
        k_table.to_excel(writer, sheet_name="K_2_to_10", index=False)
        stability.to_excel(writer, sheet_name="K4_Stability_20Seeds", index=False)
        ari_pairs.to_excel(writer, sheet_name="K4_Pairwise_ARI", index=False)
        ari_summary.to_excel(writer, sheet_name="K4_Stability_Summary", index=False)
        centers.to_excel(writer, sheet_name="K4_Cluster_Centers", index=False)
        counts.reset_index().to_excel(writer, sheet_name="Category_Counts", index=False)
        percentages.reset_index().to_excel(writer, sheet_name="Category_Percent", index=False)
        category_hsv.to_excel(writer, sheet_name="Category_HSV", index=False)
        cooccurrence.to_excel(writer, sheet_name="Cooccurrence")
        labeled.to_excel(writer, sheet_name="Labeled_300_Records", index=False)

    print("K-value results:\n", k_table.to_string(index=False))
    print("\nK=4 centers:\n", centers.to_string(index=False))
    print("\nStability summary:\n", ari_summary.to_string(index=False))
    print(f"\nSaved: {OUTPUT}")

if __name__ == "__main__":
    main()
