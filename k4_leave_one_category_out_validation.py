"""
Leave-one-category-out validation of the shared K=4 regional color palette.

For each of the five cultural categories:
  1. Hold out all 12 images (60 Adobe Color swatches) from that category.
  2. Fit the same RGB K-means model (K=4) to the remaining 240 swatches.
  3. Convert the four fitted RGB centroids to CIELAB (D65, 2-degree observer).
  4. Evaluate every pixel in each held-out image after proportional LANCZOS
     resizing to a maximum side of 512 px, using nearest-centroid CIEDE2000.

This tests cross-category generalization of the K=4 palette-learning procedure.
It does not establish a one-to-one mapping between categories and clusters.

Required files:
  Kashgar_RGB_Dataset.xlsx
  KASHGAR-COLOR-2.zip
  Y_filename_mapping.csv

Run:
  python k4_leave_one_category_out_validation.py \
      --images-zip KASHGAR-COLOR-2.zip

Outputs:
  k4_loco_results/per_image.csv
  k4_loco_results/category_summary.csv
  k4_loco_results/fold_centroids.csv
  k4_loco_results/results.xlsx
"""
from pathlib import Path
import argparse
import os
import re
import zipfile

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.cluster import KMeans
from skimage.color import rgb2lab, deltaE_ciede2000

parser = argparse.ArgumentParser()
parser.add_argument("--rgb-xlsx", default="Kashgar_RGB_Dataset.xlsx")
parser.add_argument("--images-zip", default="KASHGAR-COLOR-2.zip")
parser.add_argument("--y-mapping", default="Y_filename_mapping.csv")
parser.add_argument("--outdir", default="k4_loco_results")
args = parser.parse_args()

OUT = Path(args.outdir)
OUT.mkdir(parents=True, exist_ok=True)

D = pd.read_excel(args.rgb_xlsx)
D.columns = [str(c).strip() for c in D.columns]
required = {"图片编号", "类别名称", "色号序号", "R", "G", "B", "HEX"}
missing = required - set(D.columns)
if missing:
    raise ValueError(f"Missing columns: {sorted(missing)}")

if len(D) != 300 or D["图片编号"].nunique() != 60:
    raise ValueError("Expected 300 swatches from 60 images.")
if not (D.groupby("图片编号").size() == 5).all():
    raise ValueError("Each image must contain exactly five swatches.")
if not (D.groupby("图片编号")["色号序号"].nunique() == 5).all():
    raise ValueError("Each image must have five unique swatch indices.")
if not (D.groupby("图片编号")["类别名称"].nunique() == 1).all():
    raise ValueError("Each image ID must belong to exactly one category.")
category_image_counts = D.groupby("类别名称")["图片编号"].nunique()
if len(category_image_counts) != 5 or not (category_image_counts == 12).all():
    raise ValueError("Expected 12 images in each of five categories.")

X = D[["R", "G", "B"]].to_numpy(dtype=float)
if X.shape != (300, 3) or not np.isfinite(X).all():
    raise ValueError("RGB feature matrix must be finite and 300 x 3.")
if np.any((X < 0) | (X > 255)):
    raise ValueError("RGB values must lie in [0,255].")

hex_calc = pd.Series(
    ["{:02X}{:02X}{:02X}".format(*row.astype(int)) for row in X],
    index=D.index
)
hex_input = D["HEX"].astype(str).str.upper().str.replace("#", "", regex=False)
if not hex_input.equals(hex_calc):
    raise ValueError("At least one HEX value does not match its RGB values.")

ym = pd.read_csv(args.y_mapping)
ymap = dict(zip(ym["Excel_ID"].astype(str),
                ym["matched_archive_file"].astype(str)))

with zipfile.ZipFile(args.images_zip) as z:
    names = [n for n in z.namelist()
             if n.lower().endswith((".jpg", ".jpeg", ".png"))]

    def locate(imgid):
        prefix, num = imgid[0], int(imgid[1:])
        folder = {
            "M": "M001-M012", "X": "X001-X012", "S": "S001-S012",
            "L": "L001-L012", "Y": "Y001-Y012"
        }[prefix]
        candidates = [n for n in names if f"/{folder}/" in n]
        if prefix == "Y":
            target = os.path.basename(ymap.get(imgid, ""))
            return next((n for n in candidates
                         if os.path.basename(n) == target), None)
        if prefix in ("M", "X"):
            return next((n for n in candidates
                         if re.match(rf"{imgid}(?:-|\.)",
                                     os.path.basename(n))
                         and "裁剪" not in os.path.basename(n)), None)
        return next((n for n in candidates
                     if (m := re.match(r"(\d+)", os.path.basename(n)))
                     and int(m.group(1)) == num), None)

    image_pixels = {}
    image_paths = {}
    for imgid, group in D.groupby("图片编号", sort=True):
        path = locate(str(imgid))
        if path is None:
            raise FileNotFoundError(f"No source image found for {imgid}")
        with Image.open(z.open(path)) as source:
            original_size = source.size
            image = source.convert("RGB")
            image.thumbnail((512, 512), Image.Resampling.LANCZOS)
            pixels = np.asarray(image, dtype=np.uint8).reshape(-1, 3)
        image_pixels[str(imgid)] = pixels
        image_paths[str(imgid)] = {
            "path": path,
            "original_width": original_size[0],
            "original_height": original_size[1],
            "resized_pixels": len(pixels)
        }

if len(image_pixels) != 60 or len(set(v["path"] for v in image_paths.values())) != 60:
    raise ValueError("The 60 source images did not map to 60 unique archive files.")

def fit_centers(training):
    model = KMeans(
        n_clusters=4,
        init="k-means++",
        n_init=10,
        max_iter=300,
        tol=1e-4,
        algorithm="lloyd",
        random_state=42
    )
    model.fit(training[["R", "G", "B"]].to_numpy(dtype=float))
    return model.cluster_centers_

def evaluate_pixels(pixels_rgb, centers_rgb):
    pixels_lab = rgb2lab(pixels_rgb.reshape(-1, 1, 3) / 255.0).reshape(-1, 3)
    centers_lab = rgb2lab(
        np.clip(centers_rgb, 0, 255).reshape(-1, 1, 3) / 255.0
    ).reshape(-1, 3)
    nearest = np.full(len(pixels_lab), np.inf, dtype=float)
    for center in centers_lab:
        distances = deltaE_ciede2000(
            pixels_lab, np.broadcast_to(center, pixels_lab.shape)
        )
        nearest = np.minimum(nearest, distances)
    return {
        "mean_nearest_DeltaE00": float(nearest.mean()),
        "coverage_DeltaE00_le_10": float(np.mean(nearest <= 10)),
        "coverage_DeltaE00_le_20": float(np.mean(nearest <= 20)),
        "coverage_DeltaE00_le_30": float(np.mean(nearest <= 30)),
        "evaluated_pixels": int(len(nearest))
    }

category_order = ["门", "巷", "市", "食", "艺"]
category_en = {
    "门": "Door decorations",
    "巷": "Alleys",
    "市": "Markets",
    "食": "Cuisine",
    "艺": "Handicrafts"
}

rows = []
center_rows = []
for held_out_category in category_order:
    training = D[D["类别名称"] != held_out_category]
    if len(training) != 240:
        raise ValueError(f"Expected 240 training swatches for {held_out_category}.")
    centers = fit_centers(training)

    for idx, center in enumerate(centers, start=1):
        rounded = np.rint(center).astype(int)
        center_rows.append({
            "Held_out_category": held_out_category,
            "Held_out_category_EN": category_en[held_out_category],
            "Centroid_index": idx,
            "R_center": float(center[0]),
            "G_center": float(center[1]),
            "B_center": float(center[2]),
            "Rounded_HEX": "#{:02X}{:02X}{:02X}".format(*rounded)
        })

    held_out = D[D["类别名称"] == held_out_category]
    for imgid, group in held_out.groupby("图片编号", sort=True):
        metrics = evaluate_pixels(image_pixels[str(imgid)], centers)
        meta = image_paths[str(imgid)]
        rows.append({
            "Image_ID": str(imgid),
            "Category": held_out_category,
            "Category_EN": category_en[held_out_category],
            "Training_categories": "门;巷;市;食;艺".replace(held_out_category, "").strip(";"),
            "Training_swatches": len(training),
            "Held_out_images_in_category": 12,
            "Archive_path": meta["path"],
            "Original_width": meta["original_width"],
            "Original_height": meta["original_height"],
            **metrics
        })

result = pd.DataFrame(rows)
centroid_table = pd.DataFrame(center_rows)

summary = result.groupby(["Category", "Category_EN"], sort=False).agg(
    Images=("Image_ID", "count"),
    Mean_nearest_DeltaE00=("mean_nearest_DeltaE00", "mean"),
    SD_nearest_DeltaE00=("mean_nearest_DeltaE00", "std"),
    Mean_coverage_10=("coverage_DeltaE00_le_10", "mean"),
    SD_coverage_10=("coverage_DeltaE00_le_10", "std"),
    Mean_coverage_20=("coverage_DeltaE00_le_20", "mean"),
    SD_coverage_20=("coverage_DeltaE00_le_20", "std"),
    Mean_coverage_30=("coverage_DeltaE00_le_30", "mean"),
    SD_coverage_30=("coverage_DeltaE00_le_30", "std")
).reset_index()

overall = pd.DataFrame([{
    "Category": "Overall",
    "Category_EN": "Overall (60 held-out images)",
    "Images": len(result),
    "Mean_nearest_DeltaE00": result["mean_nearest_DeltaE00"].mean(),
    "SD_nearest_DeltaE00": result["mean_nearest_DeltaE00"].std(ddof=1),
    "Mean_coverage_10": result["coverage_DeltaE00_le_10"].mean(),
    "SD_coverage_10": result["coverage_DeltaE00_le_10"].std(ddof=1),
    "Mean_coverage_20": result["coverage_DeltaE00_le_20"].mean(),
    "SD_coverage_20": result["coverage_DeltaE00_le_20"].std(ddof=1),
    "Mean_coverage_30": result["coverage_DeltaE00_le_30"].mean(),
    "SD_coverage_30": result["coverage_DeltaE00_le_30"].std(ddof=1)
}])
summary = pd.concat([summary, overall], ignore_index=True)

method = pd.DataFrame([
    ["Input swatches", 300],
    ["Source images", 60],
    ["Images per category", 12],
    ["Training swatches per fold", 240],
    ["Held-out category folds", 5],
    ["Clusters", 4],
    ["K-means initialization", "k-means++"],
    ["n_init", 10],
    ["max_iter", 300],
    ["tol", 0.0001],
    ["algorithm", "lloyd"],
    ["random_state", 42],
    ["Image resize", "Proportional; maximum side 512 px; LANCZOS"],
    ["Pixel evaluation", "All pixels in each resized held-out image"],
    ["Color difference", "CIEDE2000 in CIELAB, D65, 2-degree observer"],
    ["Coverage threshold", "ΔE00 ≤ 20 (operational coverage threshold)"],
    ["Averaging", "Unweighted mean of image-level coverage values"],
    ["Interpretation", "Cross-category generalization; not one-to-one category–cluster matching"]
], columns=["Item", "Setting"])

result.to_csv(OUT / "per_image.csv", index=False, encoding="utf-8-sig")
summary.to_csv(OUT / "category_summary.csv", index=False, encoding="utf-8-sig")
centroid_table.to_csv(OUT / "fold_centroids.csv", index=False, encoding="utf-8-sig")
with pd.ExcelWriter(OUT / "results.xlsx", engine="openpyxl") as writer:
    result.to_excel(writer, sheet_name="Per_Image", index=False)
    summary.to_excel(writer, sheet_name="Category_Summary", index=False)
    centroid_table.to_excel(writer, sheet_name="Fold_Centroids", index=False)
    method.to_excel(writer, sheet_name="Method", index=False)

print(summary.to_string(index=False))
print(f"Saved results to: {OUT}")
