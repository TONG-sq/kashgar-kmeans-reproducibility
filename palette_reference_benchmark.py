"""
Benchmark Adobe Color's five extracted swatches against an image-specific
five-center pixel-K-means reference palette.

Inputs:
  Kashgar_RGB_Dataset.xlsx
  KASHGAR-COLOR-2.zip
  Y_filename_mapping.csv

The reference palette is a comparator, not ground truth:
  - resize each source image to max side 512 px (LANCZOS)
  - convert pixels to CIELAB (sRGB, D65, 2-degree observer)
  - sample up to 10,000 pixels without replacement (seed 20261207)
  - fit MiniBatchKMeans with 5 centers (k-means++, n_init=5,
    max_iter=100, batch_size=1024, random_state=42)
  - evaluate every resized pixel against both palettes using nearest CIEDE2000

Run:
  python palette_reference_benchmark.py --images-zip KASHGAR-COLOR-2.zip
"""
from pathlib import Path
import argparse, os, re, zipfile
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.cluster import MiniBatchKMeans
from skimage.color import rgb2lab, deltaE_ciede2000
from scipy.stats import wilcoxon

p = argparse.ArgumentParser()
p.add_argument("--rgb-xlsx", default="Kashgar_RGB_Dataset.xlsx")
p.add_argument("--images-zip", default="KASHGAR-COLOR-2.zip")
p.add_argument("--y-mapping", default="Y_filename_mapping.csv")
p.add_argument("--outdir", default="palette_benchmark_results")
a = p.parse_args()
out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)

D = pd.read_excel(a.rgb_xlsx)
required = {"图片编号", "类别名称", "色号序号", "R", "G", "B"}
if not required.issubset(D.columns):
    raise ValueError(f"Missing columns: {sorted(required - set(D.columns))}")
if len(D) != 300 or D["图片编号"].nunique() != 60:
    raise ValueError("Expected 300 RGB records from 60 images.")
if not (D.groupby("图片编号").size() == 5).all():
    raise ValueError("Each image must contain exactly five swatches.")

ym = pd.read_csv(a.y_mapping)
y_map = dict(zip(ym["Excel_ID"].astype(str), ym["matched_archive_file"].astype(str)))

with zipfile.ZipFile(a.images_zip) as z:
    names = [n for n in z.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png"))]

    def locate(imgid):
        prefix, num = imgid[0], int(imgid[1:])
        folder = {"M":"M001-M012", "X":"X001-X012", "S":"S001-S012",
                  "L":"L001-L012", "Y":"Y001-Y012"}[prefix]
        candidates = [n for n in names if f"/{folder}/" in n]
        if prefix == "Y":
            target = os.path.basename(y_map.get(imgid, ""))
            return next((n for n in candidates if os.path.basename(n) == target), None)
        if prefix in ("M", "X"):
            return next((n for n in candidates if re.match(
                rf"{imgid}(?:-|\.)", os.path.basename(n)) and "裁剪" not in os.path.basename(n)), None)
        return next((n for n in candidates if (m := re.match(r"(\d+)", os.path.basename(n)))
                     and int(m.group(1)) == num), None)

    rows = []
    for imgid, g in D.groupby("图片编号", sort=True):
        imgid = str(imgid)
        path = locate(imgid)
        if path is None:
            raise FileNotFoundError(f"Could not locate source image {imgid}")
        with Image.open(z.open(path)) as src:
            im = src.convert("RGB")
            im.thumbnail((512, 512), Image.Resampling.LANCZOS)
            rgb = np.asarray(im, dtype=np.uint8).reshape(-1, 3)

        lab = rgb2lab(rgb.reshape(-1, 1, 3) / 255.0).reshape(-1, 3)
        rng = np.random.default_rng(20261207)
        idx = rng.choice(len(lab), size=min(10000, len(lab)), replace=False)
        ref_model = MiniBatchKMeans(
            n_clusters=5, init="k-means++", n_init=5, max_iter=100,
            batch_size=1024, random_state=42
        ).fit(lab[idx])
        ref_centers = ref_model.cluster_centers_

        adobe_rgb = g.sort_values("色号序号")[["R", "G", "B"]].to_numpy(dtype=np.uint8)
        adobe_lab = rgb2lab(adobe_rgb.reshape(-1, 1, 3) / 255.0).reshape(-1, 3)

        def nearest_de(centers):
            ds = [deltaE_ciede2000(lab, np.broadcast_to(c, lab.shape)) for c in centers]
            return np.min(np.stack(ds, axis=1), axis=1)

        adobe_d = nearest_de(adobe_lab)
        ref_d = nearest_de(ref_centers)
        rows.append({
            "image_id": imgid, "category": g["类别名称"].iloc[0],
            "Adobe_mean_DeltaE00": float(adobe_d.mean()),
            "Reference_mean_DeltaE00": float(ref_d.mean()),
            "Adobe_coverage_le20": float(np.mean(adobe_d <= 20)),
            "Reference_coverage_le20": float(np.mean(ref_d <= 20)),
            "pixels_evaluated": len(rgb), "archive_path": path
        })

res = pd.DataFrame(rows)
res.to_csv(out / "per_image_palette_benchmark.csv", index=False, encoding="utf-8-sig")
summary = res.groupby("category").agg(
    images=("image_id", "count"),
    Adobe_mean_DeltaE00=("Adobe_mean_DeltaE00", "mean"),
    Adobe_coverage_le20=("Adobe_coverage_le20", "mean"),
    Reference_mean_DeltaE00=("Reference_mean_DeltaE00", "mean"),
    Reference_coverage_le20=("Reference_coverage_le20", "mean")
).reset_index()
overall = pd.DataFrame([{
    "category": "Overall", "images": len(res),
    "Adobe_mean_DeltaE00": res["Adobe_mean_DeltaE00"].mean(),
    "Adobe_coverage_le20": res["Adobe_coverage_le20"].mean(),
    "Reference_mean_DeltaE00": res["Reference_mean_DeltaE00"].mean(),
    "Reference_coverage_le20": res["Reference_coverage_le20"].mean()
}])
summary = pd.concat([summary, overall], ignore_index=True)
summary.to_csv(out / "palette_benchmark_summary.csv", index=False, encoding="utf-8-sig")

p_de = wilcoxon(res["Adobe_mean_DeltaE00"], res["Reference_mean_DeltaE00"]).pvalue
p_cov = wilcoxon(res["Adobe_coverage_le20"], res["Reference_coverage_le20"]).pvalue
with pd.ExcelWriter(out / "palette_benchmark_results.xlsx", engine="openpyxl") as w:
    res.to_excel(w, sheet_name="Per_Image", index=False)
    summary.to_excel(w, sheet_name="Summary", index=False)
    pd.DataFrame([
        ["Paired Wilcoxon: mean ΔE00", p_de],
        ["Paired Wilcoxon: coverage ≤20", p_cov],
        ["Images", len(res)],
        ["Pixel sample per image for reference fit", 10000],
        ["Reference MiniBatchKMeans random_state", 42],
        ["Sampling seed", 20261207],
    ], columns=["Metric", "Value"]).to_excel(w, sheet_name="Tests", index=False)

print(summary.to_string(index=False))
print(f"Paired Wilcoxon p-values: mean ΔE00={p_de:.4g}; coverage≤20={p_cov:.4g}")
