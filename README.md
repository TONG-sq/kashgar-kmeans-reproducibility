# Kashgar Old City Color Analysis — Reproducibility Package

This repository provides the RGB dataset, Python reimplementation, and validation scripts for the revised manuscript.

## Repository files

- `Kashgar_RGB_Dataset.xlsx` — the 300-record RGB dataset (60 source images × 5 representative colors). Keep the existing copy if it is unchanged.
- `kashgar_kmeans_reproducible.py` — validates the RGB/HEX data, evaluates K=2–10, fits K=4, exports cluster/category summaries, and evaluates 20 random initializations (190 pairwise ARI comparisons).
- `kashgar_association_validation.py` — reconstructs the 5×4 category–cluster table, computes Pearson's chi-square and Cramér's V, performs 200,000 image-block permutations, and applies Holm correction to 20 cell-wise permutation tests.
- `phase2_color_validation_512.py` — evaluates each source image against its five-color palette using CIEDE2000 in CIELAB.
- `Y_filename_mapping.csv` — maps hashed Y-category image filenames to Excel IDs Y001–Y012 using exact decoded-pixel matches.
- `Kashgar_Kmeans_Reimplementation_Results_Verified.xlsx` — verified K-selection and 20-seed stability output.
- `kashgar_association_validation_results.xlsx` — verified association and image-block permutation output.
- `Figure4_category_cluster_compact.png` — compact category-by-cluster heatmap used in the revised manuscript.
- `requirements.txt` — Python dependencies.

## Run the analyses

Install dependencies:

```bash
pip install -r requirements.txt
```

Run K-means and model stability:

```bash
python kashgar_kmeans_reproducible.py
```

Run category–cluster association:

```bash
python kashgar_association_validation.py
```

Run pixel-level representative-color validation:

```bash
python phase2_color_validation_512.py --images-zip KASHGAR-COLOR-2.zip
```

The pixel-level validation additionally requires `KASHGAR-COLOR-2.zip` (the 60 original source images) in the repository root. This archive is not included in this upload package because it is approximately 114 MB. GitHub blocks individual files larger than 100 MiB; use Git LFS or an appropriate external data repository if you are authorized to publicly share the source images. The K-means and category-association scripts do not require this image archive.

## Important interpretation

The global image-block permutation test supports a weak overall association between cultural category and cluster membership. The 20 cell-wise tests do **not** identify an individually significant category–cluster cell after Holm correction (minimum adjusted p = 0.1054). The adjusted-residual heatmap is descriptive, not evidence of cell-wise significance.

The K-means script is a documented reimplementation using the supplied spreadsheet and stated parameters; it is not a recovered copy of undocumented historical source code.
