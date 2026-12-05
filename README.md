# Reproducible K-means Analysis for Kashgar Old City Regional Colors

This repository contains the Python implementation and RGB dataset used to reproduce the K-means clustering analysis reported in the accompanying research paper.

## Files

- `kashgar_kmeans_reproducible.py` — executable Python script for RGB data validation, K=2–10 model evaluation, K=4 clustering, centroid and category-distribution export, and 20-seed initialization-stability analysis using pairwise adjusted Rand indices (ARI).
- `Kashgar_RGB_Dataset.xlsx` — the 300-record RGB dataset used as the script input.
- `requirements.txt` — Python package requirements.

## Environment

The reported computational run used Python 3.13.5, pandas 2.2.3, NumPy 2.3.5, scikit-learn 1.8.0, and openpyxl.

## Reproduction

1. Install Python 3.13 or a compatible Python 3 version.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Place the script and Excel workbook in the same directory.
4. Run:

   ```bash
   python kashgar_kmeans_reproducible.py
   ```

   Or specify the workbook path explicitly:

   ```bash
   python kashgar_kmeans_reproducible.py Kashgar_RGB_Dataset.xlsx
   ```

The script exports the K-value metrics, K=4 sample assignments, cluster centroids, category-level cluster distribution (when the category column is available), and stability summary to the current directory.

## Notes

The script implements the standard K-means algorithm using scikit-learn; it does not propose a new clustering algorithm. The computational contribution reported in the paper is the reproducible workflow combining RGB data validation, model selection, cluster interpretation, and initialization-stability evaluation.

Before making this repository public, ensure that all authors have permission to share the Excel dataset and that it contains no restricted or confidential information.
