# Kashgar Old City Regional Color Analysis — Reproducibility Repository

This repository accompanies the revised study of regional color characteristics in Kashgar Old City. It includes the 300-record RGB dataset, the K=4 K-means reimplementation, category-association tests, image-level Hellinger PERMANOVA/PERMDISP, pixel-level palette validation, and five-fold leave-one-category-out (LOCO) validation.

## Dataset

- `Kashgar_RGB_Dataset.xlsx`: 300 representative-color records from 60 indexed images, five swatches per image and 12 images in each of five cultural categories.
- `Y_filename_mapping.csv`: source-image mapping for the Y-category images (Y001–Y012).
- The original image archive `KASHGAR-COLOR-2.zip` is an external input and is not included. It is approximately 119 MB, exceeding GitHub's 100 MiB per-file limit. Keep it locally for image-based validation, or publish it separately with Git LFS / a persistent data repository if redistribution is authorized.

## Main analysis scripts

- `kashgar_kmeans_reproducible.py`: reimplements the K-means analysis and exports cluster summaries and stability checks.
- `kashgar_association_validation.py`: reconstructs the 5 × 4 category–cluster table, reports descriptive Pearson chi-square/Cramér's V, performs image-block permutation, and applies Holm correction to cell-wise tests.
- `kashgar_image_level_hellinger_permanova.py`: forms one four-part cluster-proportion vector per image, applies the Hellinger transformation, runs PERMANOVA and centroid-based PERMDISP with category-label permutations, and estimates a stratified-bootstrap confidence interval for PERMANOVA R².
- `phase2_color_validation_512.py`: evaluates the five Adobe Color swatches from each image against image pixels using CIEDE2000.
- `palette_reference_benchmark.py`: compares Adobe swatches with image-specific five-center MiniBatchKMeans reference palettes in CIELAB.
- `k4_leave_one_category_out_validation.py`: holds out one complete cultural category, fits K=4 using the other four categories (240 swatches), and evaluates the held-out images. This tests generalization of the shared palette-learning procedure; it does not imply one-to-one category–cluster correspondence.

## Key result files

- `Kashgar_Kmeans_Reimplementation_Results_Verified.xlsx`: K-selection and K-means stability results.
- `kashgar_association_validation_results.xlsx`: category-association and image-block permutation results.
- `results/kashgar_image_level_hellinger_results.xlsx`: PERMANOVA/PERMDISP and bootstrap outputs.
- `results/Kashgar_Section3_4_Reproduced_Results.xlsx`: consolidated Section 3.4 reproduced statistics.
- `k4_loco_results/` and `results/`: LOCO and validation outputs.
- `Figure4_category_cluster_counts_percentages.png`: Figure 4 version used in the revised manuscript.

## Environment

Python 3.11 or later is recommended.

```bash
python -m pip install -r requirements.txt
```

## Reproduction commands

```bash
# K-means reimplementation and stability
python kashgar_kmeans_reproducible.py

# Category–cluster association and image-block permutation
python kashgar_association_validation.py

# Image-level Hellinger PERMANOVA, centroid-based PERMDISP, and bootstrap
python kashgar_image_level_hellinger_permanova.py

# Pixel-level Adobe palette validation (requires original image archive)
python phase2_color_validation_512.py --images-zip KASHGAR-COLOR-2.zip

# Five-center pixel-KMeans reference benchmark (requires original image archive)
python palette_reference_benchmark.py --images-zip KASHGAR-COLOR-2.zip

# Five-fold leave-one-category-out validation (requires original image archive)
python k4_leave_one_category_out_validation.py --images-zip KASHGAR-COLOR-2.zip
```

If the image archive is stored elsewhere, pass its full path to `--images-zip`. The image-based scripts also use `Y_filename_mapping.csv`.

## Statistical interpretation

The five swatches extracted from each photograph are nested within that image and are not treated as 300 independent images. Image-block permutation retains the five swatches as a block and permutes category labels across the 60 images. The image-level Hellinger analyses use the 60 images as statistical units. PERMDISP is based on Euclidean distances from Hellinger-transformed image vectors to their category centroids, followed by a one-way F statistic and category-label permutation.

The LOCO procedure evaluates whether the K=4 palette-learning procedure generalizes to an omitted cultural category. The four clusters are interpreted as a shared regional color framework with category-level variation, not as one-to-one identifiers for individual cultural categories.

## Reproducibility note

The K-means script is a documented reimplementation using the supplied spreadsheet and stated parameters; it is not represented as recovered undocumented historical source code. Numerical results should be regenerated from the included scripts and inputs rather than manually edited in the result workbooks.
