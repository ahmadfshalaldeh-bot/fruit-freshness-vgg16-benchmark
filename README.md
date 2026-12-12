# One Capture, Nine Files

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25125422.svg)](https://doi.org/10.5281/zenodo.25125422)

Code, provenance records, split files and results for the article in revision at *Applied Sciences* (MDPI):
**Shalaldeh, A. "One Capture, Nine Files: Provenance Audit and Sibling-Controlled Evaluation of Deep Learning Classifiers on a Public Fresh and Rotten Fruit Image Dataset."**

Version 3.0 ([10.5281/zenodo.25125422](https://doi.org/10.5281/zenodo.25125422)) is the version used in the revised article (round 1). It adds the folder `v3/` and leaves `v2/` unchanged. The concept DOI [10.5281/zenodo.24242046](https://doi.org/10.5281/zenodo.24242046) always resolves to the latest version. Version 2.0 ([10.5281/zenodo.24273731](https://doi.org/10.5281/zenodo.24273731)) holds the records of the first submission, and version 1.0 ([10.5281/zenodo.24242047](https://doi.org/10.5281/zenodo.24242047)) the earlier single-split configuration.

## What changed in version 3.0

* **Visual audit.** 30 families, the 100 most similar cross-group pairs and 140 cross-group pairs in seven DINOv2 similarity bands were checked by eye. Verdicts (identifiers only, no images) are in `v3/results/audit_verdicts/`. The file the creator named a vertical flip is a left–right mirror image. Some source pictures were captured more than once under different names, so the filename groups are not fully independent; the former "clean" arm is now called the **unexposed (donor) arm**. File and run names still use `clean`.
* **Five detectors** (perceptual hash, VGG16, CLIP ViT-B/32, DINOv2 ViT-S/14, rotation-pooled DINOv2) over all 15.9 million same-class pairs, plus ORB + RANSAC on a balanced sample: precision–recall curves, average precision, Recall@1/@8 and group recovery (`v3/results/embed/E2b_*`).
* **Residual near-duplicates** between original captures of different capture groups (`v3/results/embed/E1b_residual_pairs.csv`) and a re-scoring of every matched fit without test captures that have such a pair (DINOv2 similarity ≥ 0.94) in training.
* **New experiments** on the same splits, initial weights and seeds: a third VGG16 seed (E3), ResNet-50 frozen and fine-tuned (E3b), exposure levels k = 1 and 4 (E6), two further donor draws (E7), an originals-only baseline with online augmentation (E8), black-corner probes (E9), and an external test on 1,193 photographs of the Mendeley *Fresh and Rotten Fruits Dataset* (E10, E4x). External images are not redistributed; `v3/results/audit/external_inventory.csv` lists their paths and checksums.
* **Dataset version.** The Kaggle collection was downloaded again on 10 December 2026; all 13,599 SHA-256 checksums matched the first download.
* **Split integrity.** Every new run record stores the number of files, checksums and capture groups shared between training, validation and evaluation sets.

| Matched study, original captures | Fit pairs | Unexposed | Exposed | Difference (fold-based interval) | Strictly clean difference |
|---|---|---|---|---|---|
| VGG16 frozen | 15 | 98.39% | 99.34% | +0.95 pp (+0.56 to +1.34) | +1.27 pp |
| VGG16 fine-tuned | 15 | 98.02% | 99.93% | +1.92 pp (+0.84 to +3.00) | +2.47 pp |
| ResNet-50 frozen | 10 | 99.17% | 100.00% | +0.83 pp (+0.42 to +1.24) | +1.11 pp |
| ResNet-50 fine-tuned | 10 | 99.34% | 100.00% | +0.66 pp (+0.20 to +1.12) | +0.84 pp |

On the external photographs, models trained on this collection reached 71–77% (E4x), and exposure made no difference.

### Reproducing the numbers of the revised article without retraining

```bash
pip install numpy pandas scipy scikit-learn matplotlib openpyxl
python v3/analysis/run_all.py          # outputs in v3/analysis/out (or $FRUIT_OUT)
python v3/analysis/figures_1_2.py none v3/analysis/out/figures
```

`run_all.py` links `v2/results` and `v3/results` into one tree and runs the scripts below. No GPU and no images are needed.

| Article item (revised numbering) | Script |
|---|---|
| Tables 6 and 7–8, Figure 5, Table S1, Section 4.4 | `e3stats.py`, `pairs.py`, `figure5.py` |
| Table 9, Figures 6–7, Sections 4.5 and 4.7 | `agg.py`, `controls.py`, `figures_rev.py` |
| Strictly clean column of Table 6, Section 4.3 | `strict.py`, `strict_stats.py`, `residual.py` |
| Table 5, Figure 3 | `v3/results/embed/E2b_*`, `figures_rev.py` |
| Figure 4 | `residual.py`, `figures_rev.py` |
| Figure 8, Section 4.6 | `probes.py`, `figures_rev.py` |
| Figure 9, Table 10 | `agg.py`, `controls.py`, `figures_rev.py` |
| Tables S1–S5, Figure S1 | `pairs.py`, `supplement.py` |

The revision experiments were run with `v3/notebook/fruit_v2_revision_run6b.ipynb` (code also in `v3/src/pipeline_v3.py`; `v3/src/design_v2.py` extends the v2 design code with the exposure-level, donor-redraw and originals-only designs and the split-integrity check). The notebook skips finished fits on restart.

---

## Version 2.0 (first submission)

## What the audit found

The Kaggle collection [*Fruits Fresh and Rotten for Classification*](https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification) (fresh and rotten apple, banana and orange) downloads as 27,198 files:

* every file appears twice (`dataset/` and `dataset/dataset/`), leaving **13,599 unique images**;
* these are **nine stored versions of 1,511 screen captures**: the capture, rotations of 15–75°, a salt-and-pepper copy, a translated copy and a stored flip named `vertical_flip` (a left–right mirror image; the operation is the file-name prefix);
* **all 2,698 images in the collection's own test folder have a sibling in its training folder**;
* 29 zero-distance perceptual-hash links join 13 pairs of families; merging them gives **1,498 capture groups**;
* a perceptual hash recovers at most 8.6% of the 54,396 sibling pairs at the thresholds tested; VGG16 embeddings rank siblings with an AUC of 0.876.

## Matched contamination study (E3)

Both arms share a donor-depleted common training base. The clean arm adds seven derived versions of a same-class donor family for each test family; the exposed arm adds the seven corresponding versions of the test family itself. Training size, class counts, version mix, initial weights and the number of optimiser updates are identical; both arms are evaluated on the same held-out original captures and withheld derived versions.

| Backbone (10 paired fits each) | Clean | Exposed | Difference | Errors (clean → exposed) |
|---|---|---|---|---|
| Frozen VGG16, original captures | 98.55% | 99.37% | +0.83 pp | 44 → 19 |
| Fine-tuned VGG16, original captures | 97.95% | 99.97% | +2.02 pp | 62 → 1 |

## Repository layout

```
v2/
  notebook/fruit_v2_experiments.ipynb   Colab notebook that ran every v2 experiment (E1-E5)
  src/pipeline_v2.py, design_v2.py      the same code as plain Python; design_v2.py defines folds, donors and statistics
  analysis/                             read-only analysis: regenerates numbers, tables and figures from v2/results
  results/
    audit/      file manifest with checksums, family and capture-group identifiers, hash pairs, cross-family links, corner checks
    embed/      embedding-detection summary (E2)
    designs/    role of every file in every E3 split (base, donor bundle, exposure bundle, validation, evaluation, unused)
    runs/       per-fit run records, training histories and predictions with class probabilities; initial-weight hashes
    environment_v2.json, requirements_lock_v2.txt
    SHA256SUMS.txt
results/, src/, analysis/, notebooks/, figures/   version 1.0 materials (historical)
```

## Reproducing the reported numbers without retraining

```bash
pip install numpy pandas scipy scikit-learn matplotlib
cd v2/analysis
python build_v2.py ../../results/image_split ../../results/photo_split ../results ./out
python supplement_v2.py ../results ./out/supp ./out     # optional: Supplementary PDF (needs pdflatex)
```

`out/numbers_used_v2.json` holds every number reported in the article; `out/TableS1_E3_pairs.csv` and `out/TableS2_split_composition.csv` are Supplementary Tables S1 and S2; `out/Figures/` holds Figures 1–3. No GPU and no images are needed.

| Article item | Source records | Produced by |
|---|---|---|
| Tables 3 and 4, Section 4.1–4.2 | `v2/results/audit/*`, `v2/results/embed/*`, v1.0 `results/*/S1_*`, `S2_*` | `build_v2.py` |
| Table 5, Figure 3, Tables 6–7, Table S1 | `v2/results/runs/E3*` | `build_v2.py`, `extra_v2.py`, `figures_v2.py` |
| Table 8 | `v2/results/runs/E4*`, `E5*`; v1.0 `results/*/S3_heldout_predictions.csv` | `build_v2.py` |
| Table S2 | `v2/results/designs/*` | `extra_v2.py` |
| Table S3 | `v2/results/audit/cross_family_tau0_pairs.csv` | `supplement_v2.py` |

## Re-running the experiments

Open `v2/notebook/fruit_v2_experiments.ipynb` in Google Colab (A100 GPU, High RAM) and run all cells. The notebook downloads the dataset with `kagglehub`, writes every result to Google Drive after each fit and skips finished fits on restart. The initial-weight files (`*.init_gpuaug.weights.h5`) are not in the repository because of their size; their SHA-256 digests are in `v2/results/runs/init_weight_hashes.csv` and the files are available from the author on request.

## Notes on version 1.0 files

* `results/photo_families.csv` now carries the photo-level split (an earlier commit carried the image-level split by mistake).
* `analysis/build_paper.py`, `make_figures.py` and `supplementary_analysis.py` reproduce the v1.0 analysis; the v1.0 bootstrap resamples individual files, not capture groups.
* The `SHA256SUMS.txt` files in `results/image_split` and `results/photo_split` also list the v1.0 model weight files, which are not in the repository because of their size.

## Licence and data

Code and derived records: MIT. The images belong to the Kaggle dataset and are not redistributed; its licence is listed as unknown. The external photographs belong to the Mendeley dataset of Sultana et al. (CC BY 4.0, https://doi.org/10.17632/bdd69gyhv8.1) and are not redistributed either. The visual-audit contact sheets contain images and are not published; only the verdicts are.
