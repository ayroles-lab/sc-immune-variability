"""
01h_downsample_targets.py — Compute the per-(Dataset, cell_type) cell-count target for downsampling.

The number of cells n in a (sample, cell_type) group biases the variability
estimate v, so 02a downsamples every sample within a (Dataset, cell_type) to a
common number of cells. That target is the 25th percentile of the per-sample
cell-count distribution within each (Dataset, cell_type). This script scans every
sample's obs (backed mode, no count matrix loaded), replicates 02a's cell-type
assignment, counts cells per (sample, cell_type), and writes the percentile targets.

The percentile is deliberately NOT derived from v_estimates.parquet's n column:
that would make the estimation input depend on a previous estimation run (circular).

Output: ../data/ct_count_ratios/n_cells_downsample.csv (columns: Dataset, cell_type, n_target).

Usage:
  python 01h_downsample_targets.py
"""
import gc
import os

import numpy as np
import pandas as pd
import scanpy as sc
from tqdm import tqdm

os.chdir(os.path.dirname(os.path.abspath(__file__)))

# 25th percentile: ~75% of samples have enough cells to subsample down to the target,
# the remaining ~25% (below target) are dropped by 02a. Trades sample retention against
# how many cells each retained sample keeps.
# [[sec:01h.downsample-targets]] Per-(dataset, cell type) cell count targets
DOWNSAMPLE_PERCENTILE = 25

# Floor on the target: no (Dataset, cell_type) is subsampled below this many cells.
# Where the 25th percentile is tiny (e.g. rare CD16 monocytes: 1K1K's is 4), fitting v
# on a handful of cells is unreliable, so the target is raised to MIN_N_CELLS and every
# sample below it is dropped by 02a instead of contributing a low-n estimate.
MIN_N_CELLS = 100

cts = [
    "CD14 monocyte",
    "CD16 monocyte",
    "Memory CD4 T cell",
    "Memory CD8 T cell",
    "Memory B cell",
    "NK cell",
    "Naive B cell",
    "Naive CD4 T cell",
    "Naive CD8 T cell",
]

annotations = pd.read_csv("../../data/cell_annotations/annotations.csv")

records = []

for dataset in sorted(os.listdir("../../data/adatas_counts")):
    # Skip batch-suffixed intermediate dirs (e.g. CIMA_1, ImmOfAging_2); 02a is only
    # ever invoked with the base dataset names. Matches the skip logic in 01e.
    if "_1" in dataset or "_2" in dataset or "_3" in dataset or "_4" in dataset:
        continue

    dataset_dir = f"../../data/adatas_counts/{dataset}"
    try:
        files = os.listdir(dataset_dir)
    except NotADirectoryError:
        continue

    # Perturb datasets collapse all cells to a single cell type (see 02a).
    dataset_cts = ["CD4 T cell"] if "Perturb" in dataset else cts

    labels = annotations[annotations.dataset == dataset]
    labels = labels[labels.label != "-"]

    # Iterate only the count matrices, and let a genuine read failure raise rather than
    # silently drop a sample (or a whole dataset) from the percentile — a silent skip
    # here is how an entire dataset's counts could go missing from the output unnoticed.
    h5ad_files = [f for f in files if f.endswith(".h5ad")]
    for f in tqdm(h5ad_files, desc=dataset):
        adata = sc.read_h5ad(f"{dataset_dir}/{f}", backed="r")

        # Replicate 02a's cell-type assignment exactly so the counted cells match
        # the cells 02a would fit.
        adata.obs.leiden = adata.obs.leiden.astype(str)
        adata.obs.cell_type = adata.obs.cell_type.astype(str)
        for c, l in zip(labels.cluster, labels.label):
            adata.obs.loc[adata.obs.leiden == str(c), "cell_type"] = l
        adata.obs.loc[adata.obs.cell_type == "Other", "cell_type"] = "Uncalled"
        if "Perturb" in dataset:
            adata.obs.cell_type = "CD4 T cell"

        # Group by SampleID as well in case a file holds more than one sample.
        # observed=True: cell_type is categorical, so this drops absent (SampleID,
        # cell_type) combinations rather than recording them as n_cells=0, which
        # would otherwise pull the percentile down.
        counts = adata.obs.groupby(["SampleID", "cell_type"], observed=True).size()
        for (sample_id, cell_type), n_cells in counts.items():
            if cell_type not in dataset_cts:
                continue
            records.append(
                {
                    "Dataset": dataset,
                    "SampleID": sample_id,
                    "cell_type": cell_type,
                    "n_cells": n_cells,
                }
            )

        del adata
        gc.collect()

per_sample = pd.DataFrame(records)

# Target = 25th percentile of the per-sample cell count across all present samples
# (every sample contributing here has >= 1 cell of that Dataset x cell_type), floored
# at MIN_N_CELLS so no cell type is fit on fewer than that many cells.
targets = (
    per_sample.groupby(["Dataset", "cell_type"])["n_cells"]
    .apply(lambda x: max(int(round(np.percentile(x, DOWNSAMPLE_PERCENTILE))), MIN_N_CELLS))
    .reset_index()
    .rename(columns={"n_cells": "n_target"})
)

targets.to_csv("../../data/ct_count_ratios/n_cells_downsample.csv", index=False)
