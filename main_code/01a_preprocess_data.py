"""
01a_preprocess_data.py — Per-dataset QC, cell-type annotation, and UMAP for one PBMC dataset.

Takes a concatenated .h5ad for one dataset (all samples merged, raw UMI counts in .X) and
produces one .h5ad per sample in out_folder/. Raw counts are restored before writing so that
downstream pseudobulk aggregation (01d) and variability estimation (02a) always operate on
integer UMIs, not normalized values. Diagnostic QC PDFs and a lost-cells CSV are also written.

QC filters applied (in order):
  1. Mitochondrial fraction  < 10% of total counts
  2. Hemoglobin (HBA1/HBA2/HBB) total counts < 2  (flags contaminating red blood cells)
  3. Cell-cycle gene fraction < 1% of total counts  (removes rare cycling contaminants)
  4. Platelet marker gene fraction < 1%              (removes platelet contamination)
  5. At least 300 genes with non-zero counts         (removes empty droplets)
  6. Scrublet doublet score < 0.15
  7. Samples with < 500 cells remaining are dropped entirely after each filter step.
"""

# imports
import numpy as np
import scipy.sparse as sp
import anndata as ad
import matplotlib.pyplot as plt
import pandas as pd
import scanpy as sc
import seaborn as sns
import harmonypy as hm
from tqdm import tqdm
import celltypist
import warnings
import sys
import os
import gc

in_file = sys.argv[1]
out_folder = sys.argv[2]
plots = sys.argv[3]
lost_cells_path = sys.argv[4]

# [[sec:01a.qc-filters]] Per-cell and per-sample QC filters
# --- QC thresholds ---
MIN_CELLS_PER_BATCH = (
    100 if ('Perturb' in in_file) else 500 # minimum cells per sample after any filter step; see filter_adata_batches
)
MAX_PCT_MT = 10  # maximum mitochondrial read fraction (%)
MAX_HBB_COUNTS = 2  # maximum hemoglobin (HBA1/HBA2/HBB) UMI count
MAX_FRAC_CC_COUNTS = 0.01  # maximum fraction of counts from cell-cycle genes
MAX_FRAC_PLATELET_COUNTS = 0.01  # maximum fraction of counts from platelet marker genes
MIN_GENES_BY_COUNTS = 300  # minimum number of genes with non-zero counts
MAX_DOUBLET_SCORE = 0.15  # Scrublet doublet score cutoff

# --- Gene filtering ---
MIN_CELL_FRAC_FOR_GENE = (
    0.01  # keep a gene if it's expressed in ≥x% of cells in any batch
)

# --- Normalization / scaling ---
NORMALIZE_TARGET_SUM = 1e4  # scanpy normalize_total target sum
LOG_PSEUDOCOUNT = 2.5  # pseudocount added before log-transform
SCALE_MAX_VALUE = 7  # clip value after z-score scaling

# --- Dimensionality reduction ---
N_PCS = 50  # number of PCA components
HARMONY_MAX_ITER = 30  # maximum Harmony iterations for batch correction
LEIDEN_RESOLUTION = 2.5  # Leiden clustering resolution
UMAP_RANDOM_STATE = 0  # random seed for UMAP reproducibility

# --- Cell type annotation ---
MIN_CELL_TYPE_PROB = 0.8  # minimum CellTypist probability to assign a cell type label

# --- Plotting ---
MAX_CELLS_TO_PLOT = 20000  # max cells shown per group in UMAP scatter (for speed)
MIN_FRAC_FOR_LEGEND = (
    0.002  # only add a legend entry if cell type is ≥0.2% of all cells
)
UMAP_DPI = 600  # rasterization DPI for UMAP PDFs


# read merged data
adata = sc.read_h5ad(in_file)

# some datasets retain a .raw slot from earlier processing steps; remove it to save memory
try:
    del adata.raw
except:
    pass

adata.var.index = adata.var.index.astype(str)
adata.var_names_make_unique()

adata.obs.SampleID = adata.obs.SampleID.astype("category")

# --- Gene sets used for per-cell QC fractions (computed once, before splitting) ---

# cell cycling gene list from Tirosh et al. 2016
# https://www.science.org/doi/10.1126/science.aad0501
# fmt: off
cell_cycle_genes = ["MCM5","PCNA","TYMS","FEN1","MCM2","MCM4","RRM1",
"UNG","GINS2","MCM6","CDCA7","DTL","PRIM1","UHRF1","MLF1","HELLS",
"RFC2","RPA2","NASP","RAD51AP1","GMNN","WDR76","SLBP","CCNE2","UBR7",
"POLD3","MSH2","ATAD2","RAD51","RRM2","CDC45","CDC6","EXO1","TIPIN",
"DSCC1","BLM","CASP8AP2","USP1","CLSPN","POLA1","CHAF1B","BRIP1",
"E2F8","HMGB2","CDK1","NUSAP1","UBE2C","BIRC5","TPX2","TOP2A","NDC80",
"CKS2","NUF2","CKS1B","MKI67","TMPO","CENPF","TACC3","JPT1","SMC4",
"CCNB2","CKAP2L","CKAP2","AURKB","BUB1","KIF11","ANP32E","TUBB4B",
"GTSE1","KIF20B","HJURP","CDCA3","PIMREG","CDC20","TTK","CDC25C",
"KIF2C","RANGAP1","NCAPD2","DLGAP5","CDCA2","CDCA8","ECT2","KIF23",
"HMMR","AURKA","PSRC1","ANLN","LBR","CKAP5","CENPE","CTCF","NEK2",
"G2E3","GAS2L3","CBX5","CENPA",]

platelet_genes = ["CD9","ITGA2B","GP9","ITGB3","SELP",
                  "GP6","PPBP","CLU","PF4","SPARC"]
# fmt: on


def filter_adata_batches(adata_batches, message=""):
    """Drop any sample that has fewer than MIN_CELLS_PER_BATCH cells after a filtering step."""
    filtered_batches = [b for b in adata_batches if len(b) > MIN_CELLS_PER_BATCH]
    if len(filtered_batches) < len(adata_batches):
        print(
            f"======WARNING: {message} filtered {len(adata_batches)} to {len(filtered_batches)} batches======",
            flush=True,
        )

    return filtered_batches


def compute_gene_set_fraction(adata, gene_list):
    """Return per-cell fraction of total UMI counts attributable to a given gene set.

    Operates directly on the sparse .X (no densification) and selects the gene-set
    columns in one pass, so cost tracks the number of cells rather than
    len(gene_list) * n_genes per call.
    """
    upper_names = adata.var.index.str.upper()
    gene_idx = np.where(upper_names.isin(gene_list))[0]
    for g in sorted(set(gene_list) - set(upper_names[gene_idx])):
        print(f"{g} not found in gene ids")
    total_counts = np.asarray(adata.X.sum(axis=1)).ravel()
    gene_set_counts = np.asarray(adata.X[:, gene_idx].sum(axis=1)).ravel()
    return gene_set_counts / total_counts


def apply_filter(adata_batches, lost_cells_df, label, mask_fn):
    """Apply a per-cell boolean mask to all batches, record cumulative cell loss, drop small batches.

    mask_fn(batch) must return a boolean array of length batch.n_obs (True = keep).
    lost_cells_df[label] records cells removed from initial_cells up to and including this step.
    """
    # Look up initial counts via a dict rather than a per-batch DataFrame scan,
    # which would make the whole loop O(n_samples^2).
    initial_by_sample = dict(zip(lost_cells_df["SampleID"], lost_cells_df["initial_cells"]))
    losses = {}
    for i in tqdm(range(len(adata_batches))):
        batch = adata_batches[i]
        batch_name = batch.obs["SampleID"].values[0]
        adata_batches[i] = batch[mask_fn(batch)]
        losses[batch_name] = initial_by_sample[batch_name] - adata_batches[i].n_obs
    # cast to object first: SampleID is categorical, and .map() preserves that dtype,
    # so .fillna(0) would try to add 0 as a new category and raise
    lost_cells_df[label] = (
        lost_cells_df["SampleID"].astype(object).map(losses).fillna(0).astype(int)
    )
    return filter_adata_batches(adata_batches, label)


def plot_qc_histogram(adata_batches, obs_col, threshold, xlabel, filename):
    """Plot a single histogram of obs_col pooled across all samples, with a red dashed
    line at the filter threshold. Pooling (one histplot call) instead of overlaying one
    histogram per sample keeps plotting cost independent of the number of samples."""
    values = pd.concat([b.obs[[obs_col]] for b in adata_batches], ignore_index=True)
    fig, ax = plt.subplots(1, 1, figsize=(15, 10))
    sns.histplot(values, x=obs_col, ax=ax, kde=True)
    ax.vlines(threshold, 0, ax.get_ylim()[1], color="r", linestyle="dashed")
    ax.set_xlabel(xlabel)
    plt.tight_layout()
    plt.savefig(os.path.join(plots, filename))


def plot_lost_cells(lost_cells_df):
    """Plot a stacked bar chart of cells removed at each QC step, per sample."""
    lost_cells_df = lost_cells_df.sort_values("initial_cells")
    fig = plt.figure(figsize=(15, 10))
    ax = plt.gca()
    sns.barplot(lost_cells_df, x="SampleID",
    
     y="initial_cells", ax=ax, color="#bbb")
    cmap = plt.get_cmap("Set1")
    for i, cat in enumerate(lost_cells_df.columns[2:][::-1]):
        sns.barplot(lost_cells_df, x="SampleID", y=cat, ax=ax, label=cat, color=cmap(i))
    plt.xticks(rotation=90)
    plt.xlabel("SampleID")
    plt.ylabel("Number of Cells")
    plt.legend()
    return


# without filtering, many warnings about data being converted to categorical
warnings.filterwarnings("ignore")

# --- Per-cell QC metrics: computed ONCE on the full object, before splitting ---
# pct_counts_mt, total_counts_Hbb, n_genes_by_counts, and the cell-cycle / platelet
# fractions are per-cell quantities that do not depend on how cells are grouped into
# samples. Computing them per-sample multiplies fixed per-call/per-gene overhead by the
# number of samples (~50x slower at 1000 samples, plus a view-materialization copy each
# iteration) while producing identical values.
# h5ad-loaded matrices can carry mismatched indptr/indices dtypes (or a read-only
# data buffer); scanpy's calculate_qc_metrics calls X.eliminate_zeros(), which then
# raises. The old per-sample path hid this because subsetting a view rebuilds the
# matrix with consistent dtypes. Normalize once to a writeable, single-dtype CSR.
if sp.issparse(adata.X):
    adata.X = adata.X.tocsr().copy()

adata.var["mt"] = adata.var_names.str.startswith("MT-")
adata.var["Hbb"] = adata.var.index.isin(["HBA1", "HBA2", "HBB"])
sc.pp.calculate_qc_metrics(
    adata, qc_vars=["mt", "Hbb"], percent_top=None, log1p=False, inplace=True
)
adata.obs["frac_cc_counts"] = compute_gene_set_fraction(adata, cell_cycle_genes)
adata.obs["platelet_counts"] = compute_gene_set_fraction(adata, platelet_genes)

warnings.filterwarnings("default")

# Split into per-sample objects in a single pass over obs (groupby.indices), rather
# than one full-length boolean scan per sample (which is O(n_samples * n_cells)).
# The per-sample list is only needed for steps that genuinely depend on the grouping:
# per-sample cell-count dropping, the per-batch gene-prevalence filter, and Scrublet.
sample_indices = adata.obs.groupby("SampleID", observed=True).indices
adata_batches = [adata[idx] for idx in sample_indices.values()]

# tracking dataframe to record how many cells each filter removes per sample
initial_counts = adata.obs["SampleID"].value_counts()
lost_cells_df = pd.DataFrame({"SampleID": list(sample_indices.keys())})
lost_cells_df["initial_cells"] = (
    lost_cells_df["SampleID"].map(initial_counts).astype(int)
)
lost_cells_df["SampleID"] = lost_cells_df["SampleID"].astype("category")
lost_cells_df["SampleID"] = lost_cells_df["SampleID"].cat.reorder_categories(
    list(lost_cells_df.sort_values("initial_cells")["SampleID"].values)
)

del adata
gc.collect()

plot_qc_histogram(
    adata_batches,
    "pct_counts_mt",
    MAX_PCT_MT,
    "Mitochondrial read fraction (%)",
    "mt_total.pdf",
)

adata_batches = apply_filter(
    adata_batches,
    lost_cells_df,
    "High MT counts",
    lambda b: b.obs["pct_counts_mt"] < MAX_PCT_MT,
)

adata_batches = apply_filter(
    adata_batches,
    lost_cells_df,
    "High HBB counts",
    lambda b: b.obs["total_counts_Hbb"] < MAX_HBB_COUNTS,
)

plot_qc_histogram(
    adata_batches,
    "frac_cc_counts",
    MAX_FRAC_CC_COUNTS,
    "Cell-cycle gene fraction",
    "cell_cycle.pdf",
)

adata_batches = apply_filter(
    adata_batches,
    lost_cells_df,
    "High CC counts",
    lambda b: b.obs["frac_cc_counts"] < MAX_FRAC_CC_COUNTS,
)

adata_batches = apply_filter(
    adata_batches,
    lost_cells_df,
    "Platelets",
    lambda b: b.obs["platelet_counts"] < MAX_FRAC_PLATELET_COUNTS,
)

plot_qc_histogram(
    adata_batches,
    "n_genes_by_counts",
    MIN_GENES_BY_COUNTS,
    "Genes with non-zero counts",
    "genes_by_counts.pdf",
)

adata_batches = apply_filter(
    adata_batches,
    lost_cells_df,
    "Low num genes",
    lambda b: b.obs["n_genes_by_counts"] > MIN_GENES_BY_COUNTS,
)

# scrublet is run per-sample (not on the full dataset) to ensure the doublet simulation
# reflects each sample's own cell-type composition

for i in tqdm(range(len(adata_batches))):
    sc.external.pp.scrublet(adata_batches[i], verbose=False)

warnings.filterwarnings("default")

plot_qc_histogram(
    adata_batches,
    "doublet_score",
    MAX_DOUBLET_SCORE,
    "Scrublet doublet score",
    "doublets.pdf",
)

adata_batches = apply_filter(
    adata_batches,
    lost_cells_df,
    "Doublet",
    lambda b: b.obs["doublet_score"] < MAX_DOUBLET_SCORE,
)

# save the QC summary before removing genes, so all filter losses are recorded
plot_lost_cells(lost_cells_df)
plt.savefig(os.path.join(plots, "lost_cells.pdf"))

lost_cells_df.to_csv(lost_cells_path, index=False)

# remove MT genes
for i in range(len(adata_batches)):
    adata_batches[i] = adata_batches[i][:, ~adata_batches[i].var["mt"]]
    gc.collect()


# keep genes expressed in >1% of cells in at least one batch;
# the union ensures a gene present in any sample is retained for all samples
genes_list = set()
for i in range(len(adata_batches)):

    batch_genes_mask, _ = sc.pp.filter_genes(
        adata_batches[i],
        min_cells=MIN_CELL_FRAC_FOR_GENE * len(adata_batches[i].obs),
        inplace=False,
    )

    batch_genes_list = list(adata_batches[i].var[batch_genes_mask].index)
    batch_genes_list.sort()

    genes_list = genes_list | set(batch_genes_list)
    gc.collect()

# always include IL* and CD* genes regardless of prevalence
genes_list = genes_list | set(
    [g for g in adata_batches[0].var_names if g.startswith("IL")]
)
genes_list = genes_list | set(
    [g for g in adata_batches[0].var_names if g.startswith("CD")]
)

combined_genes_list = list(genes_list)
combined_genes_list.sort()

print(
    "Genes before/after filtering:", adata_batches[0].n_vars, " -> ", end="", flush=True
)

# filter genes to only include genes in combined genes list
for i in range(len(adata_batches)):
    adata_batches[i] = adata_batches[i][:, combined_genes_list]
    gc.collect()

print(adata_batches[0].n_vars, flush=True)

# Normalization and log-transform are performed here ONLY for the purpose of
# PCA, Harmony batch correction, Leiden clustering, and UMAP visualization.

# Raw integer UMI counts are preserved in layers['X_raw'] and restored to .X
# before any output is written — the variability model (02a) requires raw counts.

warnings.filterwarnings("ignore")
for i, adata_batch in tqdm(enumerate(adata_batches), total=len(adata_batches)):
    adata_batch.layers["X_raw"] = adata_batch.X.copy()
    adata_batch.X = adata_batch.layers["X_raw"].toarray()
    sc.pp.normalize_total(adata_batch, target_sum=NORMALIZE_TARGET_SUM)
    adata_batch.X = np.log(adata_batch.X + LOG_PSEUDOCOUNT)
    sc.pp.scale(adata_batch, max_value=SCALE_MAX_VALUE)
    # Drop any genes that are non-finite after scaling (e.g. constant expression)
    adata_batches[i] = adata_batch[:, np.mean(np.isfinite(adata_batch.X), axis=0) == 1]
warnings.filterwarnings("default")

# combine the preprocessed adata objects
adata_preprocessed = ad.concat(adata_batches, merge="same")

gc.collect()

del adata_batches

# PCA is computed on the scaled, log-normalized expression matrix.

sc.tl.pca(adata_preprocessed, n_comps=N_PCS, svd_solver="arpack")

sc.settings.figdir = plots
sc.pl.pca_variance_ratio(adata_preprocessed, N_PCS, log=True, save="")

gc.collect()

# [[sec:01a.cell-typing]] Harmony, Leiden clustering, and CellTypist annotation
# Harmony then adjusts the PC embedding to remove inter-sample batch
# effects while preserving biological variation

meta_data = adata_preprocessed.obs
data_mat = adata_preprocessed.obsm["X_pca"]

harmony_out = hm.run_harmony(
    data_mat, meta_data, ["SampleID"], max_iter_harmony=HARMONY_MAX_ITER
)

adata_preprocessed.obsm["X_pca_old"] = adata_preprocessed.obsm["X_pca"]
adata_preprocessed.obsm["X_pca"] = np.array(harmony_out.Z_corr.T)

gc.collect()

# build neighbor graph, cluster, and embed for visualization
sc.pp.neighbors(adata_preprocessed, n_pcs=N_PCS, use_rep="X_pca")
sc.tl.leiden(adata_preprocessed, resolution=LEIDEN_RESOLUTION)
sc.tl.umap(adata_preprocessed, random_state=UMAP_RANDOM_STATE)

gc.collect()

# cellTypist expects log1p-normalized input, so we re-normalize from raw here
adata_preprocessed.X = adata_preprocessed.layers["X_raw"].copy()

sc.pp.normalize_total(adata_preprocessed, target_sum=NORMALIZE_TARGET_SUM)
sc.pp.log1p(adata_preprocessed)

# AIFI L2 model; produces fine-grained labels that are collapsed to 9 canonical types below
predictions = celltypist.annotate(
    adata_preprocessed,
    # SLURM runs this script with absolute paths as arguments, so the model path is
    # anchored to the script's own location rather than to the working directory.
    model=os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "../../data/celltypist/ref_pbmc_clean_celltypist_model_AIFI_L2_2024-04-19.pkl",
    ),
)

# Restore raw counts to .X now that annotation is complete.
adata_preprocessed.X = adata_preprocessed.layers["X_raw"].copy()
del adata_preprocessed.layers["X_raw"]
gc.collect()

# CellTypist produces fine-grained labels that we collapse to the 9 PBMC types used
cell_type_mapping = {
    "Naive B cell": "Naive B cell",
    "Memory B cell": "Memory B cell",
    "Effector B cell": "Memory B cell",
    "Naive CD4 T cell": "Naive CD4 T cell",
    "Naive CD8 T cell": "Naive CD8 T cell",
    "Memory CD4 T cell": "Memory CD4 T cell",
    "Memory CD8 T cell": "Memory CD8 T cell",
    "CD56bright NK cell": "NK cell",
    "CD56dim NK cell": "NK cell",
    "CD14 monocyte": "CD14 monocyte",
    "CD16 monocyte": "CD16 monocyte",
}

# aggregate per-fine-label probabilities into per-canonical-type probabilities
probs = (
    predictions.probability_matrix.T / np.sum(predictions.probability_matrix, axis=1)
).T
new_pm = pd.DataFrame()
for fine_label, canonical_type in cell_type_mapping.items():
    if canonical_type in new_pm.columns:
        new_pm[canonical_type] += probs[fine_label].values
    else:
        new_pm[canonical_type] = probs[fine_label].values

new_pm["Other"] = 1 - np.sum(new_pm, axis=1).values

probs = new_pm
adata_preprocessed.obs["cell_type_prob"] = np.max(probs, axis=1).values
adata_preprocessed.obs["cell_type"] = probs.columns[np.argmax(probs, axis=1)].values

# cells where the assignment has low probability are labelled 'Uncalled'
adata_preprocessed.obs.cell_type[
    adata_preprocessed.obs.cell_type_prob < MIN_CELL_TYPE_PROB
] = "Uncalled"

# Three UMAP plots are saved for quality control:
#   1. Colored by CellTypist annotation
#   2. Colored by Leiden cluster number
#   3. Colored by SampleID
plt.figure(figsize=(10, 10))
for ct in adata_preprocessed.obs.cell_type.unique():
    adata_preprocessed_ct = adata_preprocessed[adata_preprocessed.obs.cell_type == ct]
    adata_preprocessed_ct = adata_preprocessed_ct[
        np.random.randint(
            0,
            len(adata_preprocessed_ct),
            min(MAX_CELLS_TO_PLOT, len(adata_preprocessed_ct)),
        )
    ]
    if len(adata_preprocessed_ct) > MIN_FRAC_FOR_LEGEND * len(adata_preprocessed):
        plt.scatter(
            *adata_preprocessed_ct.obsm["X_umap"].T,
            alpha=0.2,
            s=1,
            label=ct,
            rasterized=True,
        )
    else:
        plt.scatter(
            *adata_preprocessed_ct.obsm["X_umap"].T, alpha=0.2, s=1, rasterized=True
        )
lg = plt.legend()
for h in lg.legend_handles:
    h.set_sizes([20.0])

plt.axis("equal")
plt.savefig(os.path.join(plots, "umap_annotations.pdf"), dpi=UMAP_DPI)

plt.figure(figsize=(10, 10))
for l in adata_preprocessed.obs.leiden.unique():
    adata_preprocessed_l = adata_preprocessed[adata_preprocessed.obs.leiden == l]
    adata_preprocessed_l = adata_preprocessed_l[
        np.random.randint(
            0,
            len(adata_preprocessed_l),
            min(MAX_CELLS_TO_PLOT, len(adata_preprocessed_l)),
        )
    ]
    if len(adata_preprocessed_l) > MIN_FRAC_FOR_LEGEND * len(adata_preprocessed):
        plt.scatter(
            *adata_preprocessed_l.obsm["X_umap"].T, alpha=0.2, s=1, rasterized=True
        )
    else:
        plt.scatter(
            *adata_preprocessed_l.obsm["X_umap"].T, alpha=0.2, s=1, rasterized=True
        )
    plt.text(
        np.median(adata_preprocessed_l.obsm["X_umap"].T[0]),
        np.median(adata_preprocessed_l.obsm["X_umap"].T[1]),
        l,
    )

plt.axis("equal")
plt.axis("off")
plt.savefig(os.path.join(plots, "umap_leiden.pdf"), dpi=UMAP_DPI)

plt.figure(figsize=(10, 10))
for l in adata_preprocessed.obs.SampleID.unique():
    adata_preprocessed_l = adata_preprocessed[adata_preprocessed.obs.SampleID == l]
    adata_preprocessed_l = adata_preprocessed_l[
        np.random.randint(
            0,
            len(adata_preprocessed_l),
            min(MAX_CELLS_TO_PLOT, len(adata_preprocessed_l)),
        )
    ]
    plt.scatter(*adata_preprocessed_l.obsm["X_umap"].T, alpha=0.2, s=1, rasterized=True)

plt.axis("equal")
plt.axis("off")
plt.savefig(os.path.join(plots, "umap_SampleID.pdf"), dpi=UMAP_DPI)

# split the annotated, batch-corrected object back into one file per sample
# at this point .X holds raw integer UMI counts
warnings.filterwarnings("ignore")

# split via a single pass over obs rather than one full-length scan per sample
sample_indices = adata_preprocessed.obs.groupby("SampleID", observed=True).indices
for s, idx in tqdm(sample_indices.items()):
    adata_preprocessed[idx].write_h5ad(f"{out_folder}/{s}.h5ad")
