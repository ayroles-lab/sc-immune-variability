"""
02a_run_variance_analysis_binom.py — Estimate transcriptional variability v for one sample.

Takes a single sample .h5ad and fits a binomial thinning NegBin model to each
gene-cell-type combination. v = log(burst size) - log(burst frequency) is the
variability metric; log_mu = log(burst size) + log(burst frequency) is the mean.

Steps (in order):
  1. Load sample .h5ad and map Leiden clusters → 9 canonical cell types.
  2. For each of the 9 cell types, for every gene with more than MIN_GENE_COUNTS UMIs:
       a. Draw the target number of cells; skip if they hold under MIN_GENE_COUNTS UMIs.
       b. Coarse grid search over v ∈ [V_GRID_MIN, V_GRID_MAX] to locate the
          credible region of the posterior (likelihood * Gaussian prior on v).
       c. Fine grid search within the credible region for high-resolution estimates.
       d. Report posterior quantiles (3rd, 50th, 97th percentile) and posterior SD.
       e. Simulate from the fitted model and run a chi-square goodness-of-fit test.
  3. Write results to ../data/v_estimates/{dataset}-{uid}.csv.

Usage:
  python 02a_run_variance_analysis_binom.py <dataset> <uid>
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
import scanpy as sc
from scipy.special import logsumexp
from scipy.stats import chisquare, hypergeom, nbinom, poisson
from tqdm import tqdm

os.chdir(os.path.dirname(os.path.abspath(__file__)))


# [[sec:02a.constants]] Estimation constants
# --- Minimum data requirements ---
MIN_GENE_COUNTS = 10  # skip gene-cell-type combinations with fewer total UMIs than this

# --- Grid search (coarse pass) ---
V_GRID_MIN = -60  # lower bound of v search range
V_GRID_MAX = 60  # upper bound of v search range
V_GRID_COARSE_N = 300  # number of grid points in coarse pass

# --- Grid search (fine pass) ---
V_GRID_FINE_N = 800  # number of grid points in refined search window
LOG_POSTERIOR_THRESHOLD = (
    -20
)  # log-posterior cutoff used to identify the credible region for refinement

# --- Prior on v ---
V_PRIOR_MEAN = 0  # center of Gaussian prior on v (log scale; 0 = no shift)
V_PRIOR_SD = 10  # SD of Gaussian prior on v

# --- Posterior quantiles reported ---
V_LOWER_QUANTILE = 0.03  # lower credible bound (3rd percentile)
V_MEDIAN_QUANTILE = 0.50  # posterior median used as point estimate
V_UPPER_QUANTILE = 0.97  # upper credible bound (97th percentile)

# --- Goodness-of-fit simulation ---
GOF_N_SAMPLES_INITIAL = 100  # draws used in initial chi-square GoF test
GOF_N_SAMPLES_FALLBACK = 1000  # draws used if any expected cell has zero probability

K_POISSON_THRESH = 1e7

# --- Per-gene cell subsampling ---
# Every (sample, cell_type) is subsampled to a common number of cells (the 25th-
# percentile target from 01h, floored at 100) to remove the effect of cell count on v.
# A fresh random subset is drawn for each gene rather than once per cell type, so no
# single fixed cell set drives every gene's estimate. Samples below the target are
# dropped (they cannot be upsampled).
DOWNSAMPLE_SEED = 0  # fixed seed so the per-gene subsamples are reproducible

dataset = sys.argv[1]
uid = sys.argv[2]
out_file = f"../../data/v_estimates/{dataset}-{uid}.csv"

adata = sc.read_h5ad(f"../../data/adatas_counts/{dataset}/{uid}.h5ad")

labels = pd.read_csv("../../data/cell_annotations/annotations.csv")
labels = labels[labels.dataset == dataset]
labels = labels[labels.label != "-"]

adata.obs.leiden = adata.obs.leiden.astype(str)
adata.obs.cell_type = adata.obs.cell_type.astype(str)

for c, l in zip(labels.cluster, labels.label):
    adata.obs.loc[adata.obs.leiden == str(c), "cell_type"] = l

adata.obs.loc[adata.obs.cell_type == "Other", "cell_type"] = "Uncalled"

if 'Perturb' in dataset:
    adata.obs.cell_type = 'CD4 T cell'

counts = adata.X.toarray()


# [[sec:02a.likelihood]] Binomial-thinned negative binomial likelihood
def log_l_binom(v, cell_gene_counts, log_mu, N, n):
    '''Numerically stable replacement: exact NegBin where k is safe, Poisson limit
    where k is large. Identical to log_l_binom in the safe region, correct beyond it.'''
    v = v[:, None]
    log_mu = np.atleast_2d(log_mu)
    n = n[None, :]
    cell_gene_counts = cell_gene_counts[None, :]

    b = np.exp((log_mu + v) / 2)
    k = np.exp((log_mu - v) / 2)
    p = 1 / (1 + (b * n / N))
    mean = k * (1 - p) / p  # NegBin mean; the Poisson limit as k -> inf at fixed mean

    with np.errstate(all='ignore'):
        log_pmf_nb = nbinom.logpmf(cell_gene_counts, k, p)
        log_pmf_po = poisson.logpmf(cell_gene_counts, mean)
    log_pmf = np.where(k < K_POISSON_THRESH, log_pmf_nb, log_pmf_po)
    return np.sum(log_pmf, axis=1)


# [[sec:02a.prior]] Weakly informative Gaussian prior on v
def log_gaussian(x):
    """
    Unnormalized log of the Gaussian prior on v.
    """
    return (-(((x - V_PRIOR_MEAN) / V_PRIOR_SD) ** 2)) / 2


# [[sec:02a.estimation-loop]] Two-pass grid search, posterior summaries, goodness of fit
results = []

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

if 'Perturb' in dataset:
    cts = ['CD4 T cell']

N_df = pd.read_csv("../../data/ct_count_ratios/N.csv", index_col=0)

# Per-(Dataset, cell_type) subsample target (25th percentile of per-sample cell
# counts, floored at 100) precomputed by 01h. A missing (dataset, cell_type) key
# raises loudly.
downsample_df = pd.read_csv(
    "../../data/ct_count_ratios/n_cells_downsample.csv", index_col=["Dataset", "cell_type"]
)

# Per-cell total UMIs over all genes (the sampling depth n in the model), aligned to
# the rows of `counts`. Precomputed once so each per-gene subsample below is a cheap
# gather rather than a re-sum.
cell_total = counts.sum(axis=1)

rng = np.random.default_rng(DOWNSAMPLE_SEED)

for cell_type in cts:
    ct_positions = np.where(
        (adata.obs.cell_type == cell_type).values
        & (adata.obs.SampleID == uid).values
    )[0]
    n_target = int(downsample_df.loc[(dataset, cell_type), "n_target"])

    # Drop this sample's cell type if it has fewer cells than the target; it cannot
    # be subsampled up to the common count.
    if len(ct_positions) < n_target:
        continue

    # Genes worth fitting: enough total UMIs across all cells of this type. The per-gene
    # subsample below is re-checked against MIN_GENE_COUNTS inside the loop.
    genes = adata.var.index[counts[ct_positions].sum(axis=0) > MIN_GENE_COUNTS]
    print(cell_type)
    for gene in tqdm(genes):
        row = {"gene": gene, "cell_type": cell_type}

        try:
            gene_idx = np.where(adata.var.index == gene)[0][0]
        except:
            results.append({**row, "fail_reason": "Gene not present"})
            continue

        # Fresh random subsample of n_target cells for THIS gene: the cells (and hence
        # per-cell depth n) differ gene to gene, but the count n_target is common across
        # samples so v stays comparable.
        chosen = rng.choice(ct_positions, size=n_target, replace=False)
        sample_gene = counts[chosen, gene_idx].astype(np.int32)
        n = cell_total[chosen]
        N = N_df.loc[cell_type].values[0]

        row["n"] = len(sample_gene)
        row["gene_counts"] = np.sum(sample_gene)

        if len(sample_gene) == 0:
            results.append({**row, "fail_reason": "No cells"})
            continue

        if np.sum(sample_gene) < MIN_GENE_COUNTS:
            results.append({**row, "fail_reason": "Few counts"})
            continue

        # Empirical Fano factor (variance/mean) of the observed sampled counts;
        # a model-free dispersion measure (confounded by sampling depth n).
        row["fano"] = np.round(np.var(sample_gene) / np.mean(sample_gene), 3)

        # Mean expression in the unsampled transcriptome: per-cell observed counts
        # rescaled by each cell's sampling fraction n/N, then averaged over cells
        # (N = median total counts in healthy cells, n = per-cell total counts).
        # A single scalar shared across all cells, leaving v as the only free parameter.
        gex_mean = np.mean(sample_gene * N / n)

        # Coarse grid pass to locate the credible region; the fine pass below
        # then refines within that window, avoiding wasteful resolution elsewhere.
        v_grid_coarse = np.linspace(V_GRID_MIN, V_GRID_MAX, V_GRID_COARSE_N)

        ll = log_l_binom(
            v_grid_coarse, sample_gene.astype(float), np.log(gex_mean), N, n
        )
        lg = log_gaussian(v_grid_coarse)

        posterior = np.array(lg) + np.array(ll)

        if np.mean(~np.isfinite(posterior)) == 1:
            results.append({**row, "fail_reason": "Posterior infinite"})
            continue

        posterior = posterior - np.nanmax(posterior)
        try:
            v_fine_lower = v_grid_coarse[
                np.clip(
                    np.where(posterior > LOG_POSTERIOR_THRESHOLD)[0][0] - 1,
                    0,
                    len(posterior),
                )
            ]
            v_fine_upper = v_grid_coarse[
                np.clip(
                    np.where(posterior > LOG_POSTERIOR_THRESHOLD)[0][-1] + 1,
                    0,
                    len(posterior),
                )
            ]
        except:
            results.append({**row, "fail_reason": "Posterior infinite"})
            continue

        v_grid_fine = np.linspace(v_fine_lower, v_fine_upper, V_GRID_FINE_N)

        ll = log_l_binom(
            v_grid_fine, sample_gene.astype(float), np.log(gex_mean), N, n
        )
        lg = log_gaussian(v_grid_fine)

        posterior = np.array(lg) + np.array(ll)
        posterior = posterior - np.nanmax(posterior)

        posterior = np.exp(posterior)
        cdf = np.nancumsum(posterior)
        cdf = cdf / np.nanmax(cdf)

        # gex_mean is already a single sample-level mean, so log_mu is just its log.
        log_mu = np.log(gex_mean)
        row["log_mu"] = log_mu

        try:
            v_lower = v_grid_fine[np.where(cdf > V_LOWER_QUANTILE)[0][0]]
            v_median = v_grid_fine[np.where(cdf > V_MEDIAN_QUANTILE)[0][0]]
            v_upper = v_grid_fine[np.where(cdf > V_UPPER_QUANTILE)[0][0]]
        except:
            results.append({**row, "fail_reason": "Posterior infinite"})
            continue

        row["v_lower"] = v_lower
        row["v"] = v_median
        row["v_upper"] = v_upper

        v = v_median

        b = np.exp((log_mu + v) / 2)
        k = np.exp((log_mu - v) / 2)

        posterior[~np.isfinite(posterior)] = 0
        posterior_sum = np.trapezoid(posterior, v_grid_fine)

        v_posterior_mean = np.trapezoid(
            v_grid_fine * posterior / posterior_sum, v_grid_fine
        )
        v_e_x_squared = np.trapezoid(
            v_grid_fine * v_grid_fine * posterior / posterior_sum, v_grid_fine
        )
        v_sd = np.sqrt(v_e_x_squared - (v_posterior_mean**2))
        row["v_sd"] = v_sd

        # GoF simulates the full generative model
        # NegBin burst counts thinned by hypergeometric sampling
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                nbinom_samples = nbinom.rvs(
                    n=k, p=1 / (1 + b), size=(GOF_N_SAMPLES_INITIAL, len(sample_gene))
                )
                thinned_samples = hypergeom.rvs(
                    M=N,
                    n=nbinom_samples,
                    N=n.astype(np.int32),
                    size=(GOF_N_SAMPLES_INITIAL, len(sample_gene)),
                )
            except:
                results.append({**row, "fail_reason": "Cannot sample"})
                continue

            thinned_flat = thinned_samples.flatten()
            expected_counts = (
                pd.Series(thinned_flat).value_counts().sort_index()
                / len(thinned_flat)
                * len(sample_gene)
            )
            observed_counts = pd.Series(sample_gene).value_counts().sort_index()
            expected_counts, observed_counts = np.array(
                pd.merge(
                    expected_counts,
                    observed_counts,
                    left_index=True,
                    right_index=True,
                    how="outer",
                ).fillna(0)
            ).T

            # Chi-square requires non-zero expected counts; retry with more draws to
            # fill any empty bins before testing.
            if np.sum(expected_counts == 0) > 0:
                try:
                    nbinom_samples = nbinom.rvs(
                        n=k,
                        p=1 / (1 + b),
                        size=(GOF_N_SAMPLES_FALLBACK, len(sample_gene)),
                    )
                    thinned_samples = hypergeom.rvs(
                        M=N,
                        n=nbinom_samples,
                        N=n.astype(np.int32),
                        size=(GOF_N_SAMPLES_FALLBACK, len(sample_gene)),
                    )
                except:
                    results.append({**row, "fail_reason": "Cannot sample"})
                    continue
                thinned_flat = thinned_samples.flatten()
                expected_counts = (
                    pd.Series(thinned_flat).value_counts().sort_index()
                    / len(thinned_flat)
                    * len(sample_gene)
                )
                observed_counts = pd.Series(sample_gene).value_counts().sort_index()
                expected_counts, observed_counts = np.array(
                    pd.merge(
                        expected_counts,
                        observed_counts,
                        left_index=True,
                        right_index=True,
                        how="outer",
                    ).fillna(0)
                ).T

        row["log_mu"] = np.round(log_mu, 3)
        row["v_lower"] = np.round(v_lower, 3)
        row["v"] = np.round(v_median, 3)
        row["v_upper"] = np.round(v_upper, 3)
        row["v_sd"] = np.round(v_sd, 3)
        warnings.filterwarnings('ignore')
        row["pval"] = chisquare(observed_counts, expected_counts).pvalue
        warnings.filterwarnings('default')
        row["fail_reason"] = ""
        results.append(row)

results_df = pd.DataFrame(results)
results_df["SampleID"] = uid
results_df = results_df[
    [
        "gene",
        "SampleID",
        "cell_type",
        "log_mu",
        "n",
        "gene_counts",
        "v_lower",
        "v",
        "v_upper",
        "v_sd",
        "fano",
        "pval",
        "fail_reason",
    ]
]


results_df.to_csv(out_file, index=False)
