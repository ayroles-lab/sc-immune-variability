"""
calibrate_v_bias.py — Empirical calibration for the cell-count (n) bias in v.

The 02a estimator has a finite-sample identifiability bias: with few, heavily
thinned cells it cannot resolve low variability (very negative v), so recovered v
depends on the number of cells n even when the truth does not (see
figures/tmp/n_bias_simulation.png). This module removes that bias empirically.

Method
------
1. BUILD (heavy, SLURM): simulate per-cell counts at a grid of KNOWN true v across
   the observed range of (n, log_mu) for each cell type (which fixes N), run the
   *exact* 02a estimator, and record the recovered v. This is the forward bias map
       recovered_v = f(true_v ; n, log_mu, cell_type).
2. INVERT (cheap): for a real estimate with recovered v = r at (n, log_mu, cell_type),
   solve f(true_v) = r for true_v. Where the forward map is too flat in true_v the
   process is non-identifiable at that n — no correction is possible, so the point is
   FLAGGED rather than silently "corrected".

The estimator below is copied verbatim from 02a_run_variance_analysis_binom.py so the
calibration inverts exactly the estimator that produced data/v_estimates.parquet.

Usage
-----
  # Build one cell type's calibration slice (parallelize across cell types on SLURM):
  python calibrate_v_bias.py <cell_type>
  # Build all cell types in one process:
  python calibrate_v_bias.py

Output: data/v_bias_calibration.parquet (long form; one row per grid point).
Apply:  VBiasCorrector.from_parquet(path).correct(recovered_v, n, log_mu, cell_type)
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import nbinom, poisson
from scipy.interpolate import RegularGridInterpolator
from tqdm import tqdm

os.chdir(os.path.dirname(os.path.abspath(__file__)))

# [[sec:calibrate-v-bias.estimator]] 02a's estimator and the model's count simulator
# ---------------------------------------------------------------------------
# 02a estimator — copied verbatim so we invert the real pipeline estimator
# ---------------------------------------------------------------------------
V_GRID_MIN, V_GRID_MAX = -60, 60
V_GRID_COARSE_N = 300
V_GRID_FINE_N = 800
LOG_POSTERIOR_THRESHOLD = -20
V_PRIOR_MEAN, V_PRIOR_SD = 0, 10
V_MEDIAN_QUANTILE = 0.50
K_POISSON_THRESH = 1e7


def log_l_binom(v, cell_gene_counts, log_mu, N, n):
    v = v[:, None]
    log_mu = np.atleast_2d(log_mu)
    n = n[None, :]
    cell_gene_counts = cell_gene_counts[None, :]
    b = np.exp((log_mu + v) / 2)
    k = np.exp((log_mu - v) / 2)
    p = 1 / (1 + (b * n / N))
    mean = k * (1 - p) / p
    with np.errstate(all='ignore'):
        log_pmf_nb = nbinom.logpmf(cell_gene_counts, k, p)
        log_pmf_po = poisson.logpmf(cell_gene_counts, mean)
    log_pmf = np.where(k < K_POISSON_THRESH, log_pmf_nb, log_pmf_po)
    return np.sum(log_pmf, axis=1)


def log_gaussian(x):
    return (-(((x - V_PRIOR_MEAN) / V_PRIOR_SD) ** 2)) / 2


def infer_v(sample_gene, n, N):
    """02a plug-in estimator: return posterior-median v. None on failure."""
    sample_gene = sample_gene.astype(float)
    gex_mean = np.mean(sample_gene * N / n)
    if gex_mean <= 0:
        return None
    log_mu = np.log(gex_mean)

    v_coarse = np.linspace(V_GRID_MIN, V_GRID_MAX, V_GRID_COARSE_N)
    post = log_l_binom(v_coarse, sample_gene, log_mu, N, n) + log_gaussian(v_coarse)
    if not np.any(np.isfinite(post)):
        return None
    post = post - np.nanmax(post)
    idx = np.where(post > LOG_POSTERIOR_THRESHOLD)[0]
    if len(idx) == 0:
        return None
    lo = v_coarse[np.clip(idx[0] - 1, 0, len(v_coarse) - 1)]
    hi = v_coarse[np.clip(idx[-1] + 1, 0, len(v_coarse) - 1)]

    v_fine = np.linspace(lo, hi, V_GRID_FINE_N)
    lp = log_l_binom(v_fine, sample_gene, log_mu, N, n) + log_gaussian(v_fine)
    post = np.exp(lp - np.nanmax(lp))
    post[~np.isfinite(post)] = 0
    cdf = np.nancumsum(post)
    if cdf[-1] <= 0:
        return None
    cdf = cdf / cdf[-1]
    return float(v_fine[np.searchsorted(cdf, V_MEDIAN_QUANTILE)])


# ---------------------------------------------------------------------------
# Simulation of per-cell counts from the model's own likelihood
# ---------------------------------------------------------------------------
# Representative per-cell library size (depth): real medians ~3-5k, CV ~0.3-0.55.
# Depth enters the likelihood only as depth/N, so this is a modelling assumption;
# per-dataset depth is a documented refinement (pass depth_median/depth_cv per slice).
DEPTH_MEDIAN = 4000
DEPTH_CV = 0.45
DEPTH_MIN = 100


def sample_depths(n_cells, rng, depth_median=DEPTH_MEDIAN, depth_cv=DEPTH_CV):
    sigma = np.sqrt(np.log1p(depth_cv ** 2))
    mu = np.log(depth_median)  # lognormal median = exp(mu)
    return np.clip(np.exp(rng.normal(mu, sigma, size=n_cells)), DEPTH_MIN, None)


def simulate_counts(v_true, log_mu_true, depths, N, rng):
    """Per-cell counts ~ NegBin(k, p = 1/(1 + b*depth/N)); the model's own likelihood."""
    b = np.exp((log_mu_true + v_true) / 2)
    k = np.exp((log_mu_true - v_true) / 2)
    p_cell = 1.0 / (1.0 + b * depths / N)
    return nbinom.rvs(k, p_cell).astype(np.int32)


# ---------------------------------------------------------------------------
# Build the forward bias map
# ---------------------------------------------------------------------------
# Full-run grids (tune for SLURM). true_v spans raw estimates (very negative) up
# through the overdispersed regime; n and log_mu span the observed data.
CAL_TRUE_V_GRID = np.round(np.arange(-24, 6.001, 2.0), 3)
CAL_N_GRID = np.unique(np.round(np.logspace(np.log10(20), np.log10(5000), 11)).astype(int))
CAL_LOG_MU_GRID = np.array([0.5, 1.0, 1.5, 2.0, 2.7, 3.5, 4.5, 6.0])
CAL_REPS = 30
CAL_SEED = 0


def run_calibration(cell_types_N, true_v_grid=CAL_TRUE_V_GRID, n_grid=CAL_N_GRID,
                    log_mu_grid=CAL_LOG_MU_GRID, reps=CAL_REPS, seed=CAL_SEED,
                    depth_median=DEPTH_MEDIAN, depth_cv=DEPTH_CV, progress=True):
    """Simulate + fit across the grid; return long-form calibration DataFrame.

    cell_types_N : dict {cell_type: N}. Recovered v is summarized by its median
    (matching the 02a point estimate) and MAD over replicates per grid cell.
    """
    rng = np.random.default_rng(seed)
    rows = []
    outer = [(ct, N, lm, nc) for ct, N in cell_types_N.items()
             for lm in log_mu_grid for nc in n_grid]
    for ct, N, log_mu_true, n_cells in (tqdm(outer) if progress else outer):
        for v_true in true_v_grid:
            recovered = np.empty(reps)
            recovered[:] = np.nan
            for r in range(reps):
                depths = sample_depths(n_cells, rng, depth_median, depth_cv)
                counts = simulate_counts(v_true, log_mu_true, depths, N, rng)
                est = infer_v(counts, depths, N)
                if est is not None:
                    recovered[r] = est
            valid = recovered[np.isfinite(recovered)]
            rows.append({
                'cell_type': ct, 'N': N, 'log_mu': log_mu_true, 'n': int(n_cells),
                'true_v': float(v_true),
                'recovered_v_median': float(np.median(valid)) if len(valid) else np.nan,
                'recovered_v_mad': float(np.median(np.abs(valid - np.median(valid)))) if len(valid) else np.nan,
                'n_valid': int(len(valid)),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Invert the forward map: correct real estimates, flag non-identifiable points
# ---------------------------------------------------------------------------
# Minimum local slope d(recovered_v)/d(true_v) for the inverse to be usable. Below
# this the forward map is flat (true v unresolvable at that n): a unit of recovered v
# implies >1/SLOPE_MIN units of true v, so we refuse to correct and flag instead.
SLOPE_MIN = 0.30
RECOVERED_GRID = np.linspace(-30, 10, 240)  # grid on which the inverse is tabulated


class VBiasCorrector:
    """Invert the forward bias map to correct recovered v, per cell type.

    Precomputes, per cell type, a correction surface over (log_mu, n, recovered_v)
    so that applying it to millions of rows is a single vectorised interpolation.
    """

    def __init__(self, correction, identifiable, grids):
        self._correction = correction    # {cell_type: RegularGridInterpolator}
        self._identifiable = identifiable  # {cell_type: RegularGridInterpolator (0/1)}
        self._grids = grids              # {cell_type: (log_mu_grid, n_grid)}

    @classmethod
    def from_parquet(cls, path):
        return cls.from_frame(pd.read_parquet(path))

    @classmethod
    def from_frame(cls, cal, slope_min=SLOPE_MIN, recovered_grid=RECOVERED_GRID):
        correction, identifiable, grids = {}, {}, {}
        for ct, sub in cal.groupby('cell_type'):
            log_mu_grid = np.sort(sub['log_mu'].unique())
            n_grid = np.sort(sub['n'].unique())
            true_v_grid = np.sort(sub['true_v'].unique())

            # forward[i, j, l] = median recovered v at (log_mu_i, n_j, true_v_l)
            forward = (sub.pivot_table(index='log_mu', columns='n', values='recovered_v_median',
                                       aggfunc='first')
                       .reindex(index=log_mu_grid, columns=n_grid))
            forward = np.stack([
                sub[sub.true_v == tv].pivot_table(index='log_mu', columns='n',
                                                  values='recovered_v_median', aggfunc='first')
                .reindex(index=log_mu_grid, columns=n_grid).values
                for tv in true_v_grid], axis=-1)  # (n_logmu, n_n, n_truev)

            # Invert per (log_mu, n): true_v as a function of recovered_v.
            # The forward map recovered=f(true_v) is monotone but flattens onto a
            # near-Poisson PLATEAU at very negative true_v (there, recovered is pinned
            # regardless of the truth). Only the steep branch at the top (least negative
            # true_v) is invertible; a recovered value on or below the plateau is
            # ambiguous — it could come from any deeply-negative true_v — so we invert
            # ONLY within the top contiguous high-slope block and flag everything below.
            corr = np.full((len(log_mu_grid), len(n_grid), len(recovered_grid)), np.nan)
            ident = np.zeros_like(corr)
            for i in range(len(log_mu_grid)):
                for j in range(len(n_grid)):
                    g = forward[i, j]                        # recovered vs true_v
                    ok = np.isfinite(g)
                    if ok.sum() < 3:
                        continue
                    tv, gg = true_v_grid[ok], g[ok]
                    gg = np.maximum.accumulate(gg)           # enforce monotone (noise)
                    slope = np.gradient(gg, tv)              # d(recovered)/d(true_v)
                    # Walk down from the most positive true_v; keep the contiguous block
                    # whose slope stays resolvable. Its lower edge is the plateau knee.
                    top = len(tv) - 1
                    if slope[top] < slope_min:
                        continue                             # flat even at the top: nothing invertible
                    lo = top
                    while lo - 1 >= 0 and slope[lo - 1] >= slope_min:
                        lo -= 1
                    tv_blk, gg_blk = tv[lo:], gg[lo:]
                    # Strictly increasing recovered needed for interp; skip degenerate blocks.
                    if len(gg_blk) < 2 or not np.all(np.diff(gg_blk) > 0):
                        continue
                    in_range = (recovered_grid >= gg_blk[0]) & (recovered_grid <= gg_blk[-1])
                    corr[i, j, in_range] = np.interp(recovered_grid[in_range], gg_blk, tv_blk)
                    ident[i, j, in_range] = 1.0

            axes = (log_mu_grid, n_grid, recovered_grid)
            correction[ct] = RegularGridInterpolator(axes, corr, bounds_error=False, fill_value=np.nan)
            identifiable[ct] = RegularGridInterpolator(axes, ident, bounds_error=False, fill_value=0.0)
            grids[ct] = (log_mu_grid, n_grid)
        return cls(correction, identifiable, grids)

    def correct(self, recovered_v, n, log_mu, cell_type):
        """Return (v_corrected, identifiable_bool), vectorised over equal-length inputs.

        v_corrected is NaN where the point is non-identifiable or outside the grid.
        Queries are clipped to the (log_mu, n) grid extent before interpolation so
        the correction extrapolates flat rather than diverging.
        """
        recovered_v = np.asarray(recovered_v, float)
        n = np.asarray(n, float)
        log_mu = np.asarray(log_mu, float)
        cell_type = np.asarray(cell_type)
        v_corr = np.full(recovered_v.shape, np.nan)
        ident = np.zeros(recovered_v.shape, bool)
        for ct in np.unique(cell_type):
            if ct not in self._correction:
                continue
            m = cell_type == ct
            lm_grid, n_grid = self._grids[ct]
            lm_q = np.clip(log_mu[m], lm_grid.min(), lm_grid.max())
            n_q = np.clip(n[m], n_grid.min(), n_grid.max())
            pts = np.column_stack([lm_q, n_q, recovered_v[m]])
            v_corr[m] = self._correction[ct](pts)
            ident[m] = self._identifiable[ct](pts) >= 0.5
        v_corr[~ident] = np.nan
        return v_corr, ident


def main():
    N_df = pd.read_csv('../../data/ct_count_ratios/N.csv', index_col=0)
    cell_types_N = {ct: float(N_df.loc[ct].values[0]) for ct in N_df.index}
    if len(sys.argv) > 1:  # single cell type (SLURM parallelization)
        ct = sys.argv[1]
        cell_types_N = {ct: cell_types_N[ct]}
    cal = run_calibration(cell_types_N)
    out = '../../data/v_bias_calibration.parquet'
    if os.path.exists(out) and len(sys.argv) > 1:
        cal = pd.concat([pd.read_parquet(out), cal]).drop_duplicates(
            ['cell_type', 'log_mu', 'n', 'true_v'], keep='last')
    cal.to_parquet(out, index=False)
    print(f'wrote {out}: {len(cal)} rows, cell types {sorted(cal.cell_type.unique())}')


if __name__ == '__main__':
    main()
