"""
compare_approximations.py — Check 02a's binomial-thinning likelihood against exact sampling.

02a models the observed count of a gene in a cell as NegBin(k, 1/(1 + b n/N)), the
binomial-thinned form of the steady-state molecule count. Sequencing actually draws n
molecules from N without replacement, so the exact likelihood is a mixture:
X ~ NegBin(k, 1/(1+b)) molecules, then Y | X ~ Hypergeom(N, X, n).

For n_samples (gene, cell type, individual) combinations drawn at random from
v_estimates.parquet, this script re-estimates v under both likelihoods, each run through
02a's own estimator (same prior, two-pass grid, posterior median, per-cell-type N, scalar
mean expression), and records both posterior medians and SDs. It fits the very cells 02a
fit: 02a draws a fresh subsample per gene from one seeded generator, and replaying that
sequence recovers each combination's cells exactly. The binomial arm therefore reproduces
the reported v, and the script raises if it does not.

Output: ../../data/binom_vs_hypergeom_acc/binom_vs_hypergeom_acc.csv, read by
plot_compare_approximations.py. The exact likelihood costs (grid points x cells x molecule
window), done as one matrix product per block of cells. Individuals are spread over one
worker per CPU SLURM allocates (--cpus-per-task); run it on SLURM.
"""
import os
import sys
from functools import partial
from multiprocessing import Pool

import numpy as np
import pandas as pd
import scanpy as sc
from scipy.special import gammaln, xlog1py, xlogy
from scipy.stats import nbinom, poisson
from tqdm import tqdm

# notebook_utils lives beside the analysis notebooks in main_code/
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'main_code'))
import notebook_utils as nbu

os.chdir(os.path.dirname(os.path.abspath(__file__)))

n_samples = 5000  # combinations re-estimated under the exact likelihood, all of them (quoted in Methods)
SAMPLE_SEED = 0

# 02a's estimator constants, copied so the binomial arm is exactly the estimator behind
# v_estimates.parquet. A change in 02a must be mirrored here.
V_GRID_MIN, V_GRID_MAX = -60, 60
V_GRID_COARSE_N = 300
V_GRID_FINE_N = 800
LOG_POSTERIOR_THRESHOLD = -20
V_PRIOR_MEAN, V_PRIOR_SD = 0, 10
V_MEDIAN_QUANTILE = 0.50
K_POISSON_THRESH = 1e7

# 02a's per-gene subsampling, copied so the replay below draws the cells 02a drew: the
# cell types in 02a's order, its gene filter and its generator seed
CELL_TYPES = ['CD14 monocyte', 'CD16 monocyte', 'Memory CD4 T cell', 'Memory CD8 T cell',
              'Memory B cell', 'NK cell', 'Naive B cell', 'Naive CD4 T cell', 'Naive CD8 T cell']
MIN_GENE_COUNTS = 10
DOWNSAMPLE_SEED = 0
# 02a writes v rounded to this many decimals, so a replayed median is rounded the same way
# before it is compared. The fine grid spans at least two coarse steps (0.8), so its points
# sit >= 1e-3 apart and a one-point shift still changes the rounded value.
V_REPORTED_DECIMALS = 3
# Leaves room only for the float error of adding and removing the dataset offset
V_MATCH_TOL = 1e-6

# The exact likelihood sums over each cell's unobserved molecule count X. Hypergeom(y | N, X, n)
# is negligible (below e^-50 of its peak) once X is this many sampling SDs from y*N/n.
X_TAIL_SD = 10
# Grid points per block of the exact likelihood, bounding memory at (block x molecule counts)
V_BLOCK = 50
# Cells per dense block of the capture matrix, bounding memory at (block x its molecule range)
CELL_BLOCK = 128
# A shifted (grid point, cell) sum below this floor has underflowed and is only an upper
# bound: every term lost to underflow is below 2.3e-308, too few of them to reach 1e-290.
UNDERFLOW_FLOOR = 1e-290
# A grid point whose upper bound sits this far below the best exact grid point keeps
# posterior weight below e^-680 even after the prior's 18-nat range over [-60, 60], so it
# moves no credible region, median or SD and is set to -inf rather than computed exactly
IRRELEVANT_NATS = 700

OUT_PATH = '../../data/binom_vs_hypergeom_acc/binom_vs_hypergeom_acc.csv'

# The CPUs SLURM allocated; os.cpu_count() would count the whole node
N_WORKERS = int(os.environ.get('SLURM_CPUS_PER_TASK', len(os.sched_getaffinity(0))))


# [[sec:compare-approximations.exact-likelihood]] Binomial-thinned against exact hypergeometric likelihood
def log_l_binom(v, cell_gene_counts, log_mu, N, n):
    '''02a's likelihood, verbatim: exact NegBin where k is safe, Poisson limit beyond.'''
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


def capture_blocks(y, n, N):
    '''Each cell's hypergeometric capture factor over its molecule window, in dense blocks.

    Returns the molecule counts x the windows span and a list of (cell indices, slice of
    those molecule counts, exp(log capture - its per-cell max), per-cell max). Cells are
    sorted by window so a block's molecule range is little wider than its cells' windows.
    '''
    scale = N / n
    spread = X_TAIL_SD * np.sqrt(y + 1)
    x_lo = np.maximum(y, np.floor((y - spread) * scale)).astype(int)
    # Past N - n + y the cell's other n - y molecules no longer fit, so capture is exactly 0
    x_hi = np.minimum(N - n + y, np.ceil((y + spread + X_TAIL_SD) * scale)).astype(int)
    x_all = np.arange(x_lo.min(), x_hi.max() + 1)

    # log C(x, y) + log C(N - x, n - y) - log C(N, n), from one log-factorial table
    log_factorial = gammaln(np.arange(N + 1) + 1)
    log_total = log_factorial[N] - log_factorial[n] - log_factorial[N - n]

    order = np.lexsort((x_hi, x_lo))
    blocks = []
    for start in range(0, len(y), CELL_BLOCK):
        cells = order[start:start + CELL_BLOCK]
        lo, hi = x_lo[cells].min(), x_hi[cells].max()
        x = np.arange(lo, hi + 1)[:, None]
        inside = (x >= x_lo[cells]) & (x <= x_hi[cells])
        # Outside a cell's window x is swapped for its window start so every table index is
        # valid; those entries are masked to zero capture below
        x = np.where(inside, x, x_lo[cells])
        y_c, n_c = y[cells], n[cells]
        log_capture = (log_factorial[x] - log_factorial[y_c] - log_factorial[x - y_c]
                       + log_factorial[N - x] - log_factorial[n_c - y_c]
                       - log_factorial[N - x - n_c + y_c] - log_total[cells])
        log_capture = np.where(inside, log_capture, -np.inf)
        capture_max = log_capture.max(axis=0)
        blocks.append((cells, slice(lo - x_all[0], hi - x_all[0] + 1),
                       np.exp(log_capture - capture_max), capture_max))
    return x_all, blocks


def log_l_exact(v, cell_gene_counts, log_mu, N, n):
    '''Exact mixture: sum over x of NegBin(x | k, 1/(1+b)) * Hypergeom(y | N, x, n), per cell.

    Shifting each grid point's NegBin row and each cell's capture column by its maximum
    puts both factors in [0, 1], so the sum over x for a block of cells is one matrix
    product. The same Poisson limit as 02a is taken for the molecule count where k is too
    large for the NegBin log-density to stay precise.
    '''
    y = cell_gene_counts.astype(int)
    n = n.astype(int)
    x_all, blocks = capture_blocks(y, n, N)
    log_x_factorial = gammaln(x_all + 1)
    molecule_mean = np.exp(log_mu)

    log_cell = np.empty((len(v), len(y)))
    underflowed = np.zeros(len(v), dtype=bool)
    for start in range(0, len(v), V_BLOCK):
        rows = slice(start, start + V_BLOCK)
        b = np.exp((log_mu + v[rows]) / 2)[:, None]
        k = np.exp((log_mu - v[rows]) / 2)[:, None]
        p = 1 / (1 + b)
        # scipy's nbinom and poisson _logpmf, written out so x! is computed once
        with np.errstate(all='ignore'):
            log_nb = gammaln(x_all + k) - log_x_factorial - gammaln(k) + k * np.log(p) + xlog1py(x_all, -p)
        log_po = xlogy(x_all, molecule_mean) - log_x_factorial - molecule_mean
        log_molecules = np.where(k < K_POISSON_THRESH, log_nb, log_po)
        row_max = log_molecules.max(axis=1, keepdims=True)
        molecules = np.exp(log_molecules - row_max)
        for cells, window, capture, capture_max in blocks:
            shifted = molecules[:, window] @ capture
            underflowed[rows] |= (shifted < UNDERFLOW_FLOOR).any(axis=1)
            log_cell[rows, cells] = row_max + capture_max + np.log(np.maximum(shifted, UNDERFLOW_FLOOR))

    # Grid points with an underflowed cell hold an upper bound, not a value
    total = log_cell.sum(axis=1)
    if underflowed.all():
        raise ValueError('every grid point underflowed: no exact log-likelihood to compare against')
    best_exact = total[~underflowed].max()
    if np.any(total[underflowed] > best_exact - IRRELEVANT_NATS):
        raise ValueError(f'a grid point within {IRRELEVANT_NATS} nats of the peak underflowed, '
                         f'so its log-likelihood is a bound, not a value')
    total[underflowed] = -np.inf
    return total


def log_gaussian(x):
    return (-(((x - V_PRIOR_MEAN) / V_PRIOR_SD) ** 2)) / 2


def estimate_v(log_likelihood, cell_gene_counts, n, N):
    '''02a's two-pass grid search under `log_likelihood`: (posterior median, posterior SD), or None.'''
    log_mu = np.log(np.mean(cell_gene_counts * N / n))

    v_coarse = np.linspace(V_GRID_MIN, V_GRID_MAX, V_GRID_COARSE_N)
    posterior = log_likelihood(v_coarse, cell_gene_counts, log_mu, N, n) + log_gaussian(v_coarse)
    if not np.any(np.isfinite(posterior)):
        return None
    posterior = posterior - np.nanmax(posterior)
    credible = np.where(posterior > LOG_POSTERIOR_THRESHOLD)[0]
    # 02a indexes one past the credible region and records a failure when that runs off the grid
    if credible[-1] + 1 >= len(v_coarse):
        return None
    v_fine = np.linspace(v_coarse[max(credible[0] - 1, 0)], v_coarse[credible[-1] + 1], V_GRID_FINE_N)

    posterior = log_likelihood(v_fine, cell_gene_counts, log_mu, N, n) + log_gaussian(v_fine)
    posterior = np.exp(posterior - np.nanmax(posterior))
    cdf = np.nancumsum(posterior)
    cdf = cdf / np.nanmax(cdf)
    v_median = v_fine[np.where(cdf > V_MEDIAN_QUANTILE)[0][0]]

    posterior[~np.isfinite(posterior)] = 0
    posterior = posterior / np.trapezoid(posterior, v_fine)
    v_mean = np.trapezoid(v_fine * posterior, v_fine)
    v_sd = np.sqrt(np.trapezoid(v_fine * v_fine * posterior, v_fine) - v_mean ** 2)
    return v_median, v_sd


def replay_subsamples(adata, counts, dataset, sample_id, n_targets, wanted):
    '''The cells 02a fit for each wanted (cell type, gene), by replaying its subsample draws.

    02a draws a fresh subsample for every gene it fits, cell type by cell type, from one
    generator seeded once per individual, so a combination's cells are fixed by every draw
    before it. Mirrors 02a's loop: same cell type order, same skip of cell types below the
    target, same gene filter, one draw per gene whether or not the fit later fails.
    '''
    rng = np.random.default_rng(DOWNSAMPLE_SEED)
    chosen = {}
    for cell_type in CELL_TYPES:
        ct_positions = np.where(((adata.obs.cell_type == cell_type)
                                 & (adata.obs.SampleID == sample_id)).values)[0]
        n_target = int(n_targets.loc[(dataset, cell_type)])
        if len(ct_positions) < n_target:
            continue
        genes = adata.var.index[counts[ct_positions].sum(axis=0) > MIN_GENE_COUNTS]
        for gene in genes:
            draw = rng.choice(ct_positions, size=n_target, replace=False)
            if (cell_type, gene) in wanted:
                chosen[(cell_type, gene)] = draw
                if len(chosen) == len(wanted):
                    return chosen
    raise KeyError(f'{dataset}/{sample_id}: 02a never fit {wanted - set(chosen)}')


def estimate_individual(individual, annotations, n_factors, n_targets):
    '''Both estimates for every combination drawn from one individual, from one file read.'''
    (dataset, sample_id), group = individual
    adata = sc.read_h5ad(f'../../data/adatas_counts/{dataset}/{sample_id}.h5ad')
    adata.obs['cell_type'] = nbu.assign_cell_types(adata.obs, dataset, annotations)
    # Dense counts and their row sums exactly as 02a builds them, so depths match to the bit
    counts = adata.X.toarray()
    cell_total = counts.sum(axis=1)
    chosen = replay_subsamples(adata, counts, dataset, sample_id, n_targets,
                               set(zip(group.cell_type, group.gene)))

    records = []
    for row in group.itertuples(index=False):
        cells = chosen[(row.cell_type, row.gene)]
        gene_index = np.where(adata.var.index == row.gene)[0][0]
        gene_counts = counts[cells, gene_index].astype(np.int32).astype(float)
        depth = cell_total[cells].astype(float)
        N = int(n_factors[row.cell_type])
        if depth.max() >= N:
            raise ValueError(f'{dataset}/{sample_id} {row.cell_type}: a cell has {depth.max():.0f} UMIs, '
                             f'more than the transcriptome size N = {N}')

        binom = estimate_v(log_l_binom, gene_counts, depth, N)
        # 03 adds the per-dataset offset to v, so subtracting it recovers 02a's median
        if (binom is None
                or abs(np.round(binom[0], V_REPORTED_DECIMALS) - (row.v - row.dataset_correction)) > V_MATCH_TOL):
            raise ValueError(f'{dataset}/{sample_id} {row.cell_type} {row.gene}: the replayed binomial '
                             f'fit gives {binom}, not the reported v = {row.v - row.dataset_correction} '
                             f'before correction, so these are not the cells 02a fit')

        # Every drawn combination must be compared: one the exact model cannot fit would leave
        # the check on a selected subset, so it stops the run instead
        exact = estimate_v(log_l_exact, gene_counts, depth, N)
        if exact is None:
            raise ValueError(f'{dataset}/{sample_id} {row.cell_type} {row.gene}: the exact-likelihood '
                             f'posterior ran off the v grid, so this combination cannot be compared')
        records.append({'gene': row.gene, 'SampleID': sample_id, 'Dataset': dataset,
                        'cell_type': row.cell_type, 'n_cells': len(gene_counts),
                        'v_binom': binom[0], 'sd_binom': binom[1],
                        'v_hypergeom': exact[0], 'sd_hypergeom': exact[1]})
    return records


def main():
    combos = (
        pd.read_parquet('../../data/v_estimates.parquet',
                        columns=['gene', 'SampleID', 'Dataset', 'cell_type', 'v', 'dataset_correction'])
        .sample(n_samples, random_state=SAMPLE_SEED)
    )
    annotations = pd.read_csv('../../data/cell_annotations/annotations.csv')
    n_factors = pd.read_csv('../../data/ct_count_ratios/N.csv', index_col='cell_type')['N']
    n_targets = pd.read_csv('../../data/ct_count_ratios/n_cells_downsample.csv',
                            index_col=['Dataset', 'cell_type'])['n_target']

    individuals = list(combos.groupby(['Dataset', 'SampleID']))
    worker = partial(estimate_individual, annotations=annotations, n_factors=n_factors, n_targets=n_targets)
    # imap hands each free worker the next individual and returns results in groupby
    # order, so the CSV is row for row what a serial run writes
    with Pool(N_WORKERS) as pool:
        per_individual = list(tqdm(pool.imap(worker, individuals), total=len(individuals)))
    results = [record for records in per_individual for record in records]

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    pd.DataFrame(results).to_csv(OUT_PATH, index=False)
    print(f'wrote {OUT_PATH}: {len(results)} combinations')


if __name__ == '__main__':
    main()
