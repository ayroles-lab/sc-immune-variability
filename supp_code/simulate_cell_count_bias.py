import marimo

__generated_with = "0.23.9"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Simulation of how the number of cells behind an estimate shifts `v` (`v = log(burst size) − log(burst frequency)`) under 02a's estimator, which is why every individual contributes the same number of cells per (dataset, cell type).
    """)
    return


@app.cell
def _():
    import os

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from tqdm import tqdm

    # 02a's estimator and the model's own count simulator, copied verbatim into this module
    import calibrate_v_bias as cal

    return cal, np, os, pd, plt, tqdm


@app.cell
def _(os):
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    return


@app.cell
def _(plt):
    plt.rcParams['font.sans-serif'] = 'Noto Sans'
    return


@app.cell(hide_code=True)
def _(mo):
    # [[sec:simulate-cell-count-bias.recovery]] Recovered v against the number of cells
    mo.md(r"""
    ## Recovered `v` against the number of cells

    Counts are simulated from the model's own likelihood (negative binomial thinned by a lognormal per-cell depth)
    at known `v` and mean expression `log_mu`, then fit with 02a's estimator. With few cells the posterior median
    cannot resolve low variability and is pulled away from the truth, so an individual's `v` would depend on how many
    cells it contributed. No correction is applied anywhere in the pipeline; 02a instead fixes the cell count within
    each (dataset, cell type), and the shaded band marks the range of those targets.
    """)
    return


@app.cell
def _(np):
    # One representative type; its transcriptome size N_t is read from N.csv below
    simulated_cell_type = 'Naive CD4 T cell'
    # Spans post-QC healthy v, whose median runs from about 1 to 5 across deciles of mean expression
    true_v_values = [-4.0, 0.0, 3.0, 6.0]
    # Near the 10th and 90th percentiles of healthy log_mu
    log_mu_values = [0.5, 3.5]
    cell_counts = np.unique(np.round(np.logspace(np.log10(20), np.log10(3000), 9)).astype(int))
    cell_counts = cell_counts[::-1]
    n_reps = 50  # simulated individuals per (true v, log_mu, cell count)
    # 03 drops every row with this many total UMIs or fewer, so such a fit never reaches v_estimates.parquet
    min_gene_counts = 20
    simulation_seed = 0
    return (
        cell_counts,
        log_mu_values,
        min_gene_counts,
        n_reps,
        simulated_cell_type,
        simulation_seed,
        true_v_values,
    )


@app.cell
def _(pd, simulated_cell_type):
    n_factor = float(pd.read_csv('../../data/ct_count_ratios/N.csv', index_col='cell_type').loc[simulated_cell_type, 'N'])

    # Range of the per-(dataset, cell type) cell counts 02a actually fits, over the atlases in the paper
    _paper_datasets = pd.read_parquet('../../data/v_estimates.parquet', columns=['Dataset']).Dataset.unique()
    _targets = pd.read_csv('../../data/ct_count_ratios/n_cells_downsample.csv')
    _targets = _targets[_targets.Dataset.isin(_paper_datasets)]
    target_range = (_targets.n_target.min(), _targets.n_target.max())
    print(f'N_t = {n_factor:.0f}; downsample targets span {target_range[0]}-{target_range[1]} cells')
    return n_factor, target_range


@app.cell
def _(
    cal,
    cell_counts,
    log_mu_values,
    min_gene_counts,
    n_factor,
    n_reps,
    np,
    pd,
    simulation_seed,
    tqdm,
    true_v_values,
):
    _rng = np.random.default_rng(simulation_seed)
    _records = []
    for _n_cells in tqdm(cell_counts):
        for _ in range(n_reps):
            _depths = cal.sample_depths(_n_cells, _rng)
            for _log_mu in log_mu_values:
                for _v_true in true_v_values:
                    _counts = cal.simulate_counts(_v_true, _log_mu, _depths, n_factor, _rng)
                    _estimate = (cal.infer_v(_counts, _depths, n_factor)
                                 if _counts.sum() > min_gene_counts else None)
                    _records.append({'log_mu': _log_mu, 'v_true': _v_true, 'n_cells': _n_cells,
                                     'recovered': np.nan if _estimate is None else _estimate})
    simulations = pd.DataFrame(_records)
    simulations.groupby(['log_mu', 'n_cells']).recovered.apply(lambda _s: _s.notna().mean()).unstack()
    return (simulations,)


@app.cell
def _(simulations):
    # A (log_mu, v, cell count) where most simulated individuals fall to the UMI filter has no
    # estimate that would reach the parquet, so it is not drawn rather than drawn from a few survivors
    min_estimated_share = 0.5
    summary = (
        simulations.groupby(['log_mu', 'v_true', 'n_cells']).recovered
        .agg(median='median', q25=lambda _s: _s.quantile(0.25), q75=lambda _s: _s.quantile(0.75),
             estimated=lambda _s: _s.notna().mean())
        .reset_index()
    )
    summary = summary[summary.estimated >= min_estimated_share]
    return (summary,)


@app.cell
def _(log_mu_values, plt, summary, target_range, true_v_values):
    # Ordinal blue ramp: true v is an ordered magnitude, so darker means more variable
    _ramp = ['#86b6ef', '#3987e5', '#1c5cab', '#0d366b']
    _fig, _axes = plt.subplots(1, len(log_mu_values), figsize=(9, 4), sharey=True)
    for _ax, _log_mu in zip(_axes, log_mu_values):
        _ax.axvspan(*target_range, color='#f0efec', zorder=0, label='Range used in this study')
        for _v_true, _color in zip(true_v_values, _ramp):
            _sub = summary[(summary.log_mu == _log_mu) & (summary.v_true == _v_true)]
            _ax.axhline(_v_true, color=_color, linestyle=':', linewidth=1)
            _ax.fill_between(_sub.n_cells, _sub.q25, _sub.q75, color=_color, alpha=0.25, linewidth=0)
            _ax.plot(_sub.n_cells, _sub['median'], color=_color, linewidth=2, marker='o', markersize=4,
                     label=f'True v = {_v_true:g}')
        _ax.set_xscale('log')
        _ax.set_xlabel('Cells per estimate')
        _ax.set_title(f'Mean expression log μ = {_log_mu:g}', fontsize=11)
        _ax.spines[['top', 'right']].set_visible(False)
    _axes[0].set_ylabel('Estimated variability (v)')
    _axes[-1].legend(frameon=False, fontsize=8, loc='lower right')
    _fig.tight_layout()
    _fig.savefig('../figures/supplementary/cell_count_bias.pdf', format='pdf', bbox_inches='tight')
    _fig
    return


if __name__ == "__main__":
    app.run()
