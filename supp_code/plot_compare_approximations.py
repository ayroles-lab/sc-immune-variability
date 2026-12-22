import marimo

__generated_with = "0.23.3"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    How far the binomial-thinning likelihood behind every reported `v` (`v = log(burst size) − log(burst frequency)`) moves the estimate, against exact hypergeometric sampling of the same cells.
    """)
    return


@app.cell
def _():
    import os
    import sys

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    # notebook_utils lives beside the analysis notebooks in main_code/
    sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'main_code'))
    import notebook_utils as nbu

    return nbu, np, os, pd, plt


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
    # [[sec:plot-compare-approximations.binom-vs-hypergeom]] Binomial against hypergeometric estimates
    mo.md(r"""
    ## Binomial against hypergeometric estimates

    `compare_approximations.py` re-estimates `v` for randomly drawn (gene, cell type, individual) combinations under
    02a's likelihood and under the exact mixture (negative binomial molecule count, hypergeometric capture), with the
    same prior, grid and `N_t`. The approximation matters only if it moves the estimate by a sizeable fraction of the
    estimate's own uncertainty, so the error is read against the posterior SD.
    """)
    return


@app.cell
def _(np, pd):
    _required = ['v_binom', 'v_hypergeom', 'sd_binom', 'sd_hypergeom', 'n_cells']
    approximation_df = pd.read_csv('../../data/binom_vs_hypergeom_acc/binom_vs_hypergeom_acc.csv')
    _missing = [_col for _col in _required if _col not in approximation_df.columns]
    if _missing:
        raise KeyError(f'binom_vs_hypergeom_acc.csv lacks {_missing}: it predates the current '
                       'compare_approximations.py, so rerun that script first')

    # compare_approximations.py raises rather than skip a combination, and Methods quotes the
    # draw count as the number compared, so a missing estimate means a stale or partial CSV
    _incomplete = int(approximation_df[_required].isna().any(axis=1).sum())
    if _incomplete:
        raise ValueError(f'{_incomplete} combinations lack an estimate: rerun compare_approximations.py')
    compared = approximation_df.copy()
    compared['abs_diff'] = np.abs(compared.v_binom - compared.v_hypergeom)
    compared['error_ratio'] = compared.abs_diff / compared.sd_hypergeom
    return (compared,)


@app.cell
def _(compared, nbu):
    # An approximation error under a tenth of the posterior SD is invisible next to the estimate's own uncertainty
    small_error_fraction = 0.1
    nbu.record_value('approximation_frac_below_tenth',
                     float(100 * (compared.error_ratio < small_error_fraction).mean()), fmt='{:.2f}',
                     note='Percent of combinations whose two posterior medians differ by under a tenth of the posterior SD')
    nbu.record_value('approximation_ratio_upper', float(compared.error_ratio.quantile(0.99)), fmt='{:.2f}',
                     note='99th percentile of |binomial - exact posterior median| / posterior SD')
    return (small_error_fraction,)


@app.cell
def _(compared, np, plt, small_error_fraction):
    _fig, (_ax_est, _ax_ratio) = plt.subplots(1, 2, figsize=(9, 4))

    _lims = [np.nanmin(compared[['v_binom', 'v_hypergeom']].values),
             np.nanmax(compared[['v_binom', 'v_hypergeom']].values)]
    _ax_est.plot(_lims, _lims, color='#52514e', linestyle='--', linewidth=1, zorder=0)
    _ax_est.scatter(compared.v_hypergeom, compared.v_binom, s=4, color='#2a78d6', alpha=0.4,
                    linewidths=0, rasterized=True)
    _ax_est.set_xlabel('Variability (v), exact hypergeometric')
    _ax_est.set_ylabel('Variability (v), binomial thinning')
    _ax_est.set_aspect('equal')

    # ECDF of the error relative to the posterior SD. Medians that land on the same fine-grid
    # point differ by exactly 0 and sit off the left edge of a log axis, so the curve starts at
    # their share rather than at 0.
    _ratios = np.sort(compared.error_ratio.values)
    _positive = _ratios[_ratios > 0]
    _ecdf = (np.arange(1, len(_positive) + 1) + (len(_ratios) - len(_positive))) / len(_ratios)
    _ax_ratio.step(_positive, _ecdf, where='post', color='#2a78d6', linewidth=2)
    _ax_ratio.axvline(small_error_fraction, color='#52514e', linestyle='--', linewidth=1)
    _ax_ratio.set_xscale('log')
    _ax_ratio.set_ylim(0, 1)
    _ax_ratio.set_xlabel('|Difference in v| / posterior SD')
    _ax_ratio.set_ylabel('Fraction of combinations')

    for _ax in (_ax_est, _ax_ratio):
        _ax.spines[['top', 'right']].set_visible(False)
    _fig.tight_layout()
    _fig.savefig('../figures/supplementary/binom_vs_hypergeom.pdf', format='pdf', dpi=300, bbox_inches='tight')
    _fig
    return


if __name__ == "__main__":
    app.run()
