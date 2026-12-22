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
    Distribution across samples of each cell type's relative mRNA content, whose median sets the per-cell-type transcriptome size `N_t` in the binomial-thinning model.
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
    # [[sec:transcriptome-size.ratios]] Transcriptome size per cell type
    mo.md(r"""
    ## Transcriptome size per cell type

    `01e` writes one row per sample to `full.csv`: each cell type's mean UMIs per cell, divided by that sample's
    across-cell-type mean, for samples carrying all nine cell types. `N.csv` is the per-cell-type median of those
    ratios times `transcriptome_scale`. This notebook redraws the distribution from `full.csv` rather than from `01e`
    itself, so the figure never requires rerunning `01e` (which would rewrite `N.csv`, an input to `02a`).
    """)
    return


@app.cell
def _(np, pd):
    # Assumed transcriptome size of the average cell type; must match the factor 01e multiplies by
    transcriptome_scale = 100_000

    ratios = pd.read_csv('../../data/ct_count_ratios/full.csv')
    n_factors = pd.read_csv('../../data/ct_count_ratios/N.csv', index_col='cell_type')['N']

    # N.csv also carries the screen's single 'CD4 T cell' type, which full.csv does not
    _expected = np.round(ratios.median(axis=0) * transcriptome_scale).astype(int)
    _used = n_factors.reindex(_expected.index)
    if _used.isna().any() or not (_used == _expected).all():
        raise ValueError(
            'N.csv no longer equals the median of full.csv times the transcriptome scale, so this '
            f'figure would not show the N the estimator used:\n{pd.DataFrame({"full.csv": _expected, "N.csv": _used})}'
        )
    return n_factors, ratios, transcriptome_scale


@app.cell
def _(n_factors, nbu, ratios, transcriptome_scale):
    _nine = n_factors.reindex(ratios.columns)
    nbu.record_value('transcriptome_size_samples', int(len(ratios)), fmt='{:,d}',
                     note='Samples with all nine cell types behind the per-cell-type transcriptome size')
    nbu.record_value('transcriptome_size_min', float(_nine.min() / transcriptome_scale), fmt='{:.2f}',
                     note='Smallest per-cell-type transcriptome size N_t, in units of 1e5 molecules')
    nbu.record_value('transcriptome_size_max', float(_nine.max() / transcriptome_scale), fmt='{:.2f}',
                     note='Largest per-cell-type transcriptome size N_t, in units of 1e5 molecules')
    return


@app.cell
def _(pd, plt, ratios):
    # Ordered by median ratio, which is what sets N_t
    _order = ratios.median(axis=0).sort_values().index.tolist()
    _palette = pd.read_csv('../../data/palette/palette.csv', index_col=0)['color']

    _fig, _ax = plt.subplots(figsize=(6, 4))
    _boxes = _ax.boxplot([ratios[_ct].values for _ct in _order], patch_artist=True, showfliers=False,
                         widths=0.6, medianprops=dict(color='#0b0b0b', linewidth=1.5),
                         whiskerprops=dict(color='#52514e', linewidth=1),
                         capprops=dict(color='#52514e', linewidth=1))
    for _patch, _ct in zip(_boxes['boxes'], _order):
        _patch.set_facecolor(_palette[_ct])
        _patch.set_edgecolor('#52514e')
    # A ratio of 1 is the sample's average cell type, i.e. N_t equal to the assumed scale
    _ax.axhline(1, color='#52514e', linestyle='--', linewidth=1, zorder=0)
    _ax.set_xticks(range(1, len(_order) + 1))
    _ax.set_xticklabels(_order, rotation=45, ha='right')
    _ax.set_ylabel('Mean UMIs per cell,\nrelative to the sample average')
    _ax.spines[['top', 'right']].set_visible(False)
    _fig.tight_layout()
    _fig.savefig('../figures/supplementary/transcriptome_size_ratios.pdf', format='pdf', bbox_inches='tight')
    _fig
    return


if __name__ == "__main__":
    app.run()
