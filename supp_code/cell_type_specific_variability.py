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
    Cell-type-specific variability in healthy individuals: for each gene and cell type, how `v` (`v = log(burst size) − log(burst frequency)`) in that cell type differs from `v` in the same individual's other cell types at matched mean expression `log_mu` (log mean expression in the unsampled transcriptome).
    """)
    return


@app.cell
def _():
    import os
    import sys

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import scipy
    from adjustText import adjust_text

    # notebook_utils lives beside the analysis notebooks in main_code/
    sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'main_code'))
    import notebook_utils as nbu

    return adjust_text, nbu, np, os, pd, plt, scipy


@app.cell
def _(os):
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    return


@app.cell
def _(plt):
    plt.rcParams['font.sans-serif'] = 'Noto Sans'
    return


@app.cell
def _(pd):
    # The five healthy atlases the healthy ranking in 04 is built on. Healthy controls in
    # the disease cohorts are left out: most cohorts carry 10-30 of them, too few for a
    # per-dataset fit, and 04's healthy analyses exclude them too.
    healthy_atlases = ['1K1K', 'AIDA', 'CIMA', 'ImmOfAging', 'HIHA']

    canonical_cell_types = [
        'Naive CD4 T cell', 'Memory CD4 T cell', 'Naive CD8 T cell', 'Memory CD8 T cell', 'NK cell',
        'Naive B cell', 'Memory B cell', 'CD14 monocyte', 'CD16 monocyte',
    ]
    ct_palette = pd.read_csv('../../data/palette/palette.csv', index_col=0)['color'].to_dict()

    # A gene-cell type contrast needs this many individuals carrying the focal cell type
    # and at least one other cell type in a dataset before that dataset contributes
    min_focal_samples = 20
    # Majority of the five atlases, so a reported contrast is never a single cohort's
    min_datasets = 3
    fdr_cutoff = 0.05
    # Within a dataset every individual contributes the same number of cells per cell
    # type, but the target differs between cell types (1K1K: 100 to 223, CIMA: 104 to
    # 1,308) and the number of cells shifts v. The robustness check keeps only (dataset,
    # cell type) pairs at or near the 100-cell floor, so every cell type compared within
    # a dataset rests on nearly the same number of cells.
    equal_n_max = 125
    # Only 1K1K and AIDA sample most cell types near the floor (CIMA, HIHA and
    # ImmOfAging reach it for CD16 monocytes alone, which leaves nothing to compare
    # within an individual), so the check cannot demand the three atlases the main fit
    # does. One atlas is enough: 1K1K alone carries ~970 healthy individuals.
    equal_n_min_datasets = 1
    return (
        canonical_cell_types,
        ct_palette,
        equal_n_max,
        equal_n_min_datasets,
        fdr_cutoff,
        healthy_atlases,
        min_datasets,
        min_focal_samples,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Data loading
    """)
    return


@app.cell
def _(canonical_cell_types, healthy_atlases, pd):
    v_healthy = pd.read_parquet(
        '../../data/v_estimates.parquet',
        columns=['gene', 'SampleID', 'cell_type', 'Dataset', 'v', 'log_mu', 'n'],
        filters=[('disease', '==', 'Healthy'), ('Dataset', 'in', healthy_atlases)],
    )
    _unexpected = set(v_healthy.cell_type.unique()) - set(canonical_cell_types)
    if _unexpected:
        raise ValueError(f'cell types outside the nine canonical ones: {_unexpected}')
    _missing = set(healthy_atlases) - set(v_healthy.Dataset.unique())
    if _missing:
        raise ValueError(f'healthy atlases with no estimates: {_missing}')
    return (v_healthy,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Within-individual contrast

    Per (gene, dataset) and focal cell type $T$:

    $$v \sim \log\mu + \mathbb{1}[\text{cell type} = T] + \text{individual}$$

    over every cell type the gene was estimated in, with one linear slope on `log_mu` per (gene, dataset).

    - **Individual fixed effect**: the comparison is paired. Each individual's `v` in the focal cell type is compared with that same individual's other cell types, so donor-level differences (age, sex, depth, the dataset offset) drop out.
    - **Mean term**: `v` falls as mean expression rises (Spearman ρ ≈ −0.6 across the atlas), so a gene expressed weakly in one cell type would otherwise look more variable there for that reason alone.
    - **Fitting**: the fixed effect is removed by demeaning within (gene, individual). The `log_mu` slope is fit once per (gene, dataset), and each focal cell type adds a single column through the Frisch–Waugh step that `nbu.fit_pooled_case_effects` uses, so every (gene, dataset) is solved at once.
    - **Centering**: each (dataset, cell type)'s per-gene coefficients are shifted to median zero before combining. This removes the shift that the cell type's cell count (fixed within a dataset, different between cell types) puts on every gene. It also removes any genuine difference in overall variability between cell types, so a reported contrast means "more (less) variable in this cell type than a typical gene is".
    - **Combining**: per-dataset coefficients are combined by a fixed-effect inverse-variance mean.
    """)
    return


@app.function
def prepare_design(data, min_samples, np, nbu):
    '''Within-(gene, SampleID) design for the focal-cell-type fits, with the log_mu term
    already fit per (gene, Dataset).

    Keeps (gene, SampleID) pairs with >= 2 cell types (a lone cell type is absorbed by the
    individual fixed effect) and (gene, Dataset) groups with >= min_samples such
    individuals (no smaller group can pass the focal-sample minimum), and demeans log_mu and
    v within each pair. Returns a dict holding the per-row arrays and, per (gene, Dataset),
    the pseudo-inverse Gram matrix, rank, moment and residual sum of squares of v on log_mu
    alone. log_mu is kept as a one-column matrix so the focal fit is the same projection
    nbu.fit_pooled_case_effects uses.
    '''
    cell_types_per_pair = data.groupby(['gene', 'SampleID']).cell_type.transform('size')
    within = data[cell_types_per_pair >= 2]
    samples_per_group = within.groupby(['gene', 'Dataset']).SampleID.transform('nunique')
    within = within[samples_per_group >= min_samples].reset_index(drop=True)
    pair_code = within.groupby(['gene', 'SampleID']).ngroup().to_numpy()
    group_code = within.groupby(['gene', 'Dataset']).ngroup().to_numpy()
    n_groups = group_code.max() + 1
    pair_size = np.bincount(pair_code)

    def group_sum(values):
        return np.bincount(group_code, weights=values, minlength=n_groups)

    def demean_within_pair(values):
        return values - (np.bincount(pair_code, weights=values) / pair_size)[pair_code]

    n_rows = np.bincount(group_code, minlength=n_groups)
    mean_terms = demean_within_pair(within.log_mu.to_numpy())[:, None]
    v_within = demean_within_pair(within.v.to_numpy())

    gram = group_sum(mean_terms[:, 0] ** 2)[:, None, None]
    moment = group_sum(mean_terms[:, 0] * v_within)[:, None]
    gram_pinv, rank = nbu._batched_pinv(gram)

    pair_group = np.zeros(pair_size.size, dtype=int)
    pair_group[pair_code] = group_code
    return {
        'keys': within.groupby(['gene', 'Dataset']).size().index.to_frame(index=False),
        'cell_type': within.cell_type.to_numpy(),
        'pair_code': pair_code,
        'pair_size': pair_size,
        'group_code': group_code,
        'n_groups': n_groups,
        'mean_terms': mean_terms,
        'v_within': v_within,
        'gram_pinv': gram_pinv,
        'rank': rank,
        'moment': moment,
        'rss': group_sum(v_within ** 2) - np.einsum('gi,gij,gj->g', moment, gram_pinv, moment),
        'n_rows': n_rows,
        # One fixed effect per individual
        'n_pairs': np.bincount(pair_group, minlength=n_groups),
    }


@app.function
def fit_focal_contrasts(design, focal_cell_type, min_focal_samples, np, nbu):
    '''Focal-cell-type coefficient per (gene, Dataset), given the log_mu term in `design`.

    Frisch-Waugh: the coefficient is the regression of v on the part of the (within-pair
    demeaned) focal indicator orthogonal to log_mu, as in nbu.fit_pooled_case_effects.
    Returns one row per qualifying (gene, Dataset) with the coefficient and its standard error.
    '''
    group_code, n_groups = design['group_code'], design['n_groups']
    pair_code = design['pair_code']

    def group_sum(values):
        return np.bincount(group_code, weights=values, minlength=n_groups)

    is_focal = (design['cell_type'] == focal_cell_type).astype(float)
    focal = is_focal - (np.bincount(pair_code, weights=is_focal) / design['pair_size'])[pair_code]
    mean_terms = design['mean_terms']

    cross = np.stack([group_sum(focal * mean_terms[:, i]) for i in range(mean_terms.shape[1])], axis=1)
    focal_ss = group_sum(focal * focal)
    projected = np.einsum('gij,gj->gi', design['gram_pinv'], cross)
    orth_ss = focal_ss - np.einsum('gi,gi->g', cross, projected)
    numerator = group_sum(focal * design['v_within']) - np.einsum('gi,gi->g', projected, design['moment'])
    residual_df = design['n_rows'] - design['n_pairs'] - design['rank'] - 1
    n_focal_samples = group_sum(is_focal)

    with np.errstate(divide='ignore', invalid='ignore'):
        beta = numerator / orth_ss
        residual_var = (design['rss'] - beta * numerator) / residual_df
        se = np.sqrt(residual_var / orth_ss)

    fits = design['keys'].assign(cell_type=focal_cell_type, beta=beta, se=se,
                                 n_focal_samples=n_focal_samples, residual_df=residual_df)
    # A focal column that log_mu explains entirely (the cell type is the only one
    # at its expression level) has no identified coefficient
    keep = ((n_focal_samples >= min_focal_samples) & (residual_df > 0)
            & (orth_ss > nbu.MIN_ORTHOGONAL_FRACTION * focal_ss) & np.isfinite(se) & (se > 0))
    return fits[keep].reset_index(drop=True)


@app.function
def center_contrasts(fits):
    '''Shift each (Dataset, cell type)'s coefficients to median zero across genes.

    The cell count is fixed within a (Dataset, cell type), so the part of its shift on v
    shared by every gene there lands in this median, together with any genuine overall
    difference in variability between cell types. The gene-specific part of the shift
    survives (see the equal cell count check). The uncentered coefficient is kept.
    '''
    offsets = fits.groupby(['Dataset', 'cell_type']).beta.transform('median')
    return fits.assign(beta_uncentered=fits.beta, beta=fits.beta - offsets)


@app.function
def fit_all_contrasts(data, cell_types, min_focal_samples, np, pd, nbu):
    '''Centered per-dataset focal coefficients for every cell type in `cell_types`.'''
    design = prepare_design(data, min_focal_samples, np, nbu)
    fits = pd.concat(
        [fit_focal_contrasts(design, _ct, min_focal_samples, np, nbu) for _ct in cell_types],
        ignore_index=True,
    )
    return center_contrasts(fits)


@app.function
def meta_analyze(fits, min_datasets, np, scipy):
    '''Fixed-effect inverse-variance combination of per-dataset focal coefficients, one row
    per (gene, cell type), with Benjamini-Hochberg FDR within each cell type.

    The log p-value comes from the normal log survival function so that the extreme
    contrasts of highly expressed genes do not underflow to p = 0 on the volcano axis.
    '''
    weighted = fits.assign(weight=1 / fits.se ** 2)
    weighted['weighted_beta'] = weighted.beta * weighted.weight
    combined = weighted.groupby(['gene', 'cell_type']).agg(
        weight_sum=('weight', 'sum'),
        weighted_beta_sum=('weighted_beta', 'sum'),
        n_datasets=('Dataset', 'nunique'),
        n_positive_datasets=('beta', lambda betas: int((betas > 0).sum())),
    ).reset_index()
    combined = combined[combined.n_datasets >= min_datasets].copy()
    combined['beta'] = combined.weighted_beta_sum / combined.weight_sum
    combined['se'] = 1 / np.sqrt(combined.weight_sum)
    combined['z'] = combined.beta / combined.se
    combined['neg_log10_p'] = -(np.log(2) + scipy.stats.norm.logsf(combined.z.abs())) / np.log(10)
    combined['pval'] = 10 ** -combined.neg_log10_p
    combined['fdr'] = combined.groupby('cell_type').pval.transform(
        lambda pvals: scipy.stats.false_discovery_control(pvals, method='bh'))
    return combined.drop(columns=['weight_sum', 'weighted_beta_sum']).reset_index(drop=True)


@app.cell
def _(
    canonical_cell_types,
    min_datasets,
    min_focal_samples,
    nbu,
    np,
    pd,
    scipy,
    v_healthy,
):
    # [[sec:cell-type-specific-variability.contrast]] Within-individual contrast of each cell type against the rest
    per_dataset_fits = fit_all_contrasts(v_healthy, canonical_cell_types, min_focal_samples, np, pd, nbu)
    ct_contrasts = meta_analyze(per_dataset_fits, min_datasets, np, scipy)

    nbu.record_value('ct_specific_min_samples', min_focal_samples, fmt='{:d}',
                     note='individuals carrying the focal cell type a dataset needs to contribute a contrast')
    nbu.record_value('ct_specific_min_datasets', min_datasets, fmt='{:d}',
                     note='healthy atlases a (gene, cell type) contrast needs to be tested')
    return (ct_contrasts,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Volcano plots
    """)
    return


@app.cell
def _(
    adjust_text,
    canonical_cell_types,
    ct_contrasts,
    ct_palette,
    fdr_cutoff,
    np,
    plt,
):
    # Genes named per direction in each panel, by smallest p-value
    n_labels_per_direction = 4
    _direction_colors = {'up': '#c0392b', 'down': '#2c6fbb', 'ns': '#bbbbbb'}

    _fig, _axes = plt.subplots(3, 3, figsize=(10, 10), sharex=True)
    for _ax, _ct in zip(_axes.flat, canonical_cell_types):
        _df = ct_contrasts[ct_contrasts.cell_type == _ct]
        _significant = _df.fdr < fdr_cutoff
        _direction = np.where(~_significant, 'ns', np.where(_df.beta > 0, 'up', 'down'))
        for _label in ['ns', 'down', 'up']:
            _subset = _df[_direction == _label]
            _ax.scatter(_subset.beta, _subset.neg_log10_p, s=4, c=_direction_colors[_label],
                        linewidths=0, rasterized=True)
        _texts = []
        for _sign in [1, -1]:
            _top = _df[_significant & (_sign * _df.beta > 0)].nsmallest(n_labels_per_direction, 'pval')
            _texts += [_ax.text(_row.beta, _row.neg_log10_p, _row.gene, fontsize=7)
                       for _row in _top.itertuples()]
        adjust_text(_texts, ax=_ax, arrowprops=dict(arrowstyle='-', color='0.4', lw=0.5))
        _ax.axvline(0, color='0.6', lw=0.6, ls='--')
        _ax.set_title(f'{_ct}\n{int((_significant & (_df.beta > 0)).sum())} up, '
                      f'{int((_significant & (_df.beta < 0)).sum())} down',
                      color=ct_palette[_ct], fontsize=10)
        _ax.spines[['top', 'right']].set_visible(False)
    for _ax in _axes[-1]:
        _ax.set_xlabel('Δ variability vs. other cell types\n(centered)')
    for _ax in _axes[:, 0]:
        _ax.set_ylabel('−log$_{10}$ p-value')
    _fig.tight_layout()
    _fig.savefig('../figures/supplementary/cell_type_specific_volcano.pdf', format='pdf', dpi=300, bbox_inches='tight')
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Robustness: equal cell counts

    Every individual contributes the same number of cells per (dataset, cell type), but that number differs between cell types of one dataset, and the number of cells behind an estimate shifts `v` (`simulate_cell_count_bias.py`). Centering removes the part of that shift shared by every gene, but the simulation shows the shift is not shared: it is large for low-`v` genes and near zero for high-`v` ones, so a gene-specific remainder survives centering. Because the cell count is constant within a (dataset, cell type) it is collinear with the cell-type indicator and cannot be adjusted for directly. Instead the whole contrast is refit on only the (dataset, cell type) pairs whose cell count is at or near the 100-cell floor, and the coefficients are compared with the full fit. Only 1K1K and AIDA sample most cell types near the floor, so the check requires one atlas rather than three; naive CD4 T cells never sit near the floor and drop out of it.
    """)
    return


@app.cell
def _(
    canonical_cell_types,
    ct_contrasts,
    equal_n_max,
    equal_n_min_datasets,
    fdr_cutoff,
    min_focal_samples,
    nbu,
    np,
    pd,
    scipy,
    v_healthy,
):
    # [[sec:cell-type-specific-variability.equal-n-check]] Refit restricted to near-equal cell counts
    _equal_n_fits = fit_all_contrasts(v_healthy[v_healthy.n <= equal_n_max], canonical_cell_types,
                                      min_focal_samples, np, pd, nbu)
    equal_n_contrasts = meta_analyze(_equal_n_fits, equal_n_min_datasets, np, scipy)

    _paired = ct_contrasts.merge(equal_n_contrasts, on=['gene', 'cell_type'], suffixes=('', '_equal_n'))
    _rho = scipy.stats.spearmanr(_paired.beta, _paired.beta_equal_n).statistic
    nbu.record_value('ct_specific_equal_n_spearman', _rho, fmt='{:.2f}',
                     note='Spearman correlation of the full contrast with its refit on near-equal cell counts')
    _significant = _paired[_paired.fdr < fdr_cutoff]
    nbu.record_value('ct_specific_equal_n_sign_pct',
                     100 * (np.sign(_significant.beta) == np.sign(_significant.beta_equal_n)).mean(), fmt='{:.0f}',
                     note='percent of significant contrasts that keep their sign in the near-equal cell count refit')
    nbu.record_value('ct_specific_equal_n_max', equal_n_max, fmt='{:d}',
                     note='largest per-(dataset, cell type) cell count kept in the equal-count refit')
    nbu.record_value('ct_specific_equal_n_cell_types', _paired.cell_type.nunique(), fmt='{:d}',
                     note='cell types with enough atlases at the cell-count floor to enter the equal-count check')
    _paired.groupby('cell_type').apply(
        lambda _df: scipy.stats.spearmanr(_df.beta, _df.beta_equal_n).statistic, include_groups=False)
    return


if __name__ == "__main__":
    app.run()
