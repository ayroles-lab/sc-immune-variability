import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Gives every (knockdown, target gene) link in the CRISPRi screen an effect on transcriptional variability (`v = log(burst size) - log(burst frequency)`), a permutation p-value against the across-KO population baseline, and a Benjamini-Hochberg FDR.
    """)
    return


@app.cell
def _():
    import itertools
    import os

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    import networkx as nx
    from tqdm import tqdm
    from scipy.stats import false_discovery_control

    import notebook_utils as nbu

    return (
        false_discovery_control,
        itertools,
        nbu,
        np,
        nx,
        os,
        pd,
        plt,
        tqdm,
    )


@app.cell
def _(np, os):
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    np.random.seed(0)
    return


@app.cell
def _(plt):
    plt.rcParams['font.sans-serif'] = 'Noto Sans'

    rest_color = '#2c7fb8'  # the resting condition, wherever a panel needs one colour
    up_color = '#27ae60'    # KO raises variability
    down_color = '#c0392b'  # KO lowers variability
    return down_color, up_color


@app.cell
def _():
    # Support filters, identical to 05 so every number here is directly comparable
    # to what that notebook reports.
    stim_condition = 'Rest'  # this notebook covers the resting condition only
    donors = ['D1', 'D2', 'D3', 'D4']

    min_kos_per_gene = 200    # genes seen in fewer KOs give an unstable population baseline
    min_donors_per_gene = 3   # a baseline resting on too few donors risks one donor's idiosyncrasies

    # A link needs at least this many donors before it is scored. Two is the lowest
    # value that buys any replication at all; with one donor the statistic is a single
    # 117-cell estimate and no null can separate it from noise.
    min_donors_per_link = 2
    return (
        donors,
        min_donors_per_gene,
        min_donors_per_link,
        min_kos_per_gene,
        stim_condition,
    )


@app.cell
def _(pd, stim_condition):
    # KO_gene 'Rest-Healthy' is the pooled non-targeting control: one 117-cell sample
    # per donor, far too small to be the reference. The across-KO population baseline
    # below is used instead, since most KOs do not affect most genes and its centre
    # therefore has thousands of times more support.
    v_estimates_unfiltered = pd.read_parquet(
        '../../data/v_estimates_perturb.parquet',
        columns=['gene', 'v', 'log_mu', 'KO_gene', 'donor', 'stim'],
        filters=[('stim', '==', stim_condition)],
    )
    v_estimates_unfiltered = v_estimates_unfiltered[~v_estimates_unfiltered.KO_gene.str.contains('Healthy')]
    v_estimates_unfiltered = v_estimates_unfiltered[v_estimates_unfiltered.KO_gene != v_estimates_unfiltered.gene]
    return (v_estimates_unfiltered,)


@app.cell
def _(min_donors_per_gene, min_kos_per_gene, v_estimates_unfiltered):
    gene_stats = v_estimates_unfiltered.groupby(['donor', 'gene'], observed=True).agg(
        base_v=('v', 'mean'), base_v_sd=('v', 'std'),
        base_log_mu=('log_mu', 'mean'), base_log_mu_sd=('log_mu', 'std'),
        n_kos=('v', 'size'),
    )
    supported_genes = gene_stats[gene_stats.n_kos >= min_kos_per_gene]

    donors_per_gene = (
        supported_genes.reset_index()
        .groupby('gene', observed=True)['donor'].transform('nunique')
    )
    supported_genes = supported_genes[donors_per_gene.values >= min_donors_per_gene]

    v_estimates = v_estimates_unfiltered[v_estimates_unfiltered.gene.isin(supported_genes.reset_index().gene)]
    return supported_genes, v_estimates


@app.cell
def _(supported_genes, v_estimates):
    v_scored = v_estimates.merge(
        supported_genes[['base_v', 'base_v_sd', 'base_log_mu', 'base_log_mu_sd']],
        left_on=['donor', 'gene'], right_index=True,
    )

    # d_v: the KO's effect on this gene's variability, in v units, relative to what
    # the KO population does to the same gene in the same donor.
    v_scored['delta_v'] = v_scored.v - v_scored.base_v
    # v_z standardises that against the same gene's library-wide spread, so under no
    # KO effect it has mean 0 and variance 1 *exactly* -- not approximately, and with
    # no distributional assumption. That is what lets donors be summed in section 4.
    v_scored['v_z'] = v_scored.delta_v / v_scored.base_v_sd
    # The matching quantities for mean expression. Not a footnote -- see section 3.
    v_scored['delta_log_mu'] = v_scored.log_mu - v_scored.base_log_mu
    v_scored['z_log_mu'] = v_scored.delta_log_mu / v_scored.base_log_mu_sd

    # Everything below indexes links by (gene, KO) and assumes one row per donor. A
    # duplicate would silently double-count a donor in every statistic.
    assert not v_scored.duplicated(['donor', 'gene', 'KO_gene']).any(), \
        'v_scored has more than one row per (donor, gene, KO_gene)'

    # Sorting by (donor, gene) makes each baseline a contiguous block, which is what
    # the permutation in section 5 shuffles within.
    v_scored = v_scored.sort_values(['donor', 'gene']).reset_index(drop=True)
    return (v_scored,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Integer indexing

    Every statistic below is a `bincount` over integer ids rather than a pandas
    `groupby`. Over 3.3M rows and hundreds of permutations that is the difference
    between minutes and hours, and it makes the observed statistic and its null
    literally the same line of code.
    """)
    return


@app.cell
def _(donors, np, pd, v_scored):
    genes = pd.Index(sorted(v_scored.gene.unique()))
    kos = pd.Index(sorted(v_scored.KO_gene.unique()))
    donor_levels = pd.Index(sorted(v_scored.donor.unique()))
    assert list(donor_levels) == donors, f'donors in the data are {list(donor_levels)}'

    gene_idx = genes.get_indexer(v_scored.gene).astype(np.int64)
    ko_idx = kos.get_indexer(v_scored.KO_gene).astype(np.int64)
    donor_idx = donor_levels.get_indexer(v_scored.donor).astype(np.int64)

    n_genes, n_kos_total, n_donors_total = len(genes), len(kos), len(donor_levels)
    n_links = n_genes * n_kos_total
    n_baselines = n_donors_total * n_genes

    link_idx = gene_idx * n_kos_total + ko_idx          # one id per (gene, KO)
    baseline_idx = donor_idx * n_genes + gene_idx       # one id per (donor, gene) baseline
    ko_donor_idx = donor_idx * n_kos_total + ko_idx     # one id per (donor, KO) sample
    return (
        baseline_idx,
        genes,
        kos,
        link_idx,
        n_baselines,
        n_genes,
        n_kos_total,
        n_links,
    )


@app.cell
def _(np):
    def group_sums(values, group, n_groups):
        return np.bincount(group, weights=values, minlength=n_groups)

    def group_means(values, group, n_groups):
        count = np.bincount(group, minlength=n_groups)
        return group_sums(values, group, n_groups) / np.maximum(count, 1)

    def standardize_within(values, group, n_groups):
        '''Centre and scale to unit variance (ddof=1) within each group.'''
        count = np.bincount(group, minlength=n_groups).astype(float)
        safe_count = np.maximum(count, 1.0)
        total = group_sums(values, group, n_groups)
        mean = total / safe_count
        sum_squares = group_sums(values * values, group, n_groups) - total ** 2 / safe_count
        variance = sum_squares / np.maximum(count - 1.0, 1.0)
        scale = np.sqrt(np.where(variance > 0, variance, np.nan))
        return (values - mean[group]) / scale[group]

    def excess_kurtosis_within(values, group, n_groups):
        '''Excess kurtosis of each group, population convention.'''
        second = group_means(values ** 2, group, n_groups)
        fourth = group_means(values ** 4, group, n_groups)
        return fourth / np.where(second > 0, second, np.nan) ** 2 - 3.0

    return excess_kurtosis_within, group_means, standardize_within


@app.cell(hide_code=True)
def _(mo):
    # [[sec:06.link-statistic]] Mean-expression matching and the link statistic
    mo.md(r"""
    ## 3. Conditioning on mean expression

    `v = log b - log k` and `log mu = log b + log k` are two coordinates of one NegBin
    fit, so a knockdown that lowers a gene's mean expression drags its variability
    estimate with it. At this grain that coupling is not a nuisance to mention in
    passing -- it is the most likely thing a hit list is made of. A
    mean-expression-conditioned statistic is therefore carried alongside the raw one
    from here on, and both get their own FDR.

    **Conditioning is done by matching, not by regression.** Regressing `d_v` on
    `d_log_mu` within a baseline fits one slope across the whole range, but the
    relation bends exactly where the hits are -- at knockdowns that flatten expression
    entirely -- so a linear fit under-corrects the only region that matters. Binning
    the KO library into quantiles of `d_log_mu` within each (donor, gene) and
    standardising `d_v` *inside* each bin assumes no functional form at all.

    The number of bins is a real choice, so section 9 reports the whole ladder. If
    strong links melt away monotonically as the matching gets finer, they were
    mean-expression effects, and no single bin count could have told you that.
    """)
    return


@app.cell
def _(baseline_idx, n_baselines, np, standardize_within, v_scored):
    # The rank of each KO within its baseline, by how far it moved mean expression.
    # Computed once; every bin count below is a different slicing of the same ranks.
    _order = np.lexsort((v_scored.delta_log_mu.to_numpy(), baseline_idx))
    _sizes = np.bincount(baseline_idx, minlength=n_baselines)
    _starts = np.concatenate([[0], np.cumsum(_sizes)[:-1]])
    _rank_in_baseline = np.empty(len(_order), dtype=np.int64)
    _rank_in_baseline[_order] = np.arange(len(_order)) - _starts[baseline_idx[_order]]
    _baseline_size = _sizes[baseline_idx]
    _d_v = v_scored.delta_v.to_numpy()

    def mu_matched_z(n_bins):
        '''Standardise d_v within quantile bins of the KO's shift in mean expression.

        n_bins = 1 is no matching at all and reproduces v_z exactly, since d_v already
        has mean 0 within a baseline and base_sd is its standard deviation there.
        '''
        bin_of_row = _rank_in_baseline * n_bins // _baseline_size
        return standardize_within(_d_v, baseline_idx * n_bins + bin_of_row,
                                  n_baselines * n_bins)

    return (mu_matched_z,)


@app.cell
def _(mu_matched_z, np):
    n_mu_bins = 20

    # Both statistics are on the same unit-variance scale, so they share every piece of
    # machinery below and their FDRs are directly comparable.
    statistic_names = ['z_mu_matched']
    statistic_values = {
        'z_mu_matched': mu_matched_z(n_mu_bins),
    }
    for _name, _values in statistic_values.items():
        assert np.isfinite(_values).all(), f'{_name} has non-finite entries'
    return statistic_names, statistic_values


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. The link statistic

    For a link measured in $n_d$ donors,

    $$\text{effect\_size} = \overline{\Delta v}, \qquad t = \sqrt{n_{donors}}\,\overline{z}$$

    `effect_size` is in `v` units so it reads as biology; `t` is the test statistic.
    Because each `z` already has variance 1 within its baseline, $t$ has variance 1
    under the null by construction -- which matters, because a variable standardised
    against several hundred KOs is *not* normal in the tail, and a `norm.sf` p-value
    would manufacture hits out of kurtosis alone.
    """)
    return


@app.cell
def _(link_idx, n_links, np, statistic_names, statistic_values, v_scored):
    n_donors_per_link = np.bincount(link_idx, minlength=n_links)
    sum_d_v = np.bincount(link_idx, weights=v_scored.delta_v.to_numpy(), minlength=n_links)
    sum_z_log_mu = np.bincount(link_idx, weights=v_scored.z_log_mu.to_numpy(),
                               minlength=n_links)
    sum_statistic = {
        name: np.bincount(link_idx, weights=statistic_values[name], minlength=n_links)
        for name in statistic_names
    }
    return n_donors_per_link, sum_d_v, sum_statistic, sum_z_log_mu


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Stratifying links by their target gene's tail

    One link gives one null draw per permutation, nowhere near enough resolution, so
    null draws have to be pooled across links. Pooling by donor count alone is not
    safe: the excess kurtosis of `z` varies by more than an order of magnitude between
    baselines, and kurtosis is a *tail* property, so one pooled tail is too tight for
    heavy-tailed genes and too loose for light-tailed ones. Under the global null that
    alone would produce a hit list enriched for heavy-tailed (low-expression,
    wide-posterior) genes and nothing else.

    Links are therefore stratified by donor count **and** by the kurtosis quintile of
    their target gene. Section 6 measures whether that is enough.
    """)
    return


@app.cell
def _(
    baseline_idx,
    excess_kurtosis_within,
    group_means,
    n_baselines,
    n_genes,
    np,
    pd,
    statistic_values,
):
    n_kurtosis_bins = 10  # quintiles: fine enough to track the tail, coarse enough to stay populated

    _per_baseline = excess_kurtosis_within(statistic_values['z_mu_matched'], baseline_idx,
                                           n_baselines)
    # baseline_idx = donor * n_genes + gene, so a baseline's gene is its remainder.
    # One number per gene: the mean over the donors that measured it, since a link's
    # own tail is a mixture of its donors' and the gene is what they share.
    _baseline_gene = np.arange(n_baselines) % n_genes
    _finite = np.isfinite(_per_baseline)
    gene_kurtosis = group_means(_per_baseline[_finite], _baseline_gene[_finite], n_genes)
    gene_kurtosis_bin = pd.qcut(gene_kurtosis, n_kurtosis_bins, labels=False,
                                duplicates='drop')
    return gene_kurtosis_bin, n_kurtosis_bins


@app.cell
def _(
    gene_kurtosis_bin,
    genes,
    kos,
    min_donors_per_link,
    n_donors_per_link,
    n_kos_total,
    n_kurtosis_bins,
    np,
    pd,
    statistic_names,
    sum_d_v,
    sum_statistic,
    sum_z_log_mu,
):
    testable = np.flatnonzero(n_donors_per_link >= min_donors_per_link)
    n_donors_testable = n_donors_per_link[testable].astype(float)

    link_effects = pd.DataFrame({
        'gene': genes[testable // n_kos_total],
        'KO_gene': kos[testable % n_kos_total],
        'n_donors': n_donors_per_link[testable],
        'effect_size': sum_d_v[testable] / n_donors_testable,
        # t_log_mu applies the same statistic to the mean-expression shift, so it is on
        # the same scale as t and can be thresholded the same way.
        't_log_mu': sum_z_log_mu[testable] / np.sqrt(n_donors_testable),
    })
    link_effects['kurtosis_bin'] = gene_kurtosis_bin[genes.get_indexer(link_effects.gene)]
    for _name in statistic_names:
        link_effects[_name] = sum_statistic[_name][testable] / np.sqrt(n_donors_testable)

    # One label per (donor count, kurtosis quintile) cell. The KO shuffle leaves both
    # unchanged, so a link's stratum is identical in the observed data and the null.
    link_strata = (link_effects.n_donors.to_numpy() * n_kurtosis_bins
                   + link_effects.kurtosis_bin.to_numpy())
    link_effects
    return link_effects, link_strata, n_donors_testable, testable


@app.cell
def _(link_idx, n_donors_per_link, os, statistic_values, v_scored):
    # 09 rebuilds the knockdown basis from this file and splits it by donor for its
    # reliability gate, which the pooled link table cannot support. Only testable links
    # are written: a single-donor link has nothing to replicate against.
    matched_z_path = '../../data/perturb_links/link_matched_z.parquet'
    os.makedirs(os.path.dirname(matched_z_path), exist_ok=True)
    # v_scored was reset_index(drop=True)-ed above, so a positional mask is safe here.
    _keep = n_donors_per_link[link_idx] >= 1
    v_scored.loc[_keep, ['donor', 'gene', 'KO_gene']].assign(
        z_mu_matched=statistic_values['z_mu_matched'][_keep],
        delta_v=v_scored.delta_v.to_numpy()[_keep],
        z_log_mu=v_scored.z_log_mu.to_numpy()[_keep],
    ).to_parquet(matched_z_path, index=False)
    return


@app.cell
def _(link_effects, n_donors_per_link, nbu, pd):
    # What this notebook can and cannot speak to. The single-donor links are not a
    # filtering choice -- they are knockdowns the library only ever gave to one donor,
    # so no statistic recovers replication for them.
    link_support = pd.Series({
        'links observed': int((n_donors_per_link > 0).sum()),
        'links with 1 donor (untestable)': int((n_donors_per_link == 1).sum()),
        'links tested': len(link_effects),
    })
    nbu.record_value('links_tested', int(len(link_effects)), fmt='{:,}',
                     note='(KO, gene) links at Rest with at least two donors')
    nbu.record_value('links_single_donor', int((n_donors_per_link == 1).sum()),
                     fmt='{:,}',
                     note='(KO, gene) links the library gave to only one donor')
    link_support
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### How much link-grain signal exists at all

    Because $t$ has null variance 1 by construction, its *observed* variance measures
    real signal directly, with no null and no model: for a link seen in $n_d$ donors,
    $\operatorname{Var}(t) = 1 + (n_d - 1)\rho$, where $\rho$ is the intraclass
    correlation of the true effect. This is the quantity `05` estimates as a
    cross-donor correlation, read off a different way, and it is this notebook's
    cross-donor reliability check -- one that needs no permutation at all. The paper
    does not cite it.
    """)
    return


@app.cell
def _(link_effects, pd, statistic_names):
    _rows = []
    for _n in sorted(link_effects.n_donors.unique()):
        _block = link_effects[link_effects.n_donors == _n]
        _row = {'n_donors': _n, 'links': len(_block)}
        for _name in statistic_names:
            _variance = _block[_name].var()
            _row[f'var(t) [{_name}]'] = _variance
            _row[f'rho [{_name}]'] = (_variance - 1) / (_n - 1)
        _rows.append(_row)
    signal_ladder = pd.DataFrame(_rows).set_index('n_donors')
    signal_ladder.round(4)
    return


@app.cell(hide_code=True)
def _(mo):
    # [[sec:06.link-null]] The permuted-knockdown null, p-values and FDR
    mo.md(r"""
    ## 5. The null: permuted KO labels

    Shuffling `KO_gene` within each (donor, gene) baseline destroys every real KO
    effect while preserving each gene's marginal distribution of `v` *and* the exact
    missingness pattern -- so a link keeps its donor count and its stratum, and
    observed and null columns line up one for one. This is the null `05` already uses
    to calibrate its link tail counts.
    """)
    return


@app.cell
def _(baseline_idx, np):
    # Resolution needed: BH can only reject the k-th ranked p when p <= k*q/M, so with
    # a few hundred thousand links and a handful of hits the binding value is ~1e-7.
    # 500 permutations over the ~100k links of the largest stratum is 5e7 draws,
    # resolving to 2e-8, and stores as ~1.2 GB of float32 per statistic.
    n_permutations = 1000

    def shuffled_within_baseline(rng):
        '''Row order that reassigns values to KOs at random within each baseline.'''
        # The same order as lexsort((u, baseline_idx)) -- u < 1 never carries a row into
        # the next baseline, and with a few thousand baselines ~40 bits of u survive the
        # addition -- but one float key on rows already sorted by baseline (v_scored is
        # sorted by donor and gene) sorts ~10x faster, and this sort was nearly all of the permutation loop.
        return np.argsort(baseline_idx + rng.random(baseline_idx.shape[0]))

    return n_permutations, shuffled_within_baseline


@app.cell
def _(
    link_idx,
    n_donors_testable,
    n_links,
    n_permutations,
    np,
    shuffled_within_baseline,
    statistic_names,
    statistic_values,
    testable,
    tqdm,
):
    _rng = np.random.default_rng(0)
    null_abs_t = {name: np.empty((n_permutations, len(testable)), dtype=np.float32)
                  for name in statistic_names}

    for _perm_i in tqdm(range(n_permutations)):
        # One shuffle drives both statistics, so their nulls are paired exactly as
        # their observed values are.
        _order = shuffled_within_baseline(_rng)
        for _name in statistic_names:
            _sums = np.bincount(link_idx, weights=statistic_values[_name][_order],
                                minlength=n_links)
            null_abs_t[_name][_perm_i] = np.abs(
                _sums[testable] / np.sqrt(n_donors_testable))
    return (null_abs_t,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. p-values and FDR

    $p = (\#\{|t_{\text{null}}| \ge |t_{\text{obs}}|\} + 1) / (BM + 1)$, read off the
    sorted pooled null of that link's stratum, then Benjamini-Hochberg within the
    stratum.
    """)
    return


@app.cell
def _(false_discovery_control, np):
    fdr_cutoff = 0.1  # the significance threshold used throughout this notebook

    def empirical_pvals(observed_abs, null_matrix, stratum):
        '''Permutation p and BH FDR, with the null pooled within each stratum.

        `null_matrix` is (permutations x links) of |t| under shuffled KO labels, in the
        same column order as `observed_abs`; `stratum` labels each link.
        '''
        pvals = np.empty(observed_abs.shape[0])
        fdr = np.empty(observed_abs.shape[0])
        for level in np.unique(stratum):
            columns = np.flatnonzero(stratum == level)
            pooled = np.sort(null_matrix[:, columns].ravel())
            n_at_least = pooled.size - np.searchsorted(pooled, observed_abs[columns],
                                                       side='left')
            # The +1 in both places is the standard permutation floor: B permutations
            # cannot license a p-value of exactly zero.
            pvals[columns] = (n_at_least + 1) / (pooled.size + 1)
            fdr[columns] = false_discovery_control(pvals[columns])
        return pvals, fdr

    return empirical_pvals, fdr_cutoff


@app.cell
def _(empirical_pvals, link_effects, link_strata, null_abs_t, statistic_names):
    _scored = {}
    for _name in statistic_names:
        _p, _fdr = empirical_pvals(link_effects[_name].abs().to_numpy(),
                                   null_abs_t[_name], link_strata)
        _scored[f'pval_{_name}'] = _p
        _scored[f'fdr_{_name}'] = _fdr

    # The raw effect on v is the primary statistic and supplies the columns merged onto
    # v_estimates; the mean-expression-matched one sits beside it as the check.
    link_stats = link_effects.assign(**_scored, pval=_scored['pval_z_mu_matched'],
                                     FDR=_scored['fdr_z_mu_matched'])
    link_stats.sort_values('pval').head(20)
    return (link_stats,)


@app.cell
def _(fdr_cutoff, link_stats, nbu, pd, statistic_names):
    # Hits clump: the block dependence does not bias BH's mean, but it does let one KO
    # contribute many links at once, so the KO count belongs next to the link count.
    hit_counts = pd.DataFrame({
        _name: {
            f'links at FDR < {fdr_cutoff}': int((link_stats[f'fdr_{_name}'] < fdr_cutoff).sum()),
            'links at FDR < 0.2': int((link_stats[f'fdr_{_name}'] < 0.2).sum()),
            'smallest FDR': link_stats[f'fdr_{_name}'].min(),
            'distinct KOs among the hits': int(
                link_stats.loc[link_stats[f'fdr_{_name}'] < fdr_cutoff, 'KO_gene'].nunique()),
        } for _name in statistic_names
    })
    nbu.record_value('link_hits', int((link_stats.FDR < fdr_cutoff).sum()), fmt='{:,}',
                     note=f'(KO, gene) links at FDR < {fdr_cutoff}, raw effect on v')
    hit_counts
    return


@app.cell
def _(
    fdr_cutoff,
    link_stats,
    min_donors_per_link,
    n_kurtosis_bins,
    n_permutations,
    nbu,
    stim_condition,
):
    # Table S4, link sheet. 05 writes the knockdown sheets into the same workbook. The
    # links up to a loose FDR, with their FDR, so a reader (and the shiny app's FDR box)
    # can choose a threshold; the significant ones are those with fdr < fdr_cutoff.
    # Benjamini-Hochberg leaves nearly every adjusted value just under 1, so a cutoff of 1
    # would keep all ~600k tested links; 0.9 keeps several thousand.
    # data/perturb_links/link_matched_z.parquet holds the per-donor values behind them.
    _table_fdr_cutoff = 0.9
    _links = (
        link_stats.loc[link_stats.FDR < _table_fdr_cutoff,
                       ['KO_gene', 'gene', 'n_donors', 'effect_size', 'z_mu_matched',
                        't_log_mu', 'kurtosis_bin', 'pval', 'FDR']]
        .rename(columns={'KO_gene': 'knockdown', 'z_mu_matched': 't', 'FDR': 'fdr'})
        .sort_values('pval')
    )
    _link_notes = {
        'knockdown': 'Gene knocked down by CRISPRi',
        'gene': 'Gene whose variability changes',
        'n_donors': 'Donors in which the link was measured',
        'effect_size': 'Mean change in v over those donors, relative to the gene\'s mean '
                       'across all knockdowns in the same donor (v units)',
        't': 'Link statistic: sqrt(n_donors) x the mean over donors of the change in v, '
             'standardized within quantile bins of the change in log mean expression for '
             'that (donor, gene). Variance 1 under the null by construction',
        't_log_mu': 'The same statistic for the change in log mean expression; large '
                    '|t_log_mu| marks a link where the knockdown also moved the mean',
        'kurtosis_bin': f'Quantile bin (0 to {n_kurtosis_bins - 1}) of the target gene\'s '
                        f'excess kurtosis; with n_donors it defines the null stratum',
        'pval': f'Permutation p-value: knockdown labels shuffled within each (donor, gene) '
                f'{n_permutations:,} times, null |t| pooled within the link\'s stratum',
        'fdr': 'Benjamini-Hochberg FDR within the link\'s stratum',
    }
    nbu.write_table('../tables/TableS4_perturb_screen.xlsx', {
        'Links': (
            _links,
            f'The (knockdown, gene) links at FDR < {_table_fdr_cutoff} in the CRISPRi screen of '
            f'primary CD4 T cells ({stim_condition}): their effect on variability (v) and FDR, '
            f'most significant first. The paper calls a link significant at fdr < '
            f'{fdr_cutoff}. '
            f'Only links measured in at least {min_donors_per_link} donors are tested, and a '
            f'knockdown scored on its own gene is excluded.',
            _link_notes),
    })
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9. What is the hit list actually made of?

    Three questions of any hit, in order of how much they cost the claim:

    1. **Is it on-target?** A KO of the gene it is scored on is the assay working, not
       a regulatory link.
    2. **Did the gene's mean expression move?** A hit with a large negative `t_log_mu`
       is a collapsed mean wearing a variability label.
    3. **What survives when neither applies?** The quiet-mean subset is the only place
       a claim about variability *specifically* can be made -- and it is almost the
       whole table, so restricting to it costs essentially no power.
    """)
    return


@app.cell
def _(fdr_cutoff, link_stats, nbu, pd, statistic_names):
    # |t_log_mu| below this is a link whose mean expression did not meaningfully move.
    mu_quiet_threshold = 3.0

    quiet = (link_stats.t_log_mu.abs() < mu_quiet_threshold)

    _composition = {}
    for _name in statistic_names:
        _hit = link_stats[f'fdr_{_name}'] < fdr_cutoff
        _composition[_name] = {
            'links tested': len(link_stats),
            f'hits (FDR < {fdr_cutoff})': int(_hit.sum()),
            f'  of which |t_log_mu| >= {mu_quiet_threshold}': int(
                (_hit & ~quiet).sum()),
            '  of which quiet-mean': int((_hit & quiet).sum()),
            'quiet-mean off-target links tested': int(quiet.sum()),
        }
    hit_composition = pd.DataFrame(_composition)

    hit_composition
    return (quiet,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 13. Figures
    """)
    return


@app.cell
def _(
    down_color,
    fdr_cutoff,
    graph_fdr_cutoff,
    itertools,
    link_graph,
    link_stats,
    nbu,
    np,
    pd,
    plt,
    up_color,
):
    # Links drawn in the network panel are ringed here, so the network reads as a subset
    # of this volcano.
    _n_link_labels = 6  # the most significant links, whether or not the network draws them

    _significant = (link_stats.FDR < fdr_cutoff).to_numpy()
    _log_p = -np.log10(link_stats.pval.to_numpy())
    _raises = _significant & (link_stats.effect_size > 0).to_numpy()
    _lowers = _significant & (link_stats.effect_size <= 0).to_numpy()
    _in_network = pd.MultiIndex.from_frame(link_stats[['KO_gene', 'gene']]).isin(
        list(link_graph.edges()))
    # Permutation p-values floor at 1 / (draws + 1), so several links can tie at the top;
    # the larger effect breaks the tie.
    _labelled = (link_stats.assign(log_p=_log_p, abs_effect=link_stats.effect_size.abs())
                 .sort_values(['log_p', 'abs_effect'], ascending=False)
                 .head(_n_link_labels))
    with plt.rc_context(nbu.PANEL_RC):
        _fig, _ax = plt.subplots(figsize=(nbu.panel_width(1), 2.3), layout='constrained')
        _ax.scatter(link_stats.effect_size[~_significant], _log_p[~_significant], s=0.5,
                    color='lightgrey', linewidths=0, rasterized=True, label=f'FDR ≥ {fdr_cutoff}')
        _ax.scatter(link_stats.effect_size[_raises], _log_p[_raises], s=3, color=up_color,
                    linewidths=0, label='Raises variability')
        _ax.scatter(link_stats.effect_size[_lowers], _log_p[_lowers], s=3, color=down_color,
                    linewidths=0, label='Lowers variability')
        _ax.scatter(link_stats.effect_size[_in_network], _log_p[_in_network], s=9,
                    facecolors='none', edgecolors='k', linewidths=0.4, zorder=3,
                    label=f'Drawn in f (FDR < {graph_fdr_cutoff})')
        _ax.axvline(0, color='k', lw=0.5, ls='--')
        # The labelled links tie near the permutation floor, so labels placed at their
        # points pile up. They are stacked instead as a column in the empty space left of
        # the significant cloud, raised by extra headroom, with a line to each point.
        # With six labels every slot assignment can be tried, so the one drawn has the
        # fewest crossing lines (ties keep _labelled's significance order).
        _column_x, _slot_top, _slot_step = 0.5, 0.97, 0.06  # axes fractions
        _ax.set_ylim(top=_log_p.max() * 1.3)
        _x_lo, _x_hi = _ax.get_xlim()
        _y_lo, _y_hi = _ax.get_ylim()
        _slot_y = _slot_top - _slot_step * np.arange(len(_labelled))
        _targets = np.column_stack([(_labelled.effect_size - _x_lo) / (_x_hi - _x_lo),
                                    (_labelled.log_p - _y_lo) / (_y_hi - _y_lo)])

        def _turn(_a, _b, _c):
            return (_c[1] - _a[1]) * (_b[0] - _a[0]) - (_b[1] - _a[1]) * (_c[0] - _a[0])

        def _crossings(_order):
            _lines = [((_column_x, _y), _targets[_k]) for _y, _k in zip(_slot_y, _order)]
            return sum(_turn(*_p, _q[0]) * _turn(*_p, _q[1]) < 0
                       and _turn(*_q, _p[0]) * _turn(*_q, _p[1]) < 0
                       for _p, _q in itertools.combinations(_lines, 2))

        _order = min(itertools.permutations(range(len(_labelled))), key=_crossings)
        for _y, _row in zip(_slot_y, _labelled.iloc[list(_order)].itertuples()):
            _ax.annotate(f'{_row.KO_gene}→{_row.gene}', xy=(_row.effect_size, _row.log_p),
                         xytext=(_column_x, _y), textcoords='axes fraction',
                         fontsize=4.5, ha='right', va='center', zorder=4,
                         bbox=dict(boxstyle='square,pad=0.1', fc='white', ec='none'),
                         arrowprops=dict(arrowstyle='-', color='k', lw=0.3,
                                         relpos=(1, 0.5), shrinkA=0, shrinkB=1.5))
        # effect_size: v minus the gene's mean v over all knockdowns, averaged over donors.
        _ax.set_xlabel('Change in $v$ vs. other knockdowns')
        _ax.set_ylabel('$-\\log_{10}$ permutation p-value')
        # The count sits in the empty lower-right corner; the legend takes the space above.
        _ax.text(0.98, 0.03, f'{int(_significant.sum()):,} of {len(link_stats):,}\n'
                 f'links at FDR < {fdr_cutoff}', transform=_ax.transAxes, ha='right',
                 va='bottom')
        _ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, markerscale=2,
                   columnspacing=0.8)
        _fig.savefig('../figures/main/perturb_link_volcano.pdf')
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    # [[sec:06.link-network]] The significant links as a directed graph
    mo.md(r"""
    ### The significant links as a directed graph

    An arrow runs from a knockdown to the gene whose variability it moves, with width
    and head size set by the size of the effect and colour by its direction. Only links
    at `graph_fdr_cutoff` are drawn, and of those only the largest connected component:
    most hits stand alone as one arrow between two genes, which says nothing a graph
    can show. Solid arrows are the quiet-mean links, where the target's
    mean expression did not move; the dashed ones are links where it did, and for those
    a change in `v` and a change in `log mu` cannot be told apart (section 9).
    """)
    return


@app.cell
def _(link_stats, nx, quiet):
    # Looser than the notebook's fdr_cutoff, so the largest component has enough links
    # to be worth drawing. The figure labels this number rather than fdr_cutoff.
    graph_fdr_cutoff = 0.1

    # One node per gene, one directed edge per significant link, pointing from the
    # knockdown to the gene whose variability moved.
    significant_links = link_stats[link_stats.FDR < graph_fdr_cutoff].assign(mu_quiet=quiet)

    link_graph = nx.DiGraph()
    for _link in significant_links.itertuples():
        link_graph.add_edge(_link.KO_gene, _link.gene, effect_size=_link.effect_size,
                            mu_quiet=_link.mu_quiet)

    # Most hits are one knockdown acting on one gene, so the graph is dominated by
    # isolated pairs that show no structure. Only the largest connected component is
    # drawn; the title says how much of the hit list that leaves out.
    _largest = max(nx.weakly_connected_components(link_graph), key=len)
    link_graph = link_graph.subgraph(_largest).copy()

    ko_nodes = [node for node in link_graph if link_graph.out_degree(node) > 0]
    target_nodes = [node for node in link_graph if link_graph.out_degree(node) == 0]
    return (
        graph_fdr_cutoff,
        ko_nodes,
        link_graph,
        significant_links,
        target_nodes,
    )


@app.cell
def _(np):
    def fan_layout(graph, ko_nodes, target_nodes, ko_radius=(0.35, 0.72)):
        '''Targets evenly around a circle, grouped by knockdown, each knockdown
        inside its own wedge.

        A spring layout of a hub-and-spoke component stacks the hubs on top of one
        another and routes every arrow through the middle. Here a knockdown sits at
        the mean angle of the targets it hits, at a radius that shrinks as its fan
        grows, so the big hubs are central and a knockdown with one target sits
        beside it.
        '''
        out_degree = {ko: graph.out_degree(ko) for ko in ko_nodes}
        widest_fan = max(out_degree.values())

        # Targets ordered so that one knockdown's targets are contiguous on the ring,
        # which is what keeps the arrows from crossing the figure.
        ko_order = {ko: rank for rank, ko in
                    enumerate(sorted(ko_nodes, key=lambda ko: -out_degree[ko]))}
        ring = sorted(target_nodes,
                      key=lambda target: (min(ko_order.get(source, len(ko_order))
                                              for source in graph.predecessors(target)),
                                          target))
        angles = {node: 2 * np.pi * i / len(ring) for i, node in enumerate(ring)}
        positions = {node: np.array([np.cos(angle), np.sin(angle)])
                     for node, angle in angles.items()}

        inner, outer = ko_radius
        for ko in ko_nodes:
            own = [angles[target] for target in graph.successors(ko) if target in angles]
            # Circular mean, so a fan straddling angle 0 is not placed opposite itself.
            mean_angle = (np.arctan2(np.mean(np.sin(own)), np.mean(np.cos(own)))
                          if own else 0.0)
            spread = (out_degree[ko] - 1) / max(widest_fan - 1, 1)
            radius = outer + (inner - outer) * spread
            positions[ko] = radius * np.array([np.cos(mean_angle), np.sin(mean_angle)])
        return positions

    return (fan_layout,)


@app.cell
def _(
    down_color,
    fan_layout,
    graph_fdr_cutoff,
    ko_nodes,
    link_graph,
    nbu,
    np,
    nx,
    plt,
    significant_links,
    target_nodes,
    up_color,
):
    _positions = fan_layout(link_graph, ko_nodes, target_nodes)
    _edges = list(link_graph.edges())
    _effects = np.array([link_graph.edges[_e]['effect_size'] for _e in _edges])
    _quiet_edge = np.array([link_graph.edges[_e]['mu_quiet'] for _e in _edges])

    # Both width and head size read the same magnitude, so a strong link is thick and
    # sharply tipped rather than one or the other.
    _relative = np.abs(_effects) / np.abs(_effects).max()
    _widths = 0.3 + 1.1 * _relative
    _arrow_sizes = [3 + 5 * _r for _r in _relative]

    # Labels pushed radially outward from the centre of the layout, so a hub's label
    # lands clear of the arrows fanning out beneath it.
    _centre = np.mean(list(_positions.values()), axis=0)
    _label_positions = {}
    for _node, _xy in _positions.items():
        _offset = _xy - _centre
        _distance = np.linalg.norm(_offset)
        _label_positions[_node] = (_xy + 0.19 * _offset / _distance if _distance > 1e-9
                                   else _xy)

    with plt.rc_context(nbu.PANEL_RC):
        # Axes placed by hand: constrained layout clips the title and legend of an
        # equal-aspect axes this narrow. The fractions make it 1.76 in square.
        _fig = plt.figure(figsize=(nbu.panel_width(1), 2.3))
        _ax = _fig.add_axes([0.06, 0.12, 0.88, 0.765])
        _node_size = 12
        nx.draw_networkx_edges(
            link_graph, _positions, ax=_ax, edgelist=_edges, node_size=_node_size,
            width=_widths, arrowsize=_arrow_sizes, arrowstyle='-|>',
            edge_color=[up_color if _e > 0 else down_color for _e in _effects],
            style='solid',
            connectionstyle='arc3,rad=0.06', alpha=0.85,
        )
        nx.draw_networkx_nodes(link_graph, _positions, ax=_ax, nodelist=ko_nodes,
                               node_size=_node_size, node_shape='s', node_color='#4d4d4d')
        nx.draw_networkx_nodes(link_graph, _positions, ax=_ax, nodelist=target_nodes,
                               node_size=_node_size, node_shape='o', node_color='#d9d9d9',
                               edgecolors='#4d4d4d', linewidths=0.3)
        nx.draw_networkx_labels(link_graph, _label_positions, ax=_ax, font_size=5, clip_on=False,
                                font_family=nbu.PANEL_RC['font.sans-serif'][0],
                                bbox=dict(boxstyle='square,pad=0.05', fc='white', ec='none',
                                          alpha=0.7))

        _legend_handles = [
            plt.Line2D([], [], color=up_color, lw=1.2, label='Raises variability'),
            plt.Line2D([], [], color=down_color, lw=1.2, label='Lowers variability'),
            plt.Line2D([], [], color='none', marker='s', markerfacecolor='#4d4d4d',
                       markeredgecolor='none', markersize=3, label='Knockdown'),
            plt.Line2D([], [], color='none', marker='o', markerfacecolor='#d9d9d9',
                       markeredgecolor='#4d4d4d', markeredgewidth=0.3, markersize=3,
                       label='Target gene'),
        ]
        # Below the graph: the layout keeps equal aspect, so a one-column panel has height
        # to spare and no width.
        _ax.legend(handles=_legend_handles, loc='upper center', bbox_to_anchor=(0.5, 0.0),
                   ncol=2, columnspacing=0.8)
        _ax.set_title(f'{len(_edges):,} of {len(significant_links):,} links at FDR < '
                      f'{graph_fdr_cutoff}:\nthe largest connected group, ringed in e')
        # Equal aspect: the layout keeps its proportions whatever box it ends up in, rather
        # than being squashed to fill one.
        _ax.set_aspect('equal')
        # The targets sit on a unit circle; the rest is room for their labels.
        _ax.set_xlim(-1.28, 1.28)
        _ax.set_ylim(-1.28, 1.28)
        _ax.set_axis_off()
        _fig.savefig('../figures/main/perturb_link_network.pdf')
    _fig
    return


if __name__ == "__main__":
    app.run()
