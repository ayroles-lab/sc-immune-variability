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
    Characterizes transcriptional variability (`v = log(burst size) − log(burst frequency)`) across all genes with a reliable estimate in healthy individuals, including burst parameter distributions, GO/TF enrichment, evolutionary constraint, and gene-set overlays.
    """)
    return


@app.cell
def _():
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    from tqdm import tqdm
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    import scipy.stats
    from scipy.stats import false_discovery_control
    from sklearn.linear_model import ElasticNetCV
    from sklearn.model_selection import cross_val_predict, KFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import r2_score
    import os
    import re
    import gseapy
    import warnings
    from adjustText import adjust_text

    import notebook_utils as nbu

    return (
        adjust_text,
        false_discovery_control,
        gseapy,
        nbu,
        np,
        os,
        pd,
        plt,
        re,
        scipy,
        smf,
        sns,
        tqdm,
    )


@app.cell
def _(os):
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    return


@app.cell
def _(np, plt):
    np.random.seed(0)
    plt.rcParams['font.sans-serif'] = 'Noto Sans'
    return


@app.cell(hide_code=True)
def _(mo):
    # [[sec:04.data-loading]] Data Loading
    mo.md(r"""
    ## Data Loading
    """)
    return


@app.cell
def _(np, pd):
    v_estimates = pd.read_parquet('../../data/v_estimates.parquet')
    v_estimates = v_estimates[v_estimates.disease=='Healthy']
    v_estimates = v_estimates[
        v_estimates.Dataset.isin([
            'AIDA',
            '1K1K',
            'ImmOfAging',
            'HIHA',
            'CIMA',
        ])
    ]

    # b = burst size = exp((log_mu + v) / 2); k = burst frequency = exp((log_mu - v) / 2)
    v_estimates['b'] = np.exp((v_estimates['log_mu']+v_estimates['v'])/2)
    v_estimates['k'] = np.exp((v_estimates['log_mu']-v_estimates['v'])/2)
    return (v_estimates,)


@app.cell
def _(v_estimates):
    # A gene must be estimated in this many of the five healthy atlases, so that its
    # consensus rank is not one atlas's ranking.
    min_atlases_per_gene = 4
    # Genes and individuals with this many surviving estimates or fewer are dropped:
    # too few ranks to place them.
    gene_estimate_floor = 250
    individual_estimate_floor = 100

    v_estimates_healthy = v_estimates[~v_estimates.gene.str.startswith('RP')]
    #other ribosomal genes not starting with RPS or RPL
    v_estimates_healthy = v_estimates_healthy[~v_estimates_healthy.gene.isin(['FAU', 'UBA52', 'RACK1', 'NACA'])]

    _vcs = v_estimates_healthy[['gene', 'Dataset']].value_counts().reset_index().gene.value_counts()
    _valid_genes = _vcs.index[_vcs >= min_atlases_per_gene]
    v_estimates_healthy = v_estimates_healthy[v_estimates_healthy.gene.isin(_valid_genes)]
    _valid_genes = v_estimates_healthy.gene.value_counts().index[v_estimates_healthy.gene.value_counts() > gene_estimate_floor]
    v_estimates_healthy = v_estimates_healthy[v_estimates_healthy.gene.isin(_valid_genes)]
    _valid_samples = v_estimates_healthy.SampleID.value_counts().index[v_estimates_healthy.SampleID.value_counts() > individual_estimate_floor]
    v_estimates_healthy = v_estimates_healthy[v_estimates_healthy.SampleID.isin(_valid_samples)]
    return (
        gene_estimate_floor,
        individual_estimate_floor,
        min_atlases_per_gene,
        v_estimates_healthy,
    )


@app.cell(hide_code=True)
def _(mo):
    # [[sec:04.parameter-space]] Parameter Space
    mo.md(r"""
    ## Parameter Space

    Joint distribution of burst size (`b`) and burst frequency (`k`) across all observations. High-`v` genes appear in the lower-right (large bursts, rare); low-`v` genes in the upper-left (small bursts, frequent).
    """)
    return


@app.cell
def _(v_estimates_healthy):
    # 1 M points render the joint plot density faithfully without overwhelming memory
    v_subsample = v_estimates_healthy.sample(n=1000000, random_state=0)
    return (v_subsample,)


@app.cell
def _(plt, sns, v_subsample):
    _g = sns.jointplot(v_subsample, x='b', y='k', kind='hex', xlim=[2, 50.0], ylim=[0.05, 10.0], xscale='log', yscale='log', gridsize=(108, 80), height=4, marginal_kws=dict(color='k'))
    plt.xlabel('Burst size', fontsize=16)
    plt.ylabel('Burst frequency', fontsize=16)
    plt.savefig('../figures/supplementary/b_k_density.pdf', format='pdf', transparent=True, bbox_inches='tight')
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    # [[sec:04.gene-variability-rankings]] Gene Variability Rankings
    mo.md(r"""
    ## Gene Variability Rankings

    Within each sample and cell type, genes are ranked by `v` and the rank is normalized to `[0, 1]`. Ranking within a cell type keeps differences in baseline `v` between cell types out of a gene's rank. Per-gene average ranks are then averaged across datasets to yield a single robust variability rank per gene.
    """)
    return


@app.cell
def _(np, pd, tqdm, v_estimates_healthy):
    gene_rankings = {d: {} for d in v_estimates_healthy.Dataset.unique()}
    all_genes = set()
    # Genes are ranked within each (individual, cell type), not across all of an
    # individual's estimates: baseline v differs between cell types (and with each cell
    # type's cell count), so a pooled rank would depend on which cell types a gene was
    # estimated in.
    for (_s, _ct), sample in tqdm(v_estimates_healthy.groupby(['SampleID', 'cell_type'], sort=False)):
        d = sample.Dataset.iloc[0]
        sample = sample.sort_values('v')
        _ranking = np.linspace(0, 1, len(sample) + 2)[1:-1]
        for _g, r in zip(sample.gene, _ranking):
            if _g in gene_rankings[d].keys():
                gene_rankings[d][_g].append(r)
            else:
                gene_rankings[d][_g] = [r]
            all_genes.add(_g)
    # Two pseudo-observations at each end of (0, 1) shrink sparsely observed genes toward
    # the middle; well-observed genes barely move.
    rank_pseudo_observations = [0, 0, 1, 1]
    _gs = []
    avg_ranks = []
    std_ranks = []
    ns = []
    ds = v_estimates_healthy.Dataset.unique()
    _atlas_ranks = []  # per gene, {atlas: that atlas's mean rank}, for Table S2
    for _g in tqdm(list(all_genes)):
        dataset_averages = []
        dataset_stds = []
        n_obs = []
        _gene_atlas_ranks = {}
        for dataset in ds:
            if _g in gene_rankings[dataset].keys():
                dataset_averages.append(np.mean(gene_rankings[dataset][_g] + rank_pseudo_observations))
                _gene_atlas_ranks[dataset] = dataset_averages[-1]
                dataset_stds.append(np.std(gene_rankings[dataset][_g]))
                n_obs.append(len(gene_rankings[dataset][_g]))
        _gs.append(_g)
        avg_ranks.append(np.mean(dataset_averages))
        std_ranks.append(np.mean(dataset_stds))
        ns.append(np.sum(n_obs))
        _atlas_ranks.append(_gene_atlas_ranks)
    avg_rank_df = pd.DataFrame({'gene': _gs, 'avg_rank': avg_ranks,'std_rank':std_ranks, 'n': ns}).sort_values('avg_rank')
    atlas_rank_df = pd.DataFrame(_atlas_ranks, index=_gs)
    v_estimates_healthy.index = range(len(v_estimates_healthy))
    return atlas_rank_df, avg_rank_df


@app.cell
def _(avg_rank_df, np, pd):
    # Every gene the Results text names, so each claim about a gene has a label to point at
    results_named_genes = ['IFI27', 'CXCL2', 'CXCL3', 'EREG', 'C1QA', 'C1QB',
                           'EEF1B2', 'EEF1D', 'EEF1G', 'PFDN5', 'HNRNPA1']
    # Labels come from the 5% of genes at each end of the ranking
    end_frac = 0.05

    def _consistency_front(end_genes, extremity):
        # Genes that no other gene beats on both extremity and consistency (lower SD):
        # walking from the most extreme gene inward, keep each gene whose SD is below
        # that of every more extreme gene.
        _ordered = end_genes.assign(extremity=extremity).sort_values('extremity', ascending=False)
        _lowest_sd_so_far = _ordered.std_rank.cummin().shift(fill_value=np.inf)
        return _ordered[_ordered.std_rank < _lowest_sd_so_far]

    _n_end = round(end_frac * len(avg_rank_df))
    _low_end = avg_rank_df.nsmallest(_n_end, 'avg_rank')
    _high_end = avg_rank_df.nlargest(_n_end, 'avg_rank')
    low_v_labeled = pd.concat([
        _consistency_front(_low_end, -_low_end.avg_rank),
        _low_end[_low_end.gene.isin(results_named_genes)],
    ]).drop_duplicates(subset='gene')
    high_v_labeled = pd.concat([
        _consistency_front(_high_end, _high_end.avg_rank),
        _high_end[_high_end.gene.isin(results_named_genes)],
    ]).drop_duplicates(subset='gene')
    # A named gene that has left the ends of the ranking would silently lose its label
    _unlabeled = set(results_named_genes) - set(low_v_labeled.gene) - set(high_v_labeled.gene)
    if _unlabeled:
        raise ValueError(f'Results-named genes outside the ends of the ranking: {_unlabeled}')
    return high_v_labeled, low_v_labeled


@app.cell
def _(avg_rank_df, high_v_labeled, low_v_labeled, nbu, np, plt):
    def _spread_log(values, min_gap):
        # Each label at its own gene's height, pushed apart in log space only as far as
        # needed to clear its neighbour, so leader lines stay short and never cross
        _logs = np.log10(values)
        _placed = _logs.copy()
        for _i in range(1, len(_placed)):
            _placed[_i] = max(_placed[_i], _placed[_i - 1] + min_gap)
        return 10 ** (_placed - (_placed.mean() - _logs.mean()))

    with plt.rc_context(nbu.PANEL_RC):
        _fig, _ax = plt.subplots(figsize=(2.15, 1.95), layout='constrained')
        _ax.scatter(avg_rank_df.avg_rank, avg_rank_df.std_rank, s=0.5, color='0.65',
                    linewidths=0, rasterized=True)
        _ax.set_yscale('log')
        # Inverted, so the most consistently ranked genes sit at the top
        _ax.set_ylim(avg_rank_df.std_rank.max() * 1.1, avg_rank_df.std_rank.min() / 1.3)
        _ax.set_xlim(-0.03, 1.03)
        for _genes, _color, _label_x, _ha, _relpos in [
                (low_v_labeled, '#3b4cc0', 0.22, 'left', (0, 0.5)),
                (high_v_labeled, '#b40426', 0.8, 'right', (1, 0.5))]:
            _ax.scatter(_genes.avg_rank, _genes.std_rank, s=3, color=_color, linewidths=0,
                        zorder=3)
            _genes = _genes.sort_values('std_rank')
            # 0.11 decades is one 5 pt line at this panel's height
            _label_ys = _spread_log(_genes.std_rank.to_numpy(), min_gap=0.11)
            for _row, _label_y in zip(_genes.itertuples(), _label_ys):
                _ax.annotate(_row.gene, xy=(_row.avg_rank, _row.std_rank),
                             xytext=(_label_x, _label_y), ha=_ha, va='center', fontsize=5,
                             color=_color,
                             arrowprops=dict(arrowstyle='-', color=_color, lw=0.3, alpha=0.7,
                                             relpos=_relpos, shrinkA=1, shrinkB=1.5))
        _ax.set_xlabel('Mean variability rank across datasets')
        _ax.set_ylabel('SD of variability rank')
        _fig.savefig('../figures/main/healthy_v_genes.pdf', transparent=True)
    plt.show()
    return


@app.cell
def _(avg_rank_df, v_estimates_healthy):
    # Initialize predictor_df with avg_rank and gene-level median expression.
    # Each subsequent factor section adds its columns directly.
    gene_mean_expr = v_estimates_healthy.groupby('gene')['log_mu'].median().reset_index().rename(columns={'log_mu': 'mean_expr'})
    predictor_df = avg_rank_df[['gene', 'avg_rank']].merge(gene_mean_expr, on='gene', how='left')
    return (gene_mean_expr,)


@app.cell(hide_code=True)
def _(mo):
    # [[sec:04.dataset-concordance]] Dataset Concordance
    mo.md(r"""
    ## Dataset Concordance

    Scatter plots of gene variability rankings for random (gene, individual 1, individual 2) pairs, comparing within-dataset (same cohort) versus between-dataset (different cohorts) concordance.
    """)
    return


@app.cell
def _(np, scipy, tqdm, v_estimates_healthy):
    # Median v across cell types gives one variability value per gene per sample
    sample_gene_v = (
        v_estimates_healthy
        .groupby(['SampleID', 'gene'])['v']
        .median()
        .unstack(fill_value=np.nan)
    )
    sample_dataset = v_estimates_healthy.groupby('SampleID')['Dataset'].first()

    # Keep full matrix with NaN — rankings are computed per pair over shared genes only
    all_ids = sample_gene_v.index.values
    mat = sample_gene_v.values  # shape (n_individuals, n_genes)

    ds_labels = sample_dataset[all_ids].values
    unique_ds = np.unique(ds_labels)
    n_indivs = len(all_ids)
    ds_to_idx = {ds: np.where(ds_labels == ds)[0] for ds in unique_ds}

    # Normalize each dataset's mean and SD to the grand mean/SD so that
    # between-dataset pairs are not spread by cohort-level v offsets or scale.
    grand_mean = np.nanmean(mat)
    grand_std = np.nanstd(mat)
    mat_norm = mat.copy()
    for _ds, _idx in ds_to_idx.items():
        _ds_mean = np.nanmean(mat[_idx])
        _ds_std = np.nanstd(mat[_idx])
        mat_norm[_idx] = (mat[_idx] - _ds_mean) / _ds_std * grand_std + grand_mean

    # Sample random (gene, individual1, individual2) triples for within- and between-dataset.
    # For each pair, rank the sampled gene against all genes measured in both individuals.
    n_pairs = 50_000
    rng = np.random.default_rng(0)

    within_rank1, within_rank2 = [], []
    between_rank1, between_rank2 = [], []

    def _sample_ranks(i, j):
        shared = np.where(~np.isnan(mat[i]) & ~np.isnan(mat[j]))[0]
        if len(shared) == 0:
            return None
        g_local = rng.integers(len(shared))
        r1 = scipy.stats.rankdata(mat[i, shared])[g_local] / len(shared)
        r2 = scipy.stats.rankdata(mat[j, shared])[g_local] / len(shared)
        v1 = mat_norm[i, shared][g_local]
        v2 = mat_norm[j, shared][g_local]
        return r1, r2, v1, v2

    within_v1, within_v2 = [], []
    between_v1, between_v2 = [], []

    for _i in tqdm(rng.integers(n_indivs, size=n_pairs)):
        _ds = ds_labels[_i]
        _same = ds_to_idx[_ds]
        _same = _same[_same != _i]
        _diff = np.concatenate([ds_to_idx[d] for d in unique_ds if d != _ds])
        if len(_same) > 0:
            _result = _sample_ranks(_i, rng.choice(_same))
            if _result:
                within_rank1.append(_result[0])
                within_rank2.append(_result[1])
                within_v1.append(_result[2])
                within_v2.append(_result[3])
        if len(_diff) > 0:
            _result = _sample_ranks(_i, rng.choice(_diff))
            if _result:
                between_rank1.append(_result[0])
                between_rank2.append(_result[1])
                between_v1.append(_result[2])
                between_v2.append(_result[3])

    within_rank1 = np.array(within_rank1)
    within_rank2 = np.array(within_rank2)
    between_rank1 = np.array(between_rank1)
    between_rank2 = np.array(between_rank2)
    within_v1 = np.array(within_v1)
    within_v2 = np.array(within_v2)
    between_v1 = np.array(between_v1)
    between_v2 = np.array(between_v2)
    return between_rank1, between_rank2, within_rank1, within_rank2


@app.cell
def _(
    between_rank1,
    between_rank2,
    nbu,
    plt,
    scipy,
    within_rank1,
    within_rank2,
):
    _fig, _axes = plt.subplots(1, 2, figsize=(8, 4), sharex=True, sharey=True)

    _within_r = scipy.stats.spearmanr(within_rank1, within_rank2).statistic
    _between_r = scipy.stats.spearmanr(between_rank1, between_rank2).statistic
    nbu.record_value('individual_rank_rho_same_atlas', _within_r, fmt='{:.2f}',
                     note='Spearman rho of gene variability ranks between two random '
                          'individuals of the same healthy atlas')
    nbu.record_value('individual_rank_rho_different_atlas', _between_r, fmt='{:.2f}',
                     note='Spearman rho of gene variability ranks between two random '
                          'individuals of different healthy atlases')

    for _ax, _x, _y, _r, _title in zip(
        _axes,
        [within_rank1, between_rank1],
        [within_rank2, between_rank2],
        [_within_r, _between_r],
        ['Within-dataset', 'Between-dataset'],
    ):
        _ax.scatter(_x, _y, s=4, alpha=0.06, linewidths=0, color='#5B3A8E')
        _ax.plot([0, 1], [0, 1], 'k--', linewidth=2, alpha=0.5)
        _ax.set_title(_title)
        _ax.set_xlabel('Gene variability rank\n(individual 1)')
        _ax.text(0.05, 0.93, f'r = {_r:.2f}', transform=_ax.transAxes, fontsize=9)

    _axes[0].set_ylabel('Gene variability rank\n(individual 2)')
    _axes[0].spines['top'].set_visible(False)
    _axes[0].spines['right'].set_visible(False)
    _axes[1].spines['top'].set_visible(False)
    _axes[1].spines['right'].set_visible(False)
    plt.xlim(0,1)
    plt.ylim(0,1)
    _fig.tight_layout()
    plt.savefig('../figures/supplementary/dataset_concordance_relative.pdf', format='pdf', bbox_inches='tight')
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    # [[sec:04.cell-type-concordance]] Cell Type Concordance
    mo.md(r"""
    ## Cell Type Concordance

    Do different cell types rank genes by variability in the same order? Each (atlas, cell type) gets a rank profile: every gene's mean rank over individuals. Profiles are correlated (Spearman) between cell types, separately for profiles from the same atlas and from different atlases.

    Individuals are split at random into two halves, and a profile from one half is only ever compared with a profile from the other. Two cell types from the same individuals would otherwise share donor effects, and the diagonal (one cell type against itself) would be 1 by construction rather than the ceiling that sampling noise allows. The correlations do not condition on mean expression.
    """)
    return


@app.cell
def _(np, pd, v_estimates_healthy):
    # Fewer individuals than this in a half make a gene's mean rank too noisy to compare
    min_individuals_per_half = 10

    _sample_ids = v_estimates_healthy.SampleID.unique()
    _half_of_sample = pd.Series(
        np.random.default_rng(0).permutation(len(_sample_ids)) % 2, index=_sample_ids)

    # A function, because marimo keeps a cell's variables alive and these tables have a
    # row per estimate: only the small profiles should outlive the cell
    def _rank_profiles(estimates):
        # Same rank as the consensus ranking: within one individual's cell type, on (0, 1)
        v_by_sample = estimates.groupby(['SampleID', 'cell_type'], observed=True)['v']
        ranks = estimates[['Dataset', 'cell_type', 'gene']].assign(
            variability_rank=v_by_sample.rank() / (v_by_sample.transform('size') + 1),
            half=estimates.SampleID.astype(str).map(_half_of_sample),
        )
        profiles = (
            ranks.groupby(['half', 'Dataset', 'cell_type', 'gene'], observed=True)
            ['variability_rank'].agg(['mean', 'size'])
        )
        return profiles[profiles['size'] >= min_individuals_per_half]['mean']

    _profiles = _rank_profiles(v_estimates_healthy)
    # Per half, a gene x (atlas, cell type) table of mean ranks
    half_profiles = [
        _profiles.loc[_half].unstack(['Dataset', 'cell_type']) for _half in (0, 1)]
    return (half_profiles,)


@app.cell
def _(half_profiles, nbu, np, pd):
    # A correlation over fewer shared genes than this is dropped
    min_shared_genes = 200

    _rows = []
    for _atlas_a, _cell_type_a in half_profiles[0].columns:
        for _atlas_b, _cell_type_b in half_profiles[1].columns:
            _shared = pd.concat(
                [half_profiles[0][(_atlas_a, _cell_type_a)],
                 half_profiles[1][(_atlas_b, _cell_type_b)]], axis=1).dropna()
            if len(_shared) < min_shared_genes:
                continue
            _rho = _shared.iloc[:, 0].corr(_shared.iloc[:, 1], method='spearman')
            _rows.append((_atlas_a == _atlas_b, _cell_type_a, _cell_type_b, _rho))
            # Which half a cell type came from is arbitrary, so each comparison counts
            # for both orders of the pair and the heatmap is symmetric
            if _cell_type_a != _cell_type_b:
                _rows.append((_atlas_a == _atlas_b, _cell_type_b, _cell_type_a, _rho))
    _comparisons = pd.DataFrame(
        _rows, columns=['same_atlas', 'cell_type_a', 'cell_type_b', 'rho'])

    _cell_types = pd.read_csv('../../data/palette/palette.csv').cell_type
    cell_type_rho = {}
    for _same_atlas in (True, False):
        _matrix = (
            _comparisons[_comparisons.same_atlas == _same_atlas]
            .groupby(['cell_type_a', 'cell_type_b'])['rho'].median()
            .unstack().reindex(index=_cell_types, columns=_cell_types)
        )
        if _matrix.isna().any(axis=None):
            raise ValueError(f'Cell type pairs with no comparison (same_atlas={_same_atlas})')
        cell_type_rho[_same_atlas] = _matrix

    # The median over the heatmap's 36 distinct pairs, so each pair counts once however
    # many atlases could compare it
    _pairs = np.triu_indices(len(_cell_types), k=1)
    nbu.record_value('cell_type_rank_rho_same_atlas',
                     np.median(cell_type_rho[True].to_numpy()[_pairs]), fmt='{:.2f}',
                     note='Median Spearman rho of variability ranks over pairs of different '
                          'cell types, same atlas, disjoint individuals')
    nbu.record_value('cell_type_rank_rho_different_atlas',
                     np.median(cell_type_rho[False].to_numpy()[_pairs]), fmt='{:.2f}',
                     note='Median Spearman rho of variability ranks over pairs of different '
                          'cell types, different atlases')
    return (cell_type_rho,)


@app.cell
def _(cell_type_rho, nbu, plt, sns):
    with plt.rc_context(nbu.PANEL_RC):
        _fig, _axes = plt.subplots(1, 2, figsize=(nbu.panel_width(3), 3.3), sharey=True,
                                   layout='constrained')
        # One color scale for both panels, so they can be compared by eye
        _lowest_rho = min(_matrix.min(axis=None) for _matrix in cell_type_rho.values())
        for _ax, _same_atlas, _title in zip(
                _axes, (True, False), ('Same atlas', 'Different atlases')):
            sns.heatmap(cell_type_rho[_same_atlas], ax=_ax, vmin=_lowest_rho, vmax=1,
                        cmap='Purples', annot=True, fmt='.2f', annot_kws={'size': 5},
                        square=True, linewidths=0.4, cbar=False)
            _ax.set_title(_title)
            _ax.set_xlabel('')
            _ax.set_ylabel('')
            _ax.tick_params(length=0)
        _fig.colorbar(_axes[0].collections[0], ax=_axes, shrink=0.6, pad=0.01,
                      label='Spearman ρ of variability ranks')
        plt.savefig('../figures/supplementary/cell_type_rank_concordance.pdf')
        plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    # [[sec:04.go-enrichment-analysis]] GO Enrichment Analysis
    mo.md(r"""
    ## GO Enrichment Analysis

    GSEA using GO Biological Process 2025 gene sets, ranked by average variability rank. Terms at the top of the ranked list are enriched for high-`v` genes; terms at the bottom for low-`v` genes.

    Every GSEA in this notebook runs through `nbu.two_step_prerank`, which prices
    out the clearly null gene sets with a cheap permutation screen before spending
    the full permutation budget on the candidates.
    """)
    return


@app.cell
def _(gseapy):
    # Fetched once as a dict so both GO analyses score identical gene sets and the
    # two-step screen can subset it without re-downloading.
    go_lib = gseapy.get_library('GO_Biological_Process_2025', organism='human')
    return (go_lib,)


@app.cell
def _(avg_rank_df, go_lib, nbu):
    n_p_final = 10_000    # precise tail estimate, candidates only
    # GO terms scored, by size. 15 is gseapy's default minimum, made explicit; above 100
    # genes a term is too broad to say what a ranking is enriched for.
    go_min_set_size = 15
    go_max_set_size = 100

    gsea_res = nbu.two_step_prerank(
        rnk=avg_rank_df[['gene', 'avg_rank']],
        gene_sets=go_lib,
        n_p_final=n_p_final,
        min_size=go_min_set_size,
        max_size=go_max_set_size,
    )
    gsea_res['GO_ID'] = gsea_res.index.str.split('_').str[-1]
    genes_per_term = gsea_res[['matched_genes']]
    gsea_res = gsea_res[['GO_ID', 'es', 'nes', 'pval', 'fdr']]
    return go_max_set_size, go_min_set_size, genes_per_term, gsea_res, n_p_final


@app.cell
def _(
    atlas_rank_df,
    avg_rank_df,
    gene_estimate_floor,
    gene_mean_expr,
    genes_per_term,
    go_max_set_size,
    go_min_set_size,
    gsea_res,
    individual_estimate_floor,
    min_atlases_per_gene,
    n_p_final,
    nbu,
):
    # Table S2. Explicit column lists, because a later cell adds a 'label' column to
    # gsea_res in place.
    _atlases = sorted(atlas_rank_df.columns)
    _ranking = (
        avg_rank_df[['gene', 'avg_rank', 'std_rank', 'n']]
        .merge(atlas_rank_df[_atlases].add_prefix('rank_'), left_on='gene', right_index=True)
        .merge(gene_mean_expr.rename(columns={'mean_expr': 'median_log_mu'}), on='gene',
               how='left')
        .sort_values('avg_rank', ascending=False)
    )
    _ranking_notes = {
        'gene': 'Gene symbol',
        'avg_rank': 'Consensus variability rank: the mean of rank_<atlas> over the atlases '
                    'that ranked the gene, each weighted equally (0 = least variable, '
                    '1 = most variable)',
        'std_rank': 'Mean over atlases of the standard deviation of the gene\'s ranks within '
                    'that atlas, across individuals and cell types (no pseudo-observations)',
        'n': 'Number of (individual, cell type) ranks behind the consensus, all atlases',
        'median_log_mu': 'Median log mean expression (log_mu) over the gene\'s healthy '
                         'estimates. The ranking does not condition on it, and v falls as '
                         'log_mu rises, so the low-rank end is also the high-expression end',
        **{f'rank_{_atlas}': f'Mean rank in {_atlas}, shrunk towards 0.5 by four '
                             f'pseudo-observations (0, 0, 1, 1); blank where the gene was '
                             f'not ranked in that atlas' for _atlas in _atlases},
    }
    _gsea = (
        gsea_res[['GO_ID', 'es', 'nes', 'pval', 'fdr']]
        .join(genes_per_term)
        .rename(columns={'GO_ID': 'term'})
        .astype({'es': float, 'nes': float, 'pval': float, 'fdr': float})
        .sort_values('pval')
    )
    _gsea_notes = {
        'term': 'GO Biological Process 2025 term, with its GO id',
        'es': 'Enrichment score',
        'nes': 'Normalized enrichment score; positive = enriched among more variable genes',
        'pval': f'Gene-permutation p-value ({n_p_final:,} permutations for terms that pass '
                f'a 1,000-permutation screen at p <= 0.05; zero p-values floored at '
                f'1/(permutations + 1))',
        'fdr': 'Benjamini-Hochberg FDR over all terms tested',
        'matched_genes': 'Genes of the term present in the ranking, separated by ;',
    }
    nbu.write_table('../tables/TableS2_healthy_variability.xlsx', {
        'Gene ranking': (
            _ranking,
            'Consensus ranking of genes by cell-to-cell variability (v = log burst size - '
            'log burst frequency) in healthy individuals of the five healthy atlases. Within '
            'each individual and cell type, genes are ranked by v and the ranks are scaled '
            'to (0, 1), so a gene contributes one rank per cell type in which it was '
            'estimated. Excluded beforehand: every gene whose symbol starts with RP, '
            f'and FAU, UBA52, RACK1 and NACA (ribosomal); genes estimated in fewer than '
            f'{min_atlases_per_gene} atlases or in {gene_estimate_floor} or fewer (individual, '
            f'cell type) pairs; and individuals with {individual_estimate_floor} or fewer '
            f'estimates.',
            _ranking_notes),
        'GSEA': (
            _gsea,
            f'Preranked GSEA of GO Biological Process terms ({go_min_set_size} to '
            f'{go_max_set_size} genes) on the '
            'consensus variability rank (avg_rank in the Gene ranking sheet).',
            _gsea_notes),
    })
    return


@app.cell
def _(gsea_res):
    gsea_res['label'] = gsea_res["GO_ID"].str.split(" ").str[:-1].str.join(' ')
    return


@app.cell
def _(gsea_res, nbu, pd, plt):
    gsea_res_top = pd.concat([gsea_res.sort_values('nes')[:8], gsea_res.sort_values('nes')[-8:]]).copy()
    # Wrapped only past 55 characters: the panel spans two columns, so most names fit on a line
    gsea_res_top['wrapped_label'] = gsea_res_top['label'].apply(nbu.sentence_case).apply(nbu.wrap_label, max_len=55)
    with plt.rc_context(nbu.PANEL_RC):
        _fig, _ax = plt.subplots(figsize=(nbu.panel_width(2), 2.35), layout='constrained')
        nbu.diverging_bar_panel(_ax, gsea_res_top['wrapped_label'], gsea_res_top['nes'],
                                gsea_res_top['fdr'], 'Less variable gene sets',
                                'More variable gene sets', xlim=4.5, key=True)
        # Named for the analysis, not just 'gsea': 08 writes its own GSEA panel and the
        # two used to collide on one file.
        _fig.savefig('../figures/main/healthy_gsea.pdf', transparent=True)
    plt.show()
    return


@app.cell
def _(genes_per_term, nbu, plt, sns, v_estimates_healthy):
    gene_median_v = v_estimates_healthy.reset_index(drop=True).groupby('gene').median(numeric_only=True)
    gene_median_v = gene_median_v.reset_index()
    gene_median_v['term'] = 'Background'
    _term = 'Oxidative Phosphorylation (GO:0006119)'
    _gs = genes_per_term.loc[_term].matched_genes.split(';')
    gene_median_v.loc[gene_median_v['gene'].isin(_gs), 'term'] = 'Oxidative Phosphorylation\n(GO:0006119)'
    _term = 'Antimicrobial Humoral Response (GO:0019730)'
    _gs = genes_per_term.loc[_term].matched_genes.split(';')
    gene_median_v.loc[gene_median_v['gene'].isin(_gs), 'term'] = 'Antimicrobial Humoral Response\n(GO:0019730)'
    with plt.rc_context(nbu.PANEL_RC):
        _fig, _ax = plt.subplots(figsize=(1.3, 1.95), layout='constrained')
        sns.boxplot(gene_median_v, y='v', x='term', hue='term', palette=['Grey', 'Purple', 'DarkBlue'],
                    order=['Oxidative Phosphorylation\n(GO:0006119)', 'Background',
                           'Antimicrobial Humoral Response\n(GO:0019730)'],
                    legend=False, showfliers=False, linewidth=0.6, ax=_ax)
        _ax.set_xticks(_ax.get_xticks(), ['Oxidative\nphosphorylation', 'Background',
                                          'Antimicrobial\nhumoral response'],
                       rotation=35, ha='right', rotation_mode='anchor')
        _ax.set_xlabel('GO term')
        _ax.set_ylabel('Median variability (v)')
        _fig.savefig('../figures/main/term_v_estimates.pdf', transparent=True)
    plt.show()
    return


@app.cell
def _(mo):
    # [[sec:04.promoter-motif-enrichment]] Promoter Motif Enrichment
    mo.md(r"""
    ### Promoter Motif Enrichment

    GSEA of the average variability rank against one gene set per STREME promoter motif
    (a gene belongs to a motif's set when that motif is present in its promoter, i.e.
    `streme_promoters` entry > 0). Positive NES = motif enriched among high-`v` genes;
    negative NES = enriched among low-`v` genes.
    """)
    return


@app.cell
def _(pd):
    streme_promoters = pd.read_csv('../../data/gene_features/promoters/streme_out/sequences.tsv', sep='\t')
    # Only hits in real promoters. STREME ran against shuffled controls (`--p` alone), and
    # its 'fp' rows are hits in those shuffled copies -- which keep the real gene's name,
    # so counting them would put a gene in a motif's set on the strength of a shuffle.
    streme_promoters = streme_promoters[streme_promoters.seq_Class == 'tp']
    streme_promoters['gene'] = streme_promoters['seq_ID'].str.split('_').str[0]
    streme_promoters = streme_promoters[['motif_ID', 'gene', 'seq_Score']].groupby(['motif_ID', 'gene']).max(numeric_only=True).reset_index()
    streme_promoters = streme_promoters.pivot(columns='motif_ID', index='gene', values='seq_Score').fillna(0)
    return (streme_promoters,)


@app.cell
def _(nbu, np, re):
    # What STREME was run on, read from its own input and command line, so the Methods
    # quotes the run that produced these motifs. The windows are built outside this
    # repository; headers are '<gene>_<n>', one window per transcript.
    _window_genes, _window_lengths = [], []
    for _line in open('../../data/gene_features/promoters/promoter_sequence.fa'):
        if _line.startswith('>'):
            _window_genes.append(_line[1:].split('_')[0])
            _window_lengths.append(0)
        else:
            _window_lengths[-1] += len(_line.strip())
    _command = next(_line for _line in open('../../data/gene_features/promoters/streme_out/streme.txt')
                    if _line.startswith('COMMAND:'))
    nbu.record_value('promoter_windows', len(_window_genes), fmt='{:,}',
                     note='Promoter windows STREME searched, one per transcript')
    nbu.record_value('promoter_window_genes', len(set(_window_genes)), fmt='{:,}',
                     note='Genes those promoter windows cover')
    nbu.record_value('promoter_window_bp', int(np.median(_window_lengths)), fmt='{:d}',
                     note='Median length of a promoter window (bp)')
    nbu.record_value('promoter_motif_min_width', int(re.search(r'--minw (\d+)', _command).group(1)),
                     fmt='{:d}', note='Narrowest promoter motif STREME searched for (bp)')
    nbu.record_value('promoter_motif_max_width', int(re.search(r'--maxw (\d+)', _command).group(1)),
                     fmt='{:d}', note='Widest promoter motif STREME searched for (bp)')
    return


@app.cell
def _(plt, sns):
    _iupac_complement = str.maketrans('ACGTRYKMSWBDHVN', 'TGCAYRMKSWVHDBN')

    def motif_label(motif_id, reverse_complement=False, rna=False):
        '''A STREME motif ID ('4-YWTTTATA') as the consensus a reader would recognize.

        STREME searches both strands, so a motif can come back as the reverse complement
        of its usual spelling; reverse_complement flips it back. rna writes a 3' UTR
        motif as the transcript carries it.
        '''
        consensus = motif_id.split('-', 1)[1]
        if reverse_complement:
            consensus = consensus.translate(_iupac_complement)[::-1]
        if rna:
            consensus = consensus.replace('T', 'U')
        return consensus

    def motif_presence_panel(presence_rank, motifs, tick_labels, xlabel):
        '''Variability rank of genes with vs without each motif, one box pair per motif.

        The promoter and 3' UTR panels sit side by side in Figure 2, so both are drawn
        here: identical decorations give constrained layout identical margins, which is
        what puts the two x-axes at the same height. Call inside nbu.PANEL_RC.
        '''
        fig, ax = plt.subplots(figsize=(0.55 + 0.4 * len(motifs), 1.95), layout='constrained')
        sns.boxplot(presence_rank, x='motif', y='avg_rank', hue='presence',
                    hue_order=['Absent', 'Present'], order=motifs, showfliers=False,
                    linewidth=0.6, ax=ax)
        # One point per gene per motif is too many to keep as vector paths; rasterizing
        # just this layer keeps the PDF small while axes and text stay vector.
        sns.stripplot(presence_rank, x='motif', y='avg_rank', hue='presence',
                      hue_order=['Absent', 'Present'], order=motifs, dodge=True,
                      palette='dark:k', s=0.6, alpha=0.5, ax=ax, rasterized=True)
        # Drop the duplicate stripplot legend entries; above the axes, clear of the points
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[:2], labels[:2], loc='lower center', bbox_to_anchor=(0.5, 1.0),
                  ncol=2, columnspacing=0.8)
        # Unrotated: a rotated label is taller and would lift this axis above its neighbour's
        ax.set_xticks(range(len(motifs)), tick_labels)
        ax.set_ylim(0, 1)
        ax.set_xlabel(xlabel)
        ax.set_ylabel('Variability rank')
        return fig

    return motif_label, motif_presence_panel


@app.cell
def _(avg_rank_df, nbu, pd, streme_promoters):
    # One gene set per motif: genes whose promoter contains the motif (score > 0)
    motif_gene_sets = {
        _motif: streme_promoters.index[streme_promoters[_motif] > 0].tolist()
        for _motif in streme_promoters.columns
    }

    # 100 k permutations gives stable p-values down to ~1e-5 without excessive runtime
    n_p_motif = 100_000
    # A motif's gene set is not a pathway, so the floor is low and there is no real ceiling.
    motif_min_set_size = 5
    motif_gsea = nbu.two_step_prerank(
        rnk=avg_rank_df[['gene', 'avg_rank']],
        gene_sets=motif_gene_sets,
        n_p_final=n_p_motif,
        min_size=motif_min_set_size,
        max_size=20000,
        seed=0,
    )
    motif_gsea = motif_gsea[['es', 'nes', 'pval', 'fdr']].apply(pd.to_numeric).sort_values('nes')
    return motif_gsea, motif_min_set_size


@app.cell
def _(avg_rank_df, motif_gsea, nbu, pd, streme_promoters):
    # Mirror of the TATA boxplot: average variability rank for genes with vs without
    # each significantly enriched motif
    promoter_motif_fdr_cutoff = 0.05
    sig_motifs = motif_gsea.index[motif_gsea.fdr < promoter_motif_fdr_cutoff].tolist()

    # Motif FDRs the manuscript quotes, keyed by exact STREME motif ID rather than by a
    # consensus substring. Two motifs carry an AP-1 core (18-TGACGTCA and 8-GTGACKCA),
    # so a substring match on 'TGAC' is ambiguous and picked whichever sorted first.
    # Naming the ID makes the choice reviewable, and a renumbered STREME run fails loudly
    # here instead of silently repointing the paper at a different motif.
    #
    # The manuscript no longer quotes an AP-1 motif: its old "motif containing an AP-1
    # binding site (TGAC), FDR=0.04" matched neither candidate, so only the TATA-box is
    # recorded.
    _quoted_motifs = (
        ('tata_motif_fdr', '4-YWTTTATA', '{:.4f}', 'TATA-box'),
    )
    for _key, _motif_id, _fmt, _label in _quoted_motifs:
        if _motif_id not in motif_gsea.index:
            raise ValueError(
                f'{_label} motif {_motif_id} is not in the GSEA results. STREME was '
                f'rerun and renumbered its motifs; available: {list(motif_gsea.index)}'
            )
        nbu.record_value(_key, float(motif_gsea.loc[_motif_id, 'fdr']), fmt=_fmt,
                         note=f'GSEA FDR for promoter motif {_motif_id} ({_label})')
    motif_rank_df = avg_rank_df[avg_rank_df.gene.isin(streme_promoters.index)].copy()
    motif_presence_rank = pd.concat([
        pd.DataFrame({
            'motif': _motif,
            'presence': ['Present' if _p else 'Absent'
                         for _p in streme_promoters.loc[motif_rank_df.gene, _motif].values > 0],
            'avg_rank': motif_rank_df.avg_rank.values,
        })
        for _motif in sig_motifs
    ], ignore_index=True)
    return motif_presence_rank, sig_motifs


@app.cell
def _(
    motif_label,
    motif_presence_panel,
    motif_presence_rank,
    nbu,
    plt,
    sig_motifs,
):
    # STREME reports the TATA box as YWTTTATA, its reverse complement; shown as the
    # conventional TATAAAWR, the spelling the Results text uses
    _reverse_complemented = {'4-YWTTTATA'}
    with plt.rc_context(nbu.PANEL_RC):
        _fig = motif_presence_panel(
            motif_presence_rank, sig_motifs,
            [motif_label(_m, reverse_complement=_m in _reverse_complemented) for _m in sig_motifs],
            'Promoter motif',
        )
        _fig.savefig('../figures/main/promoter_motifs.pdf', transparent=True)
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    # [[sec:04.3-utr-motif-enrichment]] 3' UTR Motif Enrichment
    mo.md(r"""
    ## 3' UTR Motif Enrichment

    Same analysis as the promoter motifs, but on STREME motifs discovered in 3' UTR
    sequences. GSEA of the average variability rank against one gene set per motif
    (a gene belongs to a motif's set when that motif is present in its 3' UTR, i.e.
    `streme_utrs` entry > 0). Positive NES = motif enriched among high-`v` genes;
    negative NES = enriched among low-`v` genes.
    """)
    return


@app.cell
def _(pd, re):
    # Keep only confidently discovered motifs: STREME reports an E-value per motif on the
    # 'letter-probability matrix:' line of streme.txt; we require E < 1.
    max_utr_motif_evalue = 1.0
    utr_motif_evalues = {}
    _cur_motif = None
    for _line in open('../../data/gene_features/UTR/streme_out/streme.txt'):
        _m = re.match(r'MOTIF (\S+)', _line)
        if _m:
            _cur_motif = _m.group(1)
        _e = re.search(r'E= (\S+)', _line)
        if _e and _cur_motif is not None:
            utr_motif_evalues[_cur_motif] = float(_e.group(1))
            _cur_motif = None
    confident_utr_motifs = [_motif for _motif, _e in utr_motif_evalues.items() if _e < max_utr_motif_evalue]
    confident_utr_motifs = [_m for _m in confident_utr_motifs if not ('TTTATT' in _m)]
    confident_utr_motifs = [_m for _m in confident_utr_motifs if (not('AATAAA' in _m) or _m.endswith('-AATAAA'))]

    # 3' UTR seq_IDs are '|three_prime_utr|<ENST>|<gene>|<coords>'; gene is the 4th field.
    # Rows separating STREME blocks have motif_ID '#' and a NaN seq_ID, which drop out
    # of the groupby because their parsed gene is NaN.
    streme_utrs = pd.read_csv('../../data/gene_features/UTR/streme_out/sequences.tsv', sep='\t')
    # Only hits in real 3' UTRs, not in the `--n` background set. Background IDs have no
    # '|' fields and would already parse to a NaN gene, but that is an accident of naming.
    streme_utrs = streme_utrs[streme_utrs.seq_Class == 'tp']
    streme_utrs['gene'] = streme_utrs['seq_ID'].str.split('|').str[3]
    streme_utrs = streme_utrs[['motif_ID', 'gene', 'seq_Score']].groupby(['motif_ID', 'gene']).max(numeric_only=True).reset_index()
    streme_utrs = streme_utrs.pivot(columns='motif_ID', index='gene', values='seq_Score').fillna(0)
    streme_utrs = streme_utrs[confident_utr_motifs]
    return (streme_utrs,)


@app.cell
def _(nbu, re):
    # The 3' UTR run's inputs and widths, from its own command line.
    _command = next(_line for _line in open('../../data/gene_features/UTR/streme_out/streme.txt')
                    if _line.startswith('COMMAND:'))
    nbu.record_value('utr_genome_build', re.search(r'-p \S*?(GRCh\d+\.\d+)', _command).group(1),
                     fmt='{}', note="Ensembl genome build and release of the 3' UTR sequences")
    nbu.record_value('utr_motif_min_width', int(re.search(r'--minw (\d+)', _command).group(1)),
                     fmt='{:d}', note="Narrowest 3' UTR motif STREME searched for (bp)")
    nbu.record_value('utr_motif_max_width', int(re.search(r'--maxw (\d+)', _command).group(1)),
                     fmt='{:d}', note="Widest 3' UTR motif STREME searched for (bp)")
    return


@app.cell
def _(avg_rank_df, motif_min_set_size, nbu, pd, streme_utrs):
    # One gene set per motif: genes whose 3' UTR contains the motif (score > 0)
    utr_motif_gene_sets = {
        _motif: streme_utrs.index[streme_utrs[_motif] > 0].tolist()
        for _motif in streme_utrs.columns
    }

    n_p_utr_motif = 50_000
    utr_motif_gsea = nbu.two_step_prerank(
        rnk=avg_rank_df[['gene', 'avg_rank']],
        gene_sets=utr_motif_gene_sets,
        n_p_final=n_p_utr_motif,
        min_size=motif_min_set_size,
        max_size=10000,
        seed=0,
    )
    utr_motif_gsea = utr_motif_gsea[['es', 'nes', 'pval', 'fdr']].apply(pd.to_numeric).sort_values('nes')
    return utr_motif_gene_sets, utr_motif_gsea


@app.cell
def _(avg_rank_df, pd, streme_utrs, utr_motif_gsea):
    # Mirror of the promoter motif boxplot: average variability rank for genes with vs
    # without each significantly enriched 3' UTR motif
    utr_motif_fdr_cutoff = 0.1
    utr_sig_motifs = utr_motif_gsea.index[utr_motif_gsea.fdr < utr_motif_fdr_cutoff].tolist()[::-1]
    utr_motif_rank_df = avg_rank_df[avg_rank_df.gene.isin(streme_utrs.index)].copy()
    utr_motif_presence_rank = pd.concat([
        pd.DataFrame({
            'motif': _motif,
            'presence': ['Present' if _p else 'Absent'
                         for _p in streme_utrs.loc[utr_motif_rank_df.gene, _motif].values > 0],
            'avg_rank': utr_motif_rank_df.avg_rank.values,
        })
        for _motif in utr_sig_motifs
    ], ignore_index=True)
    return utr_motif_presence_rank, utr_sig_motifs


@app.cell
def _(avg_rank_df, nbu, np, utr_motif_gene_sets):
    # The manuscript quotes the complement: the share of UTRs *lacking* the canonical
    # polyadenylation signal.
    _aataaa_present = np.mean(avg_rank_df.gene.isin(utr_motif_gene_sets['20-AATAAA']))
    nbu.record_value('utr_polya_absent_frac', 100 * (1 - _aataaa_present), fmt='{:.0f}',
                     note="Percent of 3' UTRs lacking the canonical polyadenylation signal AAUAAA")
    return


@app.cell
def _(
    motif_label,
    motif_presence_panel,
    nbu,
    plt,
    utr_motif_presence_rank,
    utr_sig_motifs,
):
    with plt.rc_context(nbu.PANEL_RC):
        _fig = motif_presence_panel(utr_motif_presence_rank, utr_sig_motifs,
                                    [motif_label(_m, rna=True) for _m in utr_sig_motifs],
                                    "3' UTR motif")
        _fig.savefig('../figures/main/utr_motifs.pdf', transparent=True)
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    # [[sec:04.age-and-sex-effects-on-variability]] Age and Sex Effects on Variability
    mo.md(r"""
    ## Age and Sex Effects on Variability

    Per-gene linear regression of `v` (variability) on age and sex, with cell type as a covariate.
    Samples are class-balanced by dataset — each dataset is downsampled to the same number of
    individuals — so that larger cohorts do not dominate the estimates. The draw is stratified
    by age decade and sex rather than random: a dataset's influence on the combined statistic
    scales with the spread of age in its subsample, not just its size, so an unstratified draw
    lets that spread drift by chance. Stratification cannot equalize the age *window* each
    cohort covers (ImmOfAging has no one under 40; HIHA has no one between 37 and 54), so the
    per-dataset age summary is printed as a check on what each cohort actually contributes.
    """)
    return


@app.cell
def _(v_estimates_healthy):
    v_estimates_healthy_age = v_estimates_healthy[v_estimates_healthy.age>=20]
    return (v_estimates_healthy_age,)


@app.cell
def _(pd, v_estimates_healthy_age):
    # One row per sample; drop individuals missing age or sex before balancing
    _sample_meta = (
        v_estimates_healthy_age.reset_index(drop=True)
        .groupby('SampleID')[['Dataset', 'age', 'sex']]
        .first()
        .reset_index()
        .dropna(subset=['age', 'sex'])
    )
    # Decade strata; the top bin is open-ended because only 1K1K and ImmOfAging reach past 80
    _age_bin_edges = [20, 30, 40, 50, 60, 70, 200]
    _sample_meta['age_bin'] = pd.cut(_sample_meta.age, _age_bin_edges, right=False)

    def _allocate_evenly(stratum_sizes, total):
        '''Spread `total` draws as evenly as possible over strata, capped by stratum size.

        Strata are filled smallest-first so that a small stratum's cap binds before the
        even share is spent, and the leftover is redistributed to strata that still have
        samples. The result is a subsample that is flat across strata wherever the dataset
        allows and falls back to the largest strata only where it does not.
        '''
        allocation = {stratum: 0 for stratum in stratum_sizes}
        remaining = min(total, sum(stratum_sizes.values()))
        while remaining > 0:
            open_strata = [s for s, size in stratum_sizes.items() if allocation[s] < size]
            share = max(1, remaining // len(open_strata))
            for stratum in sorted(open_strata, key=lambda s: stratum_sizes[s]):
                take = min(share, stratum_sizes[stratum] - allocation[stratum], remaining)
                allocation[stratum] += take
                remaining -= take
                if remaining == 0:
                    break
        return allocation

    # Balance: subsample every dataset down to the size of the smallest one
    _min_n = int(_sample_meta.groupby('Dataset').size().min())
    _draws = []
    for _ds, _dsdf in _sample_meta.groupby('Dataset'):
        _sizes = _dsdf.groupby(['age_bin', 'sex'], observed=True).size().to_dict()
        _allocation = _allocate_evenly(_sizes, _min_n)
        for _stratum, _n_draw in _allocation.items():
            if _n_draw == 0:
                continue
            _rows = _dsdf[(_dsdf.age_bin == _stratum[0]) & (_dsdf.sex == _stratum[1])]
            _draws.append(_rows.sample(n=_n_draw, random_state=42))
    balanced_samples = pd.concat(_draws).reset_index(drop=True)

    print(
        f'{_sample_meta.Dataset.nunique()} datasets × {_min_n} samples'
        f' = {len(balanced_samples)} total individuals'
    )
    # Age spread drives each dataset's weight in the combined statistic, so report it
    print(balanced_samples.groupby('Dataset').age.describe()[['mean', 'std', 'min', 'max']])
    return (balanced_samples,)


@app.cell
def _(balanced_samples, v_estimates_healthy_age):
    v_age_sex = v_estimates_healthy_age[
        v_estimates_healthy_age.SampleID.isin(balanced_samples.SampleID)
    ].reset_index(drop=True)
    return (v_age_sex,)


@app.cell
def _(
    false_discovery_control,
    nbu,
    np,
    pd,
    smf,
    tqdm,
    v_age_sex,
    v_estimates_healthy_age,
):
    # Minimum observations per gene per dataset to fit reliably given 4 continuous + 8 dummy predictors
    _min_obs = 50

    _results = []

    _len_datasets = len(v_estimates_healthy_age.Dataset.unique())
    for _g, _gdf in tqdm(v_age_sex.groupby('gene'), total=v_age_sex.gene.nunique()):
        # log_mu and n control for mean expression and cell-count differences, which both
        # influence v independently of age/sex
        _gdf = _gdf[['v', 'age', 'sex', 'cell_type', 'Dataset', 'log_mu', 'n']].dropna()
        _age_betas, _age_ps = [], []
        _sex_betas, _sex_ps = [], []
        _sex_label = ''
        _n_total = 0
        for _ds, _dsdf in _gdf.groupby('Dataset'):
            if len(_dsdf) < _min_obs:
                continue
            try:
                _fit = smf.ols('v ~ age + C(sex) + C(cell_type) + log_mu + n', data=_dsdf).fit()
                _age_betas.append(_fit.params.get('age', np.nan))
                _p = _fit.pvalues.get('age', np.nan)
                _age_ps.append(_p if np.isfinite(_p) else 1.0)
                # C(sex) encodes the non-reference sex (alphabetically: Male vs Female);
                # coefficient = mean Δv for that sex after controlling for age and cell type
                _sex_keys = [k for k in _fit.params.index if k.startswith('C(sex)')]
                if _sex_keys:
                    _sex_betas.append(_fit.params[_sex_keys[0]])
                    _p = _fit.pvalues[_sex_keys[0]]
                    _sex_ps.append(_p if np.isfinite(_p) else 1.0)
                    _sex_label = _sex_keys[0].replace('C(sex)[T.', '').rstrip(']')
                _n_total += len(_dsdf)
            except Exception:
                continue
        if not _age_betas:
            continue
        # Combine per-dataset betas with signed Stouffer, scaling by the full dataset
        # count (not just the datasets that passed the min-obs filter for this gene).
        _p_age_combined = nbu.signed_stouffer(_age_betas, _age_ps, n=_len_datasets)
        if _p_age_combined==0:
            break
        _p_sex_combined = nbu.signed_stouffer(_sex_betas, _sex_ps, n=_len_datasets) if _sex_ps else 1.0
        _results.append({
            'gene': _g,
            'beta_age': np.sum(_age_betas)/_len_datasets,
            'p_age': _p_age_combined,
            'beta_sex': np.sum(_sex_betas)/_len_datasets if _sex_betas else np.nan,
            'p_sex': _p_sex_combined,
            'sex_contrast': _sex_label,
            'n': _n_total,
        })
    age_sex_df = pd.DataFrame(_results)
    age_sex_df['fdr_age'] = false_discovery_control(age_sex_df['p_age'])
    age_sex_df['fdr_sex'] = false_discovery_control(age_sex_df['p_sex'])

    # Significance threshold behind every age count the manuscript quotes.
    age_fdr_cutoff = 0.05
    _sig_age = age_sex_df[age_sex_df.fdr_age < age_fdr_cutoff]
    nbu.record_value('age_up_genes', int((_sig_age.beta_age > 0).sum()), fmt='{:d}',
                     note='Genes with a significant (FDR < 0.05) increase in v with age')
    nbu.record_value('age_down_genes', int((_sig_age.beta_age < 0).sum()), fmt='{:d}',
                     note='Genes with a significant (FDR < 0.05) decrease in v with age')
    return age_fdr_cutoff, age_sex_df


@app.cell
def _(pd):
    # Chromosome class per gene, by the rule x_inactivation_escape.py uses: a gene with any
    # refGene transcript on chrX or chrY is a sex-chromosome gene (this puts the
    # pseudoautosomal genes there), one with transcripts only on numbered chromosomes is
    # autosomal, and anything else (absent from refGene, or only on alt/unplaced contigs)
    # is unplaced.
    _ref_gene = pd.read_csv('../../data/gene_features/encode/all_genes.csv', sep='\t',
                            usecols=['chrom', 'name2'])
    _sex_chromosome_genes = set(_ref_gene.name2[_ref_gene.chrom.isin(['chrX', 'chrY'])])
    _autosomal_genes = (set(_ref_gene.name2[_ref_gene.chrom.str.fullmatch(r'chr\d+')])
                        - _sex_chromosome_genes)

    def chromosome_class(gene):
        if gene in _sex_chromosome_genes:
            return 'sex chromosome'
        if gene in _autosomal_genes:
            return 'autosomal'
        return 'unplaced'
    return (chromosome_class,)


@app.cell
def _(age_fdr_cutoff, age_sex_df, chromosome_class, nbu):
    # Sex effects come from the same fit as the age effects. X-inactivation escape genes
    # have a higher burst frequency in females (Methods), so sex-chromosome genes are
    # expected to differ; the question is whether any autosomal gene does.
    _sex = age_sex_df.dropna(subset=['beta_sex']).copy()
    _sex['chromosome_class'] = _sex.gene.map(chromosome_class)
    _sig = _sex[_sex.fdr_sex < age_fdr_cutoff]
    _autosomal = _sex[_sex.chromosome_class == 'autosomal']
    _sex_chromosome = _sex[_sex.chromosome_class == 'sex chromosome']

    nbu.record_value('sex_tested_genes', len(_sex), fmt='{:,}',
                     note='Genes with a sex coefficient in at least one atlas')
    nbu.record_value('sex_tested_autosomal_genes', len(_autosomal), fmt='{:,}',
                     note='Autosomal genes with a sex coefficient')
    nbu.record_value('sex_tested_sex_chromosome_genes', len(_sex_chromosome), fmt='{:d}',
                     note='X- or Y-linked genes with a sex coefficient')
    nbu.record_value('sex_unplaced_genes', int((_sex.chromosome_class == 'unplaced').sum()),
                     fmt='{:d}', note='Tested genes with no refGene chromosome assignment')
    nbu.record_value('sex_sig_genes', len(_sig), fmt='{:d}',
                     note='Genes with a significant (FDR < 0.05) sex effect on v')
    nbu.record_value('sex_sig_sex_chromosome_genes',
                     int((_sig.chromosome_class == 'sex chromosome').sum()), fmt='{:d}',
                     note='X- or Y-linked genes with a significant (FDR < 0.05) sex effect')
    nbu.record_value('sex_sig_autosomal_genes',
                     int((_sig.chromosome_class == 'autosomal').sum()), fmt='{:d}',
                     note='Autosomal genes with a significant (FDR < 0.05) sex effect')

    # Effect size, not only significance: the largest autosomal |beta_sex| set against
    # the largest on the sex chromosomes, where a real difference is known to exist
    _top_autosomal = _autosomal.loc[_autosomal.beta_sex.abs().idxmax()]
    _top_sex_chromosome = _sex_chromosome.loc[_sex_chromosome.beta_sex.abs().idxmax()]
    nbu.record_value('sex_max_autosomal_abs_beta', float(abs(_top_autosomal.beta_sex)),
                     fmt='{:.2f}', note='Largest |sex effect on v| over all autosomal genes')
    nbu.record_value('sex_max_autosomal_gene', _top_autosomal.gene,
                     note='Autosomal gene with the largest |sex effect on v|')
    nbu.record_value('sex_max_sex_chromosome_abs_beta',
                     float(abs(_top_sex_chromosome.beta_sex)), fmt='{:.2f}',
                     note='Largest |sex effect on v| over X- and Y-linked genes')
    nbu.record_value('sex_max_sex_chromosome_gene', _top_sex_chromosome.gene,
                     note='X- or Y-linked gene with the largest |sex effect on v|')
    print(_sig[['gene', 'chromosome_class', 'beta_sex', 'fdr_sex']]
          .sort_values('fdr_sex').to_string(index=False))
    return


@app.cell
def _(adjust_text, age_fdr_cutoff, age_sex_df, nbu, pd, plt, scipy):
    ap_1_genes = ['JUN', 'JUNB', 'JUND', 'FOS', 'FOSB']
    _ap_one = age_sex_df[age_sex_df.gene.isin(ap_1_genes)]
    nbu.record_value('ap_one_tested', len(_ap_one), fmt='{:d}',
                     note='AP-1 family members present in the tested gene set')
    nbu.record_value('ap_one_up',
                     int(((_ap_one.fdr_age < age_fdr_cutoff) & (_ap_one.beta_age > 0)).sum()),
                     fmt='{:d}',
                     note='AP-1 family members with a significant increase in v with age')

    _vals = age_sex_df['beta_age'].dropna().values
    # Wilcoxon signed-rank test: do effects systematically deviate from zero?
    _stat, _pval = scipy.stats.wilcoxon(_vals)

    # Label the 5 most significant genes plus the single most significant gene
    # with a negative age effect (so the down-with-age direction is represented).
    _labeled = age_sex_df.dropna(subset=['beta_age', 'fdr_age'])
    _top = _labeled.nsmallest(5, 'fdr_age')
    _top_neg = _labeled[_labeled['beta_age'] < 0].nsmallest(1, 'fdr_age')
    _to_label = pd.concat([_top, _top_neg]).drop_duplicates(subset='gene')
    _ap_one_rows = age_sex_df[age_sex_df.gene.isin(ap_1_genes)]

    with plt.rc_context(nbu.PANEL_RC):
        _fig, _ax = plt.subplots(figsize=(nbu.panel_width(1), 2.1), layout='constrained')
        _ax.scatter(age_sex_df.beta_age, age_sex_df.fdr_age, s=0.8, color='#5B3A8E',
                    linewidths=0, rasterized=True)
        _ax.scatter(_ap_one_rows.beta_age, _ap_one_rows.fdr_age, s=6, color='red',
                    linewidths=0, label='AP-1 subunit')
        _ax.set_yscale('log')
        _ax.invert_yaxis()
        _ax.axvline(0, color='k', linestyle='--', linewidth=0.5)
        _ax.axhline(age_fdr_cutoff, color='k', linestyle='--', linewidth=0.5)
        _ax.set_xlabel('Age effect (Δv per year)')
        _ax.set_ylabel('FDR')
        _ax.legend(loc='upper left')
        _texts = [_ax.text(_row['beta_age'], _row['fdr_age'], _row['gene'], fontsize=5,
                           ha='center', va='center')
                  for _, _row in _to_label.iterrows()]
        adjust_text(_texts, ax=_ax, x=age_sex_df.beta_age, y=age_sex_df.fdr_age,
                    arrowprops=dict(arrowstyle='-', color='gray', lw=0.3))
        _fig.savefig('../figures/main/age_volcano.pdf', transparent=True)
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    # [[sec:04.go-enrichment-for-age-effects]] GO Enrichment for Age Effects
    mo.md(r"""
    ## GO Enrichment for Age Effects

    GSEA using GO Biological Process 2025, ranked by `beta_age`. Positive NES = enriched among genes that become more variable with age; negative NES = enriched among genes that become less variable with age.
    """)
    return


@app.cell
def _(age_sex_df, go_lib, go_max_set_size, go_min_set_size, nbu):
    n_p_age = 100_000

    age_rnk = (
        age_sex_df[['gene', 'beta_age']]
        .dropna()
        .sort_values('beta_age')
        .reset_index(drop=True)
    )
    gsea_age_res = nbu.two_step_prerank(
        rnk=age_rnk,
        gene_sets=go_lib,
        n_p_final=n_p_age,
        min_size=go_min_set_size,
        max_size=go_max_set_size,
    )
    gsea_age_res['GO_ID'] = gsea_age_res.index.str.split('_').str[-1]
    genes_per_term_age = gsea_age_res[['matched_genes']]
    gsea_age_res = gsea_age_res[['GO_ID', 'es', 'nes', 'pval', 'fdr']]
    gsea_age_res['label'] = gsea_age_res['GO_ID'].str.split(' ').str[:-1].str.join(' ')
    return genes_per_term_age, gsea_age_res, n_p_age


@app.cell
def _(
    age_sex_df,
    balanced_samples,
    chromosome_class,
    genes_per_term_age,
    gsea_age_res,
    n_p_age,
    nbu,
    pd,
    v_estimates_healthy_age,
):
    # Table S3. The sex coefficient is fitted alongside age, so its sheet sits here.
    _n_atlases = v_estimates_healthy_age.Dataset.nunique()
    _age = age_sex_df[['gene', 'beta_age', 'p_age', 'fdr_age', 'n']].sort_values('p_age')
    # One contrast label for every gene, or the sign of beta_sex would differ between genes
    _contrasts = age_sex_df.sex_contrast.replace('', pd.NA).dropna().unique()
    if len(_contrasts) != 1:
        raise ValueError(f'Expected one sex contrast across genes, found {list(_contrasts)}')
    _sex = age_sex_df[['gene', 'beta_sex', 'p_sex', 'fdr_sex', 'n']].sort_values('p_sex')
    _sex.insert(1, 'chromosome_class', _sex.gene.map(chromosome_class))
    _sex_notes = {
        'gene': 'Gene symbol',
        'chromosome_class': 'sex chromosome (any refGene transcript on chrX or chrY, '
                            'pseudoautosomal genes included), autosomal, or unplaced',
        'beta_sex': f'Difference in v, {_contrasts[0]} minus the reference sex, from the same '
                    f'model as the age effect: the sum of the per-atlas sex coefficients '
                    f'divided by the {_n_atlases} atlases, so an atlas where the gene was '
                    f'not fitted counts as zero',
        'p_sex': f'Signed Stouffer combination of the per-atlas two-sided p-values, with the '
                 f'summed z divided by sqrt({_n_atlases}) whatever the number of atlases fitted',
        'fdr_sex': 'Benjamini-Hochberg FDR of p_sex over all genes',
        'n': '(individual, cell type) rows used, summed over the atlases fitted',
    }
    _age_notes = {
        'gene': 'Gene symbol',
        'beta_age': f'Change in v per year of age: the sum of the per-atlas age coefficients '
                    f'divided by the {_n_atlases} atlases, so an atlas where the gene was '
                    f'not fitted counts as zero',
        'p_age': f'Signed Stouffer combination of the per-atlas two-sided p-values, with the '
                 f'summed z divided by sqrt({_n_atlases}) whatever the number of atlases fitted',
        'fdr_age': 'Benjamini-Hochberg FDR of p_age over all genes',
        'n': '(individual, cell type) rows used, summed over the atlases fitted',
    }
    _gsea = (
        gsea_age_res[['GO_ID', 'es', 'nes', 'pval', 'fdr']]
        .join(genes_per_term_age)
        .rename(columns={'GO_ID': 'term'})
        .astype({'es': float, 'nes': float, 'pval': float, 'fdr': float})
        .sort_values('pval')
    )
    _gsea_notes = {
        'term': 'GO Biological Process 2025 term, with its GO id',
        'es': 'Enrichment score',
        'nes': 'Normalized enrichment score; positive = enriched among genes whose v rises '
               'with age',
        'pval': f'Gene-permutation p-value ({n_p_age:,} permutations for terms that pass a '
                f'1,000-permutation screen at p <= 0.05; zero p-values floored at '
                f'1/(permutations + 1))',
        'fdr': 'Benjamini-Hochberg FDR over all terms tested',
        'matched_genes': 'Genes of the term present in the ranking, separated by ;',
    }
    nbu.write_table('../tables/TableS3_age_effects.xlsx', {
        'Age effects': (
            _age,
            f'Effect of age on variability (v) per gene in healthy individuals aged 20 or '
            f'over. Each atlas was subsampled to the same number of individuals, stratified '
            f'by age decade and sex ({len(balanced_samples):,} individuals in total). Within '
            f'each atlas with at least 50 rows for the gene, ordinary least squares '
            f'v ~ age + sex + cell type + log_mu + n (n = cells per sample), pooling the '
            f'gene\'s cell types.',
            _age_notes),
        'Sex effects': (
            _sex,
            'Effect of sex on variability (v) per gene, from the same per-atlas model and '
            'balanced subsample as the age effects. X- and Y-linked genes are expected near '
            'the top, because X-inactivation escape raises burst frequency in females.',
            _sex_notes),
        'Age GSEA': (
            _gsea,
            'Preranked GSEA of GO Biological Process terms (at most 100 genes) on beta_age.',
            _gsea_notes),
    })
    return


@app.cell
def _(age_fdr_cutoff, gsea_age_res, nbu, plt):
    # Only the more-variable end is drawn because no term is enriched among genes that
    # become less variable with age. If a rerun changes that, the panel would hide it.
    _sig_down = gsea_age_res[(gsea_age_res.nes < 0)
                             & (gsea_age_res.fdr.astype(float) < age_fdr_cutoff)]
    if len(_sig_down):
        raise ValueError(f'{len(_sig_down)} GO terms are significantly enriched among genes '
                         'less variable with age; the age GSEA panel no longer shows them')
    gsea_age_top = gsea_age_res.sort_values('nes')[-8:].copy()
    gsea_age_top['wrapped_label'] = gsea_age_top['label'].apply(nbu.sentence_case).apply(nbu.wrap_label, max_len=55)
    with plt.rc_context(nbu.PANEL_RC):
        _fig, _ax = plt.subplots(figsize=(nbu.panel_width(2), 2.1), layout='constrained')
        # The negative half holds the term names, not bars, so it gets no direction label
        nbu.diverging_bar_panel(_ax, gsea_age_top['wrapped_label'], gsea_age_top['nes'],
                                gsea_age_top['fdr'], '',
                                'More variable with age', xlim=2.6, key=True)
        _fig.savefig('../figures/main/age_gsea.pdf', transparent=True)
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    # [[sec:04.naive-memory-specific-age-effects]] Naive/Memory Specific Age Effects
    mo.md(r"""
    ### Naive/Memory Specific Age Effects

    Does age change `v` differently in naive and memory lymphocytes? The same per-gene age
    regression as above, restricted to the six cell types with a known maturation state
    (naive/memory CD4 T, CD8 T and B cells) and fit with a maturation indicator and an
    age x maturation interaction: `v ~ age * is_memory + C(lineage) + C(sex) + log_mu + n`.
    The `age` coefficient is the age slope in naive cells and `age:is_memory` is how much
    that slope differs in memory cells. Lineage (CD4 T / CD8 T / B) replaces the cell type
    covariate of the pooled fit, so lineage differences in `v` are not absorbed into the
    maturation terms. Monocytes and NK cells carry no naive/memory annotation and are dropped.
    """)
    return


@app.cell
def _(v_age_sex):
    # Cell type -> (lineage, maturation state). Only lymphocyte subsets whose annotation
    # names a maturation state can enter the interaction model.
    maturation_map = {
        'Naive CD4 T cell': ('CD4 T', 'Naive'),
        'Memory CD4 T cell': ('CD4 T', 'Memory'),
        'Naive CD8 T cell': ('CD8 T', 'Naive'),
        'Memory CD8 T cell': ('CD8 T', 'Memory'),
        'Naive B cell': ('B', 'Naive'),
        'Memory B cell': ('B', 'Memory'),
    }
    v_age_maturation = v_age_sex[v_age_sex.cell_type.isin(maturation_map)].copy()
    v_age_maturation['lineage'] = v_age_maturation.cell_type.map(lambda ct: maturation_map[ct][0])
    # Naive is the reference level, so `age` is the naive slope and `age:is_memory` the contrast
    v_age_maturation['is_memory'] = (
        v_age_maturation.cell_type.map(lambda ct: maturation_map[ct][1]) == 'Memory'
    ).astype(int)
    return (v_age_maturation,)


@app.cell
def _(
    false_discovery_control,
    nbu,
    np,
    pd,
    smf,
    tqdm,
    v_age_maturation,
    v_estimates_healthy,
):
    # Minimum observations per gene per dataset to fit reliably given 4 continuous
    # (age, log_mu, n, age:is_memory) + 4 dummy (is_memory, 2 lineage, sex) predictors
    _min_obs_maturation = 50

    _len_datasets = len(v_estimates_healthy.Dataset.unique())

    _maturation_results = []
    for _g, _gdf in tqdm(
        v_age_maturation.groupby('gene'), total=v_age_maturation.gene.nunique()
    ):
        # log_mu and n control for mean expression and cell-count differences, which both
        # influence v independently of age/sex
        _gdf = _gdf[['v', 'age', 'sex', 'is_memory', 'lineage', 'Dataset', 'log_mu', 'n']].dropna()
        _age_betas, _age_ps = [], []
        _int_betas, _int_ps = [], []
        _mem_betas, _mem_ps = [], []
        _n_total = 0
        for _ds, _dsdf in _gdf.groupby('Dataset'):
            # Both maturation states must be present or the interaction is unidentified
            if len(_dsdf) < _min_obs_maturation or _dsdf.is_memory.nunique() < 2:
                continue
            try:
                _fit = smf.ols(
                    'v ~ age * is_memory + C(lineage) + C(sex) + log_mu + n', data=_dsdf
                ).fit()
                for _term, _betas, _ps in (
                    ('age', _age_betas, _age_ps),
                    ('age:is_memory', _int_betas, _int_ps),
                    ('is_memory', _mem_betas, _mem_ps),
                ):
                    _betas.append(_fit.params.get(_term, np.nan))
                    _p = _fit.pvalues.get(_term, np.nan)
                    _ps.append(_p if np.isfinite(_p) else 1.0)
                _n_total += len(_dsdf)
            except Exception:
                continue
        if not _age_betas:
            continue
        # Combine per-dataset betas with signed Stouffer, scaling by the full dataset
        # count (not just the datasets that passed the min-obs filter for this gene).
        _maturation_results.append({
            'gene': _g,
            'beta_age_naive': np.sum(_age_betas) / _len_datasets,
            'p_age_naive': nbu.signed_stouffer(_age_betas, _age_ps, n=_len_datasets),
            'beta_age_memory_diff': np.sum(_int_betas) / _len_datasets,
            'p_age_memory_diff': nbu.signed_stouffer(_int_betas, _int_ps, n=_len_datasets),
            'beta_memory': np.sum(_mem_betas) / _len_datasets,
            'p_memory': nbu.signed_stouffer(_mem_betas, _mem_ps, n=_len_datasets),
            'n': _n_total,
        })
    age_maturation_df = pd.DataFrame(_maturation_results)
    for _col in ('age_naive', 'age_memory_diff', 'memory'):
        age_maturation_df[f'fdr_{_col}'] = false_discovery_control(age_maturation_df[f'p_{_col}'])
    return (age_maturation_df,)


@app.cell
def _(age_maturation_df, nbu):
    # Same threshold as the pooled age volcano
    maturation_fdr_cutoff = 0.05
    _sig_int = age_maturation_df[age_maturation_df.fdr_age_memory_diff < maturation_fdr_cutoff]
    nbu.record_value(
        'age_maturation_interaction_genes', int(len(_sig_int)), fmt='{:d}',
        note='Genes whose age effect on v differs significantly (FDR < 0.05) between naive and memory lymphocytes',
    )
    nbu.record_value(
        'age_maturation_tested_genes', int(len(age_maturation_df)), fmt='{:,}',
        note='Genes tested in the age x naive/memory interaction model',
    )
    return (maturation_fdr_cutoff,)


@app.cell
def _(adjust_text, age_maturation_df, maturation_fdr_cutoff, plt):
    # The y axis is the FDR the cutoff line is drawn at, as in the pooled age volcano
    _fig, _ax = plt.subplots(1, 1, figsize=(5, 4))
    _ax.scatter(age_maturation_df['beta_age_memory_diff'], age_maturation_df['fdr_age_memory_diff'],
                s=3, color='#5B3A8E', edgecolor='none', rasterized=True)
    _ax.set_yscale('log')
    _ax.invert_yaxis()
    _ax.axvline(0, color='k', linestyle='--', linewidth=1)
    _ax.axhline(maturation_fdr_cutoff, color='k', linestyle='--', linewidth=1)
    _ax.set_xlabel('Extra age effect in memory cells (Δv per year)', fontsize=13)
    _ax.set_ylabel('FDR', fontsize=13)
    _ax.spines[['top', 'right']].set_visible(False)

    _to_label = age_maturation_df.dropna(
        subset=['beta_age_memory_diff', 'fdr_age_memory_diff']
    ).nsmallest(8, 'p_age_memory_diff')
    _texts = [
        _ax.text(_row['beta_age_memory_diff'], _row['fdr_age_memory_diff'], _row['gene'],
                 fontsize=9, ha='center', va='center')
        for _, _row in _to_label.iterrows()
    ]
    adjust_text(_texts, ax=_ax, x=age_maturation_df.beta_age_memory_diff,
                y=age_maturation_df.fdr_age_memory_diff,
                arrowprops=dict(arrowstyle='->', color='gray', lw=0.5))

    _fig.tight_layout()
    plt.savefig('../figures/supplementary/age_naive_memory_interaction.pdf', format='pdf', bbox_inches='tight')
    plt.show()
    return


if __name__ == "__main__":
    app.run()
