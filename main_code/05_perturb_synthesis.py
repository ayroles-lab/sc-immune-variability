import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium")


@app.cell
def _():
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    from pyarrow import csv as pyarrow_csv
    from scipy import stats
    from statsmodels.stats.proportion import proportion_confint
    import os
    import gseapy
    from adjustText import adjust_text
    import notebook_utils as nbu

    return (
        adjust_text,
        gseapy,
        nbu,
        np,
        os,
        pd,
        plt,
        proportion_confint,
        pyarrow_csv,
        sns,
        stats,
    )


@app.cell
def _(np, os):
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    np.random.seed(0)
    return


@app.cell
def _():
    # Support filters, identical to the archived 11 and the old 07 reliability audit
    # (folded into this notebook) so every number here is directly comparable to what
    # those notebooks report.
    stim_condition = 'Rest'  # this notebook covers the resting condition only

    min_kos_per_gene = 200    # genes seen in fewer KOs give an unstable population baseline
    min_donors_per_gene = 3   # a baseline resting on too few donors risks one donor's idiosyncrasies
    min_genes_per_ko = 100    # KOs with too few scored genes give an unstable aggregate score
    min_donors_per_ko = 2     # 11's donor-diversity floor for the aggregate KO score
    return (
        min_donors_per_gene,
        min_donors_per_ko,
        min_genes_per_ko,
        min_kos_per_gene,
        stim_condition,
    )


@app.cell
def _():
    rest_color = '#2c7fb8'  # the resting condition, wherever a panel needs one colour
    up_color = '#27ae60'    # KO raises variability
    down_color = '#c0392b'  # KO lowers variability
    # One colour per annotation class in section 4, darkening as the definition
    # of 'DNA-associated' widens.
    annotation_colors = {'TF': '#6a51a3', 'DNA-binding': '#2171b5', 'Nuclear': '#238b45'}
    other_color = '#bdbdbd'   # every knockdown outside the class being tested
    return down_color, up_color


@app.cell
def _(pd, stim_condition):
    # [[sec:05.screen-table]] The screen as a table of v estimates
    # KO_gene 'Rest-Healthy' is the pooled non-targeting control: one 117-cell
    # sample per donor, far too small to be the reference. The across-KO
    # population baseline below is used instead, since most KOs do not affect most
    # genes and its median therefore has thousands of times more support.
    # (Notebook 11 left these rows in; dropping them changes one row of a ~900-row
    # ranking, but they are dropped here so archived 11 and old 07 rest on the same table.)
    v_estimates = pd.read_parquet(
        '../../data/v_estimates_perturb.parquet',
        columns=['gene', 'v', 'v_sd', 'log_mu', 'n', 'KO_gene', 'donor', 'stim'],
    )
    v_estimates = v_estimates[v_estimates.stim == stim_condition]
    v_estimates = v_estimates[~v_estimates.KO_gene.str.contains('Healthy')]

    # Tables are summarised rather than displayed whole throughout: the raw frame
    # is 11M rows and would be serialised into the exported HTML.
    pd.Series({'rows': len(v_estimates), 'knockdowns': v_estimates.KO_gene.nunique(),
               'genes': v_estimates.gene.nunique(), 'donors': v_estimates.donor.nunique()})
    return (v_estimates,)


@app.cell
def _(nbu, np, pd, v_estimates):
    # Recorders only: the scale of the screen, so the manuscript quotes the table
    # this notebook actually read rather than a number transcribed from the source
    # paper. Nothing downstream depends on this cell.
    nbu.record_value('perturb_knockdowns', int(v_estimates.KO_gene.nunique()), fmt='{:,}',
                     note='Targeting knockdowns with a v estimate at Rest')
    nbu.record_value('perturb_genes', int(v_estimates.gene.nunique()), fmt='{:,}',
                     note='Genes with a v estimate in the CRISPRi screen at Rest')

    # Every knockdown sample is downsampled to one cell count, so a second value means
    # the screen was estimated at mixed depths.
    _cells_per_sample = v_estimates.n.unique()
    if len(_cells_per_sample) != 1:
        raise ValueError(f'knockdown samples were estimated at several cell counts: {_cells_per_sample}')
    nbu.record_value('screen_cells_per_sample', int(_cells_per_sample[0]), fmt='{:d}',
                     note='Cells every knockdown sample was downsampled to before estimation')
    # The screen's transcriptome size is the 'CD4 T cell' row of N.csv, which 02a reads.
    # It is set by hand, not by 01e, and the Methods quotes it as a power of ten.
    _screen_n = pd.read_csv('../../data/ct_count_ratios/N.csv', index_col='cell_type').loc['CD4 T cell', 'N']
    _exponent = np.log10(_screen_n)
    if _exponent != round(_exponent):
        raise ValueError(f'the screen\'s transcriptome size {_screen_n} is not a power of ten')
    nbu.record_value('screen_transcriptome_size_exponent', int(round(_exponent)), fmt='{:d}',
                     note='Power of ten of the transcriptome size N used for the screen')
    return


@app.cell
def _(min_donors_per_gene, min_kos_per_gene, v_estimates):
    # [[sec:05.ko-scores]] Within-donor baseline and per-knockdown scores
    # Per-gene KO-population baseline within donor, to strip the donor batch effect
    # (D4's mean v runs ~0.7 above D2's) before any KO effect is read off.
    gene_stats = v_estimates.groupby(['donor', 'gene'], observed=True).agg(
        base_v=('v', 'mean'), base_sd=('v', 'std'),
        base_log_mu=('log_mu', 'mean'), base_log_mu_sd=('log_mu', 'std'),
        n_kos=('v', 'size'),
    )
    supported_genes = gene_stats[gene_stats.n_kos >= min_kos_per_gene]

    donors_per_gene = (
        supported_genes.reset_index()
        .groupby('gene', observed=True)['donor'].transform('nunique')
    )
    supported_genes = supported_genes[donors_per_gene.values >= min_donors_per_gene]
    return (supported_genes,)


@app.cell
def _(supported_genes, v_estimates):
    v_scored = v_estimates.merge(
        supported_genes[['base_v', 'base_sd', 'base_log_mu', 'base_log_mu_sd']],
        left_on=['donor', 'gene'], right_index=True,
    )

    # d_v: the KO's effect on this gene's variability, in v units, relative to what
    # the KO population does to the same gene in the same donor.
    v_scored['d_v'] = v_scored.v - v_scored.base_v
    # v_z and weight reproduce 11's per-KO score exactly, so the reliability audit
    # below applies to 11's actual statistic rather than a lookalike.
    v_scored['v_z'] = v_scored.d_v / v_scored.base_sd
    v_scored['weight'] = 1
    # The matching quantities for mean expression, carried along purely as a confound.
    v_scored['d_log_mu'] = v_scored.log_mu - v_scored.base_log_mu
    v_scored['z_log_mu'] = v_scored.d_log_mu / v_scored.base_log_mu_sd
    return (v_scored,)


@app.cell
def _(min_donors_per_ko, min_genes_per_ko, v_scored):
    # Weighted mean written as sum(w*z)/sum(w) rather than a groupby-apply: same
    # number, but it runs over 9M rows in seconds instead of minutes.
    def weighted_ko_score(frame, keys):
        scored = frame.assign(weighted_v_z=frame.v_z * frame.weight,
                              weighted_abs_v_z=frame.v_z.abs() * frame.weight)
        out = scored.groupby(keys, observed=True).agg(
            weighted_v_z=('weighted_v_z', 'sum'),
            weighted_abs_v_z=('weighted_abs_v_z', 'sum'),
            total_weight=('weight', 'sum'),
            n_genes=('v_z', 'size'),
            n_donors=('donor', 'nunique'),
            mu_score=('z_log_mu', 'mean'),
        )
        # score keeps each gene's sign, so a KO whose targets move in opposite
        # directions cancels towards zero. abs_score takes the magnitude of every
        # gene's change before averaging, so it asks how much a KO disturbs
        # variability at all, in either direction. Because |z| is bounded below by
        # 0, abs_score has a positive floor even for a KO with no true effect
        # (~0.8 for standard-normal noise), and that floor rises with the noise in
        # base_sd -- so a high abs_score is not on its own evidence of an effect.
        out['score'] = out.weighted_v_z / out.total_weight
        out['abs_score'] = out.weighted_abs_v_z / out.total_weight
        return out.drop(columns=['weighted_v_z', 'weighted_abs_v_z', 'total_weight'])

    # Pooled over donors, as 11's ranking was.
    ko_scores = weighted_ko_score(v_scored, ['KO_gene'])
    ko_scores = ko_scores[(ko_scores.n_genes >= min_genes_per_ko)
                          & (ko_scores.n_donors >= min_donors_per_ko)]
    return (ko_scores,)


@app.cell
def _(adjust_text, down_color, gseapy, ko_scores, nbu, plt, up_color):
    # Complexes worth watching: the SAGA/ATAC coactivator subunits and the
    # Mediator kinase module recur throughout this notebook.
    saga_kos = gseapy.get_library("GO_Cellular_Component_2023", organism='human')['SAGA Complex (GO:0000124)']

    _n_label = 10  # high-magnitude knockdowns offered a label, if one fits

    _tab = ko_scores.sort_values('abs_score').reset_index()
    # Height is the mean magnitude of the per-gene change; colour carries the sign
    # of the net effect, the one thing the magnitude ranking throws away.
    _raises = (_tab.score > 0).values
    _marked = _tab[(_tab.KO_gene.isin(saga_kos))]
    # Largest first, so when two extremes compete for the same space the bigger one wins.
    _extremes = [_i for _i in _tab.tail(_n_label).index[::-1] if _i not in _marked.index]
    with plt.rc_context(nbu.PANEL_RC):
        _fig, _ax = plt.subplots(figsize=(nbu.panel_width(1), 2.3), layout='constrained')
        _ax.scatter(_tab.score[_raises], _tab.abs_score[_raises], s=1, c=up_color,
                    alpha=0.5, linewidths=0, rasterized=True, label='Net effect raises v')
        _ax.scatter(_tab.score[~_raises], _tab.abs_score[~_raises], s=1, c=down_color,
                    alpha=0.5, linewidths=0, rasterized=True, label='Net effect lowers v')
        _ax.scatter(_marked.score, _marked.abs_score, s=10, facecolors='none',
                    edgecolors='k', linewidths=0.5, zorder=3, label='SAGA complex')
        _ax.set_xlabel('Mean change in v after knockdown')
        _ax.set_ylabel('Mean |change in v| after knockdown')
        # Above the axes: every corner of the scatter holds points or labels
        _ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, markerscale=2,
                   columnspacing=0.8)

        # Every SAGA subunit is named. Each label starts on the side away from zero and
        # adjust_text moves it off the cloud on a leader line.
        _saga_texts = [_ax.text(_row.score, _row.abs_score, _row.KO_gene, fontsize=4.5,
                                ha='right' if _row.score < 0 else 'left')
                       for _row in _marked.itertuples()]
        adjust_text(_saga_texts, target_x=_marked.score.values,
                    target_y=_marked.abs_score.values,
                    x=_tab.score.values, y=_tab.abs_score.values, ax=_ax,
                    expand=(1.3, 1.8), force_text=(0.4, 0.8), force_static=(0.4, 0.8),
                    ensure_inside_axes=True, max_move=30,
                    arrowprops=dict(arrowstyle='-', color='k', lw=0.3))

        # The extremes get a label only where it lands clear of every label already
        # placed and inside the axes, tried right of the point and then left of it.
        _fig.canvas.draw()
        _renderer = _fig.canvas.get_renderer()
        _axes_box = _ax.get_window_extent(_renderer)
        _taken = [_text.get_window_extent(_renderer).expanded(1.1, 1.3) for _text in _saga_texts]
        for _i in _extremes:
            for _dx, _ha in ((2, 'left'), (-2, 'right')):
                _text = _ax.annotate(_tab.KO_gene[_i], (_tab.score[_i], _tab.abs_score[_i]),
                                     xytext=(_dx, 0), textcoords='offset points', ha=_ha,
                                     va='center', fontsize=4.5, color='#555555')
                _box = _text.get_window_extent(_renderer)
                _fits = (not any(_box.overlaps(_other) for _other in _taken)
                         and _axes_box.x0 <= _box.x0 and _box.x1 <= _axes_box.x1
                         and _box.y1 <= _axes_box.y1)
                if _fits:
                    _taken.append(_box.expanded(1.1, 1.3))
                    break
                _text.remove()
        _fig.savefig('../figures/main/big_impact_ko_genes.pdf')
    _fig
    return


@app.cell
def _(ko_scores, pd):
    # Constraint of the knocked-down gene, from gnomAD v4.1. One MANE Select
    # transcript per gene, so each knockdown gets one pLI.
    _gnomad = pd.read_csv(
        '../../data/gene_features/constraint/gnomad.v4.1.constraint_metrics.tsv',
        sep='\t', usecols=['gene', 'mane_select', 'lof.pLI'],
    )
    _gnomad = _gnomad[_gnomad.mane_select.astype(str) == 'True'].drop_duplicates('gene')
    ko_constraint = ko_scores[['abs_score']].join(
        _gnomad.set_index('gene')['lof.pLI'].rename('pli'), how='inner').dropna()
    return (ko_constraint,)


@app.cell
def _(ko_constraint, nbu, np, pd, plt, proportion_confint, stats):
    pli_intolerant = 0.9  # gnomAD's conventional cutoff for a LoF-intolerant gene
    # 20 bins of ~135 knockdowns: fine enough to show the tail, coarse enough that each
    # bin's confidence interval stays readable. 3 to 100 bins all show the same shape.
    n_constraint_bins = 20

    _intolerant = ko_constraint.pli > pli_intolerant
    _bin = pd.qcut(ko_constraint.abs_score, n_constraint_bins, labels=False)
    _counts = _intolerant.groupby(_bin).agg(['sum', 'size'])
    _fraction = _counts['sum'] / _counts['size']
    _low, _high = proportion_confint(_counts['sum'], _counts['size'], method='wilson')
    _chi_p = stats.chi2_contingency(pd.crosstab(_bin, _intolerant))[1]

    nbu.record_value('ko_pli_knockdowns', len(ko_constraint), fmt='{:,}',
                     note='Scored knockdowns whose gene has a gnomAD v4.1 pLI')
    nbu.record_value('ko_pli_overall_frac', 100 * _intolerant.mean(), fmt='{:.0f}',
                     note='Percent of scored knockdowns with pLI > 0.9')
    nbu.record_value('ko_pli_top_bin_frac', 100 * _fraction.iloc[-1], fmt='{:.0f}',
                     note='Percent with pLI > 0.9 among the 5% of knockdowns with the largest abs_score')
    nbu.record_value('ko_pli_chisq_p', _chi_p, fmt='{:.2f}',
                     note='Chi-square p, pLI > 0.9 against the 20 abs_score bins')

    # Each point sits at its bin's centre on a 0-100 percentile scale, so the axis reads
    # as a ranking rather than as bin numbers.
    _centre = 100 * (np.arange(n_constraint_bins) + 0.5) / n_constraint_bins
    with plt.rc_context(nbu.PANEL_RC):
        # 2.3 in, the height of 06's link volcano beside it in the figure's second row.
        _fig, _ax = plt.subplots(figsize=(nbu.panel_width(1), 2.3), layout='constrained')
        _ax.errorbar(_centre, _fraction.values,
                     yerr=[_fraction.values - _low, _high - _fraction.values],
                     fmt='o', color='k', ms=2.5, lw=0.6, capsize=1.5, capthick=0.6)
        _ax.set_xlim(0, 100)
        _ax.set_xticks([0, 25, 50, 75, 100])
        _ax.set_ylim(0, None)
        _ax.set_xlabel('Percentile of mean |change in v|')
        _ax.set_ylabel(f'Fraction of knocked-down genes\nLoF-intolerant (pLI > {pli_intolerant})')
        _ax.spines[['top', 'right']].set_visible(False)
        _fig.savefig('../figures/main/ko_pli_by_v_change.pdf')
    _fig
    return


@app.cell
def _(plt, sns, v_estimates):
    sns.kdeplot(v_estimates[v_estimates.KO_gene!='PPDPF'].sample(100_000).v, clip=[-3,8], fill=True, alpha=0.5, label='Background')
    sns.kdeplot(v_estimates[v_estimates.KO_gene=='PPDPF'].v, clip=[-3,8], fill=True, alpha=0.5, label='PPDPF KD')
    plt.legend()
    plt.gca().spines[['top', 'right']].set_visible(False)
    plt.savefig('../figures/supplementary/PPDPF.pdf', bbox_inches='tight')
    plt.show()
    return


@app.cell
def _(gseapy, ko_scores, nbu):
    # Ranked by the signed score, so a negative NES marks a complex whose knockdowns
    # lower transcriptome-wide variability and a positive NES one whose knockdowns
    # raise it.
    n_perm_ko_gsea = 50_000

    # Fetched as a dict so the two-step screen can subset it for the deep pass.
    _go_lib = gseapy.get_library("GO_Cellular_Component_2023", organism='human')

    _rnk = ko_scores['score'].sort_values(ascending=False).reset_index()
    ko_gsea = nbu.two_step_prerank(
        rnk=_rnk, gene_sets=_go_lib,
        n_p_final=n_perm_ko_gsea,
        seed=0,
        min_size=5,
        max_size=100,
    )[['es', 'nes', 'pval', 'fdr']]
    ko_gsea['label'] = ko_gsea.index.str.split(' ').str[:-1].str.join(' ')
    ko_gsea = ko_gsea.astype({'nes': float, 'es': float}).sort_values('nes')
    ko_gsea.sort_values('pval')[['nes', 'pval', 'fdr']]
    return ko_gsea, n_perm_ko_gsea


@app.cell
def _(gseapy, ko_gsea, ko_scores, nbu):
    # The SAGA claim in the manuscript: which subunit knockdowns lower variability, and
    # how strongly the complex is enriched in the signed ranking.
    _saga_term = 'SAGA Complex (GO:0000124)'
    if _saga_term not in ko_gsea.index:
        raise KeyError(f'{_saga_term} is not in the knockdown GSEA; the GO library changed')
    _saga_members = gseapy.get_library('GO_Cellular_Component_2023', organism='human')[_saga_term]
    _saga_scores = ko_scores.loc[ko_scores.index.intersection(_saga_members), 'score']
    _lowering = _saga_scores[_saga_scores < 0].sort_values()

    nbu.record_value('saga_lowering_kos', ', '.join(_lowering.index), fmt='{}',
                     note='SAGA subunits whose knockdown lowers v, most negative score first')
    return


@app.cell
def _(ko_gsea, nbu, np, plt, sns):
    _n_terms = 8  # terms shown per tail

    _fig, _ax = plt.subplots(figsize=(7.5, 8))
    _top = ko_gsea.pipe(lambda d: d.iloc[list(range(_n_terms))
                                         + list(range(-_n_terms, 0))]).copy()
    _top['wrapped'] = _top['label'].apply(nbu.sentence_case).apply(nbu.wrap_label)
    _top['signed_log_fdr'] = -np.log10(_top.fdr.astype(float)) * np.sign(_top.nes)
    _lim = _top.signed_log_fdr.abs().max()
    _cmap = plt.get_cmap('coolwarm')
    _norm = plt.Normalize(vmin=-_lim, vmax=_lim)
    _palette = {_l: _cmap(_norm(_v))
                for _l, _v in zip(_top.wrapped, _top.signed_log_fdr)}

    sns.barplot(_top, x='nes', y='wrapped', hue='wrapped', palette=_palette,
                legend=False, ax=_ax)
    _ax.set_yticks([])
    _ax.set_ylabel('')
    _ax.set_xlabel('Normalized enrichment score', fontsize=11)
    for _i, (_, _row) in enumerate(_top.iterrows()):
        _side = 'left' if _row.nes < 0 else 'right'
        _ax.text(0.15 if _row.nes < 0 else -0.15, _i, _row.wrapped,
                 ha=_side, va='center', fontsize=8)
    _ax.spines[['top', 'right', 'left']].set_visible(False)
    _ax.annotate('KD lowers variability', xy=(0.02, 0.02), xycoords='axes fraction',
                 fontsize=10, style='italic')
    _ax.annotate('KD raises variability', xy=(0.98, 0.02), xycoords='axes fraction',
                 ha='right', fontsize=10, style='italic')
    _fig.tight_layout()
    _fig.savefig('../figures/supplementary/ko_score_gsea.pdf', bbox_inches='tight')
    _fig
    return


@app.cell
def _(pyarrow_csv):
    # [[sec:05.regulator-class-test]] Annotated regulators against a support-matched background
    # TFLink's regulator column is the project's on-disk human TF roster (1605
    # names, close to the Lambert et al. 2018 census). Only that one column is
    # read: the full interaction table is 1.1 GB. TFLink calls a gene a TF when it
    # is the regulator in a curated interaction, so a few non-DNA-binding
    # regulators (PTEN, CTBP1) come along; the contrast is therefore 'annotated
    # regulator vs not', a little broader than 'sequence-specific TF'.
    tf_names = set(pyarrow_csv.read_csv(
        '../../data/TF_binding/TFLink_Homo_sapiens_interactions_All_simpleFormat_v1.0.tsv',
        parse_options=pyarrow_csv.ParseOptions(delimiter='\t'),
        convert_options=pyarrow_csv.ConvertOptions(include_columns=['Name.TF']),
    ).column('Name.TF').unique().to_pylist()) - {'-'}  # '-' marks an unnamed regulator
    return (tf_names,)


@app.cell
def _(ko_scores, np, pd):
    n_support_draws = 20000   # support-matched resamples of the comparison pool
    n_support_strata = 10    # n_genes deciles the resample is matched within

    # Rank-based tests alone would not notice if an annotated group were
    # systematically better or worse supported than the rest, so the abs_score
    # comparison is repeated against a comparison pool resampled to the group's own
    # distribution of scored-gene counts.
    support_stratum = pd.qcut(ko_scores.n_genes, n_support_strata, labels=False,
                              duplicates='drop').values

    def support_matched_null(is_member, seed=0):
        """Medians of abs_score over resamples of the non-member pool, drawn to
        match the member group's n_genes decile composition."""
        per_stratum = pd.Series(support_stratum[is_member]).value_counts()
        pools = {stratum: ko_scores.abs_score.values[~is_member & (support_stratum == stratum)]
                 for stratum in per_stratum.index}
        rng = np.random.default_rng(seed)
        return np.array([
            np.mean(np.concatenate([rng.choice(pools[stratum], per_stratum[stratum],
                                                 replace=True)
                                      for stratum in per_stratum.index]))
            for _ in range(n_support_draws)])

    return (support_matched_null,)


@app.cell
def _(ko_scores, support_matched_null, tf_names):
    tf_null = support_matched_null(ko_scores.index.isin(tf_names))
    return (tf_null,)


@app.cell
def _(ko_scores, nbu, np, plt, tf_names, tf_null):
    _is_regulator = ko_scores.index.isin(tf_names)
    _tf_mean = np.mean(ko_scores[_is_regulator], axis=0)['abs_score']
    _p = 1 - np.mean(_tf_mean > tf_null)

    # The test is drawn at the scale of a group mean: the regulators' mean against
    # what support-matched groups of other knockdowns give. Per knockdown the two
    # groups overlap almost completely, so the raw spread would hide the comparison.
    # Height 2.3 in matches the other panels of the figure's first row.
    _null_low, _null_high = np.percentile(tf_null, [2.5, 97.5])
    _regulator_color = '#6a51a3'
    _other_color = '#bdbdbd'
    with plt.rc_context(nbu.PANEL_RC):
        _fig, _ax_mean = plt.subplots(figsize=(nbu.panel_width(1), 2.3),
                                      layout='constrained')
        _ax_mean.plot([_null_low, _null_high], [0, 0], color=_other_color, lw=3,
                      solid_capstyle='butt')
        _ax_mean.plot(np.median(tf_null), 0, '|', color='k', ms=5, mew=0.6)
        _ax_mean.plot(_tf_mean, 1, 'o', color=_regulator_color, ms=3.5)
        _ax_mean.set_yticks([0, 1], ['Matched\nothers',
                                     f'Regulators\n({_is_regulator.sum():,})'])
        _ax_mean.set_ylim(-0.7, 1.7)
        _ax_mean.text(_tf_mean, 1.35, f'p = {_p:.3f}', ha='center', va='bottom')
        _ax_mean.text(np.median(tf_null), -0.35, '95% of resamples', ha='center', va='top')
        _ax_mean.xaxis.set_major_locator(plt.MaxNLocator(4))
        _ax_mean.set_xlabel('Mean |change in v|, group average')
        _fig.savefig('../figures/main/TF_v_change.pdf')
    plt.show()
    return


@app.cell
def _(
    ko_gsea,
    ko_scores,
    min_donors_per_gene,
    min_donors_per_ko,
    min_genes_per_ko,
    min_kos_per_gene,
    n_perm_ko_gsea,
    nbu,
    stim_condition,
    tf_names,
):
    # Table S4, knockdown sheets. 06 writes the link sheet into the same workbook.
    _scores = (
        ko_scores[['score', 'abs_score', 'mu_score', 'n_genes', 'n_donors']]
        .assign(annotated_regulator=ko_scores.index.isin(tf_names))
        .rename_axis('knockdown')
        .reset_index()
        .sort_values('abs_score', ascending=False)
    )
    _score_notes = {
        'knockdown': 'Gene knocked down by CRISPRi',
        'score': 'Mean over the scored genes and donors of the standardized change in v '
                 '(signed): negative = the knockdown lowers variability',
        'abs_score': 'Mean of the absolute standardized change in v. Has a positive floor '
                     '(~0.8 for pure noise), so a high value alone is not evidence of an effect',
        'mu_score': 'Mean standardized change in log mean expression over the same genes',
        'n_genes': '(gene, donor) estimates scored for the knockdown',
        'n_donors': 'Donors in which the knockdown was profiled',
        'annotated_regulator': 'Knockdown is a regulator in TFLink (the class tested in '
                               'Figure 3c)',
    }
    _gsea = (
        ko_gsea[['es', 'nes', 'pval', 'fdr']]
        .astype({'pval': float, 'fdr': float})
        .rename_axis('term')
        .reset_index()
        .sort_values('pval')
    )
    _gsea_notes = {
        'term': 'GO Cellular Component 2023 term, with its GO id',
        'es': 'Enrichment score',
        'nes': 'Normalized enrichment score; negative = knockdowns of the complex lower '
               'transcriptome-wide variability',
        'pval': f'Gene-permutation p-value ({n_perm_ko_gsea:,} permutations for terms that '
                f'pass a 1,000-permutation screen at p <= 0.05; zero p-values floored at '
                f'1/(permutations + 1))',
        'fdr': 'Benjamini-Hochberg FDR over all terms tested',
    }
    nbu.write_table('../tables/TableS4_perturb_screen.xlsx', {
        'Knockdown scores': (
            _scores,
            f'Transcriptome-wide effect of each knockdown on variability (v) in the CRISPRi '
            f'screen of primary CD4 T cells ({stim_condition}). Each (donor, gene) estimate '
            f'is standardized against the mean and SD of v for that gene across all '
            f'knockdowns in that donor, for genes seen in at least {min_kos_per_gene} '
            f'knockdowns and {min_donors_per_gene} donors. Knockdowns with at least '
            f'{min_genes_per_ko} scored genes and {min_donors_per_ko} donors are listed. '
            f'Donors agree only weakly on a single knockdown\'s score, so read individual '
            f'knockdowns with caution.',
            _score_notes),
        'Knockdown GSEA': (
            _gsea,
            'Preranked GSEA of GO Cellular Component terms (5 to 100 knockdowns) on the '
            'signed knockdown score.',
            _gsea_notes),
    })
    return


if __name__ == "__main__":
    app.run()
