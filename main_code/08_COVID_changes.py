import marimo

__generated_with = "0.23.9"
app = marimo.App()


@app.cell
def _():
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    from tqdm import tqdm
    from scipy.stats import false_discovery_control, mannwhitneyu
    import os
    import warnings
    from urllib.request import urlopen
    import gseapy
    import scanpy as sc
    import sklearn
    import anndata as ad
    import gc
    import marimo as mo

    from adjustText import adjust_text


    import notebook_utils as nbu

    return (
        adjust_text,
        false_discovery_control,
        gseapy,
        mo,
        nbu,
        np,
        os,
        pd,
        plt,
        sns,
        tqdm,
        warnings,
    )


@app.cell
def _(os, plt):
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    plt.rcParams.update({'font.size': 16})
    return


@app.cell
def _(nbu, np, pd):
    v_estimates = pd.read_parquet('../../data/v_estimates.parquet')
    v_estimates = v_estimates[
        v_estimates.Dataset.isin(
            ['COVID_SC4',
            'COVID_COMBAT',
            'COVID_Cambridge',
            'COVID_ZSFG',
            'COVID_Pediatric'
            ]
        )
    ]
    v_estimates = v_estimates[
        v_estimates.disease.isin(
            ['COVID', 'Healthy']
        )
    ]
    # BALF, sputum and pleural-fluid samples from COVID_SC4 are not blood; see the helper.
    v_estimates = nbu.drop_non_pbmc_samples(v_estimates)

    v_estimates = v_estimates[
        ~((v_estimates.gene.str.startswith('RPL'))|
        (v_estimates.gene.str.startswith('RPS')))
    ]

    v_estimates['b'] = np.exp((v_estimates['log_mu']+v_estimates['v'])/2)
    v_estimates['k'] = np.exp((v_estimates['log_mu']-v_estimates['v'])/2)

    _vcs = v_estimates.gene.value_counts()
    _valid_genes = _vcs.index[_vcs>50]
    v_estimates = v_estimates[v_estimates.gene.isin(_valid_genes)]

    _vcs = v_estimates[['gene', 'Dataset']].value_counts().reset_index().gene.value_counts()
    _valid_genes = _vcs.index[_vcs>1]
    v_estimates = v_estimates[v_estimates.gene.isin(_valid_genes)]
    return (v_estimates,)


@app.cell
def _(pd, plt):
    palette = pd.read_csv('../../data/palette/palette.csv', index_col=0)
    plt.rcParams["font.sans-serif"] = "Noto Sans"
    return (palette,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## General Variability
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    # [[sec:08.covid-variability-changes]] COVID Variability Changes
    mo.md(r"""
    ### COVID Variability Changes
    """)
    return


@app.cell
def _(pd, v_estimates):
    v_estimates_reg = v_estimates.copy()
    v_estimates_reg.index = pd.MultiIndex.from_frame(v_estimates_reg[['gene', 'cell_type', 'SampleID']])
    v_estimates_reg = v_estimates_reg.sort_index()
    return (v_estimates_reg,)


@app.cell
def _(false_discovery_control, nbu, np, pd, tqdm, v_estimates_reg, warnings):
    # For each (gene, cell_type, disease), run per-dataset OLS on healthy + disease
    # samples only, then average betas and combine p-values across datasets with
    # Fisher's method. This weights each dataset equally regardless of sample count.
    min_samples_per_condition = 3  # per-dataset minimum healthy AND COVID samples for that dataset to qualify
    min_qualifying_datasets = 2  # require at least this many qualifying datasets to run the combined test
    betas = []
    ps = []
    cell_types = []
    genes = []
    # One row per coefficient that enters a combined effect, for Table S6
    covid_per_dataset_records = []
    warnings.simplefilter("error")
    cts = sorted(v_estimates_reg.cell_type.unique())
    for _g in tqdm(v_estimates_reg.gene.unique()):
        for _ct in cts:
            if _ct not in v_estimates_reg.loc[_g].cell_type.values:
                continue
            subset = v_estimates_reg.loc[_g, _ct]
            if 'Healthy' not in subset.disease.values:
                continue
            ds_betas = {}
            ds_ps = {}
            ds_ses = {}
            ds_counts = {}
            for _ds in subset.Dataset.unique():
                ds_data = subset[subset.Dataset == _ds]
                n_disease = (ds_data.disease == 'COVID').sum()
                n_healthy = (ds_data.disease == 'Healthy').sum()
                if n_disease < min_samples_per_condition or n_healthy < min_samples_per_condition:
                    continue
                mod, key = nbu.fit_disease_wls(ds_data, 'COVID')
                try:
                    mod.bse
                except:
                    continue
                if key in mod.params.index:
                    ds_betas[_ds] = mod.params.loc[key]
                    ds_ses[_ds] = mod.bse.loc[key]
                    _p = mod.pvalues.loc[key]
                    ds_ps[_ds] = _p if np.isfinite(_p) else 1
                    ds_counts[_ds] = (n_disease, n_healthy)
            if len(ds_betas) >= min_qualifying_datasets:
                covid_per_dataset_records += [
                    {'gene': _g, 'cell_type': _ct, 'Dataset': _ds, 'beta': ds_betas[_ds],
                     'se': ds_ses[_ds], 'pval': ds_ps[_ds], 'n_cases': ds_counts[_ds][0],
                     'n_controls': ds_counts[_ds][1]}
                    for _ds in ds_betas
                ]
                ds_betas = np.array(list(ds_betas.values()))
                ds_ses = np.array(list(ds_ses.values()))
                ds_ps = np.array(list(ds_ps.values()))
                betas.append(nbu.inverse_var_weighted_mean(ds_betas, ds_ses))
                combined_p = nbu.signed_stouffer(ds_betas, ds_ps)
                ps.append(combined_p if np.isfinite(combined_p) else 1)
            else:
                continue
            genes.append(_g)
            cell_types.append(_ct)

    results_df = pd.DataFrame({'gene': genes, 'cell_type': cell_types})

    results_df[f'beta'] = betas
    results_df[f'pval'] = ps
    fdr = false_discovery_control(results_df['pval'])
    results_df[f'fdr'] = fdr
    warnings.simplefilter("default")
    covid_per_dataset = pd.DataFrame(covid_per_dataset_records)
    return (
        covid_per_dataset,
        min_qualifying_datasets,
        min_samples_per_condition,
        results_df,
    )


@app.cell
def _(os, results_df):
    # Long format, matching 07's export, so 09 can concatenate the two without reshaping.
    # All nine cell types are written: 09 fits the CD4 rows and uses the other seven as a
    # wrong-cell-type control on the CD4 CRISPRi basis.
    covid_effects_dir = '../../data/disease_effects'
    os.makedirs(covid_effects_dir, exist_ok=True)
    results_df.assign(condition='COVID').to_csv(
        os.path.join(covid_effects_dir, 'covid_v_effects.csv'), index=False)
    return


@app.cell
def _(np, plt, results_df):
    _fig, _axs = plt.subplots(3, 3, figsize=(8, 6))
    labels = ['More variable\nwith infection', 'More variable\nwith infection\n(not sig.)', 'Less variable\nwith infection\n(not sig.)', 'Less variable\nwith infection']
    colors = ['#e10020', '#ff9d88', '#9db5f7', '#2e66e8']
    _cell_types = ['Naive CD8 T cell', 'Memory CD8 T cell', 'NK cell',
    'Naive CD4 T cell', 'Memory CD4 T cell', 'CD14 monocyte',
    'Naive B cell', 'Memory B cell', 'CD16 monocyte']
    for _ct, _ax in zip(_cell_types, _axs.flatten()):
        results_df_ct = results_df[results_df.cell_type==_ct]
        frac_variability_up = np.mean((results_df_ct[f'fdr'] >= 0.05) & (results_df_ct[f'beta'] > 0))
        frac_variability_sig_up = np.mean((results_df_ct[f'fdr'] < 0.05) & (results_df_ct[f'beta'] > 0))
        frac_variability_down = np.mean((results_df_ct[f'fdr'] >= 0.05) & (results_df_ct[f'beta'] < 0))
        frac_variability_sig_down = np.mean((results_df_ct[f'fdr'] < 0.05) & (results_df_ct[f'beta'] < 0))
        sizes = [frac_variability_sig_up, frac_variability_up, frac_variability_down, frac_variability_sig_down]
        # print(frac_variability_sig_up+frac_variability_up)
        _ax.pie(sizes, startangle=90, colors=colors)
        # _ax.set_title(_ct, fontsize=16, color='w', bbox=dict(
        #     facecolor=palette.loc[_ct].iloc[0], boxstyle='round', ec=palette.loc[_ct].iloc[0], lw=5
        # ))
        _ax.set_title(_ct, fontsize=16, color='k')
        _ax.axis('off')
    # l = _fig.legend(labels, loc='lower center', bbox_to_anchor=(0.5, -0.1), frameon=False, fontsize=12, ncol=len(labels))
    l = _fig.legend(labels, loc='upper right', bbox_to_anchor=(1.3, 0.5), frameon=False, fontsize=16, ncol=1)
    for _i in range(4):
        _h = l.get_patches()[_i].get_height()
        w = l.get_patches()[_i].get_width()
        y = l.get_patches()[_i].get_y()
        l.get_patches()[_i].set_height(w)
        l.get_patches()[_i].set_y(y - 0.5 * (w - _h))
    plt.tight_layout()
    # plt.suptitle('GEX Variability Changes with COVID Infection (per gene)')
    plt.savefig('../figures/supplementary/covid_cell_type_v_changes.pdf', format='pdf', transparent=True, bbox_inches='tight')
    plt.show()
    return


@app.cell
def _(nbu, pd, plt, results_df):
    # Same counts as the pie panel above, laid out as one horizontal axis per cell type so
    # the cell types can be compared directly: arrow length = number of genes whose
    # variability (v = log(burst size) - log(burst frequency)) changes significantly.
    _fdr_cutoff = 0.05  # same significance cutoff as the pie chart above
    _cell_types = ['Naive CD8 T cell', 'Memory CD8 T cell', 'NK cell',
                   'Naive CD4 T cell', 'Memory CD4 T cell', 'CD14 monocyte',
                   'Naive B cell', 'Memory B cell', 'CD16 monocyte']
    _sig = results_df[results_df['fdr'] < _fdr_cutoff]
    _counts = pd.DataFrame({
        'n_up': _sig[_sig['beta'] > 0].groupby('cell_type').size().reindex(_cell_types, fill_value=0),
        'n_down': _sig[_sig['beta'] < 0].groupby('cell_type').size().reindex(_cell_types, fill_value=0),
    })

    _xmax = _counts.to_numpy().max()
    with plt.rc_context(nbu.PANEL_RC):
        _fig, _ax = plt.subplots(figsize=(nbu.panel_width(1), 1.75), layout='constrained')
        for _i, _ct in enumerate(_cell_types):
            _y = len(_cell_types) - _i  # first cell type of the list at the top
            _ax.axhline(_y, color='0.9', lw=0.5, zorder=0)
            for _n, _color, _sign, _ha in [(_counts.loc[_ct, 'n_up'], '#e10020', 1, 'left'),
                                           (_counts.loc[_ct, 'n_down'], '#2e66e8', -1, 'right')]:
                if _n > 0:
                    _ax.annotate('', xy=(_sign * _n, _y), xytext=(0, _y),
                                 arrowprops=dict(arrowstyle='-|>', color=_color, lw=1,
                                                 shrinkA=0, shrinkB=0, mutation_scale=6))
                _ax.text(_sign * (_n + 0.03 * _xmax), _y, f'{_n:,}', color=_color,
                         va='center', ha=_ha, fontsize=5)
        _ax.axvline(0, color='k', lw=0.6)

        _ax.set_yticks(range(1, len(_cell_types) + 1), _cell_types[::-1])
        _ax.set_ylim(0.4, len(_cell_types) + 1.1)
        _ax.set_xlim(-1.3 * _xmax, 1.3 * _xmax)
        # Both directions are counts, so the axis reads as a magnitude on either side of zero.
        _ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, pos: f'{abs(int(x)):,}'))
        _ax.set_xlabel(f'Genes changing v (FDR < {_fdr_cutoff})')
        _ax.text(-0.65 * _xmax, len(_cell_types) + 0.8, 'Less variable',
                 color='#2e66e8', ha='center', va='center')
        _ax.text(0.65 * _xmax, len(_cell_types) + 0.8, 'More variable',
                 color='#e10020', ha='center', va='center')
        _ax.spines[['left']].set_visible(False)
        _ax.tick_params(axis='y', length=0)
        _fig.savefig('../figures/main/covid_changes_arrows.pdf')
    plt.show()
    return


@app.cell
def _():
    # The volcano and STAT1 panels print side by side in one row of the COVID figure. Constrained layout sizes each figure's bottom margin to its own tick labels,
    # which leaves the two x axes at different heights, so each keeps constrained
    # layout's left and right margins but has its axes' bottom and top pinned at the same
    # distance from the figure edge.
    covid_row_height_in = 2.0
    # Room for one line of tick labels and one x label.
    covid_row_axes_bottom_in = 0.33
    # Room for the one-line legend the STAT1 panel carries above its axes.
    covid_row_axes_top_in = 0.22

    def pin_row_axes(fig, ax):
        fig.canvas.draw()
        position = ax.get_position()
        fig.set_layout_engine('none')
        height_in = fig.get_figheight()
        bottom = covid_row_axes_bottom_in / height_in
        top = 1 - covid_row_axes_top_in / height_in
        ax.set_position([position.x0, bottom, position.width, top - bottom])

    return covid_row_height_in, pin_row_axes


@app.cell
def _(adjust_text, covid_row_height_in, nbu, pd, pin_row_axes, plt, results_df):
    # One point per gene, at its most significant cell type
    _per_gene = results_df.sort_values('fdr').groupby('gene').first().reset_index()
    _significant = _per_gene[_per_gene.fdr < 0.05]
    # The top 15 by FDR, plus STAT1, the Results' worked example (panel e), wherever it falls.
    _labelled = pd.concat([_significant.nsmallest(15, 'fdr'),
                           _per_gene[_per_gene.gene == 'STAT1']]).drop_duplicates('gene')
    with plt.rc_context(nbu.PANEL_RC):
        _fig, _ax = plt.subplots(figsize=(nbu.panel_width(1.5), covid_row_height_in),
                                 layout='constrained')
        _ax.scatter(_per_gene.beta, _per_gene.fdr, s=0.8, color='k', linewidths=0,
                    rasterized=True)
        for _direction, _color in [(1, 'r'), (-1, 'b')]:
            _side = _significant[_direction * _significant.beta > 0]
            _ax.scatter(_side.beta, _side.fdr, s=2.5, color=_color, linewidths=0)
        _texts = [_ax.text(_row.beta, _row.fdr, _row.gene, ha='center', va='center', fontsize=5,
                           bbox=dict(facecolor=('r' if _row.beta > 0 else 'b'), alpha=0.25,
                                     pad=0.1, edgecolor='none', boxstyle='round'))
                  for _row in _labelled.itertuples()]
        _ax.set_yscale('log')
        _ax.invert_yaxis()
        _ax.set_ylabel('FDR')
        _ax.set_xlabel('Change in variability with COVID-19')
        # Pinned before the labels are placed, so adjust_text works in the final axes.
        pin_row_axes(_fig, _ax)
        adjust_text(_texts, ax=_ax, expand=(1.2, 1.3),
                    arrowprops=dict(arrowstyle='-', color='0.5', lw=0.3))
        _fig.savefig('../figures/main/covid_betas.pdf', transparent=True)
    plt.show()
    return


@app.cell
def _(nbu, np, results_df):
    # Significance threshold behind the COVID fractions the manuscript quotes.
    covid_fdr_cutoff = 0.05
    nbu.record_value('covid_more_variable_frac', 100 * np.mean(results_df.beta > 0),
                     fmt='{:.0f}',
                     note='Percent of genes with a positive COVID beta (more variable in COVID)')
    _significant = results_df[results_df.fdr < covid_fdr_cutoff]
    nbu.record_value('covid_sig_increasing_frac', 100 * np.mean(_significant.beta > 0),
                     fmt='{:.0f}',
                     note='Percent of significant (FDR < 0.05) gene x cell type COVID changes '
                          'that increase v')
    return


@app.cell
def _(covid_row_height_in, nbu, pin_row_axes, plt, sns, v_estimates):
    with plt.rc_context(nbu.PANEL_RC):
        _fig, _ax = plt.subplots(figsize=(nbu.panel_width(1.5), covid_row_height_in),
                                 layout='constrained')
        # The legend prints the disease labels, so name the disease as the paper does.
        _stat1 = v_estimates[v_estimates.gene == 'STAT1'].assign(
            disease=lambda _df: _df.disease.astype(str).replace('COVID', 'COVID-19'))
        sns.boxplot(_stat1, x='v', y='cell_type', hue='disease',
                    palette=['#ff8fa0', '#5c63a2'], linewidth=0.5, fliersize=1, ax=_ax)
        _ax.set_xlabel('STAT1 variability (v)')
        _ax.set_ylabel('')
        _ax.spines[['left']].set_visible(False)
        _ax.tick_params(axis='y', length=0)
        _ax.legend(title=None, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2)
        pin_row_axes(_fig, _ax)
        _fig.savefig('../figures/main/STAT1.pdf', transparent=True)
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    # [[sec:08.go-enrichment]] GO enrichment of the COVID-19 changes
    mo.md(r"""
    ### GO enrichment of the COVID-19 changes
    """)
    return


@app.cell
def _(gseapy):
    # Fetched once as a dict so every cell type scores identical gene sets and the
    # two-step screen can subset it without re-downloading.
    go_lib = gseapy.get_library('GO_Biological_Process_2025', organism='human')
    return (go_lib,)


@app.cell
def _(go_lib, nbu, np, results_df):
    n_p = 50_000

    # Run prerank separately per cell type so enrichment reflects each cell type's
    # own ranking of genes by variability change, rather than a cross-cell-type median.
    # The two-step screen prices out the clearly null terms at 1000 permutations and
    # spends the full n_p budget only on the candidates, where the tail matters.
    _rnk = results_df[['gene', 'beta', 'pval']].dropna()
    _rnk['beta'] = np.sign(_rnk['beta']) * -np.log10(_rnk.pval)
    _vcs = _rnk.gene.value_counts()
    _rnk = _rnk[_rnk.gene.isin(_vcs.index[_vcs>1])]
    _rnk = _rnk.groupby('gene').mean().reset_index()
    covid_rank_score = _rnk.set_index('gene')['beta']
    gsea_res_COVID = nbu.two_step_prerank(
        rnk=_rnk[['gene', 'beta']],
        gene_sets=go_lib,
        n_p_final=n_p,
        min_size=5,
        max_size=20,
    )

    gsea_res_COVID["GO_ID"] = gsea_res_COVID.index.str.split("_").str[-1]
    genes_per_term_COVID = gsea_res_COVID[["matched_genes"]]
    gsea_res_COVID = gsea_res_COVID[["GO_ID", "es", "nes", "pval", "fdr"]]
    return covid_rank_score, genes_per_term_COVID, gsea_res_COVID, n_p


@app.cell
def _(gsea_res_COVID, nbu):
    # The term the manuscript calls the most significant program, taken from the table
    # rather than named in the text. Permutation p-values floor at 1/(n_p + 1), so
    # several terms can tie at the minimum; |NES| breaks the tie.
    _ranked = (
        gsea_res_COVID.astype({'nes': float, 'pval': float, 'fdr': float})
        .assign(abs_nes=lambda d: d.nes.abs())
        .sort_values(['pval', 'abs_nes'], ascending=[True, False])
    )
    _top = _ranked.iloc[0]
    nbu.record_value('covid_gsea_top_term', nbu.sentence_case(_top.GO_ID.rsplit(' ', 1)[0]), fmt='{}',
                     note='Most significant GO term in the GSEA on the cell-type-averaged '
                          'signed COVID ranking')
    nbu.record_value('covid_gsea_top_fdr', float(_top.fdr), fmt='{:.2g}',
                     note='FDR of the most significant COVID GSEA term')
    covid_top_term = _top.name
    return (covid_top_term,)


@app.cell
def _(
    covid_per_dataset,
    genes_per_term_COVID,
    gsea_res_COVID,
    min_qualifying_datasets,
    min_samples_per_condition,
    n_p,
    nbu,
    results_df,
):
    # Table S6
    _support = covid_per_dataset.groupby(['gene', 'cell_type']).agg(
        n_datasets=('Dataset', 'size'), n_cases=('n_cases', 'sum'),
        n_controls=('n_controls', 'sum'))
    _effects = results_df[['gene', 'cell_type', 'beta', 'pval', 'fdr']].merge(
        _support, left_on=['gene', 'cell_type'], right_index=True, how='left',
        validate='one_to_one')
    if _effects.n_datasets.isna().any():
        raise ValueError('a combined COVID effect has no per-dataset coefficient behind it')
    _effects = _effects.sort_values('pval')
    _effect_notes = {
        'gene': 'Gene symbol',
        'cell_type': 'Cell type',
        'beta': 'Change in v with COVID-19: inverse-variance weighted mean of the '
                'per-dataset coefficients (Per-dataset effects sheet)',
        'pval': 'Signed Stouffer combination of the per-dataset two-sided p-values',
        'fdr': 'Benjamini-Hochberg FDR over all (gene, cell type) rows',
        'n_datasets': 'Datasets contributing a coefficient',
        'n_cases': 'COVID-19 samples, summed over those datasets',
        'n_controls': 'Healthy samples, summed over those datasets',
    }
    _per_dataset_notes = {
        'gene': 'Gene symbol',
        'cell_type': 'Cell type',
        'Dataset': 'Dataset the coefficient was fitted in',
        'beta': 'COVID-19 coefficient of v ~ n + log_mu + disease, weighted least squares '
                'with weights 1 / v_sd^2, patients and healthy donors of this dataset only',
        'se': 'Standard error of beta',
        'pval': 'Two-sided p-value of beta (1 where the fit returned a non-finite value)',
        'n_cases': 'COVID-19 samples in the fit',
        'n_controls': 'Healthy samples in the fit',
    }
    _gsea = (
        gsea_res_COVID[['GO_ID', 'es', 'nes', 'pval', 'fdr']]
        .join(genes_per_term_COVID)
        .rename(columns={'GO_ID': 'term'})
        .astype({'es': float, 'nes': float, 'pval': float, 'fdr': float})
        .sort_values('pval')
    )
    _gsea_notes = {
        'term': 'GO Biological Process 2025 term, with its GO id',
        'es': 'Enrichment score',
        'nes': 'Normalized enrichment score; positive = enriched among genes that become '
               'more variable with COVID-19',
        'pval': f'Gene-permutation p-value ({n_p:,} permutations for terms that pass a '
                f'1,000-permutation screen at p <= 0.05; zero p-values floored at '
                f'1/(permutations + 1))',
        'fdr': 'Benjamini-Hochberg FDR over all terms tested',
        'matched_genes': 'Genes of the term present in the ranking, separated by ;',
    }
    nbu.write_table('../tables/TableS6_covid.xlsx', {
        'Effects': (
            _effects,
            f'Change in variability (v = log burst size - log burst frequency) with COVID-19, '
            f'per gene and cell type, combined over the five COVID-19 cohorts. A dataset '
            f'contributes when it has at least {min_samples_per_condition} COVID-19 and '
            f'{min_samples_per_condition} healthy samples, and a (gene, cell type) is '
            f'reported when at least {min_qualifying_datasets} datasets contribute. COVID_SC4 '
            f'samples not taken from blood are excluded; repeat samples from one patient '
            f'enter as separate samples.',
            _effect_notes),
        'Per-dataset effects': (
            covid_per_dataset,
            'The per-dataset coefficients combined in the Effects sheet.',
            _per_dataset_notes),
        'GSEA': (
            _gsea,
            'Preranked GSEA of GO Biological Process terms (5 to 20 genes). Each gene is '
            'scored by sign(beta) x -log10(p), averaged over the cell types it was tested '
            'in; genes tested in only one cell type are left out.',
            _gsea_notes),
    })
    return


@app.cell
def _(covid_top_term, genes_per_term_COVID, results_df):
    covid_top_term_genes = genes_per_term_COVID.loc[covid_top_term, 'matched_genes'].split(';')
    covid_top_term_effects = results_df[results_df.gene.isin(covid_top_term_genes)]
    return covid_top_term_effects, covid_top_term_genes


@app.cell
def _(
    covid_rank_score,
    covid_top_term,
    covid_top_term_effects,
    covid_top_term_genes,
    gsea_res_COVID,
    nbu,
    np,
    palette,
    plt,
    results_df,
):
    # One term's genes, cell type by cell type. Not a new test: the significance shown
    # is the GSEA's own, and the strip on top is descriptive. Its all-genes share is
    # computed exactly as covid_more_variable_frac.
    beta_color_limit = 1.0  # a few effects pass |1.5|; scaling to them would wash out the rest
    # White at zero, so a near-zero effect cannot be mistaken for an untested cell
    _cmap = plt.get_cmap('RdBu_r')
    _more_color, _less_color = _cmap(0.8), _cmap(0.2)
    _term = gsea_res_COVID.loc[covid_top_term]
    _cell_types = palette.index.tolist()
    # Rows in GSEA rank order, so the genes that drive the enrichment sit on top
    _gene_order = covid_rank_score[covid_top_term_genes].sort_values().index
    _effects = (covid_top_term_effects
                .pivot(index='gene', columns='cell_type', values='beta')
                .reindex(index=_gene_order, columns=_cell_types))
    _more_frac = {'All genes': np.mean(results_df.beta > 0),
                  'This term': np.mean(covid_top_term_effects.beta > 0)}
    _n_effects = {'All genes': len(results_df), 'This term': len(covid_top_term_effects)}
    with plt.rc_context(nbu.PANEL_RC):
        # Panels a and b stack beside this one, so it is as tall as both plus the gap between
        # them; compose_figures warns when the two columns stop ending level
        _fig, (_ax_share, _ax_heat) = plt.subplots(
            2, 1, figsize=(nbu.panel_width(2), 4.47), height_ratios=[1, 6],
            layout='constrained')

        for _y, (_group, _frac) in enumerate(_more_frac.items()):
            _ax_share.barh(_y, _frac, color=_more_color)
            _ax_share.barh(_y, 1 - _frac, left=_frac, color=_less_color)
            _ax_share.text(_frac / 2, _y, f'{_frac:.0%} more variable', ha='center',
                           va='center', color='white')
            _ax_share.text((1 + _frac) / 2, _y, f'{1 - _frac:.0%} less variable',
                           ha='center', va='center', color='white')
        _ax_share.set_yticks(range(len(_more_frac)),
                             [f'{_g}\n({_n_effects[_g]:,})' for _g in _more_frac])
        _ax_share.set_ylim(len(_more_frac) - 0.5, -0.5)
        _ax_share.set_xlim(0, 1)
        _ax_share.xaxis.set_major_formatter('{x:.0%}')
        _ax_share.set_xlabel('Share of gene–cell type effects in COVID-19')
        _ax_share.spines[['top', 'right']].set_visible(False)
        _ax_share.set_title(f'{nbu.sentence_case(_term.GO_ID.rsplit(" ", 1)[0])}: GSEA NES = '
                            f'{float(_term.nes):.2f}, FDR = {float(_term.fdr):.2g}')

        # Masked cells are not drawn, so untested gene-cell type pairs show this hatching
        _ax_heat.add_patch(plt.Rectangle((0, 0), *_effects.shape[::-1], fill=False,
                                         hatch='//////', edgecolor='#cccccc', lw=0,
                                         zorder=0))
        _mesh = _ax_heat.pcolormesh(np.ma.masked_invalid(_effects.values), cmap=_cmap,
                                    vmin=-beta_color_limit, vmax=beta_color_limit,
                                    edgecolors='white', linewidth=0.5)
        _ax_heat.set_yticks(np.arange(len(_gene_order)) + 0.5, _gene_order)
        _ax_heat.set_xticks(np.arange(len(_cell_types)) + 0.5, _cell_types,
                            rotation=45, ha='right', rotation_mode='anchor')
        for _tick, _ct in zip(_ax_heat.get_xticklabels(), _cell_types):
            _tick.set_color(palette.loc[_ct].iloc[0])
        _ax_heat.invert_yaxis()
        _ax_heat.tick_params(length=0)
        _ax_heat.spines[:].set_visible(False)
        _colorbar = _fig.colorbar(_mesh, ax=_ax_heat, location='bottom', shrink=0.5,
                                  aspect=25, extend='both')
        _colorbar.set_label('Change in variability (v) with COVID-19; hatched: not tested')
        _colorbar.outline.set_linewidth(0.4)
        _fig.savefig('../figures/main/covid_top_term.pdf', transparent=True)
    plt.show()
    return


@app.cell
def _(nbu, results_df):
    # STAT1 is the manuscript's example of an interferon gene becoming more uniform.
    # The denominator is the cell types where it was tested, not all nine.
    _stat_one = results_df[results_df.gene == 'STAT1']
    nbu.record_value('stat_one_tested_cell_types', int(len(_stat_one)), fmt='{:d}',
                     note='Cell types where STAT1 has a COVID coefficient')
    return


if __name__ == "__main__":
    app.run()
