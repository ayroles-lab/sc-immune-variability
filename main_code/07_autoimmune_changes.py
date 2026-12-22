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
    Measures how transcriptional variability (`v = log(burst size) - log(burst frequency)`) changes in lupus, rheumatoid arthritis and other autoimmune conditions, and asks which genes and pathways move in all three.
    """)
    return


@app.cell
def _():
    import os

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    import seaborn as sns
    from tqdm import tqdm
    from scipy.stats import false_discovery_control
    from scipy.special import gammaln
    import scipy.stats
    import gseapy
    from matplotlib_venn import venn3

    import notebook_utils as nbu

    return (
        Rectangle,
        false_discovery_control,
        gammaln,
        gseapy,
        nbu,
        np,
        os,
        pd,
        plt,
        scipy,
        sns,
        tqdm,
        venn3,
    )


@app.cell
def _(os):
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    return


@app.cell
def _(np, plt):
    np.random.seed(0)
    plt.rcParams["font.sans-serif"] = "Noto Sans"
    return


@app.cell
def _():
    diseases = [
        "SLE",
        "RA",
        "Other_AI",
    ]
    return (diseases,)


@app.cell
def _(pd):
    v_estimates = pd.read_parquet("../../data/v_estimates.parquet")
    v_estimates = v_estimates[v_estimates.Dataset.isin(['SLE_CLUES', 'RA_ALTRA', 'InflammationAtlas', 'SLE_Pediatric'])]
    return (v_estimates,)


@app.cell
def _(v_estimates):
    v_estimates_1 = v_estimates[~v_estimates.gene.str.startswith('RP')]
    return (v_estimates_1,)


@app.cell
def _(pd, v_estimates_1):
    v_estimates_1.index = pd.MultiIndex.from_frame(v_estimates_1[['gene', 'cell_type', 'SampleID']])
    v_estimates_2 = v_estimates_1.sort_index()
    return (v_estimates_2,)


@app.cell
def _(diseases, pd, v_estimates_2):
    v_estimates_reg = v_estimates_2.copy()
    v_estimates_reg.loc[v_estimates_reg.disease == 'PSA', 'disease'] = 'Other_AI'
    v_estimates_reg.loc[v_estimates_reg.disease == 'PS', 'disease'] = 'Other_AI'
    v_estimates_reg.loc[v_estimates_reg.disease == 'CD', 'disease'] = 'Other_AI'
    v_estimates_reg.loc[v_estimates_reg.disease == 'UC', 'disease'] = 'Other_AI'
    v_estimates_reg.loc[v_estimates_reg.disease == 'cirrhosis', 'disease'] = 'Other_AI'
    v_estimates_reg.loc[v_estimates_reg.disease == 'Control', 'disease'] = 'Healthy'
    v_estimates_reg = v_estimates_reg[(v_estimates_reg.disease.isin(diseases)) | (v_estimates_reg.disease=='Healthy')]
    v_estimates_reg.index = pd.MultiIndex.from_frame(v_estimates_reg[['gene', 'cell_type', 'SampleID']])
    v_estimates_reg = v_estimates_reg.sort_index()
    return (v_estimates_reg,)


@app.cell
def _(nbu, v_estimates_reg):
    # [[sec:07.cohort]] Autoimmune cohort
    # One row per donor. SampleID is only unique within a dataset, so Dataset is part of
    # the key -- grouping on SampleID alone would silently merge donors across cohorts.
    metadata = (
        v_estimates_reg[["SampleID", "Dataset", "age", "sex", "disease"]]
        .reset_index(drop=True)
        .groupby(["SampleID", "Dataset"])
        .first()
        .reset_index()
    )
    nbu.record_value('autoimmune_donors', int((metadata.disease != 'Healthy').sum()),
                     fmt='{:d}',
                     note='Donors with an autoimmune diagnosis across the four cohorts')
    nbu.record_value('sle_donors', int((metadata.disease == 'SLE').sum()), fmt='{:d}',
                     note='Lupus donors')
    nbu.record_value('ra_donors', int((metadata.disease == 'RA').sum()), fmt='{:d}',
                     note='Rheumatoid arthritis donors')
    nbu.record_value('other_ai_donors', int((metadata.disease == 'Other_AI').sum()), fmt='{:d}',
                     note='Donors in the pooled other-autoimmune group')
    nbu.record_value('autoimmune_healthy_donors', int((metadata.disease == 'Healthy').sum()),
                     fmt='{:d}',
                     note='Healthy donors in the four autoimmune cohorts')
    return


@app.cell
def _(false_discovery_control, gammaln, nbu, np, pd, scipy, tqdm):
    def _cohens_d_from_wls(res, var, alpha=0.1, denom="uncond"):
        """
        Cohen's d for a 0/1 predictor `var` in a fitted statsmodels WLS results object.
        denom   : "uncond"  -> divide by weighted SD of Y (comparable across outcomes)
                  "partial" -> divide by weighted residual SD (covariate-adjusted, ANCOVA-style)
        se_kind : "bse" or "HC0".."HC3" -> which SE feeds the d confidence interval
        """
        w = np.asarray(res.model.weights, float)
        y = np.asarray(res.model.endog, float)

        names = list(res.model.exog_names)
        j = names.index(var)
        x = np.asarray(res.model.exog[:, j], float)     # original (unwhitened) predictor
        ctrl = (x == 0)



        y = y[ctrl]
        w = w[ctrl]

        beta = res.params[var]
        se = res.bse[var]

        ybar = np.average(y, weights=w)
        sd = np.sqrt(np.average((y - ybar) ** 2, weights=w))      # scale-invariant
        n_eff = w.sum() ** 2 / np.sum(w ** 2)                  # Kish effective n
        m = n_eff - 1.0

        d = beta / sd
        var_d = (se / sd) ** 2 + d ** 2 / (2.0 * m)

        J = np.exp(gammaln(m / 2.0) - np.log(np.sqrt(m / 2.0)) - gammaln((m - 1.0) / 2.0))
        g, se_g = J * d, J * np.sqrt(var_d)

        z = scipy.stats.norm.ppf(1 - alpha / 2)
        lo, hi = g - z * se_g, g + z * se_g
        near_zero = 0.0 if lo <= 0 <= hi else (lo if g > 0 else hi)
        return near_zero

    def compute_disease_betas(df, diseases, min_disease_samples=5, return_per_dataset=False):
        '''Per (gene, cell_type, disease) effect of disease on variability v.

        For each (gene, cell_type, disease) we fit a per-dataset weighted least squares
        regression on healthy + disease samples only,
            v ~ n + log_mu + C(disease, ref='Healthy'),  weights = 1 / v_sd**2,
        then combine the disease coefficients (betas) across datasets and combine their
        p-values with Stouffer's method. log_mu and n enter purely as covariates so the
        reported beta is a change in *variability* (v = log(burst size) - log(burst
        frequency)), separated from any mean-expression or sequencing-depth shift. Age and
        sex are deliberately NOT adjusted for: the contrast is within-dataset, and these
        cohorts are female-skewed enough (consistent with SLE/RA epidemiology) that a sex
        term is collinear with disease status -- InflammationAtlas's 16 SLE donors are all
        female, exactly so. The manuscript states this and reads the coefficients as a
        case-vs-control contrast; do not describe them as age- or sex-adjusted.

        min_disease_samples: a dataset needs >= this many disease samples (and >= this many
        healthy) to contribute a coefficient, so a slope is estimable from either group.

        Returns results_df (gene, cell_type, beta_{d}, p_{d}, fdr_{d}). If return_per_dataset,
        also returns the un-shrunk, un-averaged per-(gene, cell_type, disease, Dataset) betas,
        used for cross-dataset reproducibility checks.
        '''
        cts = sorted(df.cell_type.unique())
        per_dataset_records = []
        raw_groups = []  # one dict per (gene, cell_type): {'gene', 'cell_type', disease: {'betas', 'ses', 'ps'}}
        for _g in tqdm(df.gene.unique()):
            g_block = df.loc[_g]
            for _ct in cts:
                if _ct not in g_block.cell_type.values:
                    continue
                subset = g_block.loc[_ct]
                if 'Healthy' not in subset.disease.values:
                    continue
                group = {'gene': _g, 'cell_type': _ct}
                for d in diseases:
                    ds_betas, ds_ses, ds_ps, ds_ds = [], [], [], []
                    for ds in subset.Dataset.unique():
                        ds_data = subset[(subset.Dataset == ds) & subset.disease.isin(['Healthy', d])]
                        ds_data = ds_data[['v', 'n', 'log_mu', 'disease', 'v_sd']]
                        n_disease = (ds_data.disease == d).sum()
                        n_healthy = (ds_data.disease == 'Healthy').sum()
                        if n_disease < min_disease_samples or n_healthy < min_disease_samples:
                            continue
                        mod, key = nbu.fit_disease_wls(ds_data, d)
                        if key not in mod.params.index:
                            continue
                        _b, _se, _p = mod.params.loc[key], mod.bse.loc[key], mod.pvalues.loc[key]
                        if not (np.isfinite(_p)):
                            continue
                        _d = _cohens_d_from_wls(mod, key)
                        if not (np.isfinite(_b) and np.isfinite(_se) and _se > 0):
                            continue
                        ds_betas.append(_b)
                        ds_ses.append(_se)
                        ds_ps.append(_p)
                        ds_ds.append(_d)
                        if return_per_dataset:
                            per_dataset_records.append({
                                'gene': _g, 'cell_type': _ct, 'disease': d, 'Dataset': ds,
                                'beta': _b, 'se': _se, 'p': _p, 'd': _d, 'n_disease': n_disease, 'n_healthy': n_healthy,
                            })
                    group[d] = {'betas': ds_betas, 'ses': ds_ses, 'ps': ds_ps, 'ds' : ds_ds}
                raw_groups.append(group)

        genes, cell_types = [], []
        betas = {d: [] for d in diseases}
        ps = {d: [] for d in diseases}
        ds = {d: [] for d in diseases}
        for group in raw_groups:
            genes.append(group['gene'])
            cell_types.append(group['cell_type'])
            for d in diseases:
                ds_betas, ds_ses, ds_ps, ds_ds = group[d]['betas'], group[d]['ses'], group[d]['ps'], group[d]['ds']
                if not ds_betas:
                    betas[d].append(np.nan)
                    ps[d].append(np.nan)
                    ds[d].append(np.nan)
                    continue
                betas[d].append(nbu.inverse_var_weighted_mean(ds_betas, ds_ses))
                combined_p = nbu.signed_stouffer(ds_betas, ds_ps)
                ps[d].append(combined_p)
                ds[d].append(nbu.inverse_var_weighted_mean(ds_ds, ds_ses))

        results_df = pd.DataFrame({'gene': genes, 'cell_type': cell_types})
        for d in diseases:
            results_df[f'beta_{d}'] = betas[d]
            results_df[f'p_{d}'] = ps[d]
            results_df[f'd_{d}'] = ds[d]
        # A (gene, cell type) with too few donors for a fit in every disease was never tested.
        # Keeping it would count its gene as tested and inflate the Enrichr background below.
        results_df = results_df.dropna(subset=[f'p_{d}' for d in diseases], how='all').reset_index(drop=True)
        # Per-disease BH FDR (false_discovery_control corrects down each column independently).
        for _i, d in enumerate(diseases):
            finite_p = np.isfinite(results_df[f'p_{d}'])
            fdr = false_discovery_control(results_df[f'p_{d}'][finite_p], method='bh')
            results_df[f'fdr_{d}'] = np.nan
            results_df.loc[finite_p, f'fdr_{d}'] = fdr
        if return_per_dataset:
            return results_df, pd.DataFrame(per_dataset_records)
        return results_df

    return (compute_disease_betas,)


@app.cell
def _(compute_disease_betas, diseases, v_estimates_reg):
    # [[sec:07.disease-betas]] Variability change per disease
    # return_per_dataset keeps the un-averaged dataset-level betas for the SLE
    # cross-dataset reproducibility check (A3), computed in the same single pass.
    results_df, per_dataset_betas = compute_disease_betas(
        v_estimates_reg, diseases, return_per_dataset=True
    )
    return per_dataset_betas, results_df


@app.cell
def _(diseases, os, pd, results_df):
    # Melted to the same long schema 08 writes, so 09 can concatenate the two files.
    # A (gene, cell type) with no qualifying dataset for a disease is NaN in all four of
    # that disease's columns, so those rows are dropped rather than written as blanks.
    autoimmune_effects_dir = '../../data/disease_effects'
    os.makedirs(autoimmune_effects_dir, exist_ok=True)
    autoimmune_v_effects = pd.concat([
        results_df[['gene', 'cell_type']].assign(
            condition=_d,
            beta=results_df[f'beta_{_d}'],
            pval=results_df[f'p_{_d}'],
            fdr=results_df[f'fdr_{_d}'],
        )
        for _d in diseases
    ]).dropna(subset=['beta', 'pval'])
    autoimmune_v_effects.to_csv(os.path.join(autoimmune_effects_dir, 'autoimmune_v_effects.csv'),
                                index=False)
    return (autoimmune_v_effects,)


@app.cell
def _(nbu, np, results_df):
    # Counts the manuscript quotes for the volcano panel. A fraction is over
    # (gene, cell type) tests, matching how 08 reports the COVID fractions; a count of
    # genes is over unique genes significant in at least one cell type, matching how the
    # Venn below builds its per-disease sets.
    autoimmune_fdr_cutoff = 0.05

    def _sig_genes(disease, direction):
        _sig = results_df[(results_df[f'fdr_{disease}'] < autoimmune_fdr_cutoff)
                          & (direction * results_df[f'beta_{disease}'] > 0)]
        return int(_sig.gene.nunique())

    def _up_frac(disease):
        return 100 * np.mean(results_df[f'beta_{disease}'].dropna() > 0)

    nbu.record_value('autoimmune_genes_tested', int(results_df.gene.nunique()), fmt='{:,}',
                     note='Genes with at least one testable (gene, cell type) combination')
    nbu.record_value('sle_up_frac', _up_frac('SLE'), fmt='{:.0f}',
                     note='Percent of tested (gene, cell type) combinations with a positive lupus beta')
    nbu.record_value('ra_up_frac', _up_frac('RA'), fmt='{:.0f}',
                     note='Percent of tested (gene, cell type) combinations with a positive RA beta')
    nbu.record_value('other_ai_up_frac', _up_frac('Other_AI'), fmt='{:.0f}',
                     note='Percent of tested (gene, cell type) combinations with a positive other-autoimmune beta')
    nbu.record_value('sle_sig_up', _sig_genes('SLE', 1), fmt='{:d}',
                     note='Genes significantly more variable in lupus (FDR < 0.05, any cell type)')
    nbu.record_value('sle_sig_down', _sig_genes('SLE', -1), fmt='{:d}',
                     note='Genes significantly less variable in lupus (FDR < 0.05, any cell type)')
    nbu.record_value('ra_sig_up', _sig_genes('RA', 1), fmt='{:d}',
                     note='Genes significantly more variable in RA (FDR < 0.05, any cell type)')
    nbu.record_value('ra_sig_down', _sig_genes('RA', -1), fmt='{:d}',
                     note='Genes significantly less variable in RA (FDR < 0.05, any cell type)')
    nbu.record_value('other_ai_sig_up', _sig_genes('Other_AI', 1), fmt='{:d}',
                     note='Genes significantly more variable in other autoimmune disease (FDR < 0.05, any cell type)')
    nbu.record_value('other_ai_sig_down', _sig_genes('Other_AI', -1), fmt='{:d}',
                     note='Genes significantly less variable in other autoimmune disease (FDR < 0.05, any cell type)')
    return (autoimmune_fdr_cutoff,)


@app.cell
def _(autoimmune_fdr_cutoff, diseases, nbu, plt, results_df):
    _titles = ['Lupus', 'Rheumatoid arthritis', 'Other autoimmune']
    with plt.rc_context(nbu.PANEL_RC):
        # As tall as panel a beside it (schematic_panels.py); compose_figures warns when they differ
        _fig, _axes = plt.subplots(1, 3, figsize=(nbu.panel_width(2), 3.0), sharex=True,
                                   sharey=True, layout='constrained')
        for _d, _ax, _t in zip(diseases, _axes, _titles):
            _sig = results_df[f'fdr_{_d}'] < autoimmune_fdr_cutoff
            for _mask, _color in [(_sig & (results_df[f'beta_{_d}'] < 0), 'blue'),
                                  (_sig & (results_df[f'beta_{_d}'] > 0), 'red'),
                                  (~_sig, 'grey')]:
                _ax.scatter(results_df.loc[_mask, f'beta_{_d}'], results_df.loc[_mask, f'fdr_{_d}'],
                            s=0.6, color=_color, linewidths=0, rasterized=True)
            _ax.set_title(_t)
            _ax.set_xlabel('Change in v')
        _axes[0].set_ylabel('FDR')
        _axes[0].set_yscale('log')
        _axes[0].set_ylim(1.1, 5e-6)
        # A log axis puts eight minor ticks in every decade, a dense comb at this size;
        # the labelled decades are enough to read FDR from.
        for _ax in _axes:
            _ax.minorticks_off()
        _fig.savefig('../figures/main/autoimmune_volcanos.pdf', transparent=True)
    plt.show()
    return


@app.cell
def _(diseases, false_discovery_control, gseapy, np, pd, results_df):
    # [[sec:07.per-disease-gsea]] GO enrichment per disease
    # GO Biological Process enrichment on the per-gene variability ranking, per disease.
    # Positive NES = enriched among genes that become MORE variable under the disease.
    n_p = 20_000  # permutations; gives stable p-values down to ~1/n_p
    gsea_by_disease = {}
    for _d in diseases:
        _all_ct = []
        for _ct in results_df.cell_type.unique():
            print(_d, _ct)
            _rnk = results_df[results_df.cell_type==_ct][['gene', f'beta_{_d}', f'p_{_d}', f'd_{_d}']].dropna()
            # -log10(p), not log(p): gseapy re-sorts the ranking in descending order, so the
            # score must be largest for significant increases. sign(beta) * log(p) put the
            # significant decreases on top and inverted every NES (fixed November 2026).
            _rnk['signed_log_p'] = np.sign(_rnk[f'beta_{_d}']) * -np.log10(_rnk[f'p_{_d}'])
            _rnk['rnk'] = _rnk[f'signed_log_p']
            # _rnk['rnk'] = _rnk[f'd_{_d}']
            # gseapy raises LookupError when no GO term keeps its 15-gene minimum inside the
            # ranked list, which happens for the smallest (disease, cell type) lists (e.g.
            # ~56 genes). That combination has no testable term, so it is skipped by name;
            # any other failure propagates.
            try:
                _res = gseapy.prerank(
                    rnk=_rnk[['gene', 'rnk']].sort_values('rnk'),
                    gene_sets=['GO_Biological_Process_2025'],
                    permutation_num=n_p,
                    min_size=15,  # gseapy's default, made explicit for the Methods
                    max_size=100,
                )
            except LookupError:
                print(f'SKIPPED GSEA {_d} {_ct}: no GO term passes the size filter in {len(_rnk)} genes')
                continue
            _g = pd.DataFrame(_res.results).T
            _g['GO_ID'] = _g.index.str.split('_').str[-1]
            # _g = _g[['GO_ID', 'es', 'nes', 'pval', 'fdr']]
            _g.pval = pd.to_numeric(_g.pval)
            _g.nes = pd.to_numeric(_g.nes)
            _g.loc[_g.pval == 0, 'pval'] = 1 / (n_p + 1)  # floor zeros before FDR
            _g['label'] = _g['GO_ID'].str.split(' ').str[:-1].str.join(' ')
            _g['cell_type'] = _ct
            _all_ct.append(_g)
        gsea_by_disease[_d] = pd.concat(_all_ct)
        gsea_by_disease[_d]['fdr'] = false_discovery_control(gsea_by_disease[_d].pval)
    return gsea_by_disease, n_p


@app.cell
def _(diseases, gsea_by_disease, nbu, np, pd, plt, sns):
    # Top/bottom GO terms per disease. Bars left of 0 = less variable, right = more variable.

    _titles = {'SLE': 'Lupus', 'RA': 'Rheumatoid arthritis', 'Other_AI': 'Other autoimmune'}
    _fig, _axs = plt.subplots(1, len(diseases), figsize=(7 * len(diseases), 8), sharex=True)
    for _ax, _d in zip(np.atleast_1d(_axs), diseases):
        _res = gsea_by_disease[_d]
        _top = pd.concat([_res.sort_values('nes')[:8], _res.sort_values('nes')[-8:]]).copy()
        _top['wrapped_label'] = _top['label'].apply(nbu.sentence_case).apply(nbu.wrap_label)
        _slf = -np.log10(_top['fdr'].astype(float)) * np.sign(_top['nes'])
        _absmax = np.abs(_slf).max() or 1.0
        _norm = plt.Normalize(vmin=-_absmax, vmax=_absmax)
        _cmap = plt.get_cmap('coolwarm')
        _palette = {lbl: _cmap(_norm(val)) for lbl, val in zip(_top['wrapped_label'], _slf)}
        sns.barplot(_top, x='nes', y='wrapped_label', hue='wrapped_label',
                    palette=_palette, legend=False, ax=_ax)
        _ax.axvline(0, color='k', lw=0.5)
        _ax.set_yticks([])
        _ax.set_ylabel('')
        _ax.set_xlabel('NES  (<0 less variable | >0 more variable)')
        _ax.set_title(_titles.get(_d, _d), fontsize=14)
        for _i, (_, _row) in enumerate(_top.iterrows()):
            _nes = _row['nes']
            if _nes < 0:
                _ax.text(0.05, _i, _row['wrapped_label'], ha='left', va='center', fontsize=8)
            else:
                _ax.text(-0.05, _i, _row['wrapped_label'], ha='right', va='center', fontsize=8)
        _ax.spines[['top', 'right', 'left']].set_visible(False)
    _fig.suptitle('GO terms by variability change under autoimmune disease', fontsize=15)
    plt.tight_layout()
    plt.savefig('../figures/supplementary/gsea_autoimmune.png', transparent=True, dpi=300, bbox_inches='tight')
    plt.show()
    return


@app.cell
def _(diseases, nbu, results_df):
    # [[sec:07.shared-genes]] Genes shared across autoimmune diseases
    # Balanced alternative to the FDR<0.05 gene sets above: a fixed FDR cutoff gives
    # very different set sizes per disease (SLE_CLUES has ~10x the samples of
    # RA_ALTRA), which makes the Venn overlaps and shared-enrichment set hard to
    # compare across diseases. Instead, rank genes by raw (uncorrected) p-value and
    # take a fixed number per direction per disease -- each gene contributes only its
    # most significant (lowest p) cell-type row, so no gene can occupy more than one
    # slot by virtue of being tested in several cell types.
    top_n = 500  # genes per direction per disease; balances set sizes across diseases with very different power
    top_n_up_sets = {}
    top_n_down_sets = {}
    for _d in diseases:
        _sub = results_df[['gene', f'beta_{_d}', f'p_{_d}']].dropna()
        _best = _sub.loc[_sub.groupby('gene')[f'p_{_d}'].idxmin()]
        top_n_up_sets[_d] = set(_best[_best[f'beta_{_d}'] > 0].nsmallest(top_n, f'p_{_d}')['gene'])
        top_n_down_sets[_d] = set(_best[_best[f'beta_{_d}'] < 0].nsmallest(top_n, f'p_{_d}')['gene'])

    nbu.record_value('autoimmune_top_n', top_n, fmt='{:d}',
                     note='Genes taken per direction per disease when building the balanced shared set')
    nbu.record_value('autoimmune_shared_up', len(set.intersection(*top_n_up_sets.values())), fmt='{:d}',
                     note='Genes in the top-N more-variable set of all three autoimmune disease groups')
    return top_n, top_n_down_sets, top_n_up_sets


@app.cell
def _(diseases, nbu, plt, top_n, top_n_up_sets, venn3):
    # Same Venn comparison as above, but on the balanced top-N sets instead of the
    # FDR<0.05 sets, so overlap size differences reflect biology rather than which
    # disease's dataset happened to have more power.
    _titles = {'SLE': 'Lupus', 'RA': 'Rheumatoid\narthritis', 'Other_AI': 'Other\nautoimmune'}
    _labels = [_titles.get(_d, _d) for _d in diseases]
    with plt.rc_context(nbu.PANEL_RC):
        _fig, _ax = plt.subplots(figsize=(nbu.panel_width(1), 1.7), layout='constrained')
        _venn = venn3([top_n_up_sets[_d] for _d in diseases], set_labels=_labels, ax=_ax)
        for _text in _venn.subset_labels:
            if _text is not None:
                _text.set_fontsize(5.5)
        for _text in _venn.set_labels:
            _text.set_fontsize(6)
        _ax.set_title(f'Top {top_n} genes more variable\nin each disease group')
        _fig.savefig('../figures/main/venn_autoimmune_up.pdf', transparent=True)
    plt.show()
    return


@app.cell
def _(diseases, plt, top_n, top_n_down_sets, venn3):
    # Same Venn comparison as above, but on the balanced top-N sets instead of the
    # FDR<0.05 sets, so overlap size differences reflect biology rather than which
    # disease's dataset happened to have more power.
    _titles = {'SLE': 'Lupus', 'RA': 'Rheumatoid arthritis', 'Other_AI': 'Other autoimmune'}
    _labels = [_titles.get(_d, _d) for _d in diseases]
    _fig, _ax = plt.subplots(1, 1, figsize=(6, 6))
    venn3([top_n_down_sets[_d] for _d in diseases], set_labels=_labels, ax=_ax)
    _ax.set_title(f'Top {top_n} genes with decreased variability\n(by raw p-value)')
    plt.tight_layout()
    plt.savefig('../figures/supplementary/venn_autoimmune_down.pdf', format='pdf', transparent=True, bbox_inches='tight')
    plt.show()
    return


@app.cell
def _(diseases, np, results_df, tqdm):
    # For each top_n, compare the observed 3-way shared-gene count (same
    # construction as the balanced Venn above) against a null background: n_draws
    # random sets per disease, drawn independently from that disease's own
    # tested-gene pool (not restricted by the sign of beta, matching a null of "no
    # shared signal"), gives a distribution of 3-way overlap sizes expected by chance.
    # Each gene enters at its lowest p across the cell types it was tested in, so a
    # gene tested in more cell types has more chances at a small p and makes every
    # disease's top-N more often by multiplicity alone (the shared genes were tested
    # in a median of 3-5 cell types, the rest in 1-2). The null therefore matches the
    # observed set's composition: per draw, as many genes from each
    # number-of-cell-types-tested stratum as the observed set holds. That also matches
    # set size, so a direction whose pool runs out before top_n is drawn at its real size.
    top_n_range = range(1, 800)
    n_draws = 1000  # random draws per top_n for the null background
    percentile_lo, percentile_hi = 5, 95  # background band plotted below

    _best_by_disease = {}
    for _d in diseases:
        _sub = results_df[['gene', f'beta_{_d}', f'p_{_d}']].dropna()
        _best = _sub.loc[_sub.groupby('gene')[f'p_{_d}'].idxmin()].set_index('gene')
        _best['n_cell_types'] = _sub.groupby('gene').size()
        _best_by_disease[_d] = _best
    _max_cell_types = max(int(_best.n_cell_types.max()) for _best in _best_by_disease.values())

    # Rank each disease's up/down gene pool by p-value once, up front, so the
    # per-top_n step below is a slice instead of a fresh sort.
    _direction_masks = {'up': lambda b, d: b[f'beta_{d}'] > 0, 'down': lambda b, d: b[f'beta_{d}'] < 0}
    _ranked = {}
    for _direction, _mask in _direction_masks.items():
        for _d in diseases:
            _b = _best_by_disease[_d]
            _b = _b[_mask(_b, _d)].sort_values(f'p_{_d}')
            _ranked[_direction, _d] = (_b.index.tolist(), _b.n_cell_types.to_numpy())

    # Each draw is a random order of a disease's pool within every stratum; its set at
    # a given top_n takes the first genes of each stratum's order. One order per draw
    # serves every top_n, so a draw's set at N is a subset of its set at N + 1, as the
    # observed sets are. Only genes tested in all three diseases can be shared, so the
    # orders are kept for those columns alone.
    _rng = np.random.default_rng(0)
    _shared_pool = sorted(set.intersection(*(set(_best.index) for _best in _best_by_disease.values())))
    _draw_rank = {}
    _shared_pool_strata = {}
    for _d in diseases:
        _strata = _best_by_disease[_d].n_cell_types.to_numpy()
        _keys = _rng.random((n_draws, len(_strata)))
        _ranks = np.empty(_keys.shape, dtype=np.int32)
        for _k in np.unique(_strata):
            _cols = np.flatnonzero(_strata == _k)
            _ranks[:, _cols] = _keys[:, _cols].argsort(axis=1).argsort(axis=1)
        _cols = _best_by_disease[_d].index.get_indexer(_shared_pool)
        _draw_rank[_d] = _ranks[:, _cols]
        _shared_pool_strata[_d] = _strata[_cols]

    n_shared = {'up': [], 'down': []}
    background_lo = {'up': [], 'down': []}
    background_hi = {'up': [], 'down': []}
    for _top_n in tqdm(top_n_range):
        for _direction in n_shared:
            _observed_sets = []
            _in_draw = np.ones((n_draws, len(_shared_pool)), dtype=bool)
            for _d in diseases:
                _genes, _strata = _ranked[_direction, _d]
                _observed_sets.append(set(_genes[:_top_n]))
                _per_stratum = np.bincount(_strata[:_top_n], minlength=_max_cell_types + 1)
                _in_draw &= _draw_rank[_d] < _per_stratum[_shared_pool_strata[_d]]
            n_shared[_direction].append(len(set.intersection(*_observed_sets)))
            _background_shared = _in_draw.sum(axis=1)
            background_lo[_direction].append(np.percentile(_background_shared, percentile_lo))
            background_hi[_direction].append(np.percentile(_background_shared, percentile_hi))
    return (
        background_hi,
        background_lo,
        n_shared,
        percentile_hi,
        percentile_lo,
        top_n_range,
    )


@app.cell
def _(diseases, nbu, np, pd, results_df, top_n_up_sets):
    # Exact p-value for the observed 3-way overlap at top_n, under the same
    # cell-types-matched null as the sweep above; the sweep's 1000 draws could only
    # bound p at 1/1000. Under that null each disease's set is a uniform sample within
    # each number-of-cell-types-tested stratum, independently across diseases, so a
    # gene tested in all three diseases is in all three sets with probability
    # prod_d(selected / pool) for its stratum in each disease. The overlap is the sum of
    # those indicators. Treating them as independent gives a Poisson-binomial whose
    # upper tail is conservative: sampling without replacement within a stratum makes
    # the indicators negatively associated, which narrows the true tail
    # (Dubhashi & Ranjan 1998).
    _p_in_set = []
    for _d in diseases:
        _n_cell_types = results_df[['gene', f'beta_{_d}', f'p_{_d}']].dropna().groupby('gene').size()
        _selected = _n_cell_types[_n_cell_types.index.isin(top_n_up_sets[_d])].value_counts()
        _p_by_stratum = _selected / _n_cell_types.value_counts()
        _p_in_set.append(pd.Series(_p_by_stratum.reindex(_n_cell_types.to_numpy()).fillna(0).to_numpy(),
                                   index=_n_cell_types.index))
    _p_shared = pd.concat(_p_in_set, axis=1, join='inner').prod(axis=1).to_numpy()

    _overlap_pmf = np.zeros(len(_p_shared) + 1)
    _overlap_pmf[0] = 1.0
    for _p in _p_shared:
        _overlap_pmf[1:] = _overlap_pmf[1:] * (1 - _p) + _overlap_pmf[:-1] * _p
        _overlap_pmf[0] *= 1 - _p
    _observed = len(set.intersection(*top_n_up_sets.values()))
    _shared_p = _overlap_pmf[_observed:].sum()

    nbu.record_value('autoimmune_shared_expected', _p_shared.sum(), fmt='{:.0f}',
                     note='Expected 3-way overlap of the top_n more-variable sets under the cell-types-matched null')
    # Quoted as an exponent so the paper can write $p < 10^{-x}$ rather than a raw float.
    nbu.record_value('autoimmune_shared_p_exp', int(np.floor(-np.log10(_shared_p))), fmt='{:d}',
                     note='Order of magnitude of the exact (Poisson-binomial) p for the 3-way more-variable overlap')
    return


@app.cell
def _(
    background_hi,
    background_lo,
    n_shared,
    percentile_hi,
    percentile_lo,
    plt,
    top_n_range,
):
    _x = list(top_n_range)
    _fig, _ax = plt.subplots(1, 1, figsize=(6, 5))
    # The null is matched to each direction's observed sets, so each curve has its own band.
    _colors = {'up': 'red', 'down': 'blue'}
    _labels = {'up': 'Observed v increase\n(top-N by p-value)', 'down': 'Observed v decrease\n(top-N by p-value)'}
    for _direction, _color in _colors.items():
        _ax.fill_between(_x, background_lo[_direction], background_hi[_direction], color=_color, alpha=0.15, lw=0,
                         label=f'Matched background, {_direction} ({percentile_lo}th-{percentile_hi}th pct)')
        _ax.plot(_x, n_shared[_direction], color=_color, lw=1.5, label=_labels[_direction])
    _ax.set_xlabel('Genes per disease (top N by raw p-value)')
    _ax.set_ylabel('Genes shared across all three diseases')
    _ax.legend(frameon=False, fontsize=11)
    _ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    plt.savefig('../figures/supplementary/autoimmune_shared_genes.pdf', format='pdf', transparent=True, bbox_inches='tight')
    plt.show()
    return


@app.cell
def _(diseases, false_discovery_control, gseapy, results_df, top_n_up_sets):
    # [[sec:07.shared-enrichment]] What the shared genes are
    # Enrichr on genes in the balanced top-N up set for ALL three disease groups,
    # using every gene tested in at least one disease group as the background, not the full genome.
    _background = list(results_df.gene.unique())
    _top_n_shared_up = set.intersection(*(top_n_up_sets[_d] for _d in diseases))

    _enr = gseapy.enrich(
        gene_list=list(_top_n_shared_up),
        gene_sets=['GO_Biological_Process_2025'],
        background=_background,
        outdir=None,
    )
    _res = _enr.results.copy()
    _res['fdr'] = false_discovery_control(_res['P-value'])
    # Enrichr terms carry their GO id in the label; the manuscript quotes the name alone.
    _res['label'] = _res['Term'].str.replace(r'\s*\(GO:\d+\)$', '', regex=True)
    top_n_shared_enrich = _res.sort_values('fdr')
    return (top_n_shared_enrich,)


@app.cell
def _(autoimmune_fdr_cutoff, nbu, np, top_n_shared_enrich):
    nbu.record_value('autoimmune_shared_terms',
                     int((top_n_shared_enrich.fdr < autoimmune_fdr_cutoff).sum()), fmt='{:d}',
                     note='GO Biological Process terms enriched (FDR < 0.05) in the shared more-variable gene set')
    nbu.record_value('autoimmune_shared_top_term', nbu.sentence_case(top_n_shared_enrich.label.iloc[0]), fmt='{}',
                     note='Most significantly enriched GO term in the shared more-variable gene set')
    # Quoted as an exponent so the paper can write $10^{-x}$ rather than a raw float.
    nbu.record_value('autoimmune_shared_top_fdr_exp',
                     int(np.floor(-np.log10(top_n_shared_enrich.fdr.iloc[0]))), fmt='{:d}',
                     note='Order of magnitude of the FDR of the top shared-set GO term')

    # The steroid caveat in the manuscript rests on this term specifically, so look it up
    # by GO id rather than by name -- Enrichr's labels are inconsistently title-cased. If
    # the term stops appearing, this raises rather than quietly leaving the caveat
    # standing on nothing.
    _ranked = top_n_shared_enrich.reset_index(drop=True)
    _glucocorticoid = _ranked.index[_ranked.Term.str.contains('GO:0051384', regex=False)]
    nbu.record_value('autoimmune_glucocorticoid_rank', int(_glucocorticoid[0]) + 1, fmt='{:d}',
                     note='Rank of "Response To Glucocorticoid" among enriched terms in the shared more-variable set')
    return


@app.cell
def _(
    autoimmune_v_effects,
    diseases,
    gsea_by_disease,
    n_p,
    nbu,
    pd,
    per_dataset_betas,
    top_n,
    top_n_down_sets,
    top_n_shared_enrich,
    top_n_up_sets,
):
    # Table S5
    _group_notes = 'Disease group: SLE (lupus), RA (rheumatoid arthritis) or Other_AI ' \
                   '(psoriasis, psoriatic arthritis, Crohn\'s disease, ulcerative colitis, cirrhosis)'
    _per_dataset = (
        per_dataset_betas
        .rename(columns={'disease': 'condition', 'p': 'pval',
                         'n_disease': 'n_cases', 'n_healthy': 'n_controls'})
        [['gene', 'cell_type', 'condition', 'Dataset', 'beta', 'se', 'pval',
          'n_cases', 'n_controls']]
    )
    _support = _per_dataset.groupby(['gene', 'cell_type', 'condition']).agg(
        n_datasets=('Dataset', 'size'), n_cases=('n_cases', 'sum'),
        n_controls=('n_controls', 'sum'))
    _effects = autoimmune_v_effects.merge(
        _support, left_on=['gene', 'cell_type', 'condition'], right_index=True,
        how='left', validate='one_to_one')
    if _effects.n_datasets.isna().any():
        raise ValueError('a combined autoimmune effect has no per-dataset coefficient behind it')
    _effects = _effects.sort_values('pval')
    _effect_notes = {
        'gene': 'Gene symbol',
        'cell_type': 'Cell type',
        'condition': _group_notes,
        'beta': 'Change in v with disease: inverse-variance weighted mean of the '
                'per-dataset coefficients (Per-dataset effects sheet)',
        'pval': 'Signed Stouffer combination of the per-dataset two-sided p-values',
        'fdr': 'Benjamini-Hochberg FDR over all (gene, cell type) rows of this disease group',
        'n_datasets': 'Datasets contributing a coefficient',
        'n_cases': 'Patient samples, summed over those datasets',
        'n_controls': 'Healthy samples, summed over those datasets. InflammationAtlas\'s '
                      'healthy donors are the controls for all three disease groups',
    }
    _per_dataset_notes = {
        'gene': 'Gene symbol',
        'cell_type': 'Cell type',
        'condition': _group_notes,
        'Dataset': 'Dataset the coefficient was fitted in',
        'beta': 'Disease coefficient of v ~ n + log_mu + disease, weighted least squares '
                'with weights 1 / v_sd^2, patients and healthy donors of this dataset only',
        'se': 'Standard error of beta',
        'pval': 'Two-sided p-value of beta',
        'n_cases': 'Patient samples in the fit',
        'n_controls': 'Healthy samples in the fit',
    }
    _shared = pd.DataFrame(
        [{'gene': _g, 'direction': 'more variable'}
         for _g in sorted(set.intersection(*(top_n_up_sets[_d] for _d in diseases)))]
        + [{'gene': _g, 'direction': 'less variable'}
           for _g in sorted(set.intersection(*(top_n_down_sets[_d] for _d in diseases)))],
        columns=['gene', 'direction'])
    _shared_notes = {
        'gene': 'Gene symbol',
        'direction': 'Which top-N set of all three disease groups the gene is in',
    }
    # gseapy.enrich with a library name queries the Enrichr server (the background goes
    # with it), and that route returns no Overlap column, so the count comes from Genes.
    _go = (
        top_n_shared_enrich[['Term', 'P-value', 'fdr', 'Odds Ratio', 'Genes']]
        .rename(columns={'Term': 'term', 'P-value': 'pval',
                         'Odds Ratio': 'odds_ratio', 'Genes': 'genes'})
    )
    _go.insert(1, 'n_genes', _go.genes.str.split(';').str.len())
    _go_notes = {
        'term': 'GO Biological Process 2025 term, with its GO id',
        'n_genes': 'Shared more-variable genes in the term',
        'pval': 'Hypergeometric p-value against a background of every gene tested',
        'fdr': 'Benjamini-Hochberg FDR over all terms',
        'odds_ratio': 'Enrichment odds ratio',
        'genes': 'Shared more-variable genes in the term, separated by ;',
    }
    _gsea = pd.concat([
        gsea_by_disease[_d].assign(condition=_d) for _d in diseases
    ]).rename(columns={'GO_ID': 'term'})
    _gsea = (
        _gsea[['condition', 'cell_type', 'term', 'es', 'nes', 'pval', 'fdr', 'lead_genes']]
        .astype({'es': float, 'nes': float, 'pval': float, 'fdr': float})
        .sort_values(['condition', 'pval'])
    )
    _gsea_notes = {
        'condition': _group_notes,
        'cell_type': 'Cell type whose genes were ranked',
        'term': 'GO Biological Process 2025 term, with its GO id',
        'es': 'Enrichment score',
        'nes': 'Normalized enrichment score on the metric sign(beta) x -log10(p); positive '
               '= enriched among genes that become more variable with disease',
        'pval': f'Gene-permutation p-value ({n_p:,} permutations; zero p-values floored at '
                f'1/(permutations + 1))',
        'fdr': 'Benjamini-Hochberg FDR over all (cell type, term) rows of this disease group',
        'lead_genes': 'Leading-edge genes, separated by ;',
    }
    nbu.write_table('../tables/TableS5_autoimmune.xlsx', {
        'Effects': (
            _effects,
            'Change in variability (v = log burst size - log burst frequency) with autoimmune '
            'disease, per gene, cell type and disease group, combined over datasets. A '
            'dataset contributes when it has at least five patient and five healthy samples. '
            'Age and sex are not adjusted for: these cohorts are female-skewed enough that a '
            'sex term is collinear with disease.',
            _effect_notes),
        'Per-dataset effects': (
            _per_dataset,
            'The per-dataset coefficients combined in the Effects sheet.',
            _per_dataset_notes),
        'Shared genes': (
            _shared,
            f'Genes in the top {top_n} more-variable (or less-variable) set of all three '
            f'disease groups. Each group\'s set takes the {top_n} genes with the smallest '
            f'uncorrected p-value in that direction, scoring each gene by its lowest-p cell '
            f'type.',
            _shared_notes),
        'Shared-gene GO': (
            _go,
            'Enrichment of GO Biological Process terms among the shared more-variable genes.',
            _go_notes),
        'GSEA by cell type': (
            _gsea,
            'Preranked GSEA of GO Biological Process terms (15 to 100 genes) per disease '
            'group and cell type, on each gene\'s signed significance. Combinations with no '
            'term of testable size are absent.',
            _gsea_notes),
    })
    return


@app.cell
def _(nbu, np, plt, top_n, top_n_shared_enrich):
    # Top Enrichr terms among genes in the balanced top-N up set shared across all
    # three autoimmune disease groups. Bar length is -log10(FDR); the dashed line
    # marks FDR = 0.05.
    _n_terms = 8  # readable panel width; both directions have far fewer significant terms than this
    _top = top_n_shared_enrich.sort_values('fdr').head(_n_terms).copy()
    # Wrap only the longest terms: two-line labels for all eight would collide at this height
    _top['wrapped_label'] = _top['label'].apply(nbu.sentence_case).apply(nbu.wrap_label, max_len=50)
    with plt.rc_context(nbu.PANEL_RC):
        _fig, _ax = plt.subplots(figsize=(nbu.panel_width(2), 1.7), layout='constrained')
        _ax.barh(_top['wrapped_label'], 1 - _top['fdr'], color='red', left=_top['fdr'], height=0.7)
        _ax.set_xscale('log')
        _ax.invert_yaxis()
        _ax.invert_xaxis()
        # One decade past the most significant term shown
        _ax.set_xlim(1, 10 ** np.floor(np.log10(_top['fdr'].min()) - 1))
        _ax.axvline(0.05, color='k', lw=0.5, ls='--')
        _ax.set_xlabel('FDR')
        _ax.tick_params(axis='y', length=0)
        _ax.set_title(f'Genes more variable in all three groups (top {top_n} each)')
        _fig.savefig('../figures/main/enrichr_autoimmune_shared.pdf', transparent=True)
    plt.show()
    return


@app.cell
def _():
    # [[sec:07.mean-v-shift]] Shift from the healthy baseline in mean expression and variability
    # A gene viewed as a displacement in (log_mu, v) space: log_mu = log(burst size) +
    # log(burst frequency), v = log(burst size) - log(burst frequency), so the direction
    # of the move says whether a disease changes expression level, variability, or one at
    # the expense of the other.
    # The classical MHC genes, the molecules that present antigen, for the threshold
    # hypothesis drawn beside them. Left out: non-classical class I (HLA-E, -F), the
    # peptide editors that are never presented (HLA-DMA, -DMB), HLA-DRB5, which only some
    # haplotypes carry, and the barely expressed HLA-DQA2. Chosen by what each gene does,
    # not by how it moves here, so HLA-DQA1 stays although it becomes less variable.
    mhc_class_one = ['HLA-A', 'HLA-B', 'HLA-C']
    mhc_class_two = ['HLA-DRA', 'HLA-DRB1', 'HLA-DPA1', 'HLA-DPB1', 'HLA-DQA1', 'HLA-DQB1']
    # Class II is constitutive only on professional antigen-presenting cells. In T and NK
    # cells it marks activation, a different question from how presentation is spread
    # across presenting cells, so class II is drawn in these cell types only.
    presenting_cell_types = ['Naive B cell', 'Memory B cell', 'CD14 monocyte', 'CD16 monocyte']
    # ZFP36L2 is drawn as arrows for the supplement: the treatment paragraph rests on it.
    supplementary_arrow_gene = 'ZFP36L2'

    # A dataset x cell type x disease cell this small gives a delta that is mostly
    # donor noise; the same floor is applied to the healthy reference group.
    min_donors = 5
    return (
        mhc_class_one,
        mhc_class_two,
        min_donors,
        presenting_cell_types,
        supplementary_arrow_gene,
    )


@app.cell
def _(
    mhc_class_one,
    mhc_class_two,
    min_donors,
    np,
    supplementary_arrow_gene,
    v_estimates_reg,
):
    # Deltas are formed strictly within a dataset (disease mean minus that same
    # dataset's healthy mean, same cell type) and only then averaged across datasets,
    # so a dataset-level offset in either coordinate cannot leak into an arrow.
    _genes = [*mhc_class_one, *mhc_class_two, supplementary_arrow_gene]
    _group_stats = (
        v_estimates_reg[v_estimates_reg.gene.isin(_genes)]
        .reset_index(drop=True)
        .groupby(['gene', 'Dataset', 'cell_type', 'disease'], observed=True)
        .agg(log_mu_mean=('log_mu', 'mean'), log_mu_sem=('log_mu', 'sem'),
             v_mean=('v', 'mean'), v_sem=('v', 'sem'), n_donors=('v', 'size'))
        .reset_index()
    )
    _group_stats = _group_stats[_group_stats.n_donors >= min_donors]

    _healthy = _group_stats[_group_stats.disease == 'Healthy'].drop(columns='disease')
    _paired = _group_stats[_group_stats.disease != 'Healthy'].merge(
        _healthy, on=['gene', 'Dataset', 'cell_type'], suffixes=('', '_healthy')
    )
    _paired['delta_log_mu'] = _paired.log_mu_mean - _paired.log_mu_mean_healthy
    _paired['delta_v'] = _paired.v_mean - _paired.v_mean_healthy
    # Disease and healthy groups are disjoint sets of donors, so their SEMs add in quadrature.
    _paired['delta_log_mu_se'] = np.hypot(_paired.log_mu_sem, _paired.log_mu_sem_healthy)
    _paired['delta_v_se'] = np.hypot(_paired.v_sem, _paired.v_sem_healthy)

    # Unweighted mean over datasets; SE of that mean propagated from the per-dataset SEs.
    arrow_deltas = _paired.groupby(['gene', 'cell_type', 'disease'], observed=True).agg(
        delta_log_mu=('delta_log_mu', 'mean'),
        delta_v=('delta_v', 'mean'),
        delta_log_mu_se=('delta_log_mu_se', lambda ses: np.sqrt((ses ** 2).sum()) / len(ses)),
        delta_v_se=('delta_v_se', lambda ses: np.sqrt((ses ** 2).sum()) / len(ses)),
        n_datasets=('Dataset', 'size'),
    )
    return (arrow_deltas,)


@app.cell
def _(arrow_deltas, diseases, nbu, np, pd, plt, supplementary_arrow_gene):
    _palette = pd.read_csv('../../data/palette/palette.csv').set_index('cell_type')['color']
    _titles = {'SLE': 'Lupus', 'RA': 'Rheumatoid arthritis', 'Other_AI': 'Other autoimmune'}

    def _draw_shift(gene):
        '''One axis per disease group: an arrow per cell type from the healthy baseline.'''
        _deltas = arrow_deltas.loc[gene]
        _lim = 1.15 * np.nanmax(np.abs(_deltas[['delta_log_mu', 'delta_v']].to_numpy()))
        # Two columns wide, leaving the third column of its row to the panel beside it.
        _fig, _axes = plt.subplots(1, len(diseases), figsize=(nbu.panel_width(2), 2.1),
                                   sharex=True, sharey=True, layout='constrained')
        for _ax, _disease in zip(_axes, diseases):
            # Guide lines: along y = x only burst frequency is unchanged (all of the move is
            # burst size), along y = -x only burst size is unchanged.
            # _ax.axline((0, 0), slope=1, color='lightgrey', lw=0.7, ls='--', zorder=0)
            # _ax.axline((0, 0), slope=-1, color='lightgrey', lw=0.7, ls='--', zorder=0)
            _ax.axhline(0, color='k', lw=0.4, zorder=0)
            _ax.axvline(0, color='k', lw=0.4, zorder=0)

            for _ct in _palette.index:
                if (_ct, _disease) not in _deltas.index:
                    continue
                _row = _deltas.loc[(_ct, _disease)]
                _ax.annotate('', xy=(_row.delta_log_mu, _row.delta_v), xytext=(0, 0),
                             arrowprops=dict(arrowstyle='-|>', color=_palette[_ct], lw=0.9,
                                             shrinkA=0, shrinkB=0, mutation_scale=5))
                # _ax.errorbar(_row.delta_log_mu, _row.delta_v,
                #              xerr=_row.delta_log_mu_se, yerr=_row.delta_v_se,
                #              fmt='none', ecolor=_palette[_ct], elinewidth=0.8, alpha=0.6)

            _ax.set_xlim(-_lim, _lim)
            _ax.set_ylim(-_lim, _lim)
            _ax.set_aspect('equal')
            _ax.set_title(_titles.get(_disease, _disease))

        # One shared x label: repeated under each of three narrow axes, it would not fit.
        _axes[1].set_xlabel('Change in expression (log $\\mu$)')
        _axes[0].set_ylabel(f'Change in {gene}\nvariability (v)')
        _handles = [plt.Line2D([], [], color=_palette[_ct], lw=1.2, label=_ct) for _ct in _palette.index]
        _fig.legend(handles=_handles, loc='outside lower center', ncol=3, columnspacing=1.0)
        return _fig

    with plt.rc_context(nbu.PANEL_RC):
        # A literal path, not f'{gene}_shift': make check greps savefig paths to tie each
        # paper figure to its notebook, and cannot resolve an f-string.
        _draw_shift(supplementary_arrow_gene).savefig('../figures/supplementary/ZFP36L2_shift.pdf',
                                                      transparent=True)
    plt.show()
    return


@app.cell
def _(
    Rectangle,
    arrow_deltas,
    diseases,
    mhc_class_one,
    mhc_class_two,
    nbu,
    np,
    pd,
    plt,
    presenting_cell_types,
):
    # The change in v of each classical MHC gene, per disease group and cell type: class I
    # across the top in every cell type, class II below in the presenting cells only.
    _palette = pd.read_csv('../../data/palette/palette.csv').set_index('cell_type')['color']
    _all_cell_types = list(_palette.index)
    _titles = {'SLE': 'Lupus', 'RA': 'RA', 'Other_AI': 'Other'}
    # Short so the rotated names cost little height; classical (CD14) and non-classical (CD16) monocytes
    _short_names = {'Naive CD8 T cell': 'nCD8', 'Naive CD4 T cell': 'nCD4', 'Memory CD4 T cell': 'mCD4',
                    'Memory CD8 T cell': 'mCD8', 'NK cell': 'NK', 'Naive B cell': 'nB',
                    'Memory B cell': 'mB', 'CD14 monocyte': 'cMono', 'CD16 monocyte': 'ncMono'}
    _color_limit = 0.8  # a few cells pass |1|; scaling to them would wash out the rest
    _condition_gap = 0.6  # columns of space between disease groups
    _cmap = plt.get_cmap('RdBu_r')
    _norm = plt.Normalize(-_color_limit, _color_limit)

    def _gene_order(genes, cell_types):
        '''Most-raised first, by the median change in v over the cells drawn.'''
        _drawn = arrow_deltas[arrow_deltas.index.get_level_values('cell_type').isin(cell_types)]
        return list(_drawn.delta_v.groupby('gene').median().reindex(genes)
                    .sort_values(ascending=False).index)

    def _draw_block(ax, genes, cell_types, label):
        '''Genes down, disease groups x cell types across; grey where nothing was measured.'''
        _columns = [(_i * (len(cell_types) + _condition_gap) + _j, _disease, _cell_type)
                    for _i, _disease in enumerate(diseases) for _j, _cell_type in enumerate(cell_types)]
        for _row, _gene in enumerate(genes):
            for _x, _disease, _cell_type in _columns:
                _key = (_gene, _cell_type, _disease)
                _color = _cmap(_norm(arrow_deltas.loc[_key, 'delta_v'])) if _key in arrow_deltas.index else '0.93'
                ax.add_patch(Rectangle((_x, _row), 1, 1, facecolor=_color, edgecolor='white', lw=0.4))
        ax.set_xlim(0, _columns[-1][0] + 1)
        ax.set_ylim(len(genes), 0)
        ax.set_yticks(np.arange(len(genes)) + 0.5, [_g.removeprefix('HLA-') for _g in genes])
        ax.set_ylabel(label)
        ax.set_xticks([_c[0] + 0.5 for _c in _columns], [_short_names[_c[2]] for _c in _columns],
                      rotation=90, fontsize=4.5)
        for _tick, (_, _, _cell_type) in zip(ax.get_xticklabels(), _columns):
            _tick.set_color(_palette[_cell_type])
        for _disease in diseases:
            _xs = [_c[0] for _c in _columns if _c[1] == _disease]
            ax.text((min(_xs) + max(_xs) + 1) / 2, -0.08, _titles[_disease], ha='center', va='bottom',
                    clip_on=False)
        ax.tick_params(length=0, pad=1)
        ax.spines[:].set_visible(False)
        # Square cells, so neither block stretches to fill its slot
        ax.set_aspect('equal', anchor='NW')

    _class_one_width = 3 * len(_all_cell_types) + 2 * _condition_gap
    _class_two_width = 3 * len(presenting_cell_types) + 2 * _condition_gap
    with plt.rc_context(nbu.PANEL_RC):
        # Two columns wide, beside the threshold illustration in the third. Class II sits under
        # class I with the colour bar in the space to its right, which keeps every cell square.
        _fig = plt.figure(figsize=(nbu.panel_width(2), 1.8), layout='constrained')
        _outer = _fig.add_gridspec(2, 1, height_ratios=[len(mhc_class_one), len(mhc_class_two)])
        _bottom = _outer[1].subgridspec(1, 2, width_ratios=[_class_two_width,
                                                             _class_one_width - _class_two_width])
        _ax_one, _ax_two = _fig.add_subplot(_outer[0]), _fig.add_subplot(_bottom[0])
        _draw_block(_ax_one, _gene_order(mhc_class_one, _all_cell_types), _all_cell_types, 'Class I')
        _draw_block(_ax_two, _gene_order(mhc_class_two, presenting_cell_types), presenting_cell_types,
                    'Class II\n(B cells, monocytes)')
        _slot = _fig.add_subplot(_bottom[1])
        _slot.axis('off')
        _colorbar = _fig.colorbar(plt.cm.ScalarMappable(norm=_norm, cmap=_cmap),
                                  cax=_slot.inset_axes([0.12, 0.62, 0.75, 0.08]),
                                  orientation='horizontal', extend='both')
        _colorbar.set_label('Change in variability (v),\npatients minus healthy')
        _colorbar.set_ticks([-0.8, -0.4, 0, 0.4, 0.8])
        _colorbar.outline.set_linewidth(0.4)
        _colorbar.ax.tick_params(length=1.5, pad=1)
        _slot.text(0.12, 0.05, 'Gray: not measured', transform=_slot.transAxes, color='0.4', fontsize=5)
        _fig.savefig('../figures/main/HLA_variability.pdf', transparent=True)
    plt.show()
    return


if __name__ == "__main__":
    app.run()
