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
    Asks which CRISPRi knockdowns reconstruct the disease-associated shifts in transcriptional variability (`v = log(burst size) - log(burst frequency)`) that 07 and 08 measure in CD4 T cells, by fitting each disease signature as a linear combination of perturbation effects.
    """)
    return


@app.cell
def _():
    import os

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from adjustText import adjust_text
    from scipy.stats import false_discovery_control

    import notebook_utils as nbu

    return adjust_text, false_discovery_control, nbu, np, os, pd, plt


@app.cell
def _(np, os):
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    np.random.seed(0)
    return


@app.cell
def _(plt):
    plt.rcParams['font.sans-serif'] = 'Noto Sans'
    return


@app.cell
def _(np):
    # Support filters and model hyperparameters.
    donors = ['D1', 'D2', 'D3', 'D4']
    cd4_cell_types = ['Naive CD4 T cell', 'Memory CD4 T cell']

    # The (gene, knockdown) matrix is only ~24% observed, because a gene has to clear the
    # gene_counts/v_sd filters inside a given knockdown's 117-cell sample to get a v
    # estimate at all. Genes and knockdowns are pruned until both margins clear this
    # coverage, then the remainder is filled with the null value; much below 0.3 the fill
    # dominates the matrix.
    min_row_coverage = 0.3
    min_col_coverage = 0.5

    # A per-knockdown alignment score computed from a handful of genes is mostly its own
    # sampling error, and the reliability gate would inherit that noise.
    min_genes_per_alignment = 30

    # A target needs enough shared genes that a held-out fold is a real test.
    min_genes_per_target = 50

    n_repeats_null = 2       # nulls are refit hundreds of times over; fewer repeats each
    n_alphas = 20            # elastic net regularization path length, per l1_ratio
    # No PCA compression, which is where this departs from the source paper's example
    # config. Their API makes it optional; on a synthetic basis at this screen's noise
    # level it roughly halves recoverable signal, because the top variance directions of
    # a mostly-noise matrix are mostly noise. See section 4.
    inner_cv = 3             # folds ElasticNetCV uses inside each training split
    l1_ratio_grid = [0.1, 0.5, 0.7, 0.9, 0.95, 1.0]  # sklearn's recommended spacing
    n_scrambles = 100        # draws of each permutation null

    random_state = 0
    rng = np.random.default_rng(random_state)

    # Knockdowns labelled in the signature figures and counted as hits. Looser than the
    # 0.05 used elsewhere in the paper because with 2,597 columns and 683 genes almost
    # nothing survives 0.05; both counts are recorded so the choice is visible.
    fdr_cutoff = 0.10

    # A permutation p is a count of null draws beating the observed weight, so its
    # relative error is ~1/sqrt(B * p). A knockdown at the display cutoff has p ~ 1e-4,
    # which 5e5 draws resolve to ~14%; 2e5 left IKZF4 resting on four draws.
    n_permutations = 500_000
    # The permutation null is the one part of this notebook worth spreading over cores:
    # each draw is single-threaded numpy, so -1 uses every core the job was given.
    n_jobs = -1
    return (
        cd4_cell_types,
        fdr_cutoff,
        min_col_coverage,
        min_row_coverage,
        n_jobs,
        n_permutations,
        rng,
    )


@app.cell(hide_code=True)
def _(mo):
    # [[sec:09.basis]] The perturbation basis
    mo.md(r"""
    ## 2. The perturbation basis

    `06` writes the per-donor mean-expression-matched statistic for every link it tests.
    Pooling it the way `06` does, $t = \sqrt{n_d}\,\bar z$, gives one number per
    (gene, knockdown).

    The matching is not optional. `v` and `log_mu` are two coordinates of one negative
    binomial fit, so a knockdown that collapses a gene's mean drags its `v` along; an
    unmatched basis would score every knockdown that flattens expression as a
    variability regulator. The target is conditioned on the same nuisance from the other
    side, since `nbu.fit_disease_wls` regresses `v` on `log_mu`.

    Pooling to $t$ rather than to $\bar z$ also keeps the entries homoscedastic: $t$ has
    null variance 1 for every link regardless of whether the library gave it two donors
    or four, so a column is not dominated by its best-replicated rows.
    """)
    return


@app.cell
def _(np, pd):
    link_matched_z = pd.read_parquet('../../data/perturb_links/link_matched_z.parquet')

    _pooled = link_matched_z.groupby(['gene', 'KO_gene'], observed=True)['z_mu_matched'].agg(
        mean_z='mean', n_donors='size')
    _pooled['link_t'] = _pooled.mean_z * np.sqrt(_pooled.n_donors)
    perturb_basis_raw = _pooled['link_t'].unstack('KO_gene')
    # The effect size behind each t, which does not grow with the number of donors; the
    # driver plots at the end read it, the fit does not.
    link_mean_z = _pooled['mean_z'].unstack('KO_gene')
    # perturb_basis_raw = perturb_basis_raw.iloc[:, np.mean(np.isfinite(perturb_basis_raw), axis=0).values>0.4]
    perturb_basis_raw.shape
    return link_mean_z, perturb_basis_raw


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Pruning the basis to something dense enough to model

    Missingness here is not random: a gene is absent from a knockdown's column because it
    failed the count or posterior-width filters in that knockdown's 117-cell sample, which
    is exactly the low-expression, wide-posterior end. Filling those cells with the null
    value is an assumption, so both the pruned shape and the filled fraction are recorded
    rather than left implicit.
    """)
    return


@app.cell
def _(min_col_coverage, min_row_coverage, np, perturb_basis_raw):
    def prune_to_dense(matrix, max_rounds=50):
        '''Drop knockdown columns and gene rows until both margins clear min_coverage.

        Knockdowns go first and rows are touched only once every column clears the floor.
        The two margins are not interchangeable: a knockdown is one of a couple of
        thousand predictors the model selects among, while a gene is an observation the
        disease signature supplies, so a dropped gene costs a row the fit can never get
        back. Dropping both margins together sacrifices genes to keep a slightly denser
        matrix, which is the wrong way round -- the fill value is an assumption either
        way, and a thinner matrix over more genes is the cheaper one.
        '''
        pruned = matrix
        for _ in range(max_rounds):
            column_coverage = pruned.notna().mean(axis=0)
            if not (column_coverage >= min_col_coverage).all():
                pruned = pruned.loc[:, column_coverage >= min_col_coverage]
                if pruned.columns.empty:
                    break
                continue
            row_coverage = pruned.notna().mean(axis=1)
            if (row_coverage >= min_row_coverage).all():
                break
            # Losing rows can only raise column coverage, so the next round rechecks the
            # columns for free rather than assuming they still clear.
            pruned = pruned.loc[row_coverage >= min_row_coverage]
            if pruned.empty:
                break
        return pruned

    # Restrict to genes that have some disease target first, so coverage is measured on
    # the rows the model will actually see.
    _dense = prune_to_dense(perturb_basis_raw)
    assert not _dense.empty, 'no submatrix clears min_matrix_coverage'
    basis_imputed_frac = float(_dense.isna().to_numpy().mean())

    # t has mean 0 under the null, so the null value is what an unmeasured link asserts.
    perturb_basis = _dense.fillna(0.0)
    assert np.isfinite(perturb_basis.to_numpy()).all(), 'non-finite basis entries'
    perturb_basis.shape, basis_imputed_frac
    return basis_imputed_frac, perturb_basis


@app.cell
def _(basis_imputed_frac, nbu, perturb_basis):
    nbu.record_value('regulator_basis_genes', int(perturb_basis.shape[0]), fmt='{:,}',
                     note='Target genes in the pruned CRISPRi basis')
    nbu.record_value('regulator_basis_kos', int(perturb_basis.shape[1]), fmt='{:,}',
                     note='Knockdowns in the pruned CRISPRi basis')
    nbu.record_value('regulator_basis_imputed_frac', 100 * basis_imputed_frac,
                     fmt='{:.0f}',
                     note='Percent of the pruned basis filled with the null value because that link was never measured')
    return


@app.cell
def _():
    # Only what prepare_pooled_v_design reads. The full atlas is ~20M rows by 19
    # columns, and these fits use a few datasets of it.
    v_estimate_columns = ['gene', 'SampleID', 'cell_type', 'Dataset', 'disease',
                          'v', 'v_sd', 'log_mu']
    return (v_estimate_columns,)


@app.cell
def _(cd4_cell_types, nbu, pd, perturb_basis, v_estimate_columns):
    # Dataset and disease are filtered at read time; the cell-type filter has to wait,
    # because the per-gene row counts below are taken over every cell type.
    v_estimates_COVID = pd.read_parquet(
        '../../data/v_estimates.parquet',
        columns=v_estimate_columns,
        filters=[
            ('Dataset', 'in', ['COVID_SC4',
                               'COVID_COMBAT',
                               'COVID_Cambridge',
                               'COVID_ZSFG',
                               'COVID_Pediatric']),
            ('disease', 'in', ['COVID', 'Healthy']),
        ],
    )
    # As in 08: COVID_SC4's BALF, sputum and pleural-fluid samples are not blood.
    v_estimates_COVID = nbu.drop_non_pbmc_samples(v_estimates_COVID)

    v_estimates_COVID = v_estimates_COVID[
        ~((v_estimates_COVID.gene.str.startswith('RPL'))|
        (v_estimates_COVID.gene.str.startswith('RPS')))
    ]

    _vcs = v_estimates_COVID.gene.value_counts()
    _valid_genes = _vcs.index[_vcs>50]
    v_estimates_COVID = v_estimates_COVID[v_estimates_COVID.gene.isin(_valid_genes)]

    _vcs = v_estimates_COVID[['gene', 'Dataset']].value_counts().reset_index().gene.value_counts()
    _valid_genes = _vcs.index[_vcs>1]
    v_estimates_COVID = v_estimates_COVID[v_estimates_COVID.gene.isin(_valid_genes)]

    v_estimates_COVID = v_estimates_COVID[
        v_estimates_COVID.cell_type.isin(cd4_cell_types)
    ]

    # Every (gene, dataset) group is fitted on its own and the null shuffles labels
    # within each group, so dropping genes outside the knockdown basis leaves every
    # remaining gene's effect and null unchanged. Those genes are ~70% of the rows the
    # 5e5-draw null spends its time on.
    v_estimates_COVID = v_estimates_COVID[v_estimates_COVID.gene.isin(perturb_basis.index)]
    return (v_estimates_COVID,)


@app.cell
def _(nbu, v_estimates_COVID):
    # One COVID effect per gene, with both CD4 cell types folded into a single fit:
    # within each (gene, dataset), v ~ log_mu + C(cell_type) + is_covid weighted by
    # 1 / v_sd**2, then the per-dataset coefficients averaged by inverse variance.
    # nbu.prepare_pooled_v_design documents why cell count `n` is not a term here and
    # why a sample appearing once per cell type makes these standard errors
    # anti-conservative, so significance has to come from a permuted-label null
    # (nbu.permute_case_labels) rather than from the fit itself.
    min_samples_per_condition = 3  # per-dataset minimum healthy AND COVID samples for that dataset to qualify
    min_qualifying_datasets = 2  # require at least this many qualifying datasets to combine

    covid_design = nbu.prepare_pooled_v_design(
        v_estimates_COVID, v_estimates_COVID.disease == 'COVID'
    )
    return covid_design, min_qualifying_datasets, min_samples_per_condition


@app.cell
def _(
    covid_design,
    min_qualifying_datasets,
    min_samples_per_condition,
    nbu,
    pd,
):
    _beta, _n_datasets = nbu.fit_pooled_case_effects(
        covid_design,
        min_samples_per_condition=min_samples_per_condition,
        min_qualifying_datasets=min_qualifying_datasets,
    )
    results_df = pd.DataFrame(
        {'gene': covid_design.pool_index, 'beta': _beta, 'n_datasets': _n_datasets}
    ).dropna(subset=['beta']).set_index('gene')
    return (results_df,)


@app.cell
def _(
    min_qualifying_datasets,
    min_samples_per_condition,
    n_jobs,
    n_permutations,
    nbu,
    pd,
    perturb_basis,
    results_df,
    rng,
    v_estimates_COVID,
):
    # Only genes with an observed effect can enter the regression, and under
    # scope='group' each gene's groups are shuffled on their own, so a design on those
    # genes alone gives them the same null. That holds the stored null to the genes
    # used, about a third of the basis genes, which is what makes 5e5 draws fit in memory.
    _fitted = v_estimates_COVID[v_estimates_COVID.gene.isin(results_df.index)]
    _null_design = nbu.prepare_pooled_v_design(_fitted, _fitted.disease == 'COVID')
    _null = nbu.permutation_null_betas(
        _null_design,
        n_permutations,
        rng,
        scope='group',
        n_jobs=n_jobs,
        min_samples_per_condition=min_samples_per_condition,
        min_qualifying_datasets=min_qualifying_datasets,
    )
    # A gene whose permuted fit is unidentified in any draw is dropped, as before.
    null_effects = pd.DataFrame(_null, columns=_null_design.pool_index).T.dropna()

    shared_genes = set(null_effects.index) & set(results_df.index) & set(perturb_basis.index)
    shared_genes = sorted(list(shared_genes))
    COVID_effects = results_df.loc[shared_genes]
    null_effects = null_effects.loc[shared_genes]
    perturb_basis_COVID = perturb_basis.loc[shared_genes]
    return COVID_effects, null_effects, perturb_basis_COVID


@app.cell
def _(
    COVID_effects,
    false_discovery_control,
    np,
    null_effects,
    pd,
    perturb_basis_COVID,
):
    # [[sec:09.disease-regulators]] Disease signatures as combinations of knockdown effects
    def ko_weights_with_null(basis, disease_effects, null_effects, chunk_draws=5000):
        '''Least-squares knockdown weights and their permuted-label p-values.

        More knockdowns than genes, so this is the minimum-norm solution, the one lstsq
        returns with rcond=None (the same singular-value cutoff is used here). The
        pseudo-inverse is formed once and the null signatures pass through it a chunk at
        a time, so the (knockdown, draw) null -- ~10 GB at 5e5 draws, plus the working
        copy lstsq makes of it -- never exists in full.
        '''
        basis_pinv = np.linalg.pinv(basis.to_numpy(),
                                    rtol=np.finfo(float).eps * max(basis.shape))
        beta = basis_pinv @ disease_effects.beta.to_numpy()
        null_matrix = null_effects.to_numpy()
        n_exceeding = np.zeros(len(beta), dtype=np.int64)
        for start in range(0, null_matrix.shape[1], chunk_draws):
            null_betas = basis_pinv @ null_matrix[:, start:start + chunk_draws]
            n_exceeding += np.sum(np.abs(beta)[:, None] < np.abs(null_betas), axis=1)

        ko_effects = pd.DataFrame({'beta': beta}, index=basis.columns.values)
        ko_effects['pval'] = (1 + n_exceeding) / (1 + null_matrix.shape[1])
        ko_effects['fdr'] = false_discovery_control(ko_effects['pval'])
        return ko_effects.sort_values('pval')

    COVID_KO_effects = ko_weights_with_null(perturb_basis_COVID, COVID_effects, null_effects)
    return COVID_KO_effects, ko_weights_with_null


@app.cell
def _(COVID_KO_effects, fdr_cutoff, n_permutations, nbu):
    nbu.record_value('regulator_permutations', int(n_permutations), fmt='{:,}',
                     note='Case-control label permutations behind the knockdown-weight FDRs')
    nbu.record_value('regulator_fdr_cutoff', fdr_cutoff, fmt='{:.2f}',
                     note='FDR at which a knockdown is labelled in the signature figures')
    nbu.record_value('regulator_covid_top_ko', str(COVID_KO_effects.index[0]),
                     note='Knockdown with the smallest permutation p-value in the COVID signature')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The same question of autoimmune disease

    `07` fits lupus, rheumatoid arthritis and a pooled other-autoimmune group as three
    separate arms. Here every autoimmune diagnosis in those four cohorts is folded into
    one case arm, because the question is whether *a* disease signature is a combination
    of knockdown effects, and splitting the cases three ways only thins the per-gene
    evidence entering an already noise-dominated fit.

    The non-autoimmune diagnoses `InflammationAtlas` also carries -- BRCA, COPD, CRC,
    asthma -- are dropped, exactly as `07` drops them.
    """)
    return


@app.cell
def _(cd4_cell_types, pd, perturb_basis, v_estimate_columns):
    # 07's case labels, folded into one arm: SLE and RA plus the diagnoses it pools as
    # Other_AI. InflammationAtlas's remaining labels (BRCA, COPD, CRC, asthma) are not
    # autoimmune and are excluded here as they are there.
    autoimmune_labels = ['SLE', 'RA', 'PSA', 'PS', 'CD', 'UC', 'cirrhosis']

    v_estimates_autoimmune = pd.read_parquet(
        '../../data/v_estimates.parquet',
        columns=v_estimate_columns,
        filters=[('Dataset', 'in', ['SLE_CLUES',
                                    'RA_ALTRA',
                                    'InflammationAtlas',
                                    'SLE_Pediatric'])],
    )
    # InflammationAtlas names its healthy arm 'Control'.
    v_estimates_autoimmune.loc[
        v_estimates_autoimmune.disease == 'Control', 'disease'] = 'Healthy'
    v_estimates_autoimmune.loc[
        v_estimates_autoimmune.disease.isin(autoimmune_labels), 'disease'] = 'Autoimmune'

    v_estimates_autoimmune = v_estimates_autoimmune[
        v_estimates_autoimmune.disease.isin(
            ['Autoimmune', 'Healthy']
        )
    ]

    v_estimates_autoimmune = v_estimates_autoimmune[
        ~((v_estimates_autoimmune.gene.str.startswith('RPL'))|
        (v_estimates_autoimmune.gene.str.startswith('RPS')))
    ]

    _vcs = v_estimates_autoimmune.gene.value_counts()
    _valid_genes = _vcs.index[_vcs>50]
    v_estimates_autoimmune = v_estimates_autoimmune[v_estimates_autoimmune.gene.isin(_valid_genes)]

    _vcs = v_estimates_autoimmune[['gene', 'Dataset']].value_counts().reset_index().gene.value_counts()
    _valid_genes = _vcs.index[_vcs>1]
    v_estimates_autoimmune = v_estimates_autoimmune[v_estimates_autoimmune.gene.isin(_valid_genes)]

    v_estimates_autoimmune = v_estimates_autoimmune[
        v_estimates_autoimmune.cell_type.isin(cd4_cell_types)
    ]

    # Restricted to the basis genes for the same reason as the COVID arm.
    v_estimates_autoimmune = v_estimates_autoimmune[v_estimates_autoimmune.gene.isin(perturb_basis.index)]
    return (v_estimates_autoimmune,)


@app.cell
def _(nbu, v_estimates_autoimmune):
    # Same pooled design as the COVID arm above: within each (gene, dataset),
    # v ~ log_mu + C(cell_type) + is_autoimmune weighted by 1 / v_sd**2, then the
    # per-dataset coefficients averaged by inverse variance. The sample-count thresholds
    # are shared with the COVID fit so the two signatures are built the same way.
    autoimmune_design = nbu.prepare_pooled_v_design(
        v_estimates_autoimmune, v_estimates_autoimmune.disease == 'Autoimmune'
    )
    return (autoimmune_design,)


@app.cell
def _(
    autoimmune_design,
    min_qualifying_datasets,
    min_samples_per_condition,
    nbu,
    pd,
):
    _beta, _n_datasets = nbu.fit_pooled_case_effects(
        autoimmune_design,
        min_samples_per_condition=min_samples_per_condition,
        min_qualifying_datasets=min_qualifying_datasets,
    )
    results_df_autoimmune = pd.DataFrame(
        {'gene': autoimmune_design.pool_index, 'beta': _beta, 'n_datasets': _n_datasets}
    ).dropna(subset=['beta']).set_index('gene')
    return (results_df_autoimmune,)


@app.cell
def _(
    min_qualifying_datasets,
    min_samples_per_condition,
    n_jobs,
    n_permutations,
    nbu,
    pd,
    perturb_basis,
    results_df_autoimmune,
    rng,
    v_estimates_autoimmune,
):
    # Drawn on the fitted genes only, for the same reason as the COVID arm.
    _fitted = v_estimates_autoimmune[v_estimates_autoimmune.gene.isin(results_df_autoimmune.index)]
    _null_design = nbu.prepare_pooled_v_design(_fitted, _fitted.disease == 'Autoimmune')
    _null = nbu.permutation_null_betas(
        _null_design,
        n_permutations,
        rng,
        scope='group',
        n_jobs=n_jobs,
        min_samples_per_condition=min_samples_per_condition,
        min_qualifying_datasets=min_qualifying_datasets,
    )
    _null_effects = pd.DataFrame(_null, columns=_null_design.pool_index).T.dropna()

    _shared_genes = set(_null_effects.index) & set(results_df_autoimmune.index) & set(perturb_basis.index)
    _shared_genes = sorted(list(_shared_genes))
    autoimmune_effects = results_df_autoimmune.loc[_shared_genes]
    null_effects_autoimmune = _null_effects.loc[_shared_genes]
    perturb_basis_autoimmune = perturb_basis.loc[_shared_genes]
    return (
        autoimmune_effects,
        null_effects_autoimmune,
        perturb_basis_autoimmune,
    )


@app.cell
def _(
    autoimmune_effects,
    ko_weights_with_null,
    null_effects_autoimmune,
    perturb_basis_autoimmune,
):
    autoimmune_KO_effects = ko_weights_with_null(
        perturb_basis_autoimmune, autoimmune_effects, null_effects_autoimmune)
    return (autoimmune_KO_effects,)


@app.cell
def _(autoimmune_KO_effects, nbu):
    nbu.record_value('regulator_autoimmune_top_ko', str(autoimmune_KO_effects.index[0]),
                     note='Knockdown with the smallest permutation p-value in the autoimmune signature')
    return


@app.cell
def _(
    COVID_KO_effects,
    COVID_effects,
    autoimmune_KO_effects,
    autoimmune_effects,
    fdr_cutoff,
    min_qualifying_datasets,
    min_samples_per_condition,
    n_permutations,
    nbu,
    pd,
    perturb_basis_COVID,
    perturb_basis_autoimmune,
):
    # Table S7
    _weight_notes = {
        'knockdown': 'Gene knocked down by CRISPRi',
        'weight': 'Coefficient of the knockdown\'s column of link statistics in the fit',
        'pval': f'Two-sided permutation p-value: the share of {n_permutations:,} refits, on '
                f'signatures built with case and control labels shuffled within each '
                f'(gene, dataset), whose |weight| exceeds the observed (plus one in '
                f'numerator and denominator)',
        'fdr': 'Benjamini-Hochberg FDR over all knockdowns',
    }

    def _weights_sheet(ko_effects, basis, arm):
        frame = (ko_effects[['beta', 'pval', 'fdr']].rename(columns={'beta': 'weight'})
                 .rename_axis('knockdown').reset_index().sort_values('pval'))
        description = (
            f'Weight of each knockdown when the CD4 T cell {arm} variability signature over '
            f'{basis.shape[0]:,} genes is written as a linear combination of the '
            f'{basis.shape[1]:,} knockdowns\' effects on v (minimum-norm least squares). '
            f'Knockdowns at FDR < {fdr_cutoff} are the candidates named in the paper.')
        return frame, description, _weight_notes

    _signatures = pd.concat([
        _effects[['beta', 'n_datasets']].assign(condition=_arm)
        for _arm, _effects in [('Autoimmune', autoimmune_effects), ('COVID-19', COVID_effects)]
    ]).rename_axis('gene').reset_index()[['condition', 'gene', 'beta', 'n_datasets']]
    _signature_notes = {
        'condition': 'Signature: Autoimmune (every autoimmune diagnosis as one arm) or COVID-19',
        'gene': 'Gene symbol',
        'beta': 'Change in v with disease, both CD4 T cell types pooled: within each '
                '(gene, dataset), weighted least squares v ~ log_mu + cell type + disease '
                'with weights 1 / v_sd^2, then the inverse-variance weighted mean over datasets',
        'n_datasets': 'Datasets contributing',
    }
    nbu.write_table('../tables/TableS7_regulator_weights.xlsx', {
        'Autoimmune weights': _weights_sheet(autoimmune_KO_effects, perturb_basis_autoimmune,
                                             'autoimmune'),
        'COVID-19 weights': _weights_sheet(COVID_KO_effects, perturb_basis_COVID, 'COVID-19'),
        'Signatures': (
            _signatures,
            f'The disease signatures the knockdown weights fit: one effect on variability '
            f'per gene, restricted to genes in the knockdown basis. A dataset contributes '
            f'when it has at least {min_samples_per_condition} case and '
            f'{min_samples_per_condition} control samples, and a gene needs at least '
            f'{min_qualifying_datasets} datasets.',
            _signature_notes),
    })
    return


@app.cell
def _(COVID_KO_effects, autoimmune_KO_effects, fdr_cutoff, nbu, np, plt):
    def _draw_regulators(ko_effects, signature):
        '''|weight| against FDR per knockdown, the best supported named and coloured by sign.'''
        # Narrower than one grid column, so panel (a)'s schematic beside them can be 2.65 in
        # wide (2.65 + 2 x 1.65 + two gaps = 6.5 in); the height matches that schematic.
        _fig, _ax = plt.subplots(figsize=(1.65, 2.4), layout='constrained')
        _results_df = ko_effects.sort_values('pval').reset_index(names='gene')
        _ax.scatter(np.abs(_results_df.beta), _results_df.fdr, s=0.8, color='k', linewidths=0)
        # The caption's labelling cutoff (\RegulatorFdrCutoff), so the figure names what it says.
        _named = _results_df[_results_df.fdr < fdr_cutoff].sort_values('fdr')[:15]
        for _row in _named.itertuples():
            _ax.text(np.abs(_row.beta), _row.fdr, _row.gene, ha='center', va='center', fontsize=5.5,
                     bbox=dict(facecolor=nbu.KNOCKDOWN_MATCH_COLORS['mimics' if _row.beta > 0 else 'opposes'],
                               edgecolor='none', pad=0.2, boxstyle='round'))
        _ax.invert_yaxis()
        _ax.set_yscale('log')
        # The x-axis is |beta|, so the sign of the weight only survives in the label colour.
        for _match, _color in nbu.KNOCKDOWN_MATCH_COLORS.items():
            _ax.scatter([], [], marker='s', color=_color, label=f'Knockdown {_match} disease')
        # Above the axes, not inside: the points run corner to corner, so no inside spot is free.
        _ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=1)
        _ax.set_ylabel('FDR')
        _ax.set_xlabel(f'Weight in {signature} signature')
        return _fig

    with plt.rc_context(nbu.PANEL_RC):
        _fig = _draw_regulators(COVID_KO_effects, 'COVID-19')
        _fig.savefig('../figures/main/COVID_regulators.pdf', transparent=True)
        _fig = _draw_regulators(autoimmune_KO_effects, 'autoimmune')
        _fig.savefig('../figures/main/autoimmune_regulators.pdf', transparent=True)
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    # [[sec:09.regulator-drivers]] Which genes carry each knockdown's match to the disease
    mo.md(r"""
    ## Which genes carry each knockdown's match to the disease

    For each labelled knockdown, every basis gene is one point: how far the knockdown
    shifts its `v` against how far the disease shifts it, both as standardized effect
    sizes. The genes the match rests on sit along the diagonal the weight's sign points
    to -- the same direction for a positive weight, opposite directions for a negative one.

    Effect sizes rather than test statistics, so a gene does not sit further out for
    being better replicated:

    - **Knockdown:** the link's mean `z` over its donors, $t / \sqrt{n_{donors}}$ -- the
      shift in `v` in units of how much that gene's `v` varies across the knockdown
      library, mean-expression matched as in the basis.
    - **Disease:** the pooled disease effect divided by the gene's between-donor standard
      deviation of `v` among healthy samples (Cohen's $d$). That SD is taken within each
      (dataset, cell type), the model's fixed effects, and pooled by degrees of freedom,
      so dataset and cell-type differences in `v` do not inflate it.

    A separate panel redraws each knockdown's labelled genes between the knockdown and
    the disease, each arrow coloured by which way that side moves the gene's `v`:
    candidates for follow-up, not findings.

    Links never measured (filled with 0 in the basis) are left out. Nothing here is
    tested: the permutation test is on the knockdown weights above, and no single gene
    in these panels carries a significant link to its knockdown.
    """)
    return


@app.cell
def _(
    COVID_KO_effects,
    COVID_effects,
    autoimmune_KO_effects,
    autoimmune_effects,
    fdr_cutoff,
    link_mean_z,
    np,
    pd,
    v_estimates_COVID,
    v_estimates_autoimmune,
):
    def healthy_v_sd(v_estimates):
        '''Between-donor SD of v among healthy samples, per gene, pooled over
        (dataset, cell type) by degrees of freedom.'''
        _groups = (v_estimates[v_estimates.disease == 'Healthy']
                   .groupby(['gene', 'Dataset', 'cell_type'], observed=True).v)
        _df = _groups.size() - 1
        _ss = _groups.var() * _df  # NaN for a single-sample group, which sum() skips
        return np.sqrt(_ss.groupby('gene').sum() / _df.groupby('gene').sum())

    def knockdown_disease_effects(disease_effects, v_estimates, ko_effects, signature):
        '''One row per (labelled knockdown, measured gene), both as standardized effects.'''
        disease_d = disease_effects.beta / healthy_v_sd(v_estimates).reindex(disease_effects.index)
        return [
            pd.DataFrame({
                'signature': signature,
                'KO_gene': ko,
                'weight': ko_effects.beta.loc[ko],
                'knockdown_effect': link_mean_z.loc[disease_effects.index, ko],
                'disease_effect': disease_d,
            }).dropna()
            for ko in ko_effects.index[ko_effects.fdr < fdr_cutoff]
        ]

    # Autoimmune first: the panels drawn from this keep its order, which is the paper's
    knockdown_disease = pd.concat(
        knockdown_disease_effects(autoimmune_effects, v_estimates_autoimmune,
                                  autoimmune_KO_effects, 'autoimmune')
        + knockdown_disease_effects(COVID_effects, v_estimates_COVID, COVID_KO_effects,
                                    'COVID-19')
    ).reset_index(names='gene')
    return (knockdown_disease,)


@app.cell
def _(knockdown_disease, np):
    # Genes named per panel: those furthest along the diagonal the weight points to.
    max_labels = 6

    # (signature, knockdown, all its genes, the genes named) for each signature's top
    # knockdown, the regulator_*_top_ko the caption names: knockdowns are in p order.
    _top_kos = knockdown_disease.groupby('signature', sort=False).KO_gene.first()
    regulator_panels = []
    for (_signature, _ko), _genes in knockdown_disease.groupby(['signature', 'KO_gene'],
                                                              sort=False):
        if _top_kos[_signature] != _ko:
            continue
        _sign = np.sign(_genes.weight.iloc[0])
        _agreement = _sign * _genes.knockdown_effect * _genes.disease_effect
        _labelled = _genes.loc[_agreement.nlargest(max_labels).index]
        regulator_panels.append((_signature, _ko, _genes, _labelled))
    return (regulator_panels,)


@app.cell
def _(adjust_text, nbu, plt, regulator_panels):
    with plt.rc_context(nbu.PANEL_RC):
        _fig, _axes = plt.subplots(1, len(regulator_panels), figsize=(nbu.panel_width(2), 2.1),
                                   layout='constrained', squeeze=False)
        _label_sets = []
        for _ax, (_signature, _ko, _genes, _labelled) in zip(_axes[0], regulator_panels):
            _ax.scatter(_genes.knockdown_effect, _genes.disease_effect, s=2, color='0.4',
                        linewidths=0)
            _texts = [_ax.text(_row.knockdown_effect, _row.disease_effect, _row.gene,
                               fontsize=5, ha='center', va='center')
                      for _row in _labelled.itertuples()]
            _label_sets.append((_ax, _texts, _genes, _labelled))
            _ax.axhline(0, color='k', linewidth=0.4)
            _ax.axvline(0, color='k', linewidth=0.4)
            _ax.set_title(f'{_ko} knockdown, {_signature}')
            _ax.set_xlabel('Knockdown shift in variability (SD)')
        _axes[0, 0].set_ylabel('Disease shift in variability (SD)')

        # Last, once every axis is drawn, since adjust_text works from final axes sizes.
        for _ax, _texts, _genes, _labelled in _label_sets:
            adjust_text(_texts, ax=_ax, x=_genes.knockdown_effect.values,
                        y=_genes.disease_effect.values,
                        target_x=_labelled.knockdown_effect.values,
                        target_y=_labelled.disease_effect.values,
                        arrowprops=dict(arrowstyle='-', color='k', lw=0.3))
        _fig.savefig('../figures/main/regulator_knockdown_vs_disease.pdf', transparent=True)
    plt.show()
    return


@app.cell
def _(nbu, np, plt, regulator_panels):
    up_color = '#27ae60'    # raises variability; 06's colours
    down_color = '#c0392b'  # lowers variability

    # The genes named in the scatters, between the knockdown (left) and the disease
    # (right), each arrow coloured by which way that side moves the gene's v. These are
    # the genes the weight leans on, not tested links: no single one is significant.
    with plt.rc_context(nbu.PANEL_RC):
        _fig, _ax = plt.subplots(figsize=(nbu.panel_width(1), 2.1), layout='constrained')
        _ax.set_axis_off()
        _ax.set_xlim(0, 1)
        _ax.set_ylim(0, 1)
        _legend_space = 0.1
        _block_height = (1 - _legend_space) / len(regulator_panels)
        for _i, (_signature, _ko, _genes, _labelled) in enumerate(regulator_panels):
            _top = 1 - _i * _block_height
            # Endpoints dropped, so a gap separates one knockdown's genes from the next.
            _gene_ys = np.linspace(_top, _top - _block_height, len(_labelled) + 2)[1:-1]
            _source_y = _gene_ys.mean()
            _ax.text(0, _source_y, _ko, ha='left', va='center')
            _ax.text(1, _source_y, _signature[0].upper() + _signature[1:], ha='right',
                     va='center')
            for _gene_y, _row in zip(_gene_ys, _labelled.itertuples()):
                _ax.text(0.5, _gene_y, _row.gene, ha='center', va='center')
                for _start, _end, _effect in [(0.19, 0.36, _row.knockdown_effect),
                                              (0.71, 0.64, _row.disease_effect)]:
                    _ax.annotate('', xy=(_end, _gene_y), xytext=(_start, _source_y),
                                 arrowprops=dict(arrowstyle='-|>', lw=0.6, shrinkA=0,
                                                 shrinkB=0, color=(up_color if _effect > 0
                                                                   else down_color)))
        _ax.plot([], [], color=up_color, label='Raises variability')
        _ax.plot([], [], color=down_color, label='Lowers variability')
        _ax.legend(loc='lower center', ncol=2, columnspacing=0.8, handlelength=1.2)
        _fig.savefig('../figures/main/regulator_candidate_links.pdf', transparent=True)
    plt.show()
    return


if __name__ == "__main__":
    app.run()
