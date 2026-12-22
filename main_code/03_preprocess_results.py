import marimo

__generated_with = "0.23.9"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    import scanpy as sc
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    import scipy.stats
    from scipy.stats import false_discovery_control, spearmanr
    import pyarrow as pa
    import pyarrow.csv as pacsv
    import pyarrow.dataset as ds
    import os

    return ds, np, os, pa, pacsv, pd, plt, sm, sns


@app.cell
def _(os):
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    return


@app.cell
def _(pd):
    metadata = pd.read_csv('../../data/metadata/metadata.csv')
    # metadata = metadata.sample(len(metadata), replace=False)
    return (metadata,)


@app.cell
def _(ds, pa, pacsv):
    # Column layout written by 02a. SampleID is declared as a string so it merges
    # against metadata.csv (object dtype) even for samples whose ID looks numeric.
    v_estimates_schema = pa.schema([
        ('gene', pa.string()),
        ('SampleID', pa.string()),
        ('cell_type', pa.string()),
        ('log_mu', pa.float64()),
        ('n', pa.int64()),
        ('gene_counts', pa.int64()),
        ('v_lower', pa.float64()),
        ('v', pa.float64()),
        ('v_upper', pa.float64()),
        ('v_sd', pa.float64()),
        ('fano', pa.float64()),
        ('pval', pa.float64()),
        ('fail_reason', pa.string()),
    ])

    # Arrow reads an empty field as '' rather than null, which would make every
    # failed fit look like a successful one to the fail_reason filter below.
    v_estimates_csv_format = ds.CsvFileFormat(
        convert_options=pacsv.ConvertOptions(
            column_types=v_estimates_schema,
            strings_can_be_null=True,
            null_values=[''],
        )
    )

    min_gene_counts = 20  # total UMIs for this gene x sample x cell type
    min_pval = 0.01       # chi-square goodness of fit vs NegBin
    min_v = -20           # below this the fit is degenerate, not biology
    max_v_sd = 2          # posterior wider than this leaves v unidentified

    v_estimates_filter = (
        (~ds.field('fail_reason').is_valid())
        & ds.field('pval').is_valid()
        & (ds.field('pval') > min_pval)
        & (ds.field('gene_counts') > min_gene_counts)
        & (ds.field('v') > min_v)
        & (ds.field('v_sd') < max_v_sd)
    )

    def read_v_estimates(paths):
        '''Read per-sample v estimate CSVs into a single filtered frame.

        The row filters are pushed into the scan rather than applied afterwards:
        only ~13% of rows survive them, so materializing the full set first would
        cost ~40 GB and the bulk of the runtime to build rows that are discarded.
        '''
        scan = ds.dataset(paths, format=v_estimates_csv_format, schema=v_estimates_schema)
        return scan.to_table(filter=v_estimates_filter).drop_columns(['fail_reason']).to_pandas()

    return (read_v_estimates,)


@app.cell
def _(metadata, os, pd, read_v_estimates):
    # 02a emits one CSV per sample. A sample is absent either because it has no
    # count matrix (nothing to fit) or because its fit has not been run yet.
    v_estimates_paths = [
        f'../../data/v_estimates/{d}-{s}.csv'
        for s, d in zip(metadata.SampleID, metadata.Dataset)
        if os.path.isfile(f'../../data/adatas_counts/{d}/{s}.h5ad')
        and os.path.isfile(f'../../data/v_estimates/{d}-{s}.csv')
    ]

    # 02a's CSVs carry no Dataset column, so the merge below can only key on SampleID.
    # That is safe only while no SampleID names samples in two datasets: COVID_Cambridge
    # and COVID_Pediatric both have AP1-AP12 (the same libraries), and a metadata row for
    # each would attach both datasets' metadata to every AP row.
    _shared_ids = metadata.SampleID[metadata.SampleID.duplicated(keep=False)]
    if len(_shared_ids):
        raise ValueError('SampleIDs in more than one dataset of metadata.csv, which the '
                         f'SampleID-only merge would duplicate: {sorted(set(_shared_ids))}')
    v_estimates_filtered = read_v_estimates(v_estimates_paths)
    v_estimates_filtered = pd.merge(v_estimates_filtered, metadata, how='left', on='SampleID')
    return (v_estimates_filtered,)


@app.cell
def _(plt, sm, sns, v_estimates_filtered):
    # v_estimates_filtered['log_mu_correction'] = 0.0

    for _d in v_estimates_filtered.Dataset.unique():
        _mask = v_estimates_filtered.Dataset == _d
        _v_d = v_estimates_filtered[_mask]
        _v_d = _v_d.groupby(['SampleID', 'Dataset']).median(numeric_only=True).reset_index()
        _v_d = _v_d.sort_values("log_mu")
        sns.scatterplot(_v_d, x='log_mu', y='v')
        # sns.scatterplot(_v_d, x='n', y='n_correction')
        _fitted_vs = sm.nonparametric.lowess(_v_d.v, _v_d.log_mu, return_sorted=False, frac=0.3)
        plt.plot(_v_d.log_mu, _fitted_vs, color='k')
        plt.title(_d)
        plt.xscale('log')
        plt.show()

        # Center each sample's fitted v (as a function of its median log_mu) and
        # map it back onto that sample's rows, so the per-sample v vs log_mu trend
        # is flattened while the dataset's overall v level is preserved.
        # _sample_correction = pd.Series(-(_fitted_vs - _fitted_vs.mean()), index=_v_d.SampleID)
        # v_estimates_filtered.loc[_mask, 'log_mu_correction'] = _sample_correction.loc[
        #     v_estimates_filtered.loc[_mask, 'SampleID']
        # ].values

    # v_estimates_filtered['v'] = v_estimates_filtered['v'] + v_estimates_filtered['log_mu_correction']
    return


@app.cell(hide_code=True)
def _(mo):
    # [[sec:03.dataset-correction]] Dataset correction
    mo.md(r"""
    ## Dataset correction

    Shift each dataset's healthy baseline variability onto a common reference by a
    single per-dataset offset, applied uniformly to every gene. This removes
    dataset-level batch effects while preserving each dataset's disease-vs-healthy
    differences and its gene-to-gene structure.

    The offset is the dataset effect of an additive fit
    `v ~ (gene x cell type) + dataset` to the healthy baseline medians, obtained by
    median polish. Only 385 of ~15.5k genes are measured in all 14 datasets, so
    conditioning on a shared gene set would discard most of the data; median polish
    instead ignores missing cells and draws on every observed (gene x cell type,
    dataset) combination.
    """)
    return


@app.cell
def _(np):
    # The healthy baseline needs ~33 sweeps to settle; the cap sits well clear of
    # that so that hitting it means the polish is oscillating rather than merely
    # slow. The tolerance is in log units, orders of magnitude below any
    # biologically meaningful shift in v.
    median_polish_max_iter = 100
    median_polish_tol = 1e-6

    def median_polish(matrix):
        '''Tukey's median polish of a row x column matrix that may contain NaNs.

        Fits matrix ~ row_effect + col_effect + residual by alternately sweeping out
        row and column medians. Missing cells are skipped rather than imputed, so an
        unbalanced design contributes every observed cell and no complete row set is
        required. Returns the column effects (identified only up to a constant).
        '''
        residuals = np.asarray(matrix, dtype=float).copy()
        col_effects = np.zeros(residuals.shape[1])

        for _ in range(median_polish_max_iter):
            # The grand level is absorbed into the row effects, which we discard.
            row_medians = np.nanmedian(residuals, axis=1)
            residuals = residuals - row_medians[:, None]

            col_medians = np.nanmedian(residuals, axis=0)
            residuals = residuals - col_medians[None, :]
            col_effects = col_effects + col_medians

            if max(np.abs(row_medians).max(), np.abs(col_medians).max()) < median_polish_tol:
                return col_effects

        raise RuntimeError(
            f'Median polish did not converge in {median_polish_max_iter} sweeps; the '
            'fitted dataset effects are unreliable.'
        )

    return (median_polish,)


@app.cell
def _(median_polish, np, pd, v_estimates_filtered):
    # The healthy-control label differs across datasets.
    healthy_labels = ['Healthy', 'Healthy Control', 'Control']
    _healthy = v_estimates_filtered[v_estimates_filtered.disease.isin(healthy_labels)]

    # Healthy baseline v per (gene x cell type) x dataset. Rows are gene x cell type
    # rather than gene alone so datasets with differing cell type composition are
    # compared like for like.
    _baseline = _healthy.groupby(['gene', 'cell_type', 'Dataset']).v.median().unstack('Dataset')

    # A row observed in one dataset carries no cross-dataset contrast: after row
    # centering it is exactly zero, which would drag that dataset's effect toward
    # zero rather than inform it.
    _baseline = _baseline[_baseline.notna().sum(axis=1) >= 2]

    if _baseline.isna().all(axis=0).any():
        raise ValueError(
            'Datasets with no shared (gene, cell type) baseline, so no offset is '
            f'identifiable: {list(_baseline.columns[_baseline.isna().all(axis=0)])}'
        )

    _dataset_effects = pd.Series(median_polish(_baseline.values), index=_baseline.columns)

    # v is an offset on a log scale, so the correction subtracts the dataset effect.
    # Centering on the median dataset leaves the atlas-wide level of v unchanged.
    dataset_correction = np.median(_dataset_effects) - _dataset_effects
    return (dataset_correction,)


@app.cell
def _(dataset_correction):
    dataset_correction
    return


@app.cell
def _(dataset_correction, v_estimates_filtered):

    _uncorrected = set(v_estimates_filtered.Dataset.unique()) - set(dataset_correction.index)
    if _uncorrected:
        raise ValueError(
            'Datasets with no healthy samples, so their v is not comparable to the '
            f'rest of the atlas: {sorted(_uncorrected)}'
        )

    v_estimates_filtered['dataset_correction'] = v_estimates_filtered.Dataset.map(dataset_correction)
    v_estimates_filtered['v'] = v_estimates_filtered['v'] + v_estimates_filtered['dataset_correction']
    # Derived from the corrected v, in the same cell as the offset, so that
    # log_b - log_k = v always holds in the parquet. Until December 2026 they were
    # computed before the offset and disagreed with v by dataset_correction.
    v_estimates_filtered['log_b'] = (v_estimates_filtered['log_mu'] + v_estimates_filtered['v']) / 2
    v_estimates_filtered['log_k'] = (v_estimates_filtered['log_mu'] - v_estimates_filtered['v']) / 2
    return


@app.cell
def _(v_estimates_filtered):
    # Sorted by (gene, cell type, sample) so that one gene's rows sit together on disk.
    (v_estimates_filtered.sort_values(['gene', 'cell_type', 'SampleID'])
     .reset_index(drop=True)
     .to_parquet('../../data/v_estimates.parquet'))
    return


@app.cell(hide_code=True)
def _(mo):
    # [[sec:03.read-perturb-seq]] Read Perturb-Seq
    mo.md(r"""
    ## Read Perturb-Seq
    """)
    return


@app.cell
def _(os, read_v_estimates):
    perturb_paths = [
        f'../../data/v_estimates/{f}'
        for f in os.listdir('../../data/v_estimates/')
        if 'Perturb' in f
    ]

    v_estimates_perturb = read_v_estimates(perturb_paths)
    return (v_estimates_perturb,)


@app.cell
def _(v_estimates_perturb):
    v_estimates_perturb['log_b'] = (v_estimates_perturb['log_mu'] + v_estimates_perturb['v']) / 2
    v_estimates_perturb['log_k'] = (v_estimates_perturb['log_mu'] - v_estimates_perturb['v']) / 2
    return


@app.cell
def _(plt, sm, sns, v_estimates_perturb):
    v_estimates_perturb['log_mu_correction'] = 0.0

    # Per-sample mean correction: flatten the v vs log_mu trend across samples,
    # preserving the overall v level.
    _v_mu = v_estimates_perturb.groupby('SampleID').median(numeric_only=True).reset_index()
    _v_mu = _v_mu.sort_values('log_mu')
    sns.scatterplot(_v_mu, x='log_mu', y='v', alpha=0.1, s=5)
    _fitted_vs = sm.nonparametric.lowess(_v_mu.v, _v_mu.log_mu, return_sorted=False, frac=0.3)
    plt.plot(_v_mu.log_mu, _fitted_vs, color='k')
    plt.show()

    # _sample_correction = pd.Series(-(_fitted_vs - _fitted_vs.mean()), index=_v_mu.SampleID)
    # v_estimates_perturb['log_mu_correction'] = _sample_correction.loc[v_estimates_perturb.SampleID].values
    # v_estimates_perturb['v'] = v_estimates_perturb['v'] + v_estimates_perturb['log_mu_correction']
    return


@app.cell
def _(v_estimates_perturb):
    len(v_estimates_perturb.SampleID.unique())
    return


@app.cell
def _(sns, v_estimates_perturb):
    sns.histplot(v_estimates_perturb.gene.value_counts(), binrange=[0,50])
    return


@app.cell
def _(v_estimates_perturb):
    v_estimates_perturb['KO_gene'] = v_estimates_perturb['SampleID'].str.split('_').str[-1].values
    v_estimates_perturb['donor'] = v_estimates_perturb['SampleID'].str.split('_').str[0].values
    v_estimates_perturb['stim'] = v_estimates_perturb['SampleID'].str.split('_').str[1].str.split('-').str[0].values
    return


@app.cell
def _(v_estimates_perturb):
    v_estimates_perturb[['gene', 'log_mu', 'n', 'gene_counts',
           'v_lower', 'v', 'v_upper', 'v_sd', 'fano', 'pval', 'log_b', 'log_k',
           'KO_gene', 'donor', 'stim']].to_parquet('../../data/v_estimates_perturb.parquet')
    return


if __name__ == "__main__":
    app.run()
