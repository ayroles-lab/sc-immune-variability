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
    Cohort overview of the fourteen atlases in the paper: cells and sequencing depth per individual after QC, the cell-type composition 02a fits, and the age and sex of the individuals.
    """)
    return


@app.cell
def _():
    import glob
    import os
    import sys

    import h5py
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    from anndata.io import read_elem
    from tqdm import tqdm

    # notebook_utils lives beside the analysis notebooks in main_code/
    sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'main_code'))
    import notebook_utils as nbu

    return glob, h5py, mpatches, nbu, np, os, pd, plt, pq, read_elem, tqdm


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
    # The fourteen atlases of Table 1, in the order the paper introduces them
    cohort_groups = {
        'Healthy': ['1K1K', 'AIDA', 'CIMA', 'ImmOfAging', 'HIHA'],
        'COVID-19': ['COVID_SC4', 'COVID_Cambridge', 'COVID_COMBAT', 'COVID_ZSFG', 'COVID_Pediatric'],
        'Autoimmune': ['SLE_CLUES', 'InflammationAtlas', 'RA_ALTRA', 'SLE_Pediatric'],
    }
    dataset_order = [_d for _datasets in cohort_groups.values() for _d in _datasets]

    # A dataset added to or dropped from the parquet must be a deliberate change here too
    _in_parquet = set(pd.read_parquet('../../data/v_estimates.parquet', columns=['Dataset']).Dataset.unique())
    if _in_parquet != set(dataset_order):
        raise ValueError(f'v_estimates.parquet datasets differ from this figure: '
                         f'only in parquet {_in_parquet - set(dataset_order)}, '
                         f'only here {set(dataset_order) - _in_parquet}')

    canonical_cell_types = [
        'Naive CD4 T cell', 'Memory CD4 T cell', 'Naive CD8 T cell', 'Memory CD8 T cell', 'NK cell',
        'Naive B cell', 'Memory B cell', 'CD14 monocyte', 'CD16 monocyte',
    ]
    ct_palette = pd.read_csv('../../data/palette/palette.csv', index_col=0)['color'].to_dict()
    return canonical_cell_types, cohort_groups, ct_palette, dataset_order


@app.cell(hide_code=True)
def _(mo):
    # [[sec:sample-metadata.cohort-overview]] Cohort overview
    mo.md(r"""
    ## Cohort overview

    One row per individual, read from the per-sample files 02a itself reads (`adatas_counts/<dataset>/`), after the
    per-cell and per-sample QC of `01a` and before 02a's per-gene downsampling. Only `.obs` is read. Cell types use
    02a's label remap, so the composition panel shows exactly the labels the estimator fits.
    """)
    return


@app.cell
def _(
    canonical_cell_types,
    dataset_order,
    glob,
    h5py,
    nbu,
    np,
    pd,
    read_elem,
    tqdm,
):
    _annotations = pd.read_csv('../../data/cell_annotations/annotations.csv')
    _rows = []
    for _dataset in dataset_order:
        for _path in tqdm(sorted(glob.glob(f'../../data/adatas_counts/{_dataset}/*.h5ad')), desc=_dataset):
            with h5py.File(_path, 'r') as _handle:
                _obs = read_elem(_handle['obs'])
            _cell_types = nbu.assign_cell_types(_obs, _dataset, _annotations).value_counts()
            _rows.append({
                'Dataset': _dataset,
                'SampleID': _obs.SampleID.astype(str).iloc[0],
                'n_cells': len(_obs),
                'median_umis': float(np.median(_obs.total_counts)),
                **{_ct: int(_cell_types.get(_ct, 0)) for _ct in canonical_cell_types},
            })
    per_individual = pd.DataFrame(_rows)
    per_individual.groupby('Dataset').agg(individuals=('SampleID', 'size'), cells=('n_cells', 'sum')).reindex(dataset_order)
    return (per_individual,)


@app.cell
def _(dataset_order, pd):
    sample_meta = pd.read_csv('../../data/metadata/metadata.csv')
    sample_meta = sample_meta[sample_meta.Dataset.isin(dataset_order)].copy()
    sample_meta['sex'] = sample_meta.sex.map({'female': 'Female', 'male': 'Male'}).fillna('Not recorded')
    return (sample_meta,)


@app.cell
def _(dataset_order, pq):
    # What was estimated per (sample, cell type): 02a's downsampled cell count n and 03's
    # per-dataset offset on v, which are one value per (Dataset, cell type) and per
    # Dataset. Aggregated in Arrow, since the parquet has ~20M rows.
    _summary = (
        pq.read_table('../../data/v_estimates.parquet',
                      columns=['Dataset', 'SampleID', 'cell_type', 'disease', 'n',
                               'dataset_correction'],
                      filters=[('Dataset', 'in', dataset_order)])
        .group_by(['Dataset', 'SampleID', 'cell_type', 'disease'])
        .aggregate([('n', 'min'), ('n', 'max'), ('dataset_correction', 'min'),
                    ('dataset_correction', 'max')])
        .to_pandas()
    )
    if (_summary.n_min != _summary.n_max).any():
        raise ValueError('a (sample, cell type) carries more than one cell count n')
    _per_dataset = _summary.groupby('Dataset').agg(
        lo=('dataset_correction_min', 'min'), hi=('dataset_correction_max', 'max'))
    if (_per_dataset.lo != _per_dataset.hi).any():
        raise ValueError('a dataset carries more than one dataset_correction')
    estimated_cells = _summary.rename(columns={'n_min': 'n'})[
        ['Dataset', 'SampleID', 'cell_type', 'disease', 'n']]
    dataset_offsets = _per_dataset.lo.rename('dataset_correction')
    return dataset_offsets, estimated_cells


@app.cell
def _(
    canonical_cell_types,
    dataset_offsets,
    dataset_order,
    estimated_cells,
    nbu,
    pd,
    per_individual,
    sample_meta,
):
    # Table S1, and the per-individual table behind it. The individual rows hold donor
    # metadata (age, sex, disease, severity), which is distributed only inside
    # v_estimates.parquet, so they go to the untracked data/ directory and never to tables/.
    _keys = ['Dataset', 'SampleID']
    _individuals = per_individual.merge(
        sample_meta[_keys + ['age', 'sex', 'disease']], on=_keys, how='left',
        validate='one_to_one', indicator=True)
    if (_individuals._merge != 'both').any():
        raise ValueError('individuals with a per-sample file but no row in metadata.csv: '
                         f'{_individuals.loc[_individuals._merge != "both", _keys].values.tolist()}')
    _individuals = _individuals.drop(columns='_merge')

    _estimated = (estimated_cells.pivot(index=_keys, columns='cell_type', values='n')
                  .reindex(columns=canonical_cell_types))
    _unmatched = _estimated.index.difference(_individuals.set_index(_keys).index)
    if len(_unmatched):
        raise ValueError(f'estimated samples with no per-sample file: {list(_unmatched)[:5]}')
    _individuals = _individuals.merge(
        _estimated.add_suffix(' estimated').reset_index(), on=_keys, how='left')

    _severity = pd.read_csv('../../data/metadata/COVID_severity.csv')[
        _keys + ['severity', 'outcome']].rename(
        columns={'severity': 'covid_severity', 'outcome': 'covid_outcome'})
    _individuals = _individuals.merge(_severity, on=_keys, how='left', validate='one_to_one')

    _sc4 = pd.read_csv(nbu.SC4_SAMPLE_METADATA, sep='\t').rename(columns={
        'sampleID': 'SampleID', 'Patients': 'sc4_patient',
        'characteristics: Sample type': 'sc4_sample_type'})[
        ['SampleID', 'sc4_patient', 'sc4_sample_type']].assign(Dataset='COVID_SC4')
    _individuals = _individuals.merge(_sc4, on=_keys, how='left', validate='one_to_one')

    # The same rule 08 and 09 apply, so this column cannot drift from what they drop.
    _kept = nbu.drop_non_pbmc_samples(_individuals[_keys + ['disease']])
    _individuals['excluded_not_blood'] = ~_individuals.index.isin(_kept.index)

    _qc_columns = {_ct: f'{_ct} after QC' for _ct in canonical_cell_types}
    _individuals = _individuals.rename(columns={
        'n_cells': 'cells_after_qc', 'median_umis': 'median_umis_per_cell', **_qc_columns})
    _individuals['Dataset'] = pd.Categorical(_individuals.Dataset, dataset_order, ordered=True)
    _individuals = _individuals.sort_values(_keys)[
        _keys + ['age', 'sex', 'disease', 'covid_severity', 'covid_outcome', 'sc4_patient',
                 'sc4_sample_type', 'excluded_not_blood', 'cells_after_qc',
                 'median_umis_per_cell']
        + list(_qc_columns.values())
        + [f'{_ct} estimated' for _ct in canonical_cell_types]]
    _individuals['Dataset'] = _individuals.Dataset.astype(str)
    _individuals.to_csv('../../data/metadata/individuals.csv', index=False)

    _targets = pd.read_csv('../../data/ct_count_ratios/n_cells_downsample.csv')
    _targets = _targets[_targets.Dataset.isin(dataset_order)
                        & _targets.cell_type.isin(canonical_cell_types)]
    _n_fit = estimated_cells.groupby(['Dataset', 'cell_type']).agg(
        n_fit=('n', 'first'), individuals_estimated=('SampleID', 'nunique'))
    _processing = (
        _targets.merge(_n_fit, left_on=['Dataset', 'cell_type'], right_index=True, how='left')
        .merge(pd.read_csv('../../data/ct_count_ratios/N.csv'), on='cell_type', how='left',
               validate='many_to_one')
        .merge(dataset_offsets, left_on='Dataset', right_index=True, how='left')
    )
    _mismatch = _processing.n_fit.notna() & (_processing.n_fit != _processing.n_target)
    if _mismatch.any():
        raise ValueError('estimates were fitted at a cell count other than the current '
                         f'downsampling target:\n{_processing[_mismatch]}')
    _processing['Dataset'] = pd.Categorical(_processing.Dataset, dataset_order, ordered=True)
    _processing = (_processing.sort_values(['Dataset', 'cell_type'])
                   [['Dataset', 'cell_type', 'n_target', 'individuals_estimated', 'N',
                     'dataset_correction']])
    _processing['Dataset'] = _processing.Dataset.astype(str)
    _processing['individuals_estimated'] = _processing.individuals_estimated.fillna(0).astype(int)
    _processing_notes = {
        'Dataset': 'Atlas',
        'cell_type': 'Cell type',
        'n_target': 'Cells drawn per individual for estimation (a fixed percentile of the '
                    'per-individual counts, with a floor; Methods); individuals with fewer '
                    'are dropped',
        'individuals_estimated': 'Individuals with at least one v estimate in this cell type',
        'N': 'The cell type\'s normalizing constant N in the sampling model (Methods)',
        'dataset_correction': 'Additive offset applied to every v estimate of the dataset to '
                              'align healthy baselines across datasets (median polish)',
    }
    nbu.write_table('../tables/TableS1_cohort.xlsx', {
        'Processing': (
            _processing,
            'Per-atlas and per-cell-type quantities behind every variability estimate.',
            _processing_notes),
    })
    return


@app.cell
def _(
    canonical_cell_types,
    cohort_groups,
    ct_palette,
    dataset_order,
    mpatches,
    np,
    per_individual,
    plt,
    sample_meta,
):
    _x = np.arange(len(dataset_order))
    _box_style = dict(patch_artist=True, showfliers=False, widths=0.6, manage_ticks=False,
                      boxprops=dict(facecolor='#b7d3f6', edgecolor='#52514e'),
                      medianprops=dict(color='#0b0b0b', linewidth=1.5),
                      whiskerprops=dict(color='#52514e'), capprops=dict(color='#52514e'))
    _fig, _axes = plt.subplots(5, 1, figsize=(9, 13), sharex=True)

    _ax = _axes[0]
    _ax.boxplot([per_individual.loc[per_individual.Dataset == _d, 'n_cells'] for _d in dataset_order],
                positions=_x, **_box_style)
    _ax.set_yscale('log')
    _ax.set_ylabel('Cells per individual')

    _ax = _axes[1]
    _ax.boxplot([per_individual.loc[per_individual.Dataset == _d, 'median_umis'] for _d in dataset_order],
                positions=_x, **_box_style)
    _ax.set_ylabel('Median UMIs per cell')

    _ax = _axes[2]
    # Fractions among cells carrying one of the nine labels; cells with any other label are left out
    _composition = per_individual.groupby('Dataset')[canonical_cell_types].sum().reindex(dataset_order)
    _composition = _composition.div(_composition.sum(axis=1), axis=0)
    _bottom = np.zeros(len(dataset_order))
    for _ct in canonical_cell_types:
        _ax.bar(_x, _composition[_ct], bottom=_bottom, width=0.8, linewidth=0, color=ct_palette[_ct])
        _bottom += _composition[_ct].values
    _ax.set_ylim(0, 1)
    _ax.set_ylabel('Fraction of cells')
    _handles = [mpatches.Patch(color=ct_palette[_ct], label=_ct) for _ct in canonical_cell_types]
    _ax.legend(handles=_handles, loc='center left', bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=8)

    _ax = _axes[3]
    _with_age = sample_meta.dropna(subset=['age'])
    _ax.boxplot([_with_age.loc[_with_age.Dataset == _d, 'age'] for _d in dataset_order],
                positions=_x, **_box_style)
    _ax.set_ylabel('Age (years)')

    _ax = _axes[4]
    _sex_colors = {'Female': '#2a78d6', 'Male': '#eb6834', 'Not recorded': '#c3c2b7'}
    _sex = (sample_meta.groupby(['Dataset', 'sex']).size().unstack(fill_value=0)
            .reindex(index=dataset_order, columns=list(_sex_colors), fill_value=0))
    _sex = _sex.div(_sex.sum(axis=1), axis=0)
    _bottom = np.zeros(len(dataset_order))
    for _label, _color in _sex_colors.items():
        _ax.bar(_x, _sex[_label], bottom=_bottom, width=0.8, linewidth=0, color=_color, label=_label)
        _bottom += _sex[_label].values
    _ax.set_ylim(0, 1)
    _ax.set_ylabel('Fraction of individuals')
    _ax.legend(loc='center left', bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=8)

    # Cohort groups separated by a rule and named above the top panel
    _start = 0
    for _group, _datasets in cohort_groups.items():
        _end = _start + len(_datasets)
        _axes[0].text((_start + _end - 1) / 2, 1.04, _group, transform=_axes[0].get_xaxis_transform(),
                      ha='center', va='bottom', fontsize=10)
        if _end < len(dataset_order):
            for _ax in _axes:
                _ax.axvline(_end - 0.5, color='#c3c2b7', linewidth=1, zorder=0)
        _start = _end

    for _ax in _axes:
        _ax.spines[['top', 'right']].set_visible(False)
    _axes[-1].set_xticks(_x)
    _axes[-1].set_xticklabels(dataset_order, rotation=45, ha='right')
    _fig.tight_layout()
    _fig.savefig('../figures/supplementary/cohort_overview.pdf', format='pdf', bbox_inches='tight')
    _fig
    return


if __name__ == "__main__":
    app.run()
