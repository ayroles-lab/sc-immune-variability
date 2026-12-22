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
    UMAP embedding of each of the fourteen atlases from `01a`, coloured by the cell-type label 02a fits, with the share of cells whose label comes from a curated Leiden cluster rather than the per-cell CellTypist call.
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
    from anndata.io import read_elem
    from tqdm import tqdm

    # notebook_utils lives beside the analysis notebooks in main_code/
    sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'main_code'))
    import notebook_utils as nbu

    return glob, h5py, mpatches, nbu, np, os, pd, plt, read_elem, tqdm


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
    dataset_order = [
        '1K1K', 'AIDA', 'CIMA', 'ImmOfAging', 'HIHA',
        'COVID_SC4', 'COVID_Cambridge', 'COVID_COMBAT', 'COVID_ZSFG', 'COVID_Pediatric',
        'SLE_CLUES', 'InflammationAtlas', 'RA_ALTRA', 'SLE_Pediatric',
    ]
    # 00 splits these atlases round-robin into separately preprocessed runs, each with its own
    # Leiden clustering and UMAP, and 02a then reads all runs from one directory. Their panels show
    # the first run only, so that one embedding is never drawn over another.
    first_run = {'CIMA': 'CIMA_1', 'ImmOfAging': 'ImmOfAging_1'}

    individuals_per_dataset = 40  # files read per atlas; the embedding is shared, so a subset suffices
    cells_per_panel = 30_000  # enough to show every cluster without one atlas saturating its panel
    sampling_seed = 0

    canonical_cell_types = [
        'Naive CD4 T cell', 'Memory CD4 T cell', 'Naive CD8 T cell', 'Memory CD8 T cell', 'NK cell',
        'Naive B cell', 'Memory B cell', 'CD14 monocyte', 'CD16 monocyte',
    ]
    ct_palette = pd.read_csv('../../data/palette/palette.csv', index_col=0)['color'].to_dict()
    annotations = pd.read_csv('../../data/cell_annotations/annotations.csv')
    return (
        annotations,
        canonical_cell_types,
        cells_per_panel,
        ct_palette,
        dataset_order,
        first_run,
        individuals_per_dataset,
        sampling_seed,
    )


@app.cell(hide_code=True)
def _(mo):
    # [[sec:umaps.by-dataset]] UMAP per atlas
    mo.md(r"""
    ## UMAP per atlas

    Each panel reads `.obs` and `X_umap` from a seeded subset of the per-sample files 02a reads
    (`adatas_counts/<dataset>/`) and labels cells with 02a's remap. The panel title reports the share of all cells
    read whose Leiden cluster has a curated row in `annotations.csv` (the label `Uncalled` included); the rest carry
    the per-cell CellTypist call, because their cluster is marked `-` or their dataset has no curated rows at all.
    """)
    return


@app.cell
def _(
    annotations,
    canonical_cell_types,
    cells_per_panel,
    dataset_order,
    first_run,
    glob,
    h5py,
    individuals_per_dataset,
    nbu,
    np,
    os,
    pd,
    read_elem,
    sampling_seed,
    tqdm,
):
    _rng = np.random.default_rng(sampling_seed)
    embeddings = {}
    curated_share = {}
    for _dataset in tqdm(dataset_order):
        _files = sorted(glob.glob(f'../../data/adatas_counts/{_dataset}/*.h5ad'))
        if not _files:
            raise FileNotFoundError(f'no per-sample files for {_dataset}')
        if _dataset in first_run:
            _members = {os.path.basename(_f) for _f in glob.glob(f'../../data/adatas_counts/{first_run[_dataset]}/*.h5ad')}
            _available = {os.path.basename(_f) for _f in _files}
            if not _members or not _members <= _available:
                raise FileNotFoundError(
                    f'{first_run[_dataset]} lists {len(_members - _available)} samples absent from {_dataset}/, '
                    'so its run cannot be isolated')
            _files = [_f for _f in _files if os.path.basename(_f) in _members]
        _chosen = _rng.choice(_files, size=min(individuals_per_dataset, len(_files)), replace=False)

        _frames = []
        _curated_dataset = annotations[(annotations.dataset == _dataset) & (annotations.label != '-')]
        _curated_clusters = set(_curated_dataset.cluster.astype(str))
        for _path in _chosen:
            with h5py.File(_path, 'r') as _handle:
                _obs = read_elem(_handle['obs'])
                _umap = _handle['obsm']['X_umap'][:, :2]
            _frames.append(pd.DataFrame({
                'umap_1': _umap[:, 0], 'umap_2': _umap[:, 1],
                'cell_type': nbu.assign_cell_types(_obs, _dataset, annotations).values,
                'curated': _obs.leiden.astype(str).isin(_curated_clusters).values,
            }))
        _cells = pd.concat(_frames, ignore_index=True)
        curated_share[_dataset] = _cells.curated.mean()
        _cells = _cells.sample(min(cells_per_panel, len(_cells)), random_state=sampling_seed)
        _cells['fitted'] = _cells.cell_type.isin(canonical_cell_types)
        embeddings[_dataset] = _cells
    pd.Series(curated_share).round(3)
    return (embeddings,)


@app.cell
def _(
    canonical_cell_types,
    ct_palette,
    dataset_order,
    embeddings,
    mpatches,
    plt,
):
    _not_fitted = '#c3c2b7'
    _fig, _axes = plt.subplots(4, 4, figsize=(12, 12))
    for _ax, _dataset in zip(_axes.flat, dataset_order):
        _cells = embeddings[_dataset]
        # Cells outside the nine types underneath, the nine types in random order on top
        _rest = _cells[~_cells.fitted]
        _fitted = _cells[_cells.fitted]
        _ax.scatter(_fitted.umap_1, _fitted.umap_2, s=0.3, c=_fitted.cell_type.map(ct_palette),
                    linewidths=0, rasterized=True)
        _ax.set_title(f'{_dataset}',
                      fontsize=12)
        _ax.set_aspect('equal')
        _ax.axis('off')
    for _ax in _axes.flat[len(dataset_order):]:
        _ax.axis('off')
    _handles = [mpatches.Patch(color=ct_palette[_ct], label=_ct) for _ct in canonical_cell_types]
    _handles.append(mpatches.Patch(color=_not_fitted, label='Not one of the nine types'))
    _axes.flat[len(dataset_order)].legend(handles=_handles, loc='center', frameon=False, fontsize=9)
    _fig.tight_layout()
    _fig.savefig('../figures/supplementary/umaps_by_dataset.pdf', format='pdf', dpi=300, bbox_inches='tight')
    _fig
    return


if __name__ == "__main__":
    app.run()
