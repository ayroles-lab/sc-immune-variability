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
    Whether RNA variability `v` (`v = log(burst size) − log(burst frequency)`) reaches the protein: across individuals, does a gene's `v` predict how widely its surface protein is spread over cells, at equal mean RNA and equal mean protein?

    CITE-seq counts RNA and antibody-bound surface protein in the same cells. Each individual's cells of one type are split at random. `v` is estimated from one part and the protein is measured in the other, so no cell contributes to both sides and noise shared within a cell cannot create a correlation.
    """)
    return


@app.cell
def _():
    import glob
    import os
    import sys

    import anndata as ad
    import h5py
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import scipy.sparse as sp
    from joblib import Parallel, delayed
    from scipy.special import logit

    # notebook_utils lives beside the analysis notebooks in main_code/
    sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'main_code'))
    import notebook_utils as nbu

    return Parallel, ad, delayed, glob, h5py, logit, nbu, np, os, pd, plt, sp


@app.cell
def _(os):
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    return


@app.cell
def _(pd):
    # [[sec:protein-spread.setup]] Cell split, support filters and the antibody-to-gene map
    cell_types = [
        'Naive CD4 T cell', 'Memory CD4 T cell', 'Naive CD8 T cell', 'Memory CD8 T cell', 'NK cell',
        'Naive B cell', 'Memory B cell', 'CD14 monocyte', 'CD16 monocyte',
    ]
    ct_palette = pd.read_csv('../../data/palette/palette.csv', index_col=0)['color'].to_dict()
    transcriptome_size = pd.read_csv('../../data/ct_count_ratios/N.csv').set_index('cell_type').N

    # Cells that v is estimated from. The same number for everyone, since v shifts with the
    # number of cells; 100 is also the floor of the atlas-wide target (01h).
    n_rna_cells = 100
    # Fewest remaining cells to measure a protein's spread on
    min_protein_cells = 50
    # Random splits per individual, averaged so that no one split decides a pair
    n_splits = 3

    # The row filters 03 applies to the atlas
    min_gene_counts = 20
    max_v_sd = 2
    min_v = -20

    # A (protein, cell type) pair is tested when this many individuals have an estimate of v
    min_individuals = 30
    # ... and when the protein is neither absent nor on every cell: the median individual's
    # share of cells above background has to fall in this range. Background is the 99th
    # percentile of the protein in the cell type that carries least of it.
    detected_range = (0.02, 0.98)
    background_quantile = 0.99
    # A cell whose antibody total is this many times above or below its batch median failed
    # to stain or carries antibody aggregates
    max_antibody_fold = 5

    # 'High gate' for the share-of-cells check: the top 5% of cells in that batch and cell type
    high_gate_quantile = 0.95

    n_permutations = 5_000
    random_state = 0

    # Antibodies whose name is not the symbol of the gene they detect
    antibody_gene = {
        'OX40L': 'TNFSF4', 'CD3': 'CD3E', 'CD8': 'CD8A', 'CD56': 'NCAM1', 'CD123': 'IL3RA', 'CD16': 'FCGR3A',
        'CD25': 'IL2RA', 'PD1': 'PDCD1', 'CD20': 'MS4A1', 'podoplanin': 'PDPN', 'IgM': 'IGHM', 'IgD': 'IGHD',
        'IgA': 'IGHA1', 'TCRg_d': 'TRDC', 'CD62L': 'SELL', 'CD161': 'KLRB1', 'HLA-DR': 'HLA-DRA', 'CD64': 'FCGR1A',
        'CD141': 'THBD', 'CD1d': 'CD1D', 'CD21': 'CR2', 'CD235ab': 'GYPA', 'MMR': 'MRC1', 'BAFFR': 'TNFRSF13C',
        'TCR': 'TRAC', 'TACI': 'TNFRSF13B', 'FcERIa': 'FCER1A', 'RANKL': 'TNFSF11', 'GITR': 'TNFRSF18',
        'CD303': 'CLEC4C', 'TSLPR': 'CRLF2', 'CD45': 'PTPRC', 'CD71': 'TFRC', 'CD79b': 'CD79B', 'CD1a': 'CD1A',
        'CD304': 'NRP1', 'CD158': 'KIR2DL1', 'langerin': 'CD207', 'CD158b': 'KIR2DL3', 'BAFF': 'TNFSF13B',
        'Igkappa': 'IGKC', 'Iglambda': 'IGLC2', 'IGLL1': 'IGLC2', 'Podocalyxin': 'PODXL', 'c-Met': 'MET',
        'LIGHT': 'TNFSF14', 'DR3': 'TNFRSF25',
    }
    # Antibodies that no single gene's RNA stands for: glycans, splice isoforms, receptor
    # V-segment clones, antibodies to several genes or one allele, and isotype controls
    no_single_gene = {
        'CD15', 'FUT4', 'B3GAT1', 'CD45RA', 'CD45RO', 'PTPRC-1', 'PTPRC-2', 'PTPRC-3', 'TRAV24', 'TRAV7', 'TRBV13',
        'TRGV9', 'TRDV2', 'TRG', 'HLA-ABC', 'HLA-A_2', 'HLA-A-1', 'HLA-A-2', 'CEACAM1/5/6', 'IGHG1', 'IgG_Fc',
        'NA1', 'NA2', 'NA3', 'NA4', 'phosphoTau', 'MAPT',
    }
    return (
        antibody_gene,
        background_quantile,
        cell_types,
        ct_palette,
        detected_range,
        high_gate_quantile,
        max_antibody_fold,
        max_v_sd,
        min_gene_counts,
        min_individuals,
        min_protein_cells,
        min_v,
        n_permutations,
        n_rna_cells,
        n_splits,
        no_single_gene,
        random_state,
        transcriptome_size,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Data

    RNA counts and cell type labels are the ones `02a` estimates `v` from. The antibody counts come from the authors' files, which the pipeline otherwise drops, joined on the cell barcode.
    """)
    return


@app.cell
def _(Parallel, ad, antibody_gene, delayed, glob, nbu, no_single_gene, np, pd, sp):
    def _read_sample(path, dataset, genes, annotations):
        '''Labels, UMI totals and the counts of `genes` for one per-sample file.'''
        _sample = ad.read_h5ad(path)
        _counts = sp.csc_matrix(_sample.X)
        _obs = pd.DataFrame({
            'SampleID': _sample.obs.SampleID.astype(str),
            'cell_type': nbu.assign_cell_types(_sample.obs, dataset, annotations),
            'n_umi': np.asarray(_counts.sum(axis=1)).ravel(),
        })
        _measured = [g for g in genes if g in _sample.var_names]
        _rna = pd.DataFrame(_counts[:, _sample.var_names.get_indexer(_measured)].toarray(),
                            index=_sample.obs_names, columns=_measured, dtype='float32')
        return _obs, _rna.reindex(columns=genes, fill_value=0)


    def load_rna(dataset, antibody_names, available_genes):
        '''Per-cell labels and RNA for every gene with an antibody, and the antibody-to-gene map.'''
        _genes = {a: antibody_gene.get(a, a) for a in antibody_names if a not in no_single_gene}
        _genes = {a: g for a, g in _genes.items() if g in available_genes}
        _annotations = pd.read_csv('../../data/cell_annotations/annotations.csv')
        _samples = Parallel(n_jobs=8)(
            delayed(_read_sample)(p, dataset, sorted(set(_genes.values())), _annotations)
            for p in sorted(glob.glob(f'../../data/adatas_counts/{dataset}/*.h5ad')))
        return pd.concat([s[0] for s in _samples]), pd.concat([s[1] for s in _samples]), _genes

    return (load_rna,)


@app.cell
def _(ad, load_rna, pd, sp):
    # [[sec:protein-spread.cohorts]] CITE-seq antibody counts of the three cohorts
    # Stephenson et al. The antibodies are extra columns of the count matrix, named AB_*.
    _raw = ad.read_h5ad('../../data/adatas_raw/Haniffa21COVID.h5ad')
    _is_antibody = (_raw.var.feature_types == 'Antibody Capture').to_numpy()
    _names = [name.removeprefix('AB_') for name in _raw.var_names[_is_antibody]]
    _obs, _rna, _genes = load_rna('COVID_Cambridge', _names, set(_raw.var_names[~_is_antibody]))
    _rows = _raw.obs_names.get_indexer(_obs.index)
    assert (_rows >= 0).all(), 'a processed cell is missing from the raw antibody matrix'

    _meta = _raw.obs.iloc[_rows]
    _obs['batch'] = _meta.Site.astype(str).to_numpy()
    _obs['status'] = _meta.Status.astype(str).to_numpy()
    _obs['patient'] = _meta.patient_id.astype(str).to_numpy()
    _obs['is_repeat'] = (_meta.Resample != 'Initial').to_numpy()
    _antibody = pd.DataFrame(sp.csr_matrix(_raw[:, _is_antibody].X)[_rows].toarray(),
                             index=_obs.index, columns=_names, dtype='float32')

    # COVID-19 patients and healthy donors, one sample per patient. The LPS-challenged
    # volunteers and the patients with other respiratory disease are left out.
    _samples = _obs.drop_duplicates('SampleID').query("status in ['Covid', 'Healthy']")
    _samples = _samples.sort_values(['patient', 'is_repeat', 'SampleID']).drop_duplicates('patient')
    _keep = _obs.SampleID.isin(_samples.SampleID).to_numpy()
    cambridge = {'obs': _obs[_keep], 'rna': _rna[_keep], 'antibody': _antibody[_keep], 'genes': _genes}
    antibody_panel = _names
    return antibody_panel, cambridge


@app.cell
def _(ad, antibody_panel, load_rna, np, pd, sp):
    # Ahern et al. (COMBAT). The CELLxGENE file 00 reads has no antibodies; this is the
    # authors' full object, COMBAT-CITESeq-DATA.h5ad from Zenodo record 6120249.
    _raw = ad.read_h5ad('../../data/adatas_raw/COMBAT-CITESeq-DATA.h5ad')
    _is_antibody = _raw.var_names.str.startswith('AB_')
    # The same commercial panel in the same order as Stephenson et al., under longer names
    # (CD56_NCAM for CD56), so the shorter names are used. Names that are a bare CD number
    # in both files check the order.
    _long_names = [name.removeprefix('AB_').removeprefix('human') for name in _raw.var_names[_is_antibody]]
    assert len(_long_names) == len(antibody_panel)
    assert all(long_name.split('_')[0] == name for long_name, name in zip(_long_names, antibody_panel)
               if name.startswith('CD') and name[2:].isdigit()), 'the two antibody panels are not in the same order'

    _obs, _rna, _genes = load_rna('COVID_COMBAT', antibody_panel, set(_raw.var_names[~_is_antibody]))
    _rows = _raw.obs_names.get_indexer(_obs.index)
    assert (_rows >= 0).all(), 'a processed cell is missing from the raw antibody matrix'
    _meta = _raw.obs.iloc[_rows]
    _obs['batch'] = _meta.Pool_ID.astype(str).to_numpy()
    _obs['status'] = _meta.Source.astype(str).to_numpy()
    _antibody = pd.DataFrame(sp.csr_matrix(_raw.layers['raw'][:, np.flatnonzero(_is_antibody)])[_rows].toarray(),
                             index=_obs.index, columns=antibody_panel, dtype='float32')

    # The atlas pools an individual's blood draws. Two draws mixed into one sample would be
    # more variable in RNA and in protein at once, so keep each individual's largest draw.
    _draw = _meta.scRNASeq_sample_ID.astype(str).to_numpy()
    _largest = pd.Series(_draw, index=_obs.index).groupby(_obs.SampleID).agg(lambda d: d.value_counts().index[0])
    _keep = _draw == _obs.SampleID.map(_largest).to_numpy()
    combat = {'obs': _obs[_keep], 'rna': _rna[_keep], 'antibody': _antibody[_keep], 'genes': _genes}
    assert (combat['obs'].groupby('SampleID').batch.nunique() == 1).all()
    return (combat,)


@app.cell
def _(h5py, load_rna, pd, sp):
    # Yoshida et al. The antibody matrix sits in `uns`, already corrected for background by
    # the authors. The adults this cohort shares with Stephenson et al. were dropped in 00.
    with h5py.File('../../data/adatas_raw/COVID_Yoshida.h5ad') as _file:
        _matrix = _file['uns/antibody_X']
        _antibody = sp.csc_matrix((_matrix['data'][:], _matrix['indices'][:], _matrix['indptr'][:]),
                                  shape=tuple(_matrix.attrs['shape'])).tocsr()
        _names = [n.removeprefix('AB-') for n in _file['uns/antibody_features/_index'].asstr()[:]]
        _cells = pd.Index(_file['obs/_index'].asstr()[:])
        _var = _file['var/feature_name']
        _available = set(_var['categories'].asstr()[:]) if 'categories' in _var else set(_var.asstr()[:])
        _meta = pd.DataFrame({
            c: _file[f'obs/{c}/categories'].asstr()[:][_file[f'obs/{c}/codes'][:]] for c in ['Group', 'COVID_status']
        }, index=_cells)

    _obs, _rna, _genes = load_rna('COVID_Pediatric', _names, _available)
    _rows = _cells.get_indexer(_obs.index)
    assert (_rows >= 0).all(), 'a processed cell is missing from the raw antibody matrix'
    _obs['batch'] = 'all'
    # Children and adults are separate groups, so that age cannot stand in for disease
    _obs['status'] = (_meta.Group + ' ' + _meta.COVID_status).to_numpy()[_rows]
    yoshida = {
        'obs': _obs, 'rna': _rna, 'genes': _genes,
        'antibody': pd.DataFrame(_antibody[_rows].toarray(), index=_obs.index, columns=_names, dtype='float32'),
    }
    return (yoshida,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Variability from one part of the cells, protein from the other

    Protein signal is the antibody count scaled to a common total per cell and log-transformed, the usual normalization for CITE-seq. Its spread is the standard deviation over cells.
    """)
    return


@app.cell
def _(np, os):
    def fit_v(counts, depth, N):
        '''02a's grid-search posterior: the log mean, and the median and SD of v.

        calibrate_v_bias holds the verbatim copy of 02a's likelihood and constants; its
        infer_v returns the median only, and the SD is needed for 03's filter.
        '''
        # Imported here because the workers run this function in their own process
        import sys
        sys.path.append(_supp_code)
        import calibrate_v_bias as cal

        _log_mu = np.log(np.mean(counts * N / depth))

        def _log_posterior(v):
            _lp = cal.log_l_binom(v, counts, _log_mu, N, depth) + cal.log_gaussian(v)
            return _lp - np.nanmax(_lp)

        _coarse = np.linspace(cal.V_GRID_MIN, cal.V_GRID_MAX, cal.V_GRID_COARSE_N)
        _credible = np.where(_log_posterior(_coarse) > cal.LOG_POSTERIOR_THRESHOLD)[0]
        _fine = np.linspace(_coarse[max(_credible[0] - 1, 0)],
                            _coarse[min(_credible[-1] + 1, len(_coarse) - 1)], cal.V_GRID_FINE_N)
        _posterior = np.nan_to_num(np.exp(_log_posterior(_fine)))
        _posterior /= _posterior.sum()
        _mean = (_fine * _posterior).sum()
        return (_log_mu, _fine[np.searchsorted(_posterior.cumsum(), cal.V_MEDIAN_QUANTILE)],
                np.sqrt((_fine ** 2 * _posterior).sum() - _mean ** 2))


    _supp_code = os.path.dirname(os.path.abspath(__file__))
    return (fit_v,)


@app.cell
def _(
    Parallel,
    background_quantile,
    cell_types,
    delayed,
    fit_v,
    high_gate_quantile,
    max_antibody_fold,
    min_gene_counts,
    min_protein_cells,
    n_rna_cells,
    n_splits,
    np,
    pd,
    random_state,
    transcriptome_size,
):
    def _split_sample(rna, signal, depth, N, background, high_gate, seed):
        '''v from n_rna_cells random cells and protein statistics from the rest, n_splits times.'''
        _rng = np.random.default_rng(seed)
        _rna_rows, _protein_rows = [], []
        for _split in range(n_splits):
            _order = _rng.permutation(len(depth))
            _a, _b = _order[:n_rna_cells], _order[n_rna_cells:]
            for _gene in rna.columns:
                _counts = rna[_gene].to_numpy(dtype=float)
                if _counts[_a].sum() <= min_gene_counts or _counts[_b].sum() == 0:
                    continue
                _log_mu, _v, _v_sd = fit_v(_counts[_a], depth[_a], N)
                _rna_rows.append({
                    'split': _split, 'gene': _gene, 'v': _v, 'v_sd': _v_sd,
                    # Mean RNA of the protein's own cells. Taking it from v's cells, or from all
                    # cells, would let the error in v leak into the covariate.
                    'log_mu': np.log(np.mean(_counts[_b] * N / depth[_b])),
                })
            _cells = signal.to_numpy()[_b]
            _protein_rows.append(pd.DataFrame({
                'split': _split, 'protein': signal.columns, 'spread': _cells.std(axis=0), 'level': _cells.mean(axis=0),
                'detected': (_cells > background).mean(axis=0),
                'n_above_gate': (_cells > high_gate).sum(axis=0), 'n_cells': len(_b),
            }))
        return pd.DataFrame(_rna_rows), pd.concat(_protein_rows)


    def split_estimates(cohort):
        '''Per (individual, cell type, split): v of each gene and the spread of each protein.'''
        _total = cohort['antibody'].sum(axis=1)
        _keep = cohort['obs'].cell_type.isin(cell_types)
        _fold = _total / _total[_keep].groupby(cohort['obs'].batch[_keep]).median().reindex(cohort['obs'].batch).to_numpy()
        _keep = (_keep & _fold.between(1 / max_antibody_fold, max_antibody_fold)).to_numpy()
        _obs, _rna, _total = cohort['obs'][_keep], cohort['rna'][_keep], _total[_keep]
        _scale = _obs.batch.map(_total.groupby(_obs.batch).median()) / _total
        _signal = np.log1p(cohort['antibody'][_keep].mul(_scale, axis=0))

        _background, _high_gate = {}, {}
        for _batch, _cells in _signal.groupby(_obs.batch):
            _by_type = _cells.groupby(_obs.cell_type[_cells.index])
            _lowest = _by_type.mean().idxmin()
            _quantile = _by_type.quantile(background_quantile)
            _background[_batch] = np.array([_quantile.at[_lowest[p], p] for p in _signal])
            _high_gate[_batch] = _by_type.quantile(high_gate_quantile)

        _jobs, _ids = [], []
        for _i, ((_sample, _cell_type), _cells) in enumerate(_obs.groupby(['SampleID', 'cell_type']).groups.items()):
            if len(_cells) < n_rna_cells + min_protein_cells:
                continue
            _batch = _obs.batch[_cells[0]]
            _ids.append({'SampleID': _sample, 'cell_type': _cell_type})
            _jobs.append(delayed(_split_sample)(
                _rna.loc[_cells], _signal.loc[_cells], _obs.n_umi[_cells].to_numpy(dtype=float),
                transcriptome_size[_cell_type], _background[_batch], _high_gate[_batch].loc[_cell_type].to_numpy(),
                [random_state, _i]))
        _results = Parallel(n_jobs=8)(_jobs)
        return (pd.concat([r[0].assign(**i) for r, i in zip(_results, _ids)], ignore_index=True),
                pd.concat([r[1].assign(**i) for r, i in zip(_results, _ids)], ignore_index=True))

    return (split_estimates,)


@app.cell
def _(cambridge, combat, split_estimates, yoshida):
    # [[sec:protein-spread.split-estimates]] v and protein spread from disjoint cells
    cohorts = {'Stephenson et al.': cambridge, 'COMBAT': combat, 'Yoshida et al.': yoshida}
    estimates = {name: split_estimates(cohort) for name, cohort in cohorts.items()}
    return cohorts, estimates


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The test

    For one (protein, cell type) pair, the statistic is the partial correlation across individuals between `v` and the protein's spread, given mean RNA, mean protein (each with its square, since the spread of a log signal is not linear in its mean), collection site and disease group.

    Two nulls guard it. **Mismatched proteins** pair each gene's `v` with every other tested protein of the same cell type in the same individuals; anything that makes one individual's estimates all more variable, such as a poor sample, shows up there too. **Permutation** shuffles the part of `v` the covariates do not explain between individuals of a batch, with one shuffle applied to every pair, because pairs share individuals and are not independent.
    """)
    return


@app.cell
def _(
    detected_range,
    logit,
    max_v_sd,
    min_individuals,
    min_v,
    n_splits,
    np,
    pd,
):
    def residualize(values, covariates):
        return values - covariates @ np.linalg.lstsq(covariates, values, rcond=None)[0]


    def _standardize(values):
        return values / np.sqrt((values ** 2).sum(axis=0))


    def covariate_terms(samples, v_rows, protein_rows):
        '''The design without and with the protein's mean level, for rows indexed by SampleID.'''
        _groups = pd.get_dummies(samples.loc[v_rows.index, ['batch', 'status']], drop_first=True, dtype=float)
        _rna_terms = np.column_stack([np.ones(len(v_rows)), _groups, v_rows.log_mu, v_rows.log_mu ** 2])
        return _rna_terms, np.column_stack([_rna_terms, protein_rows.level, protein_rows.level ** 2])


    def test_pairs(cohort, estimates, n_permutations, seed):
        '''Partial correlations for every matched and mismatched pair, and their permutation null.

        Returns one row per (cell type, gene, protein) with `matched`, and one row per
        permutation with the mean correlation over matched and over mismatched pairs.
        '''
        _v, _protein = estimates
        _v = _v[(_v.v_sd < max_v_sd) & (_v.v > min_v)]
        _samples = cohort['obs'].drop_duplicates('SampleID').set_index('SampleID')
        _detected = _protein.groupby(['cell_type', 'protein']).detected.median().between(*detected_range)
        _support = _v[_v.split == 0].groupby(['cell_type', 'gene']).SampleID.nunique()
        _pairs = [(ct, g, p) for (ct, p), ok in _detected.items()
                  if ok and (g := cohort['genes'].get(p)) and _support.get((ct, g), 0) >= min_individuals]
        _matched = {(ct, g, p) for ct, g, p in _pairs}
        _tests = sorted({(ct, g, p) for ct, g, _ in _pairs for ct_p, _, p in _pairs if ct_p == ct})

        _v_by = {k: d.set_index('SampleID') for k, d in _v.groupby(['split', 'cell_type', 'gene'])}
        _protein_by = {k: d.set_index('SampleID') for k, d in _protein.groupby(['split', 'cell_type', 'protein'])}
        # One random key per (individual, permutation), shared by all pairs
        _keys = pd.DataFrame(np.random.default_rng(seed).random((len(_samples), n_permutations)), index=_samples.index)

        _rows, _null = [], {True: np.zeros(n_permutations), False: np.zeros(n_permutations)}
        for _ct, _gene, _prot in _tests:
            _is_matched = (_ct, _gene, _prot) in _matched
            if not _is_matched and cohort['genes'][_prot] == _gene:
                continue
            _r = []
            for _split in range(n_splits):
                _a = _v_by[_split, _ct, _gene]
                _b = _protein_by[_split, _ct, _prot].loc[_a.index]
                _rna_terms, _all_terms = covariate_terms(_samples, _a, _b)
                _v_values = _a.v.to_numpy()
                _v_residual = residualize(_v_values, _all_terms)
                _spread = _standardize(residualize(_b.spread.to_numpy(), _all_terms))
                _above = logit((_b.n_above_gate.to_numpy() + 0.5) / (_b.n_cells.to_numpy() + 1))
                _r.append({
                    'r_spread': _standardize(_v_residual) @ _spread,
                    'r_high_gate': _standardize(residualize(_v_values, _rna_terms))
                    @ _standardize(residualize(_above, _rna_terms)),
                    'individuals': len(_a),
                })
                # Shuffle the residual within each batch, then remove the covariates again
                _shuffled = np.empty((len(_a), n_permutations))
                for _members in _samples.loc[_a.index].groupby('batch').indices.values():
                    _order = np.argsort(_keys.loc[_a.index[_members]].to_numpy(), axis=0)
                    _shuffled[_members] = _v_residual[_members][_order]
                _null[_is_matched] += _spread @ _standardize(residualize(_shuffled, _all_terms)) / n_splits
            _rows.append({'cell_type': _ct, 'gene': _gene, 'protein': _prot, 'matched': _is_matched,
                          **pd.DataFrame(_r).mean()})
        _rows = pd.DataFrame(_rows)
        return _rows, pd.DataFrame({name: _null[is_matched] / (_rows.matched == is_matched).sum()
                                    for name, is_matched in [('matched', True), ('mismatched', False)]})

    return covariate_terms, residualize, test_pairs


@app.cell
def _(cohorts, estimates, n_permutations, pd, random_state, test_pairs):
    # [[sec:protein-spread.test]] Partial correlation of v with protein spread, and its two nulls
    _tested = {name: test_pairs(cohorts[name], estimates[name], n_permutations, random_state) for name in cohorts}
    pair_results = {name: rows for name, (rows, _) in _tested.items()}


    def _summarize(name, rows, null):
        _own, _other = rows[rows.matched], rows[~rows.matched]
        # The p-value is for the excess over other proteins, not over zero: an individual whose
        # cells are more heterogeneous altogether raises both, and is no evidence that a gene's
        # v reaches that gene's protein
        _excess = _own.r_spread.mean() - _other.r_spread.mean()
        return {
            'cohort': name, 'individuals': estimates[name][0].SampleID.nunique(),
            'pairs': len(_own), 'genes': _own.gene.nunique(), 'positive_pct': 100 * (_own.r_spread > 0).mean(),
            'matched': _own.r_spread.mean(), 'mismatched': _other.r_spread.mean(),
            'p': (1 + (null.matched - null.mismatched >= _excess).sum()) / (1 + len(null)),
            'high_gate': _own.r_high_gate.mean(), 'high_gate_mismatched': _other.r_high_gate.mean(),
        }


    summary = pd.DataFrame([_summarize(name, *result) for name, result in _tested.items()]).set_index('cohort')
    summary
    return pair_results, summary


@app.cell
def _(pair_results, pd):
    all_pairs = pd.concat(pair_results, names=['cohort']).reset_index('cohort')
    all_pairs.query('matched').sort_values('r_spread', ascending=False)
    return (all_pairs,)


@app.cell
def _(
    detected_range,
    high_gate_quantile,
    min_individuals,
    min_protein_cells,
    n_permutations,
    n_rna_cells,
    n_splits,
    nbu,
    np,
    summary,
):
    # [[sec:protein-spread.values]] Numbers the Methods paragraph quotes
    nbu.record_value('protein_min_individuals', min_individuals, note='individuals with an estimate of v for a pair to be tested')
    nbu.record_value('protein_min_cells', min_protein_cells, note='fewest cells a protein\'s spread is measured on')
    nbu.record_value('protein_rna_cells', n_rna_cells, note='cells v is estimated from in the protein comparison')
    nbu.record_value('protein_min_detected_pct', 100 * detected_range[0], fmt='{:.0f}', note='lowest share of cells above background for a protein to be tested')
    nbu.record_value('protein_max_detected_pct', 100 * detected_range[1], fmt='{:.0f}', note='highest share of cells above background for a protein to be tested')
    nbu.record_value('protein_high_gate_pct', 100 * (1 - high_gate_quantile), fmt='{:.0f}', note='percent of cells above the high gate')
    nbu.record_value('protein_splits', n_splits, note='random splits of each individual\'s cells')
    nbu.record_value('protein_permutations', n_permutations, fmt='{:,d}', note='permutations of v between individuals')
    for _prefix, _cohort in [('protein_stephenson', 'Stephenson et al.'), ('protein_combat', 'COMBAT'),
                             ('protein_yoshida', 'Yoshida et al.')]:
        _row = summary.loc[_cohort]
        nbu.record_value(f'{_prefix}_individuals', int(_row.individuals), fmt='{:d}', note=f'individuals with an estimate of v, {_cohort}')
        nbu.record_value(f'{_prefix}_pairs', int(_row.pairs), fmt='{:d}', note=f'(protein, cell type) pairs tested, {_cohort}')
        nbu.record_value(f'{_prefix}_genes', int(_row.genes), fmt='{:d}', note=f'genes among the tested pairs, {_cohort}')
        nbu.record_value(f'{_prefix}_spread_r', _row.matched, fmt='{:.2f}',
                         note=f'mean partial correlation of v with its own protein\'s spread, {_cohort}')
        nbu.record_value(f'{_prefix}_spread_r_mismatched', _row.mismatched, fmt='{:.2f}',
                         note=f'the same against other proteins of the cell type, {_cohort}')
        nbu.record_value(f'{_prefix}_spread_p', float(np.format_float_positional(_row.p, precision=1, fractional=False)),
                         fmt='{}', note=f'one-sided permutation p that own proteins exceed other proteins, {_cohort}')
        nbu.record_value(f'{_prefix}_high_gate_r_mismatched', _row.high_gate_mismatched, fmt='{:.2f}',
                         note=f'the same against other proteins of the cell type, {_cohort}')
        nbu.record_value(f'{_prefix}_high_gate_r', _row.high_gate, fmt='{:.2f}',
                         note=f'mean partial correlation of v with the share of cells in the top 5% of the protein, {_cohort}')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Figure

    The example is HLA-DR on CD14 monocytes, because MHC class II variability is what the autoimmune section of the paper reports. It is one of the stronger pairs, not a typical one; panel b shows every pair. The cohort is the largest of the three.
    """)
    return


@app.cell
def _(cohorts, covariate_terms, estimates, max_v_sd, min_v, n_splits, pd, residualize):
    # One point per individual: both axes with the covariates removed, averaged over splits
    _v, _protein = estimates['COMBAT']
    _samples = cohorts['COMBAT']['obs'].drop_duplicates('SampleID').set_index('SampleID')
    _splits = []
    for _split in range(n_splits):
        _a = _v[(_v.split == _split) & (_v.cell_type == 'CD14 monocyte') & (_v.gene == 'HLA-DRA')
                & (_v.v_sd < max_v_sd) & (_v.v > min_v)].set_index('SampleID')
        _b = _protein[(_protein.split == _split) & (_protein.cell_type == 'CD14 monocyte')
                      & (_protein.protein == 'HLA-DR')].set_index('SampleID').loc[_a.index]
        _, _terms = covariate_terms(_samples, _a, _b)
        _splits.append(pd.DataFrame({'v': residualize(_a.v.to_numpy(), _terms),
                                     'spread': residualize(_b.spread.to_numpy(), _terms)}, index=_a.index))
    example = pd.concat(_splits).groupby(level=0).mean()
    return (example,)


@app.cell
def _(ct_palette, example, nbu, np, pair_results, plt, summary):
    # [[sec:protein-spread.figure]] An example pair, and every pair against the other-protein baseline
    with plt.rc_context(nbu.PANEL_RC):
        _fig, _axes = plt.subplots(1, 2, figsize=(4.75, 2.2), layout='constrained')

        _ax = _axes[0]
        _ax.scatter(example.v, example.spread, s=7, color=ct_palette['CD14 monocyte'], linewidth=0)
        _slope, _intercept = np.polyfit(example.v, example.spread, 1)
        _x = np.array([example.v.min(), example.v.max()])
        _ax.plot(_x, _intercept + _slope * _x, color='0.2', lw=0.8)
        _ax.set_xlabel('HLA-DRA variability (v), adjusted')
        _ax.set_ylabel('SD of HLA-DR protein across cells, adjusted')
        _ax.set_title('CD14 monocytes')

        _ax = _axes[1]
        _rng = np.random.default_rng(0)
        _half_width = 0.32
        _ax.axhline(0, color='0', lw=1, zorder=0)
        for _x, (_cohort, _row) in enumerate(summary.iterrows()):
            _own = pair_results[_cohort].query('matched').r_spread
            _ax.scatter(_x + _rng.uniform(-0.2, 0.2, len(_own)), _own, s=7, color='#8fa8c0', linewidth=0)
            _ax.hlines(_row.matched, _x - _half_width, _x + _half_width, color='0.1', lw=1.4,
                       label='Average' if _x == 0 else None)
            _ax.hlines(_row.mismatched, _x - _half_width, _x + _half_width, color='0.1', lw=0.9, linestyle=(0, (3, 2)),
                       label='Baseline (other proteins)' if _x == 0 else None)
        _ax.set_xticks(range(len(summary)), summary.index)
        _ax.set_ylim(-0.4, 0.8)
        _ax.set_ylabel('Correlation of v with protein SD')
        _ax.legend(loc='upper left', handlelength=2)

        for _ax, _letter in zip(_axes, 'ab'):
            _ax.annotate(_letter, (0, 1), xycoords='axes fraction', xytext=(-24, 4), textcoords='offset points',
                         fontsize=8, fontweight='bold')
        _fig.savefig('../figures/supplementary/protein_spread.pdf', dpi=300)
    _fig
    return


if __name__ == "__main__":
    app.run()
