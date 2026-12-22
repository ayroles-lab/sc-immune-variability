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
    Spike-in power of 04's test for an age effect on variability (`v = log(burst size) − log(burst frequency)`) that differs between naive and memory lymphocytes.
    """)
    return


@app.cell
def _():
    import json
    import os
    import sys

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import scipy.stats
    from scipy.stats import false_discovery_control

    # notebook_utils lives beside the analysis notebooks in main_code/
    sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'main_code'))
    import notebook_utils as nbu

    return false_discovery_control, json, nbu, np, os, pd, plt, scipy


@app.cell
def _(os):
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 04's balanced age subsample

    This repeats 04's selection step by step: the five healthy atlases, its gene and
    individual floors, individuals aged 20 or more, and the draw that subsamples every atlas
    to the size of the smallest one, balanced by age decade and sex. A later cell refits 04's
    models on the result and raises if the counts differ from what 04 recorded, so a change
    to 04's selection cannot pass unnoticed.
    """)
    return


@app.cell
def _(pd):
    healthy_atlases = ['AIDA', '1K1K', 'ImmOfAging', 'HIHA', 'CIMA']
    v_estimates = pd.read_parquet(
        '../../data/v_estimates.parquet',
        columns=['gene', 'SampleID', 'cell_type', 'log_mu', 'v', 'Dataset', 'age', 'sex', 'n'],
        filters=[('Dataset', 'in', healthy_atlases), ('disease', '==', 'Healthy')],
    )
    return (v_estimates,)


@app.cell
def _(v_estimates):
    # 04's thresholds, copied: a gene in at least 4 of the 5 atlases, and genes and
    # individuals with more than 250 and 100 surviving estimates
    min_atlases_per_gene = 4
    gene_estimate_floor = 250
    individual_estimate_floor = 100
    min_age_years = 20

    _v = v_estimates[~v_estimates.gene.str.startswith('RP')]
    _v = _v[~_v.gene.isin(['FAU', 'UBA52', 'RACK1', 'NACA'])]
    _atlas_counts = _v[['gene', 'Dataset']].value_counts().reset_index().gene.value_counts()
    _v = _v[_v.gene.isin(_atlas_counts.index[_atlas_counts >= min_atlases_per_gene])]
    _gene_counts = _v.gene.value_counts()
    _v = _v[_v.gene.isin(_gene_counts.index[_gene_counts > gene_estimate_floor])]
    _sample_counts = _v.SampleID.value_counts()
    _v = _v[_v.SampleID.isin(_sample_counts.index[_sample_counts > individual_estimate_floor])]
    v_healthy_age = _v[_v.age >= min_age_years]
    n_healthy_atlases = _v.Dataset.nunique()
    return n_healthy_atlases, v_healthy_age


@app.cell
def _(pd, v_healthy_age):
    def allocate_evenly(stratum_sizes, total):
        '''04's allocation: spread `total` draws evenly over strata, capped by stratum size.'''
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

    _sample_meta = (
        v_healthy_age.reset_index(drop=True)
        .groupby('SampleID')[['Dataset', 'age', 'sex']].first().reset_index()
        .dropna(subset=['age', 'sex'])
    )
    _sample_meta['age_bin'] = pd.cut(_sample_meta.age, [20, 30, 40, 50, 60, 70, 200], right=False)
    _min_n = int(_sample_meta.groupby('Dataset').size().min())
    _draws = []
    for _ds, _dsdf in _sample_meta.groupby('Dataset'):
        _sizes = _dsdf.groupby(['age_bin', 'sex'], observed=True).size().to_dict()
        for _stratum, _n_draw in allocate_evenly(_sizes, _min_n).items():
            if _n_draw:
                _rows = _dsdf[(_dsdf.age_bin == _stratum[0]) & (_dsdf.sex == _stratum[1])]
                _draws.append(_rows.sample(n=_n_draw, random_state=42))
    balanced_samples = pd.concat(_draws).reset_index(drop=True)
    v_balanced = v_healthy_age[v_healthy_age.SampleID.isin(balanced_samples.SampleID)].reset_index(drop=True)
    return (v_balanced,)


@app.cell
def _(v_balanced):
    maturation_map = {
        'Naive CD4 T cell': ('CD4 T', 0), 'Memory CD4 T cell': ('CD4 T', 1),
        'Naive CD8 T cell': ('CD8 T', 0), 'Memory CD8 T cell': ('CD8 T', 1),
        'Naive B cell': ('B', 0), 'Memory B cell': ('B', 1),
    }
    v_lymph = v_balanced[v_balanced.cell_type.isin(maturation_map)].copy()
    v_lymph['lineage'] = v_lymph.cell_type.map(lambda ct: maturation_map[ct][0])
    v_lymph['is_memory'] = v_lymph.cell_type.map(lambda ct: maturation_map[ct][1])
    v_lymph = v_lymph.dropna(subset=['v', 'age', 'sex', 'log_mu', 'n']).reset_index(drop=True)
    v_pooled = v_balanced.dropna(subset=['v', 'age', 'sex', 'log_mu', 'n']).reset_index(drop=True)
    return v_lymph, v_pooled


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 04's test, solved once per design

    04 fits each (gene, atlas) with statsmodels OLS, then combines atlases by a signed
    Stouffer sum divided by √5 and applies BH FDR over genes. A spike-in changes only `v`,
    never the design, so each design's pseudoinverse is computed once and then applied to
    every spiked `v` at the same time. The coefficient, standard error and p-value are
    statsmodels' own (pseudoinverse fit, residual df = rows − rank).
    """)
    return


@app.cell
def _(np):
    def build_designs(data, categorical, numeric, term, min_obs, need_both_states):
        '''One OLS design per (gene, atlas), as statsmodels would build it.

        Columns: intercept, treatment dummies for each categorical column (the first sorted
        level present is the reference), then the numeric columns. Returns a list of
        (gene, row positions, X, pinv(X), index of `term`, residual df).
        '''
        designs = []
        term_index = 1 + numeric.index(term)
        for (gene, _ds), rows in data.groupby(['gene', 'Dataset']).indices.items():
            block = data.iloc[rows]
            # 04's per-atlas minimum; the interaction also needs both maturation states
            if len(rows) < min_obs or (need_both_states and block.is_memory.nunique() < 2):
                continue
            columns = [np.ones(len(rows))]
            for col in categorical:
                levels = sorted(block[col].unique())
                columns += [(block[col].values == level).astype(float) for level in levels[1:]]
            n_dummies = len(columns) - 1
            columns += [block[col].values.astype(float) for col in numeric]
            design = np.column_stack(columns)
            residual_df = len(rows) - np.linalg.matrix_rank(design)
            designs.append((gene, rows, design, np.linalg.pinv(design), term_index + n_dummies, residual_df))
        return designs

    return (build_designs,)


@app.cell
def _(false_discovery_control, nbu, np, pd, scipy):
    def run_test(designs, responses, n_atlases):
        '''04's per-atlas OLS and combination, for each column of `responses` (rows x k).

        Returns one frame per column: gene, combined beta (sum / n_atlases), Stouffer p
        (divided by sqrt(n_atlases)), FDR and the number of atlases fitted.
        '''
        per_atlas = []
        for gene, rows, design, pinv, j, residual_df in designs:
            y = responses[rows]
            coefs = pinv @ y
            resid = y - design @ coefs
            scale = (resid ** 2).sum(axis=0) / residual_df
            se = np.sqrt(scale * (pinv[j] ** 2).sum())
            beta = coefs[j]
            p = 2 * scipy.stats.t.sf(np.abs(beta / se), residual_df)
            per_atlas.append((gene, beta, np.where(np.isfinite(p), p, 1.0)))
        results = []
        for k in range(responses.shape[1]):
            by_gene = {}
            for gene, beta, p in per_atlas:
                by_gene.setdefault(gene, ([], []))
                by_gene[gene][0].append(beta[k])
                by_gene[gene][1].append(p[k])
            frame = pd.DataFrame([
                (gene, np.sum(b) / n_atlases, nbu.signed_stouffer(b, p, n=n_atlases), len(b))
                for gene, (b, p) in by_gene.items()
            ], columns=['gene', 'beta', 'p', 'n_atlases'])
            frame['fdr'] = false_discovery_control(frame.p)
            results.append(frame)
        return results

    return (run_test,)


@app.cell
def _(build_designs, v_lymph, v_pooled):
    interaction_numeric = ['age', 'is_memory', 'age_x_memory', 'log_mu', 'n']
    pooled_numeric = ['age', 'log_mu', 'n']

    def interaction_designs(data):
        data = data.assign(age_x_memory=data.age * data.is_memory)
        return build_designs(data, ['lineage', 'sex'], interaction_numeric, 'age_x_memory',
                             min_obs=50, need_both_states=True)

    real_interaction_designs = interaction_designs(v_lymph)
    real_pooled_designs = build_designs(v_pooled, ['cell_type', 'sex'], pooled_numeric, 'age',
                                        min_obs=50, need_both_states=False)
    return interaction_designs, real_interaction_designs, real_pooled_designs


@app.cell
def _(
    json,
    n_healthy_atlases,
    real_interaction_designs,
    real_pooled_designs,
    run_test,
    v_lymph,
    v_pooled,
):
    # Reproduce 04's recorded counts before trusting anything simulated on top of them
    age_fdr_cutoff = 0.05
    pooled_real = run_test(real_pooled_designs, v_pooled.v.values[:, None], n_healthy_atlases)[0]
    interaction_real = run_test(real_interaction_designs, v_lymph.v.values[:, None], n_healthy_atlases)[0]
    with open('../manuscript/values/04_healthy_variability.json') as _fh:
        _recorded = {key: entry['value'] for key, entry in json.load(_fh).items()}
    _sig = pooled_real[pooled_real.fdr < age_fdr_cutoff]
    _reproduced = {
        'age_up_genes': int((_sig.beta > 0).sum()),
        'age_down_genes': int((_sig.beta < 0).sum()),
        'age_maturation_interaction_genes': int((interaction_real.fdr < age_fdr_cutoff).sum()),
        'age_maturation_tested_genes': len(interaction_real),
    }
    _mismatch = {k: (v, _recorded[k]) for k, v in _reproduced.items() if v != _recorded[k]}
    if _mismatch:
        raise ValueError(f'Not 04\'s test: (reproduced, recorded) differ for {_mismatch}')
    print('Reproduces 04:', _reproduced)
    return age_fdr_cutoff, pooled_real


@app.cell
def _(
    age_fdr_cutoff,
    n_healthy_atlases,
    np,
    pooled_real,
    real_pooled_designs,
    v_pooled,
):
    # Scale for the spike: the median per-atlas age slope of 04's significant age genes.
    # Per atlas, because the spike enters every atlas at full size; 04's combined beta
    # divides by the five atlases and would understate it.
    _sig_genes = set(pooled_real.gene[pooled_real.fdr < age_fdr_cutoff])
    _slopes = []
    for _gene, _rows, _design, _pinv, _j, _df in real_pooled_designs:
        if _gene in _sig_genes:
            _slopes.append(abs(_pinv[_j] @ v_pooled.v.values[_rows]))
    typical_age_slope = float(np.median(_slopes))
    print(f'{len(_sig_genes)} significant age genes over {n_healthy_atlases} atlases; '
          f'median per-atlas |slope| = {typical_age_slope:.4f} v per year')
    return (typical_age_slope,)


@app.cell(hide_code=True)
def _(mo):
    # [[sec:age-interaction-power.spike-in]] Spike-in power of the interaction test
    mo.md(r"""
    ## Spike-in power

    Age and sex are shuffled between individuals within each atlas, which removes every
    real age effect while keeping the data's noise, missingness and atlas structure. A known
    interaction `δ × age × is_memory` is then added to `v` for a random 5% of genes (in
    memory cells only, so `δ` is the memory slope minus the naive slope), and the test is
    rerun. Power is the share of spiked genes at FDR < 0.05. Each replicate draws its own
    shuffle and its own spiked genes.
    """)
    return


@app.cell
def _(np):
    # 0.002 steps resolve the rise from no power to most; 0.04 is ~7x the typical age slope
    spike_deltas = np.round(np.arange(0, 0.0401, 0.002), 4)
    # 5% of genes: a minority, so BH is not dominated by the spiked genes
    spike_fraction = 0.05
    n_replicates = 2
    replicate_seeds = [11, 12]
    return n_replicates, replicate_seeds, spike_deltas, spike_fraction


@app.cell
def _(
    age_fdr_cutoff,
    interaction_designs,
    n_healthy_atlases,
    np,
    pd,
    replicate_seeds,
    run_test,
    spike_deltas,
    spike_fraction,
    v_lymph,
):
    _power_rows = []
    for _seed in replicate_seeds:
        _rng = np.random.default_rng(_seed)
        _donors = v_lymph.groupby('SampleID')[['Dataset', 'age', 'sex']].first().reset_index()
        for _col in ('age', 'sex'):
            _donors[_col] = _donors.groupby('Dataset')[_col].transform(lambda c: _rng.permutation(c.values))
        _shuffled = v_lymph.drop(columns=['age', 'sex']).merge(
            _donors[['SampleID', 'age', 'sex']], on='SampleID')
        _genes = _shuffled.gene.unique()
        _spiked = set(_rng.choice(_genes, int(spike_fraction * len(_genes)), replace=False))
        _spike = (_shuffled.age * _shuffled.is_memory * _shuffled.gene.isin(_spiked)).values
        _responses = _shuffled.v.values[:, None] + _spike[:, None] * spike_deltas[None, :]
        _results = run_test(interaction_designs(_shuffled), _responses, n_healthy_atlases)
        for _delta, _res in zip(spike_deltas, _results):
            _is_spiked = _res.gene.isin(_spiked)
            _power_rows.append({
                'seed': _seed, 'delta': _delta,
                'power': (_res.fdr[_is_spiked] < age_fdr_cutoff).mean(),
                'false_hits': int((_res.fdr[~_is_spiked] < age_fdr_cutoff).sum()),
            })
    interaction_power = pd.DataFrame(_power_rows)
    interaction_power
    return (interaction_power,)


@app.cell
def _(interaction_power, n_replicates, nbu, np, spike_fraction, typical_age_slope):
    _mean_power = interaction_power.groupby('delta').power.mean()
    nbu.record_value('age_power_spike_percent', round(100 * spike_fraction), fmt='{:d}',
                     note='Percent of genes given a known age x memory interaction')
    nbu.record_value('age_power_replicates', n_replicates, fmt='{:d}',
                     note='Shuffle and spike-in replicates per interaction size')
    nbu.record_value('age_power_delta_max', float(interaction_power.delta.max()), fmt='{:.2f}',
                     note='Largest spiked interaction (v per year)')
    nbu.record_value('age_power_typical_slope', typical_age_slope, fmt='{:.3f}',
                     note='Median per-atlas age slope of the significant age genes (v per year)')
    nbu.record_value('age_power_at_typical_slope',
                     100 * float(_mean_power.iloc[np.abs(_mean_power.index - typical_age_slope).argmin()]),
                     fmt='{:.0f}', note='Interaction power (%) at the spiked size nearest the typical age slope')
    nbu.record_value('age_power_half_delta', float(_mean_power.index[(_mean_power >= 0.5).argmax()]),
                     fmt='{:.3f}', note='Smallest spiked interaction (v per year) detected in at least half the spiked genes')
    nbu.record_value('age_power_max_false_hits', int(interaction_power.false_hits.max()), fmt='{:d}',
                     note='Most unspiked genes at FDR < 0.05 in any run')
    return


@app.cell
def _(interaction_power, nbu, plt, typical_age_slope):
    _summary = interaction_power.groupby('delta').power.agg(['mean', 'min', 'max']).reset_index()
    with plt.rc_context(nbu.PANEL_RC):
        _fig, _ax = plt.subplots(figsize=(nbu.panel_width(1), 2.0), layout='constrained')
        # Band: the range over replicates
        _ax.fill_between(_summary.delta, _summary['min'], _summary['max'], color='0.8', lw=0)
        _ax.plot(_summary.delta, _summary['mean'], color='k', lw=1, marker='o', ms=2)
        _ax.axvline(typical_age_slope, color='C3', ls='--', lw=0.8)
        _ax.text(typical_age_slope + 0.0007, 0.92, 'Typical age\nslope', color='C3', va='top')
        _ax.set(xlabel='Interaction effect size\n(memory − naive, Δv per year)',
                ylabel='Interaction power (FDR < 0.05)',
                xlim=(0, _summary.delta.max()), ylim=(0, 1))
        _ax.spines[['top', 'right']].set_visible(False)
        _fig.savefig('../figures/supplementary/age_interaction_power.pdf')
    plt.show()
    return


if __name__ == "__main__":
    app.run()
