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
    Positive control for the burst model: genes that escape X inactivation should show a higher burst frequency `log_k` in females than in males and an unchanged burst size `log_b`, and genes subject to X inactivation should show neither.
    """)
    return


@app.cell
def _():
    import os
    import sys

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import scipy

    # notebook_utils lives beside the analysis notebooks in main_code/
    sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'main_code'))
    import notebook_utils as nbu

    return nbu, np, os, pd, plt, scipy


@app.cell
def _(os):
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    return


@app.cell
def _(np):
    # The five healthy atlases the healthy analyses use. Disease-cohort controls are left
    # out, as in 04: most cohorts carry too few of them for a per-sex median.
    healthy_atlases = ['1K1K', 'AIDA', 'CIMA', 'ImmOfAging', 'HIHA']

    # Individuals of each sex an (atlas, cell type, gene) needs before its female - male
    # difference of medians enters a gene's mean shift
    min_donors_per_sex = 10

    # Tukiainen et al. 2017 report that expression from the inactive X at escape genes
    # averages 33% of expression from the active X. If the two alleles burst
    # independently, females then have 1.33 times the male burst frequency.
    xi_to_xa_ratio = 0.33
    expected_escape_dlog_k = np.log(1 + xi_to_xa_ratio)

    # The table names genes by their Gencode v19 symbols, and the atlases use more than
    # one HGNC release (CIMA writes FAM122B where AIDA writes PABIR2). Every name, in the
    # table and in the estimates, is mapped to its current symbol. '2017-09-06 00:00:00'
    # is SEPT6 after Excel read it as a date.
    current_symbol = {
        '2017-09-06 00:00:00': 'SEPTIN6', 'SEPT6': 'SEPTIN6', 'HDHD1': 'PUDP', 'MST4': 'STK26',
        'FAM127A': 'RTL8C', 'FAM127B': 'RTL8A', 'FAM127C': 'RTL8B', 'KIAA2022': 'NEXMIF',
        'DDX26B': 'INTS6L', 'WBP5': 'TCEAL9', 'PHF16': 'JADE3', 'CXorf67': 'EZHIP',
        'FAM58A': 'CCNQ', 'RGAG4': 'RTL5', 'FAM122B': 'PABIR2', 'FAM122C': 'PABIR3',
        'CXorf40A': 'EOLA1', 'CXorf40B': 'EOLA2', 'CXorf21': 'TASL', 'TAZ': 'TAFAZZIN',
    }

    # Histogram bin width, in log units, shared by both panels
    shift_bin_width = 0.05
    class_colors = {'Inactive': '#2c6fbb', 'Escape': '#c0392b'}
    return (
        class_colors,
        current_symbol,
        expected_escape_dlog_k,
        healthy_atlases,
        min_donors_per_sex,
        shift_bin_width,
        xi_to_xa_ratio,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## X-inactivation status

    Status comes from the `Reported XCI status` column of Tukiainen et al. 2017, Supplementary Table 13. That column is the catalogue the paper combined from two allele-resolved surveys of expression from the inactive X (Carrel & Willard 2005, Xi hybrids; Cotton et al. 2013, clonal cell lines). It does not use male-female expression differences, so the test below cannot select genes on the outcome it measures. Pseudoautosomal (PAR) genes have a Y-linked copy in males, so they get their own class whatever their status.
    """)
    return


@app.cell
def _(current_symbol, np, pd):
    xci_table = pd.read_excel('../../data/sex_chromosomes/tukiainen_2017_table_s13.xlsx')
    xci_table = xci_table.dropna(subset=['Gene ID'])
    xci_table['gene'] = xci_table['Gene name'].astype(str).replace(current_symbol)
    xci_table['xci_class'] = np.where(xci_table.Region == 'PAR', 'PAR', xci_table['Reported XCI status'])
    # IDS has two Ensembl IDs, one 'Inactive' and one 'Unknown'; keep the known status
    xci_table = xci_table[~(xci_table.gene.duplicated(keep=False) & (xci_table.xci_class == 'Unknown'))]
    # XIST is transcribed only from the inactive X, so it is not a second copy of an
    # active-X gene and the two-allele prediction does not apply to it
    xci_table = xci_table[xci_table.gene != 'XIST']
    if xci_table.gene.duplicated().any():
        raise ValueError(f'genes with more than one XCI status: {sorted(xci_table.gene[xci_table.gene.duplicated()])}')
    xci_class = xci_table.set_index('gene').xci_class
    return (xci_class,)


@app.cell
def _(pd):
    # A gene is autosomal if every refGene transcript of it sits on a numbered chromosome
    _ref_gene = pd.read_csv('../../data/gene_features/encode/all_genes.csv', sep='\t',
                            usecols=['chrom', 'name2'])
    _on_autosome = _ref_gene.chrom.str.fullmatch(r'chr\d+')
    _on_sex_chromosome = _ref_gene.chrom.isin(['chrX', 'chrY'])
    autosomal_genes = set(_ref_gene.name2[_on_autosome]) - set(_ref_gene.name2[_on_sex_chromosome])
    return (autosomal_genes,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Data loading

    `v = log(burst size) − log(burst frequency)` and `log_mu = log(burst size) + log(burst frequency)` (log mean expression in the unsampled transcriptome), so `log_b = (log_mu + v) / 2` and `log_k = (log_mu − v) / 2`. Both are recomputed here from `v` and `log_mu`, because the parquet's `log_b` and `log_k` come from `v` before `03`'s per-dataset offset. That offset is one constant per dataset, so it cancels in a female − male difference within one atlas in any case.
    """)
    return


@app.cell
def _(autosomal_genes, current_symbol, healthy_atlases, pd, xci_class):
    v_healthy = pd.read_parquet(
        '../../data/v_estimates.parquet',
        columns=['gene', 'SampleID', 'cell_type', 'Dataset', 'sex', 'v', 'log_mu'],
        filters=[('disease', '==', 'Healthy'), ('Dataset', 'in', healthy_atlases),
                 ('sex', 'in', ['female', 'male'])],
    )
    _missing = set(healthy_atlases) - set(v_healthy.Dataset.unique())
    if _missing:
        raise ValueError(f'healthy atlases with no estimates: {_missing}')
    v_healthy['gene'] = v_healthy.gene.replace(current_symbol)
    v_healthy['log_b'] = (v_healthy.log_mu + v_healthy.v) / 2
    v_healthy['log_k'] = (v_healthy.log_mu - v_healthy.v) / 2
    v_healthy['xci_class'] = v_healthy.gene.map(xci_class)
    v_healthy.loc[v_healthy.gene.isin(autosomal_genes), 'xci_class'] = 'Autosomal'
    # Genes on neither list (unplaced, Y-linked or absent from the XCI table) are dropped
    v_healthy = v_healthy.dropna(subset=['xci_class'])
    return (v_healthy,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Female − male shifts

    Within each (atlas, cell type, gene), the shift is the female median minus the male median, so the atlas offset and the atlas's cell count (fixed within an (atlas, cell type)) both cancel. A gene's shift is the mean of its (atlas, cell type) shifts.

    The burst model predicts, for an escape gene whose inactive-X allele bursts independently of the active one, a shift of `log(1 + Xi/Xa)` in `log_k` and none in `log_b`: a second allele adds bursts, not larger bursts.
    """)
    return


@app.cell
def _(min_donors_per_sex, v_healthy):
    _burst_terms = ['log_mu', 'v', 'log_b', 'log_k']
    _groups = v_healthy.groupby(['Dataset', 'cell_type', 'gene', 'xci_class', 'sex'])[_burst_terms]
    _medians = _groups.median().unstack('sex')
    # A unit with no individuals of one sex has NaN there, which min() would skip
    _donors = _groups.size().unstack('sex').fillna(0)
    _both_sexes = _donors.min(axis=1) >= min_donors_per_sex
    unit_shifts = (_medians.xs('female', axis=1, level='sex')
                   - _medians.xs('male', axis=1, level='sex'))[_both_sexes].reset_index()
    gene_shifts = unit_shifts.groupby(['gene', 'xci_class'])[_burst_terms].mean().reset_index()
    gene_shifts.groupby('xci_class')[_burst_terms].median()
    return (gene_shifts,)


@app.cell
def _(
    expected_escape_dlog_k,
    gene_shifts,
    min_donors_per_sex,
    nbu,
    np,
    scipy,
    xi_to_xa_ratio,
):
    # [[sec:x-inactivation-escape.sex-shift]] Burst-size and burst-frequency shifts of escape against inactivated genes
    _escape = gene_shifts[gene_shifts.xci_class == 'Escape']
    _inactive = gene_shifts[gene_shifts.xci_class == 'Inactive']
    _par = gene_shifts[gene_shifts.xci_class == 'PAR']
    _dlog_k_p = scipy.stats.mannwhitneyu(_escape.log_k, _inactive.log_k).pvalue
    _dlog_b_p = scipy.stats.mannwhitneyu(_escape.log_b, _inactive.log_b).pvalue

    nbu.record_value('xci_min_donors_per_sex', min_donors_per_sex, fmt='{:d}',
                     note='individuals of each sex an (atlas, cell type, gene) needs to give a female - male shift')
    nbu.record_value('xci_escape_genes', len(_escape), fmt='{:d}', note='escape genes with a female - male shift')
    nbu.record_value('xci_inactive_genes', len(_inactive), fmt='{:d}',
                     note='X-inactivated genes with a female - male shift')
    nbu.record_value('xci_escape_dlogk', _escape.log_k.median(), fmt='{:.2f}',
                     note='median female - male shift in log burst frequency, escape genes')
    nbu.record_value('xci_inactive_dlogk', _inactive.log_k.median(), fmt='{:.2f}',
                     note='median female - male shift in log burst frequency, inactivated genes')
    nbu.record_value('xci_escape_dlogb', _escape.log_b.median(), fmt='{:.2f}',
                     note='median female - male shift in log burst size, escape genes')
    nbu.record_value('xci_inactive_dlogb', _inactive.log_b.median(), fmt='{:.2f}',
                     note='median female - male shift in log burst size, inactivated genes')
    nbu.record_value('xci_dlogk_p_exp', int(np.floor(-np.log10(_dlog_k_p))), fmt='{:d}',
                     note='order of magnitude of the Mann-Whitney p, escape against inactivated, shift in log_k')
    nbu.record_value('xci_dlogb_p', _dlog_b_p, fmt='{:.2f}',
                     note='Mann-Whitney p, escape against inactivated, shift in log_b')
    nbu.record_value('xci_xi_to_xa_pct', 100 * xi_to_xa_ratio, fmt='{:.0f}',
                     note='mean inactive-X expression at escape genes as a percent of active-X expression (Tukiainen 2017)')
    nbu.record_value('xci_expected_dlogk', expected_escape_dlog_k, fmt='{:.2f}',
                     note='shift in log burst frequency expected from that Xi/Xa ratio')
    nbu.record_value('xci_par_genes', len(_par), fmt='{:d}', note='pseudoautosomal genes with a female - male shift')
    nbu.record_value('xci_par_dlogk', _par.log_k.median(), fmt='{:.2f}',
                     note='median female - male shift in log burst frequency, pseudoautosomal genes')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mean-matched autosomal control

    A shift in `log_k` alone is what the model predicts for a second allele, but it is also what the estimator would report if any rise in mean expression went mainly to burst frequency. Autosomal genes have one allele per autosome in both sexes, so those whose mean is female-biased by as much as the escape genes' is cannot owe it to allele number. If they too shift in `log_k` and not in `log_b`, this check confirms that the estimator puts allele number into burst frequency, but not that it tells allele number apart from other causes of a higher mean.
    """)
    return


@app.cell
def _(gene_shifts, nbu, scipy):
    # [[sec:x-inactivation-escape.matched-autosomal]] Autosomal genes with an escape-sized female bias in mean
    _escape = gene_shifts[gene_shifts.xci_class == 'Escape']
    _autosomal = gene_shifts[gene_shifts.xci_class == 'Autosomal']
    # The middle half of the escape genes' female bias in log_mu
    _low, _high = _escape.log_mu.quantile([0.25, 0.75])
    _matched = _autosomal[_autosomal.log_mu.between(_low, _high)]
    _dlog_b_p = scipy.stats.mannwhitneyu(_escape.log_b, _matched.log_b).pvalue

    nbu.record_value('xci_matched_autosomal_genes', len(_matched), fmt='{:,d}',
                     note='autosomal genes whose female - male log_mu shift lies in the escape genes\' interquartile range')
    nbu.record_value('xci_matched_autosomal_dlogk', _matched.log_k.median(), fmt='{:.2f}',
                     note='median female - male shift in log burst frequency, mean-matched autosomal genes')
    nbu.record_value('xci_matched_autosomal_dlogb', _matched.log_b.median(), fmt='{:.2f}',
                     note='median female - male shift in log burst size, mean-matched autosomal genes')
    nbu.record_value('xci_matched_autosomal_dlogb_p', _dlog_b_p, fmt='{:.2f}',
                     note='Mann-Whitney p, escape against mean-matched autosomal genes, shift in log_b')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Figure

    One histogram per burst parameter, escape against inactivated genes on shared bins. Each class is normalized to unit area, since the escape class holds about an eighth as many genes.
    """)
    return


@app.cell
def _(class_colors, gene_shifts, nbu, np, plt, shift_bin_width):
    # [[sec:x-inactivation-escape.figure]] Histograms of the burst-size and burst-frequency shifts
    _x_linked = gene_shifts[gene_shifts.xci_class.isin(['Escape', 'Inactive'])]
    _all_shifts = _x_linked[['log_b', 'log_k']].to_numpy()
    _bins = np.arange(np.floor(_all_shifts.min() / shift_bin_width),
                      np.ceil(_all_shifts.max() / shift_bin_width) + 1) * shift_bin_width
    with plt.rc_context(nbu.PANEL_RC):
        _fig, _axes = plt.subplots(1, 2, figsize=(4.5, 1.9), sharex=True, sharey=True, layout='constrained')
        for _ax, _term, _label in [(_axes[0], 'log_b', 'Δ log burst size (female − male)'),
                                   (_axes[1], 'log_k', 'Δ log burst frequency (female − male)')]:
            for _xci_class in ['Inactive', 'Escape']:
                _genes = _x_linked[_x_linked.xci_class == _xci_class]
                _ax.hist(_genes[_term], bins=_bins, density=True, histtype='stepfilled', alpha=0.45,
                         color=class_colors[_xci_class], edgecolor=class_colors[_xci_class], linewidth=0.6,
                         label=f'{_xci_class} ({len(_genes)})')
            _ax.axvline(0, color='0.5', lw=0.5)
            _ax.set_xlabel(_label)
        _axes[0].set_ylabel('Density')
        _axes[1].legend(loc='upper right', title='X-linked genes')
        _fig.savefig('../figures/supplementary/xci_escape_burst_shift.pdf', dpi=300)
    _fig
    return


if __name__ == "__main__":
    app.run()
