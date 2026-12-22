'''Shared helpers for the analysis notebooks (04-09) in this directory.

These are small, pure functions that were previously copy-pasted across several
marimo notebooks. Importing them here keeps a single definition so the behavior
stays identical everywhere. Each function is parameterized to reproduce every
original call site's exact behavior -- notably the per-notebook significance
thresholds and zero-p-value floors, which are deliberate analysis choices and
must NOT be silently unified.

`record_value` is the exception to "small and pure": it writes to disk. It is the
entry point for the manuscript loop -- a number recorded here becomes a LaTeX macro,
so the paper quotes the code rather than a hand-copied literal.

Usage from a marimo notebook (in the imports cell):
    import notebook_utils as nbu
    ...
    return (..., nbu, ...)
and add `nbu` to the signature of any cell that calls one of these.
'''

import datetime
import inspect
import json
import os
import re
import tempfile
from types import SimpleNamespace

import gseapy
import joblib
import matplotlib.pyplot as plt
from matplotlib.transforms import ScaledTranslation
import numpy as np
import pandas as pd
import scipy.stats
from scipy.stats import false_discovery_control
import statsmodels.formula.api as smf
from tqdm import tqdm

# This file lives in main_code/, one level below the repo root.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Numbers the manuscript quotes are written here, one JSON file per notebook, and
# compiled into LaTeX macros by manuscript/scripts/build_numbers.py. The directory
# is tracked, so `git diff` shows when an analysis change moves a number in the paper.
VALUES_DIR = os.path.join(REPO_ROOT, 'manuscript', 'values')

# A LaTeX macro name may contain only letters, so a key with a digit in it would
# compile to something unusable. Reject it at record time rather than at build time.
VALID_VALUE_KEY = re.compile(r'^[a-z][a-z_]*$')

# GEO's per-sample table for COVID_SC4 (GSE158055), in the untracked atlas beside the repo.
SC4_SAMPLE_METADATA = os.path.join(os.path.dirname(REPO_ROOT), 'data', 'adatas_raw',
                                   'GSE158055_sample_metadata.tsv')


def _caller_file_line(caller, source_path, key):
    '''Line of the record_value call in the file, not in the cell marimo compiled.

    marimo compiles each cell body separately, so `caller.f_lineno` counts from the top
    of the cell: a call on line 1147 of a notebook records as line 58. The number then
    points at unrelated code, which is worse than having no number at all.

    So prefer the unique literal `record_value('<key>'` in the source. A key built at
    run time has no literal to find, and a cell may legitimately call the same helper
    twice; in either case fall back to the frame's own number rather than guessing.
    '''
    try:
        with open(source_path) as handle:
            lines = handle.read().splitlines()
    except OSError:
        return caller.f_lineno
    pattern = re.compile(r'record_value\(\s*[\'"]' + re.escape(key) + r'[\'"]')
    hits = [i for i, line in enumerate(lines, 1)
            if not line.lstrip().startswith('#') and pattern.search(line)]
    return hits[0] if len(hits) == 1 else caller.f_lineno


def record_value(key, value, fmt='{}', note=None):
    '''Record a number for the manuscript to quote in place of a typed-in literal.

    Writes `key` into manuscript/values/<calling file>.json, replacing any earlier
    entry. build_numbers.py turns each entry into a macro -- `age_up_genes` becomes
    `\\AgeUpGenes` -- so main.tex cites the value the code last computed instead of
    one transcribed by hand.

    `fmt` is a str.format template applied to `value` to produce the text that lands
    in the PDF ('{:.0f}', '{:,d}', '{:.4f}'). Keep LaTeX out of it: write `\\%` in the
    .tex beside the macro rather than baking markup into the recorded string.
    `note` is a one-line description of what the number is, shown by `make check`.

    Returns `value`, so a call can wrap the expression it records:
        n_sig = nbu.record_value('age_up_genes', int((df.fdr < 0.05).sum()))
    '''
    if not VALID_VALUE_KEY.match(key):
        raise ValueError(
            f'record_value key {key!r} must be lowercase letters and underscores only '
            '(it becomes a LaTeX macro name, which cannot contain digits).'
        )
    caller = inspect.currentframe().f_back
    source_path = caller.f_globals.get('__file__')
    if source_path is None:
        raise RuntimeError(
            'record_value could not determine the calling file. Call it from a '
            'notebook or script on disk, not from an interactive session.'
        )
    # numpy scalars are not JSON-serializable, and a pandas/numpy bool would render
    # as 'True' rather than a number.
    if hasattr(value, 'item'):
        value = value.item()

    path = os.path.join(VALUES_DIR, os.path.splitext(os.path.basename(source_path))[0] + '.json')
    os.makedirs(VALUES_DIR, exist_ok=True)
    recorded = {}
    if os.path.exists(path):
        with open(path) as handle:
            recorded = json.load(handle)
    recorded[key] = {
        'value': value,
        'rendered': fmt.format(value),
        'fmt': fmt,
        'note': note,
        # Repo-root-relative, not a bare basename: the build scripts resolve this
        # against the repo root, and every notebook now sits in a subdirectory.
        'source': os.path.relpath(source_path, REPO_ROOT),
        'line': _caller_file_line(caller, source_path, key),
        'recorded': datetime.datetime.now().isoformat(timespec='seconds'),
    }
    with open(path, 'w') as handle:
        json.dump(dict(sorted(recorded.items())), handle, indent=2)
        handle.write('\n')
    return value


# Excel's hard limits: a sheet holds at most this many rows (header included), and a
# sheet name at most this many characters. openpyxl does not enforce either.
EXCEL_MAX_ROWS = 1_048_576
EXCEL_MAX_SHEET_NAME = 31
TABLE_README_COLUMNS = ['sheet', 'column', 'description', 'source']


def write_table(path, sheets):
    '''Write a supplementary table: one .xlsx, a README sheet, then one sheet per frame.

    `sheets` maps a sheet name to (dataframe, description, column_notes), where
    column_notes maps every column of the frame to a one-line meaning. A column without
    a note, or a note naming a column the frame lacks, raises: the README is the only
    place a reader learns what a column means, so it must never drift from the frame.
    Frames are written without their index, so put anything worth keeping in a column.

    One table can be written by more than one notebook (Table S4 takes its knockdown
    sheets from 05 and its link sheet from 06). Each call therefore replaces only the
    sheets the *calling file* wrote last time, identified by the README's `source`
    column, and keeps every other notebook's sheets in place. A consequence: a notebook
    must write all of its sheets of one table in a single call, since a second call
    from the same file drops the first call's sheets as stale.
    '''
    caller = inspect.currentframe().f_back
    source_path = caller.f_globals.get('__file__')
    if source_path is None:
        raise RuntimeError(
            'write_table could not determine the calling file. Call it from a notebook '
            'or script on disk, not from an interactive session.'
        )
    source = os.path.relpath(source_path, REPO_ROOT)

    readme_rows = []
    for name, (frame, description, column_notes) in sheets.items():
        if name == 'README' or len(name) > EXCEL_MAX_SHEET_NAME:
            raise ValueError(f'sheet name {name!r} is reserved or longer than '
                             f'{EXCEL_MAX_SHEET_NAME} characters')
        missing = [col for col in frame.columns if col not in column_notes]
        extra = [col for col in column_notes if col not in frame.columns]
        if missing or extra:
            raise ValueError(f'sheet {name!r}: columns without a note {missing}, '
                             f'notes for absent columns {extra}')
        if len(frame) + 1 > EXCEL_MAX_ROWS:
            raise ValueError(f'sheet {name!r} has {len(frame):,} rows, more than Excel holds')
        readme_rows.append({'sheet': name, 'column': '', 'description': description,
                            'source': source})
        readme_rows += [{'sheet': name, 'column': col, 'description': column_notes[col],
                         'source': source} for col in frame.columns]

    frames = {name: frame for name, (frame, _, _) in sheets.items()}
    readme = pd.DataFrame(readme_rows, columns=TABLE_README_COLUMNS)
    if os.path.exists(path):
        # keep_default_na=False with na_values=[''] reads blank cells as missing but
        # leaves strings such as 'NA' alone; a gene symbol must survive the round trip.
        existing = pd.read_excel(path, sheet_name=None, keep_default_na=False,
                                 na_values=[''])
        old_readme = existing.pop('README')
        foreign = old_readme[old_readme.source != source]
        foreign_sheets = [name for name in existing if name in set(foreign.sheet)]
        clash = set(foreign_sheets) & set(sheets)
        if clash:
            raise ValueError(f'sheets {sorted(clash)} of {path} were written by '
                             f'{sorted(set(foreign.source))}, not {source}')
        frames.update({name: existing[name] for name in foreign_sheets})
        foreign = foreign[foreign.sheet.isin(foreign_sheets)]
        readme = pd.concat([foreign[TABLE_README_COLUMNS], readme], ignore_index=True)
    # Sheets grouped by the file that wrote them, in path order (05 before 06), and in
    # each file's own order within that, so the layout does not depend on which
    # notebook happened to run last.
    readme = readme.sort_values('source', kind='stable')
    order = list(dict.fromkeys(readme.sheet))

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with pd.ExcelWriter(path, engine='openpyxl') as writer:
        readme.to_excel(writer, sheet_name='README', index=False)
        for name in order:
            frames[name].to_excel(writer, sheet_name=name, index=False)
    return path


def assign_cell_types(obs, dataset, annotations):
    '''The cell-type label 02a fits for each cell of a per-sample file, as a Series.

    Mirrors 02a_run_variance_analysis_binom.py lines 80-90 exactly: a curated label for the
    cell's Leiden cluster (annotations.csv rows for `dataset`) overrides the per-cell
    CellTypist call, and 'Other' becomes 'Uncalled'. Clusters marked '-' have no curated
    label and keep the per-cell call, and so does every cell of a dataset with no rows at
    all. Used by the supp_code figures so that what they draw is what 02a estimated on.
    '''
    labels = annotations[(annotations.dataset == dataset) & (annotations.label != '-')]
    curated = dict(zip(labels.cluster.astype(str), labels.label))
    cell_type = obs.leiden.astype(str).map(curated).fillna(obs.cell_type.astype(str))
    return cell_type.replace('Other', 'Uncalled')


# Main-text panels are drawn at the size they print. compose_figures.py places each panel
# file at its own size, on a grid of three PANEL_COLUMN_IN columns across the 6.5 in text
# width with PANEL_GAP_IN between them (the composer leaves the same gap). Draw a panel
# with `figsize=(nbu.panel_width(columns), height)` and layout='constrained', inside
# `with plt.rc_context(nbu.PANEL_RC):`, and save it without bbox_inches='tight', which
# would crop it to a size the layout does not expect. The context has to stay open
# through savefig: matplotlib creates tick labels lazily, at draw time.
PANEL_COLUMN_IN = 2.0
PANEL_GAP_IN = 0.25
# Type and line weights for a panel printed at 100%, matching schematic_panels.py.
PANEL_RC = {
    'font.family': 'sans-serif',
    'font.sans-serif': ['Noto Sans', 'DejaVu Sans'],
    'font.size': 6,
    'axes.titlesize': 6.5,
    'axes.labelsize': 6.5,
    'figure.titlesize': 6.5,
    'xtick.labelsize': 5.5,
    'ytick.labelsize': 5.5,
    'legend.fontsize': 5.5,
    'legend.title_fontsize': 6,
    'legend.frameon': False,
    'legend.handlelength': 1.2,
    'legend.handletextpad': 0.4,
    'legend.borderaxespad': 0.2,
    'axes.linewidth': 0.6,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.titlepad': 3,
    'axes.labelpad': 2,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
    'xtick.minor.width': 0.4,
    'ytick.minor.width': 0.4,
    'xtick.major.size': 2.5,
    'ytick.major.size': 2.5,
    'xtick.minor.size': 1.5,
    'ytick.minor.size': 1.5,
    'xtick.major.pad': 1.5,
    'ytick.major.pad': 1.5,
    'lines.linewidth': 0.8,
    'patch.linewidth': 0.5,
    'boxplot.flierprops.markersize': 2,
    'figure.constrained_layout.w_pad': 0.01,
    'figure.constrained_layout.h_pad': 0.01,
    'savefig.dpi': 600,
    # Text stays TrueType, so the panels remain editable in a vector editor.
    'pdf.fonttype': 42,
}

# Figure 6: a knockdown whose effects on v match a disease signature (positive weight) or
# reverse it (negative). Orange and pink, so neither reads as the red/blue of a change in v
# in the schematic's matrix, and light enough for 09's black labels to sit on.
KNOCKDOWN_MATCH_COLORS = {'mimics': '#f28e1c', 'opposes': '#e864a8'}


def panel_width(columns):
    '''Width in inches of a main-text panel spanning `columns` of the three-column grid.'''
    return columns * PANEL_COLUMN_IN + (columns - 1) * PANEL_GAP_IN


def diverging_bar_panel(ax, labels, values, fdrs, less_label, more_label, xlim,
                        label_size=5, key=False):
    '''Bars either side of zero, each named on the opposite side so names never cover bars.

    The layout of the GSEA panels in 04 and 08: one bar per term, the term's name written
    across the empty half of the axis, and the two directions named down either side.
    Bars are coloured by signed -log10 FDR, on a scale symmetric about zero and spanning
    the terms shown, so colour adds significance to what the bar length already says about
    direction and NES.

    key=True draws a colour bar in the free corner beside the x-axis label.
    '''
    # gseapy reports NES and FDR as object columns
    values = np.asarray(values, dtype=float)
    fdrs = np.asarray(fdrs, dtype=float)
    signed_log_fdr = -np.log10(fdrs) * np.sign(values)
    cmap = plt.get_cmap('coolwarm')
    norm = plt.Normalize(-np.abs(signed_log_fdr).max(), np.abs(signed_log_fdr).max())
    positions = np.arange(len(labels))
    ax.barh(positions, values, color=cmap(norm(signed_log_fdr)), height=0.8)
    for position, label, value in zip(positions, labels, values):
        side = 1 if value < 0 else -1
        ax.text(side * 0.03 * xlim, position, label, va='center', fontsize=label_size,
                linespacing=0.9, ha='left' if value < 0 else 'right')
    if key:
        # Below the tick labels, level with the centred x-axis label, where the panel is
        # empty. Offsets are in inches so the key sits the same way on panels of any height.
        below_ticks = ax.transAxes + ScaledTranslation(0, -0.27, ax.figure.dpi_scale_trans)
        colorbar_ax = ax.inset_axes([0.78, 0, 0.2, 0.02], transform=below_ticks)
        colorbar = ax.figure.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap),
                                      cax=colorbar_ax, orientation='horizontal')
        colorbar.outline.set_linewidth(0.4)
        colorbar.ax.tick_params(labelsize=label_size - 0.5, length=1.5, pad=1)
        colorbar_ax.xaxis.set_major_locator(plt.MaxNLocator(3))
        colorbar_ax.set_title('Signed $-\\log_{10}$ FDR', fontsize=label_size, pad=1.5)
    ax.set_xlim(-xlim, xlim)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.axvline(0, color='k', lw=0.6)
    ax.set_yticks([])
    ax.spines[['left']].set_visible(False)
    ax.set_xlabel('Normalized enrichment score')
    ax.text(-0.02, 0.5, less_label, transform=ax.transAxes, rotation=90,
            ha='right', va='center', fontsize=PANEL_RC['axes.labelsize'])
    ax.text(1.02, 0.5, more_label, transform=ax.transAxes, rotation=90,
            ha='left', va='center', fontsize=PANEL_RC['axes.labelsize'])


def sentence_case(term):
    '''A GO term in sentence case, the case of every other figure label; Enrichr title-cases its terms.

    Only words written as one capital and lower-case letters change, so acronyms and symbols
    (ATP, MHC, mRNA, T cell, class II) survive. Names that keep their capital are listed.
    '''
    proper_names = {'Golgi', 'Wnt', 'Notch', 'Toll', 'Fc'}
    words = re.sub(r'\b[A-Z][a-z]+\b',
                   lambda match: match[0] if match[0] in proper_names else match[0].lower(), term)
    # A first word such as mRNA or tRNA keeps its lower-case first letter
    return words if words[1:2].isupper() else words[0].upper() + words[1:]


def wrap_label(label, max_len=35):
    '''Insert a newline near the middle of labels exceeding max_len characters.

    Splits on the whitespace closest to the midpoint so long GO/TF term names
    wrap onto two roughly balanced lines in figure axes.
    '''
    if len(label) <= max_len:
        return label
    mid = len(label) // 2
    left = label.rfind(' ', 0, mid)
    right = label.find(' ', mid)
    if left == -1 and right == -1:
        return label
    if left == -1:
        split_at = right
    elif right == -1:
        split_at = left
    else:
        split_at = left if mid - left <= right - mid else right
    return label[:split_at] + '\n' + label[split_at + 1:]


def signed_stouffer(betas, ps, n=None):
    '''Combine per-dataset two-tailed p-values into one, signed by effect direction.

    Each p-value becomes a z-score signed by its beta, so concordant datasets add
    and discordant datasets cancel; the summed z is scaled by sqrt(n). `n` defaults
    to len(betas) (07/08); pass a fixed dataset count to reproduce 04's denominator.
    '''
    betas = np.asarray(betas)
    ps = np.asarray(ps)
    if n is None:
        n = len(betas)
    zs = scipy.stats.norm.isf(ps / 2) * np.sign(betas)
    z_combined = np.sum(zs) / np.sqrt(n)
    return float(2 * scipy.stats.norm.sf(np.abs(z_combined)))


def floor_pvals_and_fdr(df, n_perm, plus_one=True, pcol='pval', fdrcol='fdr'):
    '''Floor zero permutation p-values then recompute FDR, in place.

    gseapy.prerank reports p = 0 when no permutation exceeded the observed ES.
    Those zeros are replaced by the smallest resolvable p-value before FDR
    correction so they do not propagate through downstream log transforms. Most
    notebooks floor at 1/(n_perm+1); the archived cell-type and population notebooks
    floored at 1/n_perm, which is what plus_one=False reproduces. No current
    notebook passes it. Returns the same (mutated) DataFrame for convenience.
    '''
    df[pcol] = pd.to_numeric(df[pcol])
    floor = 1 / (n_perm + 1) if plus_one else 1 / n_perm
    df.loc[df[pcol] == 0, pcol] = floor
    df[fdrcol] = false_discovery_control(df[pcol])
    return df


def two_step_prerank(rnk, gene_sets, n_p_final, n_p_screen=1_000, screen_cutoff=0.05,
                     **prerank_kwargs):
    '''Screen every gene set cheaply, then re-run the candidates at full depth.

    Two-stage adaptive permutation for gseapy.prerank. A cheap screen of
    `n_p_screen` permutations prices out the clearly null gene sets; the expensive
    `n_p_final` pass then runs only on the sets that screened at or below
    `screen_cutoff`, where we actually need small p-values. In gene-permutation
    GSEA each set's null is independent of the rest of the collection, so
    restricting stage 2 to the candidates gives them p-values identical to a full
    deep run, but every permutation is far cheaper because it scores a handful of
    sets instead of the whole collection. The default cutoff is generous: a set
    with a true p worth reporting will essentially never screen above 0.05 at 1000
    permutations, so this keeps every plausible hit.

    `gene_sets` must be a dict (term -> genes) so stage 2 can subset it. Returns
    the merged gseapy result table with zero p-values floored at 1/(n_p_final+1)
    and FDR recomputed over the full set of terms.
    '''
    def run_prerank(sets, n_perm):
        res = gseapy.prerank(
            rnk=rnk,
            gene_sets=sets,
            permutation_num=n_perm,
            **prerank_kwargs,
        )
        out = pd.DataFrame(res.results).T
        out['pval'] = pd.to_numeric(out['pval'])
        return out

    screen = run_prerank(gene_sets, n_p_screen)
    candidates = screen.index[screen['pval'] <= screen_cutoff]

    # Candidates take the precise stage-2 estimate; every other set keeps the screen.
    merged = screen.copy()
    if len(candidates) > 0:
        final = run_prerank({term: gene_sets[term] for term in candidates}, n_p_final)
        merged.loc[final.index] = final

    # gseapy reports p = 0 when no permutation exceeded the observed ES. Only
    # candidates can reach 0 (non-candidates screened above screen_cutoff), so
    # floor at 1/(n_p_final+1) before recomputing FDR over the full term set.
    floor_pvals_and_fdr(merged, n_p_final)
    return merged


def cross_donor_fisher_r(wide, donors, min_n=30):
    '''Fisher-z combined cross-donor correlation of a per-row quantity.

    `wide` is indexed by the unit of analysis (a KO, a (KO, gene) pair, ...) with
    one column per donor. Every donor pair contributes the correlation over the
    units both donors measured; because donors are independently prepared
    samples, their estimation errors are independent and cancel, so only
    reproducible signal survives. Pairs sharing fewer than `min_n` units are
    dropped -- their correlation is mostly its own sampling error.

    Returns (per_pair_frame, combined) where `combined` holds the pooled r, its
    z statistic, the two-sided p-value, and the total paired-observation count.
    No current notebook calls it: the callers it was written for (the old 07, the
    pre-reorg 09 and 11) were renumbered or archived.
    '''
    pair_rows = []
    for i, donor_a in enumerate(donors):
        for donor_b in donors[i + 1:]:
            paired = wide[[donor_a, donor_b]].dropna()
            if len(paired) < min_n:
                continue
            pair_rows.append({
                'pair': f'{donor_a}-{donor_b}',
                'n': len(paired),
                'r': np.corrcoef(paired[donor_a], paired[donor_b])[0, 1],
            })
    pairs = pd.DataFrame(pair_rows)
    fisher_z = np.arctanh(pairs.r.clip(-0.999, 0.999))
    weights = pairs.n - 3
    z_combined = (fisher_z * weights).sum() / weights.sum()
    z_stat = z_combined * np.sqrt(weights.sum())
    return pairs, {
        'r': np.tanh(z_combined),
        'z_stat': z_stat,
        'pval': 2 * scipy.stats.norm.sf(abs(z_stat)),
        'n_total': int(pairs.n.sum()),
    }


def drop_non_pbmc_samples(v_estimates):
    '''Drop the COVID_SC4 samples that were not taken from blood.

    GSE158055 profiled bronchoalveolar lavage, sputum and pleural fluid from some patients
    alongside their blood, and v_estimates.parquet carries those samples as ordinary COVID
    donors. A sample is kept when its GEO sample type names PBMC, which keeps the FACS- and
    MACS-sorted T and B cell samples: they are PBMC, only enriched. Repeat samples from one
    patient are kept.

    Every dropped sample must be a COVID case. 03's per-dataset offset is fit on healthy
    samples alone, so it never saw them and nothing upstream needs rebuilding; a dropped
    healthy sample would break that, so it raises instead. SampleID is unique only within a
    dataset, hence the Dataset condition.
    '''
    sc4_samples = pd.read_csv(SC4_SAMPLE_METADATA, sep='\t')
    non_pbmc = sc4_samples.loc[
        ~sc4_samples['characteristics: Sample type'].str.contains('PBMC'), 'sampleID']
    drop = (v_estimates.Dataset == 'COVID_SC4') & v_estimates.SampleID.isin(non_pbmc)
    if (v_estimates.disease[drop] != 'COVID').any():
        raise ValueError('a non-PBMC COVID_SC4 sample is not a COVID case, so 03 used it in '
                         'the healthy per-dataset offset')
    return v_estimates[~drop]


def fit_disease_wls(data, disease, ref='Healthy', weight_col='v_sd', covariates=()):
    '''Fit the per-dataset variability regression used in 07 and 08.

        v ~ n + log_mu + <covariates> + C(disease, Treatment(reference=ref)),  weights = 1/weight_col**2

    log_mu and n enter as covariates so the disease coefficient reflects a change
    in variability separated from mean-expression and cell-count shifts. `covariates`
    adds further adjustment terms as bare column names (e.g. ('sex', 'age')); rows
    missing any of them are dropped first so an unfilled value can't propagate as NaN
    into the whole fit. Both current callers leave it empty: COVID_ZSFG and most of
    COVID_Pediatric's Healthy samples are missing age/sex, and dropping them would
    silently remove those datasets from 08's combined COVID beta, while 07 adjusts for
    neither by design (see compute_disease_betas' own docstring). So both notebooks fit
    the identical formula, which is what makes their betas comparable.
    Returns (fitted_results, coef_key); the caller extracts the coefficient at coef_key
    and applies its own finiteness / inclusion checks (which differ between notebooks).
    '''
    if covariates:
        data = data.dropna(subset=list(covariates))
    covariate_terms = ''.join(f' + {c}' for c in covariates)
    formula = f"v ~ n + log_mu{covariate_terms} + C(disease, Treatment(reference='{ref}'))"
    coef_key = f"C(disease, Treatment(reference='{ref}'))[T.{disease}]"
    fitted = smf.wls(formula, data, weights=1 / (data[weight_col] ** 2)).fit()
    return fitted, coef_key


def inverse_var_weighted_mean(values, ses):
    '''Inverse-variance weighted mean of per-dataset effect sizes.

    Weights are 1/se**2, normalized to mean 1 so the result stays on the scale of
    `values`. Used to average per-dataset betas (07/08) and Cohen's d (07).
    '''
    values = np.asarray(values)
    weights = 1 / (np.asarray(ses) ** 2)
    weights /= np.mean(weights)
    return np.mean(values * weights)


# Relative size a case column's component orthogonal to the rest of the design must
# reach before its coefficient is treated as identified. Below this the case column is
# (numerically) a combination of the covariates -- a permutation that handed one cell
# type every case, say -- and the coefficient means nothing.
MIN_ORTHOGONAL_FRACTION = 1e-8


def _batched_pinv(gram):
    '''Moore-Penrose pseudo-inverse and rank of a stack of symmetric PSD matrices.

    Rank-deficient groups are ordinary here rather than exceptional: a (gene, dataset)
    group in which only one cell type survived QC has a constant cell-type dummy. Using
    the pseudo-inverse reproduces what statsmodels does with such a design -- the
    minimum-norm coefficients and the pinv(X'X) covariance -- and leaves every
    estimable quantity, which is all this module reads out, unchanged.
    '''
    eigvals, eigvecs = np.linalg.eigh(gram)
    # Eigenvalues of X'WX are squared singular values of the whitened design, so a
    # relative cutoff of a few eps here is a ~1e-8 relative cutoff on the design itself.
    tol = eigvals.max(axis=-1, keepdims=True) * gram.shape[-1] * np.finfo(float).eps
    keep = eigvals > tol
    inv_eigvals = np.where(keep, 1 / np.where(keep, eigvals, 1), 0)
    return np.einsum('gij,gj,gkj->gik', eigvecs, inv_eigvals, eigvecs), keep.sum(axis=-1)


def prepare_pooled_v_design(data, is_case, group_cols=('gene', 'Dataset'), pool_col='gene',
                            numeric_covariates=('log_mu',), categorical_covariates=('cell_type',),
                            sample_col='SampleID', stratum_col='Dataset'):
    '''Precompute the part of the pooled variability regression a label permutation cannot change.

    The model fitted separately within each group -- by default each (gene, dataset) --
    is

        v ~ log_mu + C(cell_type) + is_case,   weights = 1 / v_sd**2

    and `fit_pooled_case_effects` combines the per-group case coefficients across
    datasets into one effect per `pool_col`. This differs from `fit_disease_wls` in that
    cell types enter a single fit as a factor instead of being fitted separately, so a
    gene gets one estimate pooled over whichever cell types are present rather than one
    per cell type.

    Cell count `n` is deliberately absent. 02a downsamples to a common per-(Dataset,
    cell type) target, so inside a (gene, dataset) group `n` takes exactly one value per
    cell type: it is an exact linear function of the cell-type dummies and adds a
    redundant column and nothing else.

    ⚠️ A sample contributes one row per cell type and the model does not know those two
    rows come from the same donor, so the case standard errors are anti-conservative.
    They are used here only for inverse-variance weighting, which needs relative
    precision; calibration has to come from `permute_case_labels`, which shuffles at the
    sample level and therefore keeps the repeated measurement intact.

    Everything the case column does not touch -- the covariate cross-products, their
    pseudo-inverse, the covariate-only residual sum of squares and rank -- is computed
    once here. `fit_pooled_case_effects` then adds the case column by Frisch-Waugh, so a
    permutation costs a handful of bincounts rather than a refit.

    `is_case` is the observed row-level case indicator; it must be constant within a
    sample, since disease status is sample metadata.
    '''
    if pool_col not in group_cols:
        raise ValueError(f'pool_col {pool_col!r} must be one of group_cols {group_cols!r}')

    group_codes, group_keys = pd.MultiIndex.from_frame(data[list(group_cols)]).factorize()
    n_groups = len(group_keys)
    group_keys = pd.DataFrame(group_keys.tolist(), columns=list(group_cols))
    pool_codes, pool_index = pd.factorize(group_keys[pool_col])

    # Dummies are built from the string form so an unused pandas category can't
    # contribute an all-zero column to every group.
    dummies = [pd.get_dummies(data[c].astype(str), drop_first=True).to_numpy(dtype=float)
               for c in categorical_covariates]
    base = np.column_stack(
        [np.ones(len(data))]
        + [data[c].to_numpy(dtype=float) for c in numeric_covariates]
        + dummies
    )
    response = data['v'].to_numpy()
    weights = 1 / data['v_sd'].to_numpy() ** 2

    n_terms = base.shape[1]
    base_gram = np.empty((n_groups, n_terms, n_terms))
    for i in range(n_terms):
        for j in range(i, n_terms):
            base_gram[:, i, j] = base_gram[:, j, i] = np.bincount(
                group_codes, weights=weights * base[:, i] * base[:, j], minlength=n_groups)
    base_moment = np.stack(
        [np.bincount(group_codes, weights=weights * base[:, i] * response, minlength=n_groups)
         for i in range(n_terms)],
        axis=1,
    )
    response_ss = np.bincount(group_codes, weights=weights * response ** 2, minlength=n_groups)
    group_sizes = np.bincount(group_codes, minlength=n_groups)

    base_pinv, base_rank = _batched_pinv(base_gram)
    base_rss = response_ss - np.einsum('gi,gij,gj->g', base_moment, base_pinv, base_moment)

    is_case = np.asarray(is_case, dtype=float)
    sample_codes, sample_index = pd.factorize(data[sample_col])
    first_row = np.zeros(len(sample_index), dtype=int)
    first_row[sample_codes[::-1]] = np.arange(len(sample_codes))[::-1]
    sample_is_case = is_case[first_row]
    if not np.array_equal(sample_is_case[sample_codes], is_case):
        raise ValueError('is_case varies within a sample; it must be sample-level metadata')

    # (group, sample) pairs, stored sorted by group so `permute_case_labels` can reshuffle
    # inside a group with one lexsort. A pair covers a sample's rows for every cell type
    # it contributed to that group, which keeps the two rows of a donor on one label.
    pair_codes, pair_keys = pd.factorize(
        group_codes.astype(np.int64) * len(sample_index) + sample_codes)
    pair_order = np.argsort(pair_keys // len(sample_index), kind='stable')
    pair_position = np.empty(len(pair_keys), dtype=np.int64)
    pair_position[pair_order] = np.arange(len(pair_keys))

    return SimpleNamespace(
        base=base, response=response, weights=weights,
        group_codes=group_codes, group_keys=group_keys, n_groups=n_groups, group_sizes=group_sizes,
        base_pinv=base_pinv, base_moment=base_moment, base_rss=base_rss, base_rank=base_rank,
        pool_codes=pool_codes, pool_index=pool_index,
        is_case=is_case, sample_codes=sample_codes, sample_is_case=sample_is_case,
        sample_stratum=data[stratum_col].to_numpy()[first_row],
        pair_codes=pair_position[pair_codes],
        pair_group=(pair_keys // len(sample_index))[pair_order],
        pair_is_case=sample_is_case[(pair_keys % len(sample_index))[pair_order]],
    )


def fit_pooled_case_effects(design, is_case=None, min_samples_per_condition=3,
                            min_qualifying_datasets=2):
    '''Case effect on v per pooling unit, for one assignment of case/control labels.

    Fits the model `prepare_pooled_v_design` describes in every group at once, keeps the
    groups with at least `min_samples_per_condition` distinct samples on each side of the
    contrast and an identified case coefficient, then averages those coefficients across the
    datasets of each pooling unit by inverse variance -- the same combination
    `inverse_var_weighted_mean` performs, evaluated for every unit at once.

    `is_case` defaults to the observed labels; pass a permuted vector from
    `permute_case_labels` to draw from the null. Returns (beta, n_datasets) aligned to
    `design.pool_index`, with beta NaN wherever fewer than `min_qualifying_datasets`
    groups qualified.
    '''
    case = design.is_case if is_case is None else np.asarray(is_case, dtype=float)
    weighted_case = design.weights * case
    n_terms = design.base.shape[1]

    case_cross = np.stack(
        [np.bincount(design.group_codes, weights=weighted_case * design.base[:, i],
                     minlength=design.n_groups) for i in range(n_terms)],
        axis=1,
    )
    case_ss = np.bincount(design.group_codes, weights=weighted_case * case, minlength=design.n_groups)
    case_moment = np.bincount(design.group_codes, weights=weighted_case * design.response,
                              minlength=design.n_groups)

    # Count distinct samples, not rows: a sample contributes a row per cell type, so a
    # group with two COVID donors can hold four COVID rows and would clear a row-based
    # minimum that was written to demand three donors.
    pair_case = np.zeros(len(design.pair_group))
    pair_case[design.pair_codes] = case
    n_case = np.bincount(design.pair_group, weights=pair_case, minlength=design.n_groups)
    n_samples = np.bincount(design.pair_group, minlength=design.n_groups)

    # Frisch-Waugh: the case coefficient equals the weighted regression of v on the part
    # of the case column orthogonal to the covariates. `orth_ss` is that part's weighted
    # sum of squares, so it is also the coefficient's precision up to the error variance,
    # and its vanishing is exactly the condition for the coefficient to be unidentified.
    projected = np.einsum('gij,gj->gi', design.base_pinv, case_cross)
    orth_ss = case_ss - np.einsum('gi,gi->g', case_cross, projected)
    numerator = case_moment - np.einsum('gi,gi->g', projected, design.base_moment)
    df_resid = design.group_sizes - design.base_rank - 1

    qualifies = (
        (n_case >= min_samples_per_condition)
        & (n_samples - n_case >= min_samples_per_condition)
        & (orth_ss > MIN_ORTHOGONAL_FRACTION * case_ss)
        & (df_resid > 0)
    )
    fitted = np.flatnonzero(qualifies)
    beta = numerator[fitted] / orth_ss[fitted]
    # Adding one orthogonal direction takes the covariate-only residual sum of squares
    # down by the sum of squares that direction explains.
    scale = (design.base_rss[fitted] - beta * numerator[fitted]) / df_resid[fitted]
    precision = orth_ss[fitted] / scale  # 1 / se**2

    usable = np.isfinite(precision) & (precision > 0)
    fitted, beta, precision = fitted[usable], beta[usable], precision[usable]

    pools = design.pool_codes[fitted]
    n_pools = len(design.pool_index)
    n_datasets = np.bincount(pools, minlength=n_pools)
    total_precision = np.bincount(pools, weights=precision, minlength=n_pools)
    weighted_beta = np.bincount(pools, weights=precision * beta, minlength=n_pools)
    pooled = np.where(n_datasets >= min_qualifying_datasets,
                      weighted_beta / np.where(total_precision > 0, total_precision, 1),
                      np.nan)
    return pooled, n_datasets


def permute_case_labels(design, rng, scope='dataset'):
    '''Shuffle case/control status and expand it back over rows, under one of two schemes.

    Disease status belongs to a sample, not to a row: one sample supplies a row for every
    gene and cell type that passed QC, all carrying the same label. Both schemes shuffle
    per sample, never per row, so the donor pairing the folded cell types create survives.

    `scope='dataset'` shuffles a dataset's samples against each other, so every group sees
    the same donor carrying the same label -- the between-gene correlation that shared
    donors induce is preserved, which is what a null for any statistic pooled over genes
    needs. It does NOT preserve which groups are analyzable. A (gene, dataset) group holds
    only the samples where that gene passed QC, a median of about a tenth of the dataset's
    roster, so moving labels across the whole roster moves each group's own case and
    control counts and the `min_samples_per_condition` filter then admits a different set
    of groups than the observed data. In this atlas that difference is neither small nor
    symmetric: detection is confounded with disease status, so a permutation admits
    substantially MORE groups than the observed labels do and the null ends up describing
    an easier problem than the one being tested.

    `scope='group'` shuffles the samples of each (gene, dataset) group against each other.
    Group case and control counts are then invariant, so exactly the observed groups and
    genes qualify in every draw and a per-gene p-value is an exact permutation p-value.
    The price is that one donor can be a case for one gene and a control for the next, so
    the null betas are independent across genes where the observed ones are not: use this
    for per-gene calibration and not for a statistic read off the whole gene vector.
    '''
    if scope == 'dataset':
        shuffled = design.sample_is_case.copy()
        for stratum in np.unique(design.sample_stratum):
            in_stratum = design.sample_stratum == stratum
            shuffled[in_stratum] = rng.permutation(shuffled[in_stratum])
        return shuffled[design.sample_codes]
    if scope == 'group':
        # pair_group is sorted, so ordering by (group, random) and reading the labels off
        # in that order deals each group its own labels in a random order. The two keys go
        # into one int64 -- group in the high bits, randomness in the low 32 -- so this is
        # a single argsort instead of the two stable passes np.lexsort would make, which is
        # ~8x faster and matters because the permutation is drawn 1e6 times.
        if design.n_groups > 2 ** 31:
            raise ValueError('too many groups to pack a permutation key into int64')
        keys = (design.pair_group.astype(np.int64) << 32) | rng.integers(
            0, 2 ** 32, len(design.pair_group), dtype=np.int64)
        within_group = np.argsort(keys, kind='stable')
        return design.pair_is_case[within_group][design.pair_codes]
    raise ValueError(f"scope must be 'dataset' or 'group', got {scope!r}")


def _null_beta_block(design_path, n_draws, rng, scope, fit_kwargs):
    """One worker's block of permutation draws; module level so joblib can pickle it.

    The design arrives as a path rather than a value: it carries a row-length array per
    model term, so shipping it with every task would cost more than the draws do.
    `mmap_mode='r'` maps the arrays instead of copying them, and the fit only reads.
    """
    design = joblib.load(design_path, mmap_mode='r')
    return np.array([
        fit_pooled_case_effects(design, permute_case_labels(design, rng, scope=scope),
                                **fit_kwargs)[0]
        for _ in range(n_draws)
    ])


def permutation_null_betas(design, n_permutations, rng, scope='dataset', n_jobs=-1,
                           progress=True, temp_folder=None, **fit_kwargs):
    """Draw `n_permutations` null replicates of `fit_pooled_case_effects` in parallel.

    Both the fit and the label shuffle are single-threaded numpy, so the draws are spread
    over processes rather than threads. Each worker gets its own child generator from
    `rng.spawn`, which makes the streams independent but also means the null is not
    reproducible against a serial loop, nor across a change in worker count -- only
    against a rerun with the same `random_state` and `n_jobs`.

    The design is written once to `temp_folder` (whatever `TMPDIR` points at by default)
    and memory-mapped by the workers, so blocks can be small enough to give the progress
    bar useful resolution without each one re-shipping the design. Blocks are written
    into a preallocated (n_permutations, n_pools) array as they arrive, since
    concatenating them afterwards would briefly double what is already the largest array
    in the caller.
    """
    n_workers = joblib.effective_n_jobs(n_jobs)
    # Enough blocks that the bar moves in steps of well under a percent, and at least a
    # few per worker so one slow block cannot hold up the whole draw.
    n_blocks = min(n_permutations, max(4 * n_workers, 200))
    block_sizes = [len(b) for b in np.array_split(np.arange(n_permutations), n_blocks)]
    null = np.empty((n_permutations, len(design.pool_index)))
    with tempfile.TemporaryDirectory(dir=temp_folder) as tmpdir:
        design_path = os.path.join(tmpdir, 'design.joblib')
        joblib.dump(design, design_path)
        blocks = joblib.Parallel(n_jobs=n_jobs, return_as='generator')(
            joblib.delayed(_null_beta_block)(design_path, size, child_rng, scope, fit_kwargs)
            for size, child_rng in zip(block_sizes, rng.spawn(len(block_sizes)))
        )
        # Counted in draws, not blocks: a bar over blocks reads as stalled, since a block
        # is thousands of draws and the results arrive in bursts of `n_workers`.
        start = 0
        with tqdm(total=n_permutations, unit=' draws', disable=not progress) as progress_bar:
            for size, block in zip(block_sizes, blocks):
                null[start:start + size] = block
                start += size
                progress_bar.update(size)
    return null
