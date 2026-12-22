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
    Draws panel (a) of Figures 2 to 6: for each analysis, the data it was run on and what it compares with what. Also draws Figure 4f, an illustration of how more variable antigen presentation could change T cell activation, a supplementary schematic of how burst size and frequency rotate into mean expression and `v`, and the three panels of Figure 7, which illustrate the Discussion's argument about decanalization, response thresholds and what an average misses.

    Each panel is a short flow from data to comparison to output. The counts are data, computed from the same tables, with the same selections, as the analysis notebooks that the figure's other panels come from. The example gene orderings in the healthy panel and the histogram in the screen panel are synthetic and only illustrate a procedure.
    """)
    return


@app.cell
def _():
    import json
    import os
    import re

    import fitz  # PyMuPDF
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from matplotlib.colors import to_rgb
    from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
    from scipy import stats

    import notebook_utils as nbu

    return (
        FancyBboxPatch,
        Polygon,
        Rectangle,
        fitz,
        json,
        nbu,
        np,
        os,
        pd,
        plt,
        re,
        stats,
        to_rgb,
    )


@app.cell
def _(os):
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    return


@app.cell
def _(np, plt):
    rng = np.random.default_rng(0)
    plt.rcParams['font.sans-serif'] = 'Noto Sans'
    plt.rcParams['axes.linewidth'] = 0.6
    # Embed text as TrueType so the panels stay editable in a vector editor
    plt.rcParams['pdf.fonttype'] = 42
    return (rng,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Shared constants

    Every panel fills one 2 in column of the composed figure's grid (`nbu.PANEL_COLUMN_IN`; `manuscript/scripts/compose_figures.py` places panels at the size drawn). The panels are drawn at just under that width and saved with almost no padding, so their text prints at the size set here.
    """)
    return


@app.cell
def _(np, to_rgb):
    # One 2 in column of the composed figure's grid, less the padding savefig adds
    panel_width = 1.95
    body_size, note_size = 6, 5.5
    # Height of one line of body text, in inches
    line_height = 0.1
    arrow_color = '0.3'
    # Figure 1's cohort colours, so a cohort reads the same in every figure
    cohort_colors = {'Healthy': '#6b6b6b', 'COVID-19': '#41ab5d', 'Autoimmune': '#5c63a2', 'CRISPRi': '#d9822b'}

    def tint(color, weight):
        '''Blend `color` toward white; weight 1 is the colour itself, 0 is white.'''
        return tuple(1 - weight * (1 - np.array(to_rgb(color))))

    return (
        arrow_color,
        body_size,
        cohort_colors,
        line_height,
        note_size,
        panel_width,
        tint,
    )


@app.cell
def _():
    # The dataset lists of 04, 08 and 07, in the order the panels draw them
    healthy_atlases = ['1K1K', 'AIDA', 'CIMA', 'ImmOfAging', 'HIHA']
    covid_cohorts = ['COVID_SC4', 'COVID_Cambridge', 'COVID_COMBAT', 'COVID_ZSFG', 'COVID_Pediatric']
    autoimmune_cohorts = ['SLE_CLUES', 'SLE_Pediatric', 'RA_ALTRA', 'InflammationAtlas']
    # 07 pools these InflammationAtlas diagnoses into one other-autoimmune group and drops
    # every other diagnosis (cancers, COPD, asthma). Must stay in step with 07's
    # v_estimates_reg cell.
    other_autoimmune_diagnoses = ['PSA', 'PS', 'CD', 'UC', 'cirrhosis']
    autoimmune_groups = {'SLE': 'Lupus', 'RA': 'RA', 'Other_AI': 'Other', 'Healthy': 'Healthy'}
    cohort_labels = {
        'COVID_SC4': 'SC4', 'COVID_Cambridge': 'Cambridge', 'COVID_COMBAT': 'COMBAT', 'COVID_ZSFG': 'ZSFG',
        'COVID_Pediatric': 'Pediatric', 'SLE_CLUES': 'CLUES', 'SLE_Pediatric': 'Pediatric SLE',
        'RA_ALTRA': 'ALTRA', 'InflammationAtlas': 'Inflammation Atlas',
    }
    # The screen condition 05 and 06 report
    screen_condition = 'Rest'
    return (
        autoimmune_cohorts,
        autoimmune_groups,
        cohort_labels,
        covid_cohorts,
        healthy_atlases,
        other_autoimmune_diagnoses,
        screen_condition,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Counts

    Each count repeats the selection of the notebook whose analysis the panel describes, so the panel shows the donors that analysis actually used. Disease cohorts are counted as in Figure 1c: donors with a `v` estimate (`v = log(burst size) - log(burst frequency)`), not rows of `metadata.csv`, which also lists samples that estimation dropped.
    """)
    return


@app.cell
def _(nbu, pd):
    # Counted after 08's and 09's exclusion of COVID_SC4's non-blood samples.
    estimated_individuals = nbu.drop_non_pbmc_samples(
        pd.read_parquet('../../data/v_estimates.parquet', columns=['SampleID', 'Dataset', 'disease'])
        .drop_duplicates()
    )
    # SampleID is only unique within a dataset. An individual carrying two disease labels
    # would be counted twice, so fail rather than pick one.
    if estimated_individuals.duplicated(['SampleID', 'Dataset']).any():
        raise ValueError('An individual carries more than one disease label in v_estimates.parquet')
    return (estimated_individuals,)


@app.cell
def _(healthy_atlases, pd):
    # Must stay in step with 04's two selection cells. The consensus ranking keeps a gene
    # only if it was estimated in more than this many atlases and more than this many times
    # in total, and an individual only with more than this many surviving estimates, so it
    # ranks fewer individuals than have a v estimate.
    gene_atlas_floor = 3
    gene_estimate_floor = 250
    individual_estimate_floor = 100
    # Ribosomal genes whose symbols do not start with RP, which 04 also drops
    other_ribosomal_genes = ['FAU', 'UBA52', 'RACK1', 'NACA']

    _healthy = pd.read_parquet('../../data/v_estimates.parquet', columns=['gene', 'SampleID', 'Dataset', 'disease'],
                               filters=[('Dataset', 'in', healthy_atlases)])
    _healthy = _healthy[(_healthy.disease == 'Healthy') & ~_healthy.gene.str.startswith('RP')
                        & ~_healthy.gene.isin(other_ribosomal_genes)]
    _atlases_per_gene = _healthy[['gene', 'Dataset']].drop_duplicates().gene.value_counts()
    _healthy = _healthy[_healthy.gene.isin(_atlases_per_gene.index[_atlases_per_gene > gene_atlas_floor])]
    _estimates_per_gene = _healthy.gene.value_counts()
    _healthy = _healthy[_healthy.gene.isin(_estimates_per_gene.index[_estimates_per_gene > gene_estimate_floor])]
    _estimates_per_individual = _healthy.SampleID.value_counts()
    _healthy = _healthy[_healthy.SampleID.isin(
        _estimates_per_individual.index[_estimates_per_individual > individual_estimate_floor])]

    ranked_individuals = (_healthy[['SampleID', 'Dataset']].drop_duplicates()
                          .Dataset.value_counts().reindex(healthy_atlases))
    ranked_individuals
    return (ranked_individuals,)


@app.cell
def _(covid_cohorts, estimated_individuals, pd):
    # 08's selection: the five cohorts, COVID patients and healthy controls only
    _covid = estimated_individuals[estimated_individuals.Dataset.isin(covid_cohorts)
                                   & estimated_individuals.disease.isin(['COVID', 'Healthy'])]
    covid_counts = pd.crosstab(_covid.Dataset, _covid.disease).reindex(covid_cohorts)
    covid_counts
    return (covid_counts,)


@app.cell
def _(
    autoimmune_cohorts,
    autoimmune_groups,
    estimated_individuals,
    other_autoimmune_diagnoses,
    pd,
):
    # 07's relabelling: five diagnoses pooled, and InflammationAtlas's 'Control' read as healthy
    _autoimmune = estimated_individuals[estimated_individuals.Dataset.isin(autoimmune_cohorts)]
    _group = _autoimmune.disease.replace({**{_d: 'Other_AI' for _d in other_autoimmune_diagnoses},
                                          'Control': 'Healthy'})
    autoimmune_counts = pd.crosstab(_autoimmune.Dataset, _group).reindex(
        index=autoimmune_cohorts, columns=list(autoimmune_groups), fill_value=0)
    autoimmune_counts
    return (autoimmune_counts,)


@app.cell
def _(pd, screen_condition):
    _screen = pd.read_parquet('../../data/v_estimates_perturb.parquet', columns=['KO_gene', 'donor', 'stim'])
    _screen = _screen[_screen.stim == screen_condition]
    # 05's filter: the non-targeting guides are labelled '<stim>-Healthy'
    _screen = _screen[~_screen.KO_gene.str.contains('Healthy')]

    _assignments = _screen[['KO_gene', 'donor']].drop_duplicates()
    knockdowns_per_donor = _assignments.donor.value_counts().sort_index()
    donors_per_knockdown = _assignments.KO_gene.value_counts()
    knockdowns_per_donor, donors_per_knockdown.value_counts().sort_index()
    return donors_per_knockdown, knockdowns_per_donor


@app.cell
def _(autoimmune_cohorts, covid_cohorts, nbu, other_autoimmune_diagnoses, pd):
    # 09's two case arms. 09 fits only the CD4 T cell types, so donors are counted by a CD4
    # v estimate; its gene filters drop genes, not donors, and are not repeated here.
    _cd4 = nbu.drop_non_pbmc_samples(
        pd.read_parquet('../../data/v_estimates.parquet', columns=['SampleID', 'Dataset', 'disease', 'cell_type'],
                        filters=[('cell_type', 'in', ['Naive CD4 T cell', 'Memory CD4 T cell'])])
        [['SampleID', 'Dataset', 'disease']].drop_duplicates())
    _covid = _cd4[_cd4.Dataset.isin(covid_cohorts)].disease
    # 09 folds every autoimmune diagnosis into one arm and reads InflammationAtlas's 'Control'
    # as healthy. Must stay in step with 09's autoimmune_labels.
    _autoimmune = _cd4[_cd4.Dataset.isin(autoimmune_cohorts)].disease.replace(
        {**{_d: 'Autoimmune' for _d in ['SLE', 'RA', *other_autoimmune_diagnoses]}, 'Control': 'Healthy'})
    # Autoimmune first, the order of the Results and of Figure 6's panels
    signature_counts = pd.DataFrame({
        'Autoimmune': {'patients': (_autoimmune == 'Autoimmune').sum(), 'controls': (_autoimmune == 'Healthy').sum()},
        'COVID-19': {'patients': (_covid == 'COVID').sum(), 'controls': (_covid == 'Healthy').sum()},
    }).T
    signature_counts
    return (signature_counts,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Check against the recorded values

    Where an analysis notebook has recorded one of these counts for the text, the panel must show the same number. A mismatch means the selections above have drifted from that notebook's, or the notebook has not been rerun since `v_estimates.parquet` changed.
    """)
    return


@app.cell
def _(autoimmune_counts, donors_per_knockdown, json, nbu, os):
    def recorded_value(notebook, key):
        with open(os.path.join(nbu.VALUES_DIR, f'{notebook}.json')) as _file:
            return json.load(_file)[key]['value']

    _drawn_vs_recorded = {
        ('07_autoimmune_changes', 'sle_donors'): autoimmune_counts['SLE'].sum(),
        ('07_autoimmune_changes', 'ra_donors'): autoimmune_counts['RA'].sum(),
        ('07_autoimmune_changes', 'other_ai_donors'): autoimmune_counts['Other_AI'].sum(),
        ('07_autoimmune_changes', 'autoimmune_healthy_donors'): autoimmune_counts['Healthy'].sum(),
        ('05_perturb_synthesis', 'perturb_knockdowns'): len(donors_per_knockdown),
    }
    _mismatches = [f'{_notebook} records {_key} = {recorded_value(_notebook, _key)}, the panel counts {_drawn}'
                   for (_notebook, _key), _drawn in _drawn_vs_recorded.items()
                   if recorded_value(_notebook, _key) != _drawn]
    if _mismatches:
        raise ValueError('Panel counts disagree with recorded values:\n' + '\n'.join(_mismatches))
    return (recorded_value,)


@app.cell
def _(recorded_value):
    # The pruned basis is 09's own; its size is read from what 09 recorded rather than
    # rebuilt here, so the panel cannot drift from the fit it describes
    basis_genes = recorded_value('09_variability_regulators', 'regulator_basis_genes')
    basis_knockdowns = recorded_value('09_variability_regulators', 'regulator_basis_kos')
    basis_unmeasured_percent = recorded_value('09_variability_regulators', 'regulator_basis_imputed_frac')
    return basis_genes, basis_knockdowns, basis_unmeasured_percent


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Synthetic illustrations

    The healthy panel shows three individuals' orderings of six genes (A to F). Each row stands for one individual's ranking within one cell type, which is the unit 04 actually ranks. The consensus row beneath them is computed from those rows by mean position rather than typed in, so it is the order those inputs actually give. The ranking does not adjust for mean expression, so the panel makes no claim that it does.

    The screen panel's histogram stands for one gene's `v` across every knockdown in one donor, the baseline a knockdown is scored against. It is drawn from a standard normal, not from the screen.
    """)
    return


@app.cell
def _(knockdowns_per_donor, np, rng):
    # Three individuals agree on the broad order of genes A-F and disagree about neighbours
    example_genes = list('ABCDEF')
    individual_orderings = [list('ABDCEF'), list('BACDFE'), list('ACBDEF')]
    _mean_position = {_g: np.mean([_order.index(_g) for _order in individual_orderings]) for _g in example_genes}
    if len(set(_mean_position.values())) < len(example_genes):
        raise ValueError('Two example genes tie on mean position, so their consensus order is undefined')
    consensus_ordering = sorted(example_genes, key=_mean_position.get)

    # One standardized v per knockdown, as many as the largest donor received
    library_v = rng.normal(0, 1, int(knockdowns_per_donor.max()))
    # The knockdown the panel marks sits in the upper tail of its library
    marked_knockdown_v = float(np.quantile(library_v, 0.97))
    return (
        consensus_ordering,
        individual_orderings,
        library_v,
        marked_knockdown_v,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Drawing helpers

    Each panel is one axis covering the whole figure, with data units in inches, so positions and text sizes can be laid out against each other directly.
    """)
    return


@app.cell
def _(
    Rectangle,
    arrow_color,
    body_size,
    line_height,
    note_size,
    panel_width,
    plt,
    tint,
):
    def new_panel(canvas_height=3, width=panel_width):
        '''A figure one panel slot wide (or `width` inches), with one axis whose data units are inches.

        The canvas is taller than any panel; trim_panel cuts it to the content once drawn.
        Returns the figure, the axis and the y at which to start drawing.'''
        _fig = plt.figure(figsize=(width, canvas_height))
        _ax = _fig.add_axes([0, 0, 1, 1])
        _ax.set_xlim(0, width)
        _ax.set_ylim(0, canvas_height)
        _ax.axis('off')
        return _fig, _ax, canvas_height - 0.02

    def trim_panel(fig, ax, bottom):
        '''Cut the figure off just below `bottom`. bbox_inches='tight' keeps the whole axis, so
        unused canvas would otherwise stay in the saved figure as empty space.'''
        _bottom, _top = bottom - 0.03, ax.get_ylim()[1]
        ax.set_ylim(_bottom, _top)
        fig.set_size_inches(fig.get_size_inches()[0], _top - _bottom)

    def draw_title(ax, top, title, subtitle):
        '''Two heading lines in one style, the data and its totals. Returns the y below them.'''
        _center = ax.get_xlim()[1] / 2
        for _line, _text in enumerate([title, subtitle]):
            ax.text(_center, top - _line * 1.2 * line_height, _text, ha='center', va='top', fontsize=body_size,
                    fontweight='bold')
        return top - 2.5 * line_height

    def draw_count_bars(ax, top, labels, counts, color, label_right=0.62, bar_span=0.95, row_height=0.11):
        '''One labelled horizontal bar per row, all on one scale, with its count at the end. Returns the y below them.'''
        _scale = bar_span / max(counts)
        for _row, (_label, _count) in enumerate(zip(labels, counts)):
            _y = top - (_row + 0.5) * row_height
            ax.text(label_right - 0.04, _y, _label, ha='right', va='center', fontsize=body_size)
            ax.add_patch(Rectangle((label_right, _y - 0.32 * row_height), _count * _scale, 0.64 * row_height,
                                   facecolor=color, edgecolor='none'))
            ax.text(label_right + _count * _scale + 0.03, _y, f'{_count:,}', ha='left', va='center',
                    fontsize=note_size)
        return top - len(labels) * row_height

    def draw_arrow(ax, start, end):
        ax.annotate('', xy=end, xytext=start,
                    arrowprops=dict(arrowstyle='-|>', color=arrow_color, linewidth=0.7, mutation_scale=6,
                                    shrinkA=0, shrinkB=0))

    def draw_step(ax, top, text, arrow_length=0.12):
        '''A downward arrow from `top` to the step it leads to, as centred text. Returns the y below the text.'''
        _center = ax.get_xlim()[1] / 2
        draw_arrow(ax, (_center, top), (_center, top - arrow_length))
        _text_top = top - arrow_length - 0.03
        ax.text(_center, _text_top, text, ha='center', va='top', fontsize=body_size)
        return _text_top - (text.count('\n') + 1) * line_height - 0.03

    def draw_cohort_boxes(ax, top, cohort_shifts, meta_shifts, colors, reference, label_right=0.58,
                          box_height=0.06, cohort_gap=0.035, reference_offset=0.35, block_titles=None,
                          title_height=0.09):
        '''Schematic boxplots of v, one row of boxes per cohort, then each group's average effect as an arrow.

        `cohort_shifts` maps each block of cohorts to {cohort label: {group: shift}}, the shift in inches of
        that group's box from the `reference` group's, which is drawn last in each cohort at shift 0. A block
        is drawn under its title from `block_titles` (key -> text, coloured as `colors[key]`), or untitled
        when `block_titles` is None. `meta_shifts` maps each compared group to the combined shift its arrow
        reaches. Boxes are drawn, not computed: a box spans the middle half, whiskers the rest. Returns the
        y below the axis arrow.'''
        _baseline = label_right + reference_offset
        _box_half, _whisker_half = 0.09, 0.2
        _y = top
        for _block, _cohorts in cohort_shifts.items():
            if block_titles is not None:
                ax.text(0.02, _y - title_height / 2, block_titles[_block], ha='left', va='center',
                        fontsize=body_size, fontweight='bold', color=colors[_block])
                _y -= title_height
            for _cohort, _shifts in _cohorts.items():
                _groups = [*_shifts, reference]
                for _i, _group in enumerate(_groups):
                    _x = _baseline + (_shifts[_group] if _group in _shifts else 0)
                    _row_y = _y - (_i + 0.5) * box_height
                    ax.plot([_x - _whisker_half, _x + _whisker_half], [_row_y, _row_y], color=colors[_group],
                            linewidth=0.5)
                    ax.add_patch(Rectangle((_x - _box_half, _row_y - 0.37 * box_height), 2 * _box_half,
                                           0.74 * box_height, facecolor=tint(colors[_group], 0.5),
                                           edgecolor='none'))
                    ax.plot([_x, _x], [_row_y - 0.37 * box_height, _row_y + 0.37 * box_height],
                            color=colors[_group], linewidth=0.9)
                ax.text(label_right - 0.04, _y - len(_groups) * box_height / 2, _cohort, ha='right', va='center',
                        fontsize=body_size)
                _y -= len(_groups) * box_height + cohort_gap
        _boxes_bottom = _y + cohort_gap
        # The reference median, so each cohort's shift reads against it
        ax.plot([_baseline, _baseline], [_boxes_bottom, top], color='0.55', linewidth=0.5, linestyle=(0, (2, 2)),
                zorder=0)

        # A forest plot's pooled row: a rule, then one arrow per compared group
        _rule_y = _boxes_bottom - 0.03
        ax.plot([label_right - 0.5, panel_width - 0.05], [_rule_y, _rule_y], color='0.75', linewidth=0.5)
        _meta_top = _rule_y - 0.03
        for _i, (_group, _shift) in enumerate(meta_shifts.items()):
            _row_y = _meta_top - (_i + 0.5) * box_height
            _x = _baseline + _shift
            ax.annotate('', xy=(_x, _row_y), xytext=(_baseline, _row_y),
                        arrowprops=dict(arrowstyle='-|>', color=colors[_group], linewidth=0.9, mutation_scale=6,
                                        shrinkA=0, shrinkB=0))
        _meta_bottom = _meta_top - len(meta_shifts) * box_height
        ax.text(label_right - 0.04, (_meta_top + _meta_bottom) / 2, 'Average effect', ha='right', va='center',
                fontsize=body_size, fontweight='bold')
        ax.plot([_baseline, _baseline], [_meta_bottom, _meta_top], color='0.55', linewidth=0.5, linestyle=(0, (2, 2)),
                zorder=0)

        # An unnumbered axis: the boxes are a picture of the comparison, not data
        _axis_y = _meta_bottom - 0.04
        draw_arrow(ax, (label_right + 0.05, _axis_y), (panel_width - 0.08, _axis_y))
        ax.text((label_right + panel_width) / 2, _axis_y - 0.03, 'Variability (v)', ha='center', va='top',
                fontsize=note_size, color='0.3')
        return _axis_y - 0.03 - line_height

    return (
        draw_arrow,
        draw_cohort_boxes,
        draw_count_bars,
        draw_step,
        draw_title,
        new_panel,
        trim_panel,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Figure 2a: the healthy variability ranking

    Five atlases of very different size, with each individual's genes ranked against that individual's own other genes in the same cell type, so neither an individual's nor a cell type's overall level of `v` enters. Ranks are averaged within each atlas, then the atlases are averaged with equal weight; the bars show the size differences that equal weighting sets aside.
    """)
    return


@app.cell
def _(
    FancyBboxPatch,
    cohort_colors,
    consensus_ordering,
    draw_count_bars,
    draw_step,
    draw_title,
    healthy_atlases,
    individual_orderings,
    line_height,
    new_panel,
    note_size,
    plt,
    ranked_individuals,
    tint,
    trim_panel,
):
    # [[sec:schematics.healthy]] Figure 2a: the data and the comparison behind the consensus ranking
    _fig, _ax, _y = new_panel()
    _y = draw_title(_ax, _y, f'{len(healthy_atlases)} healthy atlases',
                    f'{ranked_individuals.sum():,} individuals ranked')
    _y = draw_count_bars(_ax, _y, healthy_atlases, ranked_individuals.tolist(), tint(cohort_colors['Healthy'], 0.55))

    # Each gene keeps the colour of its consensus position, so it can be followed between rows
    _gene_colors = {_g: plt.cm.viridis(0.1 + 0.8 * _i / (len(consensus_ordering) - 1))
                    for _i, _g in enumerate(consensus_ordering)}
    _box, _gap, _row_height = 0.12, 0.025, 0.15
    _boxes_left = 0.82
    _boxes_right = _boxes_left + len(consensus_ordering) * (_box + _gap) - _gap

    def _gene_row(y, ordering, label):
        _ax.text(_boxes_left - 0.05, y, label, ha='right', va='center', fontsize=note_size, color='0.3')
        for _i, _g in enumerate(ordering):
            _x = _boxes_left + _i * (_box + _gap)
            _color = _gene_colors[_g]
            _ax.add_patch(FancyBboxPatch((_x, y - _box / 2), _box, _box, boxstyle=f'round,pad=0,rounding_size={_box / 5}',
                                         facecolor=_color, edgecolor='none'))
            # Dark text on the light end of viridis, white on the dark end
            _ax.text(_x + _box / 2, y, _g, ha='center', va='center', fontsize=note_size,
                     color='black' if sum(_color[:3]) > 1.5 else 'white')

    _y = draw_step(_ax, _y - 0.02, 'Within each individual × cell type,\nrank genes least to most variable')
    for _i, _ordering in enumerate(individual_orderings):
        _gene_row(_y - (_i + 0.5) * _row_height, _ordering, f'Individual {_i + 1}')
    _y -= len(individual_orderings) * _row_height
    _y = draw_step(_ax, _y, 'Average ranks within each atlas,\nthen weight the atlases equally')
    _gene_row(_y - 0.5 * _row_height, consensus_ordering, 'Consensus')
    _y -= _row_height
    _ax.text((_boxes_left + _boxes_right) / 2, _y - 0.01, 'Least → most variable', ha='center', va='top',
             fontsize=note_size, color='0.3')
    trim_panel(_fig, _ax, _y - 0.01 - line_height)

    _fig.savefig('../figures/main/healthy_schematic.pdf', format='pdf', bbox_inches='tight', pad_inches=0.02)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Figure 3a: the CRISPRi screen and how a knockdown is scored

    A knockdown's effect on a gene is read against what the rest of the library does to that same gene in that same donor, rather than against the non-targeting controls; the scores are then averaged over genes (one score per knockdown) or pooled over donors (one statistic per knockdown–gene link).
    """)
    return


@app.cell
def _(
    Rectangle,
    arrow_color,
    body_size,
    cohort_colors,
    draw_arrow,
    library_v,
    line_height,
    marked_knockdown_v,
    new_panel,
    note_size,
    np,
    panel_width,
    tint,
    trim_panel,
):
    # [[sec:schematics.perturb]] Figure 3a: the screen and the within-donor library baseline
    _color = cohort_colors['CRISPRi']
    _fig, _ax, _y = new_panel()
    # Room between the steps, set so the panel is as tall as panels b and c beside it
    _step_gap = 0.24
    _ax.text(panel_width / 2, _y, 'For one gene in one donor:', ha='center', va='top', fontsize=body_size)
    _y -= line_height + 0.03
    # The library baseline: a histogram scaled into a box of fixed size
    _hist_left, _hist_width, _hist_height = 0.35, 1.25, 0.75
    _frequency, _edges = np.histogram(library_v, bins=25)
    _x_of = lambda _v: _hist_left + (_v - _edges[0]) / (_edges[-1] - _edges[0]) * _hist_width
    _hist_top = _y - 0.12
    _hist_bottom = _hist_top - _hist_height
    for _f, _left, _right in zip(_frequency, _edges[:-1], _edges[1:]):
        _ax.add_patch(Rectangle((_x_of(_left), _hist_bottom), _x_of(_right) - _x_of(_left),
                                _f / _frequency.max() * _hist_height, facecolor=tint(_color, 0.7),
                                edgecolor='white', linewidth=0.3))
    _ax.plot([_hist_left, _hist_left + _hist_width], [_hist_bottom, _hist_bottom], color=arrow_color, linewidth=0.6)
    _marked_x = _x_of(marked_knockdown_v)
    _ax.plot([_marked_x, _marked_x], [_hist_bottom, _hist_top + 0.02], color=_color, linewidth=1)
    _ax.text(_marked_x, _hist_top + 0.04, 'One knockdown', ha='center', va='bottom', fontsize=note_size, color=_color)
    _ax.text(_hist_left + _hist_width / 2, _hist_bottom - 0.02, 'v of that gene in each knockdown', ha='center',
             va='top', fontsize=note_size, color='0.3')
    _y = _hist_bottom - 0.03 - line_height
    _ax.text(panel_width / 2, _y - _step_gap, 'Scored against the rest of the library,\nnot the non-targeting controls',
             ha='center', va='top', fontsize=body_size)
    _y -= _step_gap + 0.03 + 2 * line_height

    # The two grains the figure's other panels report, named by the panels that show them
    _grains = [(0.5, 'Average over genes:\nknockdown score (b–d)'), (1.45, 'Pool over 2+ donors:\nknockdown–gene link (e, f)')]
    for _x, _text in _grains:
        draw_arrow(_ax, (panel_width / 2, _y), (_x, _y - 0.12 - _step_gap))
        _ax.text(_x, _y - 0.15 - _step_gap, _text, ha='center', va='top', fontsize=note_size)
    trim_panel(_fig, _ax, _y - 0.15 - _step_gap - 2 * line_height)

    _fig.savefig('../figures/main/perturb_schematic.pdf', format='pdf', bbox_inches='tight', pad_inches=0.02)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Figure 5a: the COVID-19 cohorts

    Patients and controls per cohort, drawn on one scale so the imbalance between them is visible. Every comparison is made within a cohort, between its patients and its own controls, and the per-cohort effects are then combined.

    The lower half pictures that comparison for one gene and cell type: each cohort's patients against its own controls, then the cohorts' effects combined into one average effect (08's inverse-variance weighted mean). The boxes and their shifts are synthetic and only illustrate the procedure; the effect 08 fits also adjusts for mean expression.
    """)
    return


@app.cell
def _(cohort_labels, covid_cohorts, np):
    # Its own generator, so these draws do not depend on whether the other synthetic cells ran first.
    # Shifts are in inches on the panel: every cohort moves the same way, by different amounts.
    _rng = np.random.default_rng(4)
    # One untitled block: COVID-19 is the only condition
    covid_box_shifts = {'COVID': {cohort_labels[_c]: {'COVID': 0.2 + _rng.normal(0, 0.07)} for _c in covid_cohorts}}
    covid_meta_shift = {'COVID': float(np.mean([_s['COVID'] for _s in covid_box_shifts['COVID'].values()]))}
    return covid_box_shifts, covid_meta_shift


@app.cell
def _(
    Rectangle,
    body_size,
    cohort_colors,
    cohort_labels,
    covid_box_shifts,
    covid_cohorts,
    covid_counts,
    covid_meta_shift,
    draw_cohort_boxes,
    draw_step,
    draw_title,
    new_panel,
    note_size,
    tint,
    trim_panel,
):
    # [[sec:schematics.covid]] Figure 5a: COVID-19 patients and controls per cohort, and the within-cohort comparison
    _fig, _ax, _y = new_panel()
    _y = draw_title(_ax, _y, f'{len(covid_cohorts)} COVID-19 cohorts',
                    # Samples, not people: 08 fits a COVID_SC4 patient's repeat samples separately
                    f'{covid_counts.COVID.sum():,} patient, {covid_counts.Healthy.sum():,} control samples')
    # Controls grow left from the centre line and patients right, on one shared scale
    _label_right, _center, _patient_span, _row_height = 0.58, 0.95, 0.72, 0.11
    _scale = _patient_span / covid_counts.values.max()
    _arms = [('Healthy', -1, cohort_colors['Healthy'], 'Controls'), ('COVID', 1, cohort_colors['COVID-19'], 'Patients')]
    _y -= 0.04
    for _disease, _direction, _color, _header in _arms:
        _ax.text(_center + _direction * 0.04, _y, _header, ha='left' if _direction > 0 else 'right', va='center',
                 fontsize=note_size, color=_color)
    _y -= 0.08
    for _row, _cohort in enumerate(covid_cohorts):
        _row_y = _y - (_row + 0.5) * _row_height
        _ax.text(_label_right - 0.04, _row_y, cohort_labels[_cohort], ha='right', va='center', fontsize=body_size)
        for _disease, _direction, _color, _ in _arms:
            _length = covid_counts.loc[_cohort, _disease] * _scale
            _ax.add_patch(Rectangle((_center, _row_y - 0.32 * _row_height), _direction * _length, 0.64 * _row_height,
                                    facecolor=tint(_color, 0.6), edgecolor='none'))
            _ax.text(_center + _direction * (_length + 0.03), _row_y, f'{covid_counts.loc[_cohort, _disease]:,}',
                     ha='left' if _direction > 0 else 'right', va='center', fontsize=note_size)
    _y -= len(covid_cohorts) * _row_height
    _ax.plot([_center, _center], [_y, _y + len(covid_cohorts) * _row_height], color='0.3', linewidth=0.6)

    _y = draw_step(_ax, _y - 0.02, 'Per gene and cell type, patients vs\ncontrols within each cohort')
    _y = draw_cohort_boxes(_ax, _y - 0.04, covid_box_shifts, covid_meta_shift,
                           {_disease: _color for _disease, _, _color, _ in _arms}, 'Healthy', label_right=_label_right)
    trim_panel(_fig, _ax, _y)

    _fig.savefig('../figures/main/covid_schematic.pdf', format='pdf', bbox_inches='tight', pad_inches=0.02)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Figure 4a: the autoimmune cohorts

    Donors per cohort and disease group. Each disease group is compared with the healthy donors of its own cohort, drawn as a line along the row, then combined across cohorts separately for each group. Inflammation Atlas's healthy donors are the reference for all three groups, and the pooled "Other" group comes from that cohort alone.

    The lower half pictures that comparison for one gene and cell type, one block per disease group: each cohort that holds the group, its patients against that cohort's controls, then one average effect per group combined across those cohorts. Inflammation Atlas appears in all three blocks, against the same controls each time. Which groups each cohort holds is the data's; the boxes and their shifts are synthetic.
    """)
    return


@app.cell
def _(autoimmune_counts, autoimmune_groups, cohort_labels, np):
    # Its own generator, as above. Each group has its own typical shift, in inches on the panel,
    # and each cohort that holds the group moves it by a little more or less.
    _rng = np.random.default_rng(5)
    # Grouped by disease group, so each block holds the cohorts its average effect combines.
    _group_shift = {'SLE': 0.22, 'RA': 0.12, 'Other_AI': 0.26}
    autoimmune_box_shifts = {
        _g: {cohort_labels[_cohort]: {_g: _group_shift[_g] + _rng.normal(0, 0.06)}
             for _cohort in autoimmune_counts.index if autoimmune_counts.loc[_cohort, _g] > 0}
        for _g in _group_shift
    }
    autoimmune_meta_shift = {_g: float(np.mean([_s[_g] for _s in autoimmune_box_shifts[_g].values()]))
                             for _g in autoimmune_groups if _g != 'Healthy'}
    return autoimmune_box_shifts, autoimmune_meta_shift


@app.cell
def _(
    FancyBboxPatch,
    autoimmune_box_shifts,
    autoimmune_cohorts,
    autoimmune_counts,
    autoimmune_groups,
    autoimmune_meta_shift,
    body_size,
    cohort_colors,
    cohort_labels,
    draw_cohort_boxes,
    draw_step,
    draw_title,
    new_panel,
    note_size,
    tint,
    trim_panel,
):
    # [[sec:schematics.autoimmune]] Figure 4a: donors per autoimmune cohort and group, and the within-cohort comparison
    _disease_groups = [_g for _g in autoimmune_groups if _g != 'Healthy']
    _fig, _ax, _y = new_panel()
    _y = draw_title(_ax, _y, f'{len(autoimmune_cohorts)} autoimmune cohorts',
                    f'{autoimmune_counts[_disease_groups].values.sum():,} patients, '
                    f'{autoimmune_counts.Healthy.sum():,} controls')
    # Column centres: the three disease groups, then a gap, then the healthy controls
    _column_x = dict(zip(autoimmune_groups, [0.98, 1.24, 1.5, 1.8]))
    _cell_width, _cell_height, _row_height = 0.23, 0.1, 0.13
    _group_colors = {**{_g: tint(cohort_colors['Autoimmune'], 0.3) for _g in _disease_groups},
                     'Healthy': tint(cohort_colors['Healthy'], 0.3)}
    # Three shades of the autoimmune colour tell the groups' boxes apart below; the column
    # headers carry the same shades, so they double as the boxplots' key
    _box_colors = {'SLE': '#2e3270', 'RA': '#6f76c4', 'Other_AI': '#a6abe0', 'Healthy': cohort_colors['Healthy']}
    _y -= 0.04
    for _group, _label in autoimmune_groups.items():
        _ax.text(_column_x[_group], _y, _label, ha='center', va='center', fontsize=note_size, color=_box_colors[_group])
    _y -= 0.08
    for _row, _cohort in enumerate(autoimmune_cohorts):
        _row_y = _y - (_row + 0.5) * _row_height
        _ax.text(_column_x['SLE'] - _cell_width / 2 - 0.04, _row_y, cohort_labels[_cohort], ha='right', va='center',
                 fontsize=body_size)
        _present = [_g for _g in autoimmune_groups if autoimmune_counts.loc[_cohort, _g] > 0]
        if 'Healthy' not in _present:
            raise ValueError(f'{_cohort} has no healthy donors, so its disease groups have no reference')
        # Every disease group in the row is compared with that row's healthy donors
        _ax.plot([_column_x[_present[0]], _column_x['Healthy']], [_row_y, _row_y], color='0.55', linewidth=0.6,
                 zorder=1)
        for _group in autoimmune_groups:
            _count = autoimmune_counts.loc[_cohort, _group]
            _x = _column_x[_group]
            if _count == 0:
                continue
            _ax.add_patch(FancyBboxPatch((_x - _cell_width / 2, _row_y - _cell_height / 2), _cell_width, _cell_height,
                                         boxstyle=f'round,pad=0,rounding_size={_cell_height / 3}',
                                         facecolor=_group_colors[_group], edgecolor='none', zorder=2))
            _ax.text(_x, _row_y, f'{_count:,}', ha='center', va='center', fontsize=note_size, zorder=3)
    _y -= len(autoimmune_cohorts) * _row_height

    _y = draw_step(_ax, _y - 0.02, "Per gene and cell type, each group vs\nits own cohort's controls")
    _y = draw_cohort_boxes(_ax, _y - 0.04, autoimmune_box_shifts, autoimmune_meta_shift, _box_colors, 'Healthy',
                           label_right=_column_x['SLE'] - _cell_width / 2, block_titles=autoimmune_groups)
    trim_panel(_fig, _ax, _y)

    _fig.savefig('../figures/main/autoimmune_schematic.pdf', format='pdf', bbox_inches='tight', pad_inches=0.02)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Supplementary figure: burst size and frequency as mean and variability

    The model's two parameters, burst size `b` and burst frequency `k`, and the two coordinates the paper reports, `log_mu = log(b) + log(k)` and `v = log(b) - log(k)`, are the same plane rotated by 45°. The two diagonals split it into four regions, each named by the parameter that dominates there and what that does to mean and variability. Nothing here is data.
    """)
    return


@app.cell
def _(nbu, plt):
    # [[sec:schematics.burst-coordinates]] Supplementary: log b and log k rotated into log mu and v
    # (region corners, colour, label); the diagonals through the centre bound each region
    _regions = [
        ([(-1, 1), (1, 1)], '#fff2cc', 'Frequent bursts:\nHigh mean, low\nvariability', (0, 0.6)),
        ([(1, 1), (1, -1)], '#d5e8d4', 'Large bursts:\nHigh mean,\nhigh variability', (0.6, 0)),
        ([(1, -1), (-1, -1)], '#f8cecc', 'Infrequent bursts:\nLow mean, high\nvariability', (0, -0.6)),
        ([(-1, -1), (-1, 1)], '#dae8fc', 'Small bursts:\nLow mean, low\nvariability', (-0.6, 0)),
    ]
    _label_box = dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='black', linewidth=0.6)
    # The rotated axes stop short of the corners, leaving room for their names
    _arrow_reach = 0.68
    with plt.rc_context(nbu.PANEL_RC):
        _fig, _ax = plt.subplots(figsize=(3.2, 3.2), layout='constrained')
        for _corners, _color, _label, _label_at in _regions:
            _ax.fill(*zip((0, 0), *_corners), color=_color, linewidth=0)
            _ax.text(*_label_at, _label, ha='center', va='center', bbox=_label_box, linespacing=1.3)
        for _direction, _name, _rotation in [((1, 1), 'log μ', 45), ((1, -1), 'v', -45)]:
            _ax.annotate('', xy=(_arrow_reach * _direction[0], _arrow_reach * _direction[1]),
                         xytext=(-_arrow_reach * _direction[0], -_arrow_reach * _direction[1]),
                         arrowprops=dict(arrowstyle='<|-|>', color='k', linewidth=0.9, mutation_scale=7))
            _ax.text(0.8 * _direction[0], 0.8 * _direction[1], _name, rotation=_rotation, ha='center', va='center',
                     bbox=dict(boxstyle='square,pad=0.25', facecolor='white', edgecolor='none'))
        _ax.set_xlim(-1, 1)
        _ax.set_ylim(-1, 1)
        _ax.set_aspect('equal')
        _ax.set_xticks([])
        _ax.set_yticks([])
        _ax.set_xlabel('Burst size (log b)')
        _ax.set_ylabel('Burst frequency (log k)')
        _ax.spines[['top', 'right']].set_visible(False)
        _fig.savefig('../figures/supplementary/burst_coordinates.pdf', transparent=True)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Figure 4f: how decanalized antigen presentation could matter

    An illustration of the hypothesis the autoimmune Results put forward, not a result. If a T cell is activated when the density of peptide–MHC on a presenting cell crosses a threshold, then widening the spread of that density across cells, at the same mean, raises the share of cells above the threshold. Both curves are normal densities with one mean; the shaded tail areas are computed from them. The threshold and the two spreads are arbitrary.
    """)
    return


@app.cell
def _(np):
    # Arbitrary units: one shared mean, the healthy spread as the unit, and a threshold
    # far enough into the healthy tail that few healthy cells cross it
    presentation_mean = 0.0
    presentation_spreads = {'Healthy': 1.0, 'Autoimmune': 1.8}
    activation_threshold = 2.5
    presentation_grid = np.linspace(-6, 6, 1201)
    presentation_density = {
        _group: np.exp(-0.5 * ((presentation_grid - presentation_mean) / _spread) ** 2) / (_spread * np.sqrt(2 * np.pi))
        for _group, _spread in presentation_spreads.items()
    }
    _step = presentation_grid[1] - presentation_grid[0]
    fraction_above_threshold = {_group: float(_density[presentation_grid > activation_threshold].sum() * _step)
                                for _group, _density in presentation_density.items()}
    fraction_above_threshold
    return activation_threshold, presentation_density, presentation_grid


@app.cell
def _(
    activation_threshold,
    cohort_colors,
    nbu,
    plt,
    presentation_density,
    presentation_grid,
):
    # [[sec:schematics.decanalization]] Figure 4f: wider antigen presentation at one mean puts more cells over an activation threshold
    _labels = {'Healthy': 'Healthy', 'Autoimmune': 'Autoimmune\n(more variable)'}
    # Drawn on the analysis panels' grid rather than trimmed like panel (a), so it matches
    # the height of panel (e) beside it
    with plt.rc_context(nbu.PANEL_RC):
        _fig, _ax = plt.subplots(figsize=(nbu.panel_width(1), 1.8), layout='constrained')
        _above = presentation_grid > activation_threshold
        for _group, _density in presentation_density.items():
            _color = cohort_colors[_group]
            _ax.plot(presentation_grid, _density, color=_color, linewidth=1, label=_labels[_group])
            _ax.fill_between(presentation_grid[_above], _density[_above], color=_color, alpha=0.35, linewidth=0)
        _ax.axvline(activation_threshold, color='k', linewidth=0.8)
        _top = max(_density.max() for _density in presentation_density.values())
        _ax.text(activation_threshold + 0.15, 1.04 * _top, 'T cell\nactivation\nthreshold', ha='left', va='top')
        _ax.set_xlim(presentation_grid[0], presentation_grid[-1])
        _ax.set_ylim(0, 1.25 * _top)
        _ax.set_xticks([])
        _ax.set_yticks([])
        _ax.set_xlabel('Peptide–MHC density on a presenting cell')
        _ax.set_ylabel('Share of presenting cells')
        _ax.spines[['top', 'right']].set_visible(False)
        # Left of centre, where both curves are near zero, clear of the labels along the top
        _ax.legend(loc='upper left', bbox_to_anchor=(0, 0.92), frameon=False, handlelength=1.2)
        _fig.savefig('../figures/main/decanalization_threshold.pdf', transparent=True)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Figure 6a: disease signatures written in knockdown effects

    Each disease signature is one change in `v` per gene in CD4 T cells, and 09 fits it by least squares as a weighted sum of the knockdowns' effects on the same genes, one weight per knockdown. The panel reads top to bottom: the two comparisons that give a change in `v`, the fit, and the weights it returns. Significance comes from refitting on signatures built with shuffled disease labels, not from the fit, and is left to the caption.

    Only the counts are data. The small matrix and the weights are synthetic, and the signature beside the matrix is computed from them, so the picture is a sum that actually holds. The two heavily weighted columns are built from one shared pattern, one following it and one mirroring it, and the genes are sorted by the signature, so a reader can see that a large positive weight means a knockdown that looks like the disease and a large negative one a knockdown that looks like its reverse. Those two take the colours panels b and c box a knockdown in (`nbu.KNOCKDOWN_MATCH_COLORS`). The share of cells at zero is at least the share of the pruned basis that 09 filled with the null value.
    """)
    return


@app.cell
def _(basis_unmeasured_percent, np):
    # Its own generator, so these draws do not depend on whether the other synthetic cell ran first
    _rng = np.random.default_rng(6)
    _n_genes, _n_knockdowns = 8, 13
    example_basis = _rng.normal(0, 0.7, (_n_genes, _n_knockdowns))
    # Links never measured enter 09's fit as the null value, so they are drawn as no change
    example_basis[_rng.random(example_basis.shape) < basis_unmeasured_percent / 100] = 0
    # Most knockdowns contribute little; one resembles the disease shift and one opposes it.
    # Those two columns are built from one shared pattern (and fully measured), so the
    # picture shows what a large weight means: a column that looks like the signature, or
    # like its mirror image
    _mimic, _oppose = 3, 9
    # Half the genes up and half down, none near zero, so the match is visible in every row
    _disease_pattern = np.array([1.8, 1.5, 1.1, 0.7, -0.7, -1.1, -1.5, -1.8])
    example_basis[:, _mimic] = _disease_pattern + _rng.normal(0, 0.25, _n_genes)
    example_basis[:, _oppose] = -_disease_pattern + _rng.normal(0, 0.25, _n_genes)
    example_weights = _rng.normal(0, 0.15, _n_knockdowns)
    example_weights[[_mimic, _oppose]] = [0.9, -0.7]
    example_signature = example_basis @ example_weights
    # Genes in order of their disease shift: the order carries no meaning in the fit, but it
    # turns the two matching columns into gradients a reader can compare by eye
    _gene_order = np.argsort(-example_signature)
    example_basis, example_signature = example_basis[_gene_order], example_signature[_gene_order]
    return example_basis, example_signature, example_weights


@app.cell
def _(
    Rectangle,
    arrow_color,
    basis_genes,
    basis_knockdowns,
    body_size,
    cohort_colors,
    draw_arrow,
    example_basis,
    example_signature,
    example_weights,
    line_height,
    nbu,
    new_panel,
    note_size,
    np,
    plt,
    signature_counts,
    tint,
    trim_panel,
):
    # [[sec:schematics.regulators]] Figure 6a: the CD4 disease signatures and the knockdown basis they are fit on
    # Wider than the other (a) panels, with 09's panels b and c narrowed to match, so the
    # example matrix is large enough to read: 2.65 + 2 x 1.65 + two 0.25 in gaps fills the
    # 6.5 in text width once savefig adds its padding.
    _width = 2.65
    _fig, _ax, _y = new_panel(width=_width)

    # Horizontal layout of the fit, which the two inputs above it are placed over
    _cell = 0.115
    _n_genes, _n_knockdowns = example_basis.shape
    _signature_x, _matrix_left = 0.32, 0.72
    _matrix_right = _matrix_left + _n_knockdowns * _cell

    # The two inputs side by side: each is a change in v against its own reference
    _input_top, _input_height = _y, 0.34
    _input_bottom = _input_top - line_height - 0.04 - _input_height
    _disease_left, _disease_right = 0.02, 1.24
    _library_left, _library_right = 1.5, _width - 0.02
    _disease_center = (_disease_left + _disease_right) / 2
    _library_center = (_library_left + _library_right) / 2
    for _x, _text in [(_disease_center, 'Patients vs controls'), (_library_center, 'Knockdown vs all others')]:
        _ax.text(_x, _input_top, _text, ha='center', va='top', fontsize=body_size, fontweight='bold')

    # Donors per signature: patients then controls in one bar, both arms on one scale
    _bar_left, _row_height = 0.54, _input_height / len(signature_counts)
    _scale = (_disease_right - _bar_left) / signature_counts.sum(axis=1).max()
    for _row, (_arm, _counts) in enumerate(signature_counts.iterrows()):
        _row_y = _input_bottom + _input_height - (_row + 0.5) * _row_height
        _ax.text(_bar_left - 0.04, _row_y, _arm, ha='right', va='center', fontsize=body_size)
        _bar_x = _bar_left
        for _column, _color in [('patients', tint(cohort_colors[_arm], 0.55)),
                                ('controls', tint(cohort_colors['Healthy'], 0.3))]:
            _length = _counts[_column] * _scale
            _ax.add_patch(Rectangle((_bar_x, _row_y - 0.4 * _row_height), _length, 0.8 * _row_height,
                                    facecolor=_color, edgecolor='white', linewidth=0.5))
            _ax.text(_bar_x + _length / 2, _row_y - 0.003, f'{_counts[_column]:,}', ha='center', va='center',
                     fontsize=note_size)
            _bar_x += _length

    # One gene's v across the library, and where one knockdown falls in it, as in Figure 3a
    _library_color = cohort_colors['Healthy']
    _library_z = np.linspace(-3, 3, 100)
    _library_x = _library_center + _library_z / 3 * 0.45
    _ax.fill_between(_library_x, _input_bottom, _input_bottom + 0.9 * _input_height * np.exp(-_library_z ** 2 / 2),
                     facecolor=tint(_library_color, 0.3), edgecolor='none')
    _ax.plot(_library_x[[0, -1]], [_input_bottom, _input_bottom], color=arrow_color, linewidth=0.6)
    _knockdown_x = _library_center + 0.28
    _ax.plot([_library_center, _library_center], [_input_bottom, _input_bottom + 0.9 * _input_height],
             color='white', linewidth=0.7)
    _ax.plot([_knockdown_x, _knockdown_x], [_input_bottom, _input_bottom + 0.75 * _input_height],
             color=arrow_color, linewidth=1)
    draw_arrow(_ax, (_library_center, _input_bottom + 0.35 * _input_height),
               (_knockdown_x - 0.01, _input_bottom + 0.35 * _input_height))

    # Each input leads to its side of the fit
    _matrix_top = _input_bottom - 0.35
    _matrix_bottom = _matrix_top - _n_genes * _cell
    _signature_center, _matrix_center = _signature_x + _cell / 2, (_matrix_left + _matrix_right) / 2
    _ax.text(_signature_center, _matrix_top + 0.03, 'Disease', ha='center', va='bottom', fontsize=body_size)
    _ax.text(_matrix_center, _matrix_top + 0.03, f'{basis_knockdowns:,} knockdowns', ha='center', va='bottom',
             fontsize=body_size)
    for _x in (_signature_center, _library_center):
        draw_arrow(_ax, (_x, _input_bottom - 0.04), (_x, _matrix_top + 0.15))
    _ax.text(_signature_x - 0.05, (_matrix_top + _matrix_bottom) / 2, f'{basis_genes:,} genes', ha='right',
             va='center', rotation=90, fontsize=body_size)

    # signature ≈ basis × weights. Red raises v and blue lowers it; the map's darkest ends
    # are left out so no cell prints near black.
    _value_limit = 2.5
    _cmap_range = (0.08, 0.92)
    _shade = lambda _fraction: plt.cm.RdBu_r(_cmap_range[0] + (_cmap_range[1] - _cmap_range[0]) * _fraction)
    _shade_value = lambda _value: _shade(np.clip((_value + _value_limit) / (2 * _value_limit), 0, 1))
    for _i in range(_n_genes):
        _cell_y = _matrix_top - (_i + 1) * _cell
        _row_cells = [(_signature_x, example_signature[_i])]
        _row_cells += [(_matrix_left + _j * _cell, _value) for _j, _value in enumerate(example_basis[_i])]
        for _cell_x, _value in _row_cells:
            _ax.add_patch(Rectangle((_cell_x, _cell_y), _cell, _cell, facecolor=_shade_value(_value),
                                    edgecolor='white', linewidth=0.5))
    _ax.text((_signature_x + _cell + _matrix_left) / 2, (_matrix_top + _matrix_bottom) / 2, '≈', ha='center',
             va='center', fontsize=9, color='0.25')

    # The fit's output: a weight under each knockdown's column
    _weight_height = 0.16
    _weight_base = _matrix_bottom - _weight_height - 0.03
    _weight_scale = _weight_height / np.abs(example_weights).max()
    _large_weight = np.abs(example_weights) > 0.5 * np.abs(example_weights).max()
    _label_y = _weight_base - _weight_height - 0.02
    for _j, _weight in enumerate(example_weights):
        _column_x = _matrix_left + _j * _cell
        _match = 'mimics' if _weight > 0 else 'opposes'
        _color = nbu.KNOCKDOWN_MATCH_COLORS[_match] if _large_weight[_j] else '0.75'
        _ax.add_patch(Rectangle((_column_x + 0.15 * _cell, _weight_base), 0.7 * _cell, _weight * _weight_scale,
                                facecolor=_color, edgecolor='none'))
        if _large_weight[_j]:
            # Outline the knockdown's column, so the weight reads as scaling that column of effects
            _ax.add_patch(Rectangle((_column_x, _matrix_bottom), _cell, _n_genes * _cell, facecolor='none',
                                    edgecolor=_color, linewidth=1.3, joinstyle='round', zorder=3))
            _ax.text(_column_x + _cell / 2, _label_y, f'{_match.capitalize()}\ndisease', ha='center', va='top',
                     fontsize=body_size, fontweight='bold', color=_color)
    _ax.plot([_matrix_left, _matrix_right], [_weight_base, _weight_base], color='0.45', linewidth=0.5)
    _ax.text(_matrix_left - 0.05, _weight_base, '× weight per\nknockdown', ha='right', va='center',
             fontsize=body_size)

    # Colour key for the signature and the matrix: a thin strip, lower to higher v
    _key_x, _key_width, _key_steps = _matrix_right + 0.07, 0.04, 48
    _key_height = _n_genes * _cell
    for _k in range(_key_steps):
        # Each step runs to the top of the strip and the next covers it, so no seams show
        _step_y = _k * _key_height / _key_steps
        _ax.add_patch(Rectangle((_key_x, _matrix_bottom + _step_y), _key_width, _key_height - _step_y,
                                facecolor=_shade((_k + 0.5) / _key_steps), edgecolor='none'))
    for _key_y, _label, _va in [(_matrix_top, 'v up', 'top'), (_matrix_bottom, 'v down', 'bottom')]:
        _ax.text(_key_x + _key_width + 0.02, _key_y, _label, ha='left', va=_va, fontsize=note_size, color='0.25')
    # ~2.4 in tall once saved, which panels b and c in 09 match
    trim_panel(_fig, _ax, _label_y - 1.9 * line_height)

    _fig.savefig('../figures/main/regulators_schematic.pdf', format='pdf', bbox_inches='tight', pad_inches=0.02)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Figure 7: what a change in variability could do to a population of cells

    Three illustrations of the Discussion's argument, not results. Panels a and b draw 20 cells per group at evenly spaced quantiles of a normal density of log expression, so the count of cells past a threshold is the model's and not a lucky draw. Low variability is blue and high variability red, where variability is `v = log(burst size) - log(burst frequency)`; a filled cell is past a threshold, into the disease state (b) or into responding (a, c), and an open one is not. The spreads, the thresholds and the signal strengths are arbitrary.
    """)
    return


@app.cell
def _(np):
    cells_per_group = 20
    # Standard normal quantiles at the midpoints of equal-probability bins, read off a
    # numerical CDF
    _grid = np.linspace(-5, 5, 10001)
    _cdf = np.cumsum(np.exp(-0.5 * _grid ** 2))
    _cdf /= _cdf[-1]
    cell_quantiles = np.interp((np.arange(cells_per_group) + 0.5) / cells_per_group, _cdf, _grid)

    def normal_cdf(z):
        return np.interp(z, _grid, _cdf)

    def swarm_offsets(positions, candidates, diameter, base=None):
        '''Offset each dot by the first candidate that clears the dots already placed.

        All lengths are in inches. `base` is the height each dot's offset is measured
        from, zero for all when not given. Dots nearest the middle are placed first.
        '''
        base = np.zeros_like(positions) if base is None else base
        offsets = np.full(len(positions), np.nan)
        for _i in np.argsort(np.abs(positions - np.median(positions))):
            _placed = ~np.isnan(offsets)
            for _candidate in candidates:
                _gap = np.hypot(positions[_placed] - positions[_i],
                                base[_placed] + offsets[_placed] - base[_i] - _candidate)
                if (_gap >= diameter).all():
                    offsets[_i] = _candidate
                    break
            else:
                raise ValueError('No candidate offset clears the dots already placed; widen the candidates.')
        return offsets

    # The two ends of the coolwarm map the paper's change-in-v panels use
    variability_colors = {'low': '#3b4cc0', 'high': '#b40426'}
    return cell_quantiles, normal_cdf, swarm_offsets, variability_colors


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Figure 7b: decanalization as a loss of buffering

    Each cell sits in a valley whose walls push its expression of a gene back to the shared mean. The valley is the quadratic potential that has the drawn normal density as its stationary distribution, so a shallower valley and a wider spread of cells are one change, not two. The mean is the same in both states. The disease state lies on both sides of the mean because the panel stands for any buffered gene: too little expression is the case the Discussion makes for respiration genes in aging, too much the case Figure 4f makes for antigen presentation.
    """)
    return


@app.cell
def _(cell_quantiles, nbu, np, plt, swarm_offsets, variability_colors):
    # [[sec:schematics.buffering-loss]] Figure 7b: weaker buffering at one mean puts more cells in a disease state
    _states = [('Canalized', 'Strong\nbuffering', 0.42, variability_colors['low']),
               ('Decanalized', 'Buffering\neroded', 1.1, variability_colors['high'])]
    # A cell further than this from the mean, on either side, is in the disease state
    _disease_limit = 1.1
    _x_limit = 2.9
    _width, _height = nbu.panel_width(1), 2.3
    _axis_left, _axis_width, _axis_height = 0.05, _width - 0.1, 0.92
    _axis_bottoms = [1.24, 0.2]
    _inches_per_unit = _axis_width / (2 * _x_limit)
    _dot = 0.062
    # Height of the valley wall, in inches, one unit of potential above its floor
    _wall_scale = 0.11
    _wall_top = 0.6
    _grid = np.linspace(-_x_limit, _x_limit, 801)
    with plt.rc_context(nbu.PANEL_RC):
        _fig = plt.figure(figsize=(_width, _height))
        for (_state, _note, _spread, _color), _bottom in zip(_states, _axis_bottoms):
            _ax = _fig.add_axes([_axis_left / _width, _bottom / _height, _axis_width / _width, _axis_height / _height])
            _wall = _wall_scale * 0.5 * (_grid / _spread) ** 2
            _inside = _wall <= _wall_top
            _ax.plot(_grid[_inside], _wall[_inside], color='0.45', linewidth=1)

            _cells = _spread * cell_quantiles
            _floor = _wall_scale * 0.5 * (_cells / _spread) ** 2 + 0.6 * _dot
            _heights = _floor + swarm_offsets(_cells * _inches_per_unit, np.arange(0, 0.8, 0.004), _dot, _floor)
            _diseased = np.abs(_cells) > _disease_limit
            _ax.scatter(_cells, _heights, s=(_dot * 72 * 0.86) ** 2, linewidth=0.6, edgecolor=_color,
                        facecolor=[_color if _is_diseased else 'white' for _is_diseased in _diseased], zorder=3)

            for _side in (-1, 1):
                _ax.axvspan(_side * _disease_limit, _side * _x_limit, color='0.92', linewidth=0, zorder=-1)
                _ax.axvline(_side * _disease_limit, color='k', linewidth=0.8, zorder=1)
                if _state == 'Canalized':
                    _ax.text(_side * (_disease_limit + _x_limit) / 2, _axis_height + 0.02, 'Disease state',
                             ha='center', va='bottom')
            _ax.text(-_x_limit + 0.1, _axis_height - 0.04, _state, ha='left', va='top', fontsize=6.5, fontweight='bold', color=_color)
            _ax.text(-_x_limit + 0.1, _axis_height - 0.16, _note, ha='left', va='top', color=_color)
            # Centred, since the count covers both disease regions
            _ax.text(0, _axis_height - 0.04, f'{_diseased.sum()} of {len(_cells)} cells\nin disease state', ha='center', va='top')
            _ax.set_xlim(-_x_limit, _x_limit)
            _ax.set_ylim(0, _axis_height)
            _ax.set_xticks([])
            _ax.set_yticks([])
            _ax.spines['left'].set_visible(False)
        _ax.set_xlabel('Gene expression in a cell')
        _fig.savefig('../figures/main/buffering_loss.pdf', transparent=True)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Figure 7a: variability sets how a population answers a signal

    A signal raises a gene's mean expression, and a cell responds once its expression passes a threshold. The two genes have the same mean at every signal strength. When cells are alike they cross together, so the population is a switch; when they differ, the share responding climbs gradually. The curves are the normal probability of lying above the threshold.
    """)
    return


@app.cell
def _(
    cell_quantiles,
    nbu,
    normal_cdf,
    np,
    plt,
    swarm_offsets,
    variability_colors,
):
    # [[sec:schematics.response-threshold]] Figure 7a: with one mean and one threshold, a uniform gene switches the population and a variable gene grades it
    _genes = [('Uniform gene', 0.25, variability_colors['low']), ('Variable gene', 1.0, variability_colors['high'])]
    # Mean expression relative to the threshold at each signal strength, symmetric about it
    _signals = np.array([-1.5, -0.5, 0.5, 1.5])
    _x_limit, _y_limit = 2.3, 3.7
    _width, _height = nbu.panel_width(2), 2.3
    _axis_width, _axis_height, _axis_bottom = 1.17, 1.78, 0.33
    _axis_lefts = [0.18, 1.5, 3.05]
    _dot = 0.045
    # Outward from the column's centre, trying both sides at each distance
    _sideways = np.ravel([[_step, -_step] for _step in np.arange(0, 0.2, 0.002)])
    with plt.rc_context(nbu.PANEL_RC):
        _fig = plt.figure(figsize=(_width, _height))
        _axes = [_fig.add_axes([_left / _width, _axis_bottom / _height, _axis_width / _width, _axis_height / _height])
                 for _left in _axis_lefts]
        for _ax, (_gene, _spread, _color) in zip(_axes, _genes):
            for _signal in _signals:
                _cells = _signal + _spread * cell_quantiles
                _offsets = swarm_offsets(_cells * _axis_height / (2 * _y_limit), _sideways, _dot)
                _offsets -= (_offsets.min() + _offsets.max()) / 2
                _ax.scatter(_signal + _offsets * 2 * _x_limit / _axis_width, _cells, s=(_dot * 72 * 0.84) ** 2,
                            linewidth=0.5, edgecolor=_color, zorder=3,
                            facecolor=[_color if _cell > 0 else 'white' for _cell in _cells])
            _ax.axhline(0, color='k', linewidth=0.8)
            _mean_line, = _ax.plot(_signals, _signals, color='0.45', linewidth=0.6, linestyle=(0, (3, 2)), zorder=1)
            _ax.set_ylim(-_y_limit, _y_limit)
            _ax.set_yticks([])
            _ax.set_title(_gene, color=_color, fontweight='bold')
        _axes[0].set_ylabel('Expression in a cell')
        _axes[0].text(-_x_limit + 0.08, 0.1, 'Response\nthreshold', ha='left', va='bottom')
        # Both keys sit in the corners the uniform gene's cells leave empty
        _responds, _does_not = [
            _axes[0].scatter([], [], s=(_dot * 72 * 0.84) ** 2, linewidth=0.5, edgecolor='0.3', facecolor=_face)
            for _face in ('0.3', 'white')
        ]
        _axes[0].add_artist(_axes[0].legend([_responds, _does_not], ['Responds', 'Does not'], loc='upper left'))
        _axes[0].legend([_mean_line], ['Mean, same in\nboth genes'], loc='lower right')

        _curve_ax = _axes[2]
        _grid = np.linspace(-_x_limit, _x_limit, 401)
        for _gene, _spread, _color in _genes:
            _curve_ax.plot(_grid, 100 * normal_cdf(_grid / _spread), color=_color, linewidth=1.2)
        _curve_ax.set_ylim(0, 100)
        _curve_ax.set_yticks([0, 50, 100])
        _curve_ax.set_ylabel('Cells responding (%)')
        _curve_ax.set_title('Population response')
        _curve_ax.text(0.05, 85, 'Switch', color=variability_colors['low'], ha='right', va='center')
        _curve_ax.text(0.65, 62, 'Graded', color=variability_colors['high'], ha='left', va='center')

        for _ax in _axes:
            _ax.set_xlim(-_x_limit, _x_limit)
            _ax.set_xticks(_signals[[0, -1]], ['Weak', 'Strong'])
            _ax.tick_params(axis='x', length=0)
            _ax.set_xlabel('Activation signal')
        _fig.savefig('../figures/main/response_threshold.pdf', transparent=True)
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Figure 7c: two scientists, one measurement, opposite conclusions

    A cytokine in T cells in health and disease, drawn with the same mean protein level and different variability, in three parts: two columns, one per scientist, and the cells behind them. The columns run downwards so that neither scientist lines up with one condition's distribution. Both scientists run flow cytometry. In the left column one compares the mean fluorescence intensity and finds no difference; in the middle column the other compares the share of positive cells and finds one. On the right are the two distributions across cells that both graphs' bar heights are computed from. The example is invented, so it names no protein or disease, and the error bars are set by hand. The mean is the arithmetic mean; a median or geometric mean, which flow cytometry also reports as "MFI", would be lower in the variable condition. The scientists and the instrument are from NIH BioArt Source (public domain; `data/bioart/README.md`); the lecturing scientist is recoloured to match the pipetting one.
    """)
    return


@app.cell
def _(fitz, np, re):
    def art_bounds(page):
        '''The part of an illustration's page that is drawn on, as a rectangle in page points.'''
        _zoom = 2
        _pixels = page.get_pixmap(matrix=fitz.Matrix(_zoom, _zoom), alpha=True)
        _opacity = np.frombuffer(_pixels.samples, np.uint8).reshape(_pixels.height, _pixels.width, _pixels.n)[..., -1]
        _rows, _columns = np.flatnonzero(_opacity.any(axis=1)), np.flatnonzero(_opacity.any(axis=0))
        return fitz.Rect(_columns[0], _rows[0], _columns[-1] + 1, _rows[-1] + 1) / _zoom

    # The two scientists come from different BioArt series. These are the lecturing scientist's colours, each with the colour the
    # pipetting scientist's drawing uses for the same thing, so that both print in one flat style
    _line, _hair, _hair_light, _skin, _coat = '#002434', '#6d6a5f', '#bab5a4', '#e2dbc3', '#ffffff'
    lecturing_recolor = {
        '#332e1f': _line, '#57524e': _line, '#484541': _line, '#79564d': _line,
        '#2d2a27': _hair, '#a7a09f': _hair_light,
        '#e3baa1': _skin, '#ba9a84': _skin, '#fcd0bf': _skin, '#f2d8c7': _skin, '#ebb09f': _skin, '#af7c6f': _skin,
        '#d6d2d2': _coat, '#bfbbbb': _coat, '#ffffff': _coat,
    }

    def recolor_art(illustration, recolor):
        '''Replace every fill colour of an open one-page illustration, in memory. A colour missing from `recolor` raises.'''
        def _swap(fill):
            _old = '#' + ''.join(f'{round(255 * float(_channel)):02x}' for _channel in fill.groups())
            return ' '.join(f'{int(recolor[_old][_start:_start + 2], 16) / 255:.4f}' for _start in (1, 3, 5)) + ' rg'

        _page = illustration[0]
        _drawing = re.sub(r'([\d.]+) ([\d.]+) ([\d.]+) rg\b', _swap, _page.read_contents().decode())
        illustration.update_stream(_page.get_contents()[0], _drawing.encode())

    return art_bounds, lecturing_recolor, recolor_art


@app.cell
def _(np, stats):
    # Protein across cells is gamma distributed, as bursting predicts: the shape is the burst frequency, so at one mean
    # a lower shape is more variability. Protein is in arbitrary units
    _mean, _burst_frequency = 5, {'Healthy': 12, 'Disease': 1.5}
    # Placed so that a few cells of the uniform condition pass it
    flow_gate = 8
    condition_expression = {_name: stats.gamma(_shape, scale=_mean / _shape) for _name, _shape in _burst_frequency.items()}
    condition_means = {_name: _cells.mean() for _name, _cells in condition_expression.items()}
    condition_positive = {_name: 100 * _cells.sf(flow_gate) for _name, _cells in condition_expression.items()}
    if not np.isclose(condition_means['Healthy'], condition_means['Disease']):
        raise ValueError(f'The paradox needs one mean expression, got {condition_means}')
    condition_means, condition_positive
    return condition_expression, condition_means, condition_positive, flow_gate


@app.cell
def _(
    FancyBboxPatch,
    Polygon,
    Rectangle,
    art_bounds,
    condition_expression,
    condition_means,
    condition_positive,
    fitz,
    flow_gate,
    lecturing_recolor,
    mo,
    nbu,
    np,
    plt,
    recolor_art,
):
    # [[sec:schematics.readouts]] Figure 7c: at one mean, comparing the mean and the share of positive cells of one flow cytometry measurement gives opposite answers
    _width, _height = nbu.panel_width(3), 2.25
    # Pink and orange name the two conditions; blue and red stay reserved for low and high v in the other panels
    _colors = {'Healthy': '#cf3a8c', 'Disease': '#e88a12'}
    # One column per scientist, read downwards: its centre, how they read the measurement, the graph's axis label, the value per
    # condition, an illustrative error bar (half-length, same units), the axis maximum and what the scientist concludes
    _tracks = [
        (0.9, 'Measuring mean intensity', 'Cytokine intensity', condition_means, {'Healthy': 0.4, 'Disease': 0.6}, 7, 'Same cytokine response!'),
        (2.72, 'Measuring % of cells positive', '% cytokine$^+$ cells', condition_positive, {'Healthy': 1.2, 'Disease': 3}, 26, 'Stronger cytokine response!'),
    ]
    _people_floor, _graph_base = 1.04, 0.2
    # (file, part of its page in points or None for all of it, centre x, bottom y, height), placed on the saved panel below
    _art = [
        ('scientist_lecturing', (180, 126, 340, 363), _tracks[0][0] - 0.28, _people_floor, 0.6),
        ('flow_cytometer', None, _tracks[0][0] + 0.45, _people_floor, 0.4),
        ('scientist_pipetting', (96, 128, 423, 369), _tracks[1][0] - 0.28, _people_floor, 0.6),
        ('flow_cytometer', None, _tracks[1][0] + 0.45, _people_floor, 0.4),
    ]
    _bar_width, _bar_height = 0.28, 0.62
    # The cells: left end of the expression axis, inches per expression unit, inches per unit of density,
    # the highest expression shown and each condition's baseline
    _axis_left, _unit, _density_height, _most = 4.0, 0.14, 2.1, 17
    _baselines = {'Healthy': 1.28, 'Disease': 0.35}
    _notes = {'Healthy': 'Low variability', 'Disease': 'High variability'}
    with plt.rc_context(nbu.PANEL_RC):
        _fig = plt.figure(figsize=(_width, _height))
        # One axis whose unit is an inch, so every part is placed in print units
        _ax = _fig.add_axes([0, 0, 1, 1])
        _ax.set_xlim(0, _width)
        _ax.set_ylim(0, _height)
        _ax.axis('off')

        for _middle, _method, _label, _values, _errors, _limit, _conclusion in _tracks:
            _ax.text(_middle, 2.1, _method, ha='center', va='bottom', fontsize=6.5, fontweight='bold')
            # Speech bubble; its tail covers the bubble's edge, so only the tail's two sides are outlined
            _ax.add_patch(FancyBboxPatch((_middle - 0.78, 1.8), 1.56, 0.22, boxstyle='round,pad=0,rounding_size=0.08',
                                         facecolor='white', edgecolor='0.3', linewidth=0.9))
            _tail = [(_middle - 0.2, 1.81), (_middle - 0.24, 1.68), (_middle - 0.08, 1.81)]
            _ax.add_patch(Polygon(_tail, facecolor='white', linewidth=0, zorder=2))
            _ax.plot(*zip(*_tail), color='0.3', linewidth=0.9, zorder=2.1)
            _ax.text(_middle, 1.905, _conclusion, ha='center', va='center', fontsize=6.5, fontweight='bold', zorder=3)
            # The graph this scientist looks at
            _base, _bar_left = _graph_base, _middle - 0.45
            _ax.plot([_bar_left] * 2 + [_bar_left + 0.96], [_base + _bar_height, _base, _base], color='0.3', linewidth=0.8)
            _ax.text(_bar_left - 0.06, _base + _bar_height / 2, _label, ha='right', va='center', rotation=90)
            for _position, (_name, _value) in enumerate(_values.items()):
                _center = _bar_left + 0.25 + 0.46 * _position
                _top = _base + _bar_height * _value / _limit
                _ax.add_patch(Rectangle((_center - _bar_width / 2, _base), _bar_width, _top - _base, facecolor=_colors[_name]))
                _ax.errorbar(_center, _top, yerr=_bar_height * _errors[_name] / _limit, color='k', linewidth=0.8, capsize=2.5, capthick=0.8)
                _ax.text(_center, _base - 0.03, _name, ha='center', va='top', fontsize=6.5, fontweight='bold', color=_colors[_name])

        def _x_of(expression):
            return _axis_left + _unit * np.asarray(expression)

        _ax.plot([3.7, 3.7], [0.08, 2.18], color='0.8', linewidth=0.8)
        for _name, _base in _baselines.items():
            _expression = np.linspace(0, _most, 600)
            _outline = _base + _density_height * condition_expression[_name].pdf(_expression)
            # Every cell is shaded lightly, and the cells past the gate solidly
            _ax.fill_between(_x_of(_expression), _base, _outline, color=_colors[_name], alpha=0.18, linewidth=0)
            _past = _expression >= flow_gate
            _ax.fill_between(_x_of(_expression[_past]), _base, _outline[_past], color=_colors[_name], linewidth=0)
            _ax.plot(_x_of(_expression), _outline, color=_colors[_name], linewidth=1.1, zorder=3)
            _ax.plot([_axis_left, _x_of(_most)], [_base, _base], color='0.3', linewidth=0.8, zorder=3)
            _ax.text(_x_of(_most), _base + 0.38, _name, ha='right', va='bottom', fontsize=6.5,
                     fontweight='bold', color=_colors[_name])
            _ax.text(_x_of(_most), _base + 0.36, _notes[_name], ha='right', va='top', color=_colors[_name])

        # One mean and one gate run through both conditions: the first scientist reads one, the second the other
        _bottom, _top = _baselines['Disease'], 2.07
        _ax.plot([_x_of(condition_means['Healthy'])] * 2, [_bottom, _top], color='0.3', linewidth=0.9, linestyle=(0, (3, 2)), zorder=1)
        _ax.text(_x_of(condition_means['Healthy']) + 0.12, _top + 0.02, 'Same mean', ha='right', va='bottom')
        _ax.plot([_x_of(flow_gate)] * 2, [_bottom, _top], color='k', linewidth=0.9, zorder=1)
        _ax.text(_x_of(flow_gate) - 0.12, _top + 0.02, 'Flow gate', ha='left', va='bottom')
        _ax.text(_x_of(_most / 2), _bottom - 0.05, 'Cytokine in a T cell', ha='center', va='top', fontsize=6.5)
        _fig.savefig('../figures/main/readout_comparison.pdf', transparent=True)
        plt.close(_fig)

    # matplotlib cannot place a vector illustration, so the art is laid onto the saved page, as compose_figures.py does
    with open('../figures/main/readout_comparison.pdf', 'rb') as _saved:
        _panel = fitz.open('pdf', _saved.read())
    for _name, _part, _center_x, _floor, _art_height in _art:
        with fitz.open(f'../../data/bioart/{_name}.pdf') as _illustration:
            if _name == 'scientist_lecturing':
                recolor_art(_illustration, lecturing_recolor)
            _bounds = fitz.Rect(_part) if _part else art_bounds(_illustration[0])
            _art_width = _art_height * _bounds.width / _bounds.height
            _left, _upper = _center_x - _art_width / 2, _height - _floor - _art_height
            _slot = fitz.Rect(_left, _upper, _left + _art_width, _upper + _art_height) * 72
            _panel[0].show_pdf_page(_slot, _illustration, 0, clip=_bounds)
    _panel.save('../figures/main/readout_comparison.pdf', garbage=4, deflate=True)
    mo.image(_panel[0].get_pixmap(dpi=200).tobytes('png'))
    return


if __name__ == "__main__":
    app.run()
