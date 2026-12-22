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
    Draws the overview figure: what cell-to-cell variability is, how `v = log(burst size) − log(burst frequency)` is inferred from a single snapshot of a cell population, the four data sources it is measured in, and the comparisons the paper makes with it.

    Panels a, b and d are schematics drawn from the model, not from data. The only measured numbers are the counts in panel c. Capture (binomial thinning of each cell's transcripts by sequencing) is part of every fit, but it is left out of the schematic.
    """)
    return


@app.cell
def _():
    import os

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from matplotlib.colors import LinearSegmentedColormap, to_rgb
    from matplotlib.patches import Circle, ConnectionPatch, Ellipse, FancyBboxPatch, Polygon, Rectangle
    from scipy.stats import nbinom, norm

    import notebook_utils as nbu

    return (
        Circle,
        ConnectionPatch,
        Ellipse,
        FancyBboxPatch,
        LinearSegmentedColormap,
        Polygon,
        Rectangle,
        nbinom,
        nbu,
        norm,
        np,
        os,
        pd,
        plt,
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
    plt.rcParams['font.size'] = 7
    plt.rcParams['axes.linewidth'] = 0.6
    # Embed text as TrueType so the schematic stays editable in a vector editor
    plt.rcParams['pdf.fonttype'] = 42
    return (rng,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Shared constants

    Everything below has the same mean, 10 transcripts per cell. Panel a is a plain schematic of two expression distributions with that mean and different spreads. In panel b both burst regimes have `b * k = 10`, so they share `log_mu = log(b) + log(k)` and differ only in `v`. Under the model, bursts of size `b` arrive at rate `k` and each mRNA degrades at rate 1, giving a steady state of `NegBin(k, 1 / (1 + b))`.
    """)
    return


@app.cell
def _(np, pd, to_rgb):
    mean_expression = 10
    # Panel a: the spread of gene A's expression across one individual's cells. Individual 1's
    # cells are all drawn at the mean, so that population reads as uniform.
    expression_sds = {'Individual 1': 1.5, 'Individual 2': 4}
    uniform_individual = 'Individual 1'
    # Panel b: (burst size b, burst frequency k), keyed by the label each row carries
    trace_regimes = {'Low frequency, large bursts (high v)': (20, 0.5),
                     'High frequency, small bursts (low v)': (1, 10)}

    cell_type_palette = pd.read_csv('../../data/palette/palette.csv', index_col=0)['color'].to_dict()
    # The cluster panel a zooms into. The figure never names it, so the schematic stands for any
    # cell type; it only lends its palette colour to the zoomed cells and every drawing after them.
    highlighted_cell_type = 'Memory CD4 T cell'
    cell_hue = cell_type_palette[highlighted_cell_type]
    cohort_colors = {'Healthy': '#6b6b6b', 'COVID-19': '#41ab5d', 'Autoimmune': '#5c63a2', 'CRISPRi': '#d9822b'}

    def tint(color, weight):
        '''Blend `color` toward white; weight 1 is the colour itself, 0 is white.'''
        return tuple(1 - weight * (1 - np.array(to_rgb(color))))

    return (
        cell_hue,
        cell_type_palette,
        cohort_colors,
        expression_sds,
        highlighted_cell_type,
        mean_expression,
        tint,
        trace_regimes,
        uniform_individual,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Simulated transcription

    Each cell is simulated exactly rather than step by step. Bursts arrive as a Poisson process at rate `k`, each burst makes a geometric number of mRNAs with mean `b`, and each mRNA lives for an exponential time with mean 1. A cell's copy number at time `t` is the number of mRNAs born by `t` minus the number that have died by `t`.
    """)
    return


@app.cell
def _(np):
    # Transcripts made more than this many mRNA lifetimes before t = 0 have all decayed
    # (survival e^-15), so every simulated cell starts at its steady state
    burn_in_lifetimes = 15

    def simulate_cell(burst_size, burst_frequency, duration, rng):
        '''Birth and death times of every mRNA one cell makes in [-burn_in, duration].'''
        _n_bursts = rng.poisson(burst_frequency * (duration + burn_in_lifetimes))
        _burst_times = rng.uniform(-burn_in_lifetimes, duration, _n_bursts)
        # numpy's geometric counts from 1; subtracting 1 gives the mean-b burst whose
        # steady state is NegBin(k, 1 / (1 + b))
        _burst_sizes = rng.geometric(1 / (1 + burst_size), _n_bursts) - 1
        births = np.repeat(_burst_times, _burst_sizes)
        deaths = births + rng.exponential(1.0, births.size)
        return births, deaths

    def mrna_count(births, deaths, times):
        '''Copy number at each of `times`: mRNAs born by then minus mRNAs dead by then.'''
        return (np.searchsorted(np.sort(births), times, side='right')
                - np.searchsorted(np.sort(deaths), times, side='right'))

    def mrna_trajectory(births, deaths, duration):
        '''Exact copy number on [0, duration] as step-plot vertices (draw with where='post').'''
        _events = np.concatenate([births, deaths])
        _times = np.concatenate([[0], np.sort(_events[(_events > 0) & (_events < duration)]), [duration]])
        return _times, mrna_count(births, deaths, _times)

    return mrna_count, mrna_trajectory, simulate_cell


@app.cell
def _(mrna_count, np, rng, simulate_cell, trace_regimes):
    # Window shown in panel b, in mRNA lifetimes
    trace_duration = 15
    # Enough snapshot cells that the histogram is smooth and the moment check below is tight
    n_snapshot_cells = 10_000

    # One cell per regime, followed over time
    trace_cells = {_name: simulate_cell(_b, _k, trace_duration, rng) for _name, (_b, _k) in trace_regimes.items()}
    # A snapshot of many independent cells, each read once at t = 0: what scRNA-seq sees
    snapshot_counts = {
        _name: np.array([mrna_count(*simulate_cell(_b, _k, 0, rng), [0])[0] for _ in range(n_snapshot_cells)])
        for _name, (_b, _k) in trace_regimes.items()
    }
    return snapshot_counts, trace_cells, trace_duration


@app.cell
def _(nbinom, snapshot_counts, trace_regimes):
    # The histogram in panel b claims the snapshot follows NegBin(k, 1 / (1 + b)). A broken
    # simulator (an off-by-one burst size, a wrong degradation rate) would still draw a
    # plausible picture, so check the first two moments against the model. With 10,000
    # cells these tolerances are about four standard errors.
    _mean_tolerance, _variance_tolerance = 0.05, 0.15
    for _name, (_b, _k) in trace_regimes.items():
        _expected_mean, _expected_variance = nbinom.stats(_k, 1 / (1 + _b), moments='mv')
        _counts = snapshot_counts[_name]
        if (abs(_counts.mean() / _expected_mean - 1) > _mean_tolerance
                or abs(_counts.var() / _expected_variance - 1) > _variance_tolerance):
            raise ValueError(
                f'{_name}: simulated snapshot mean {_counts.mean():.2f} / variance {_counts.var():.1f} '
                f'do not match NegBin mean {_expected_mean:.2f} / variance {_expected_variance:.1f}'
            )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Data sources

    Individuals are counted from `v_estimates.parquet` rather than `metadata.csv`, because these are the donors the analyses actually use. Estimation drops samples below the per-(dataset, cell type) cell-count target, so `metadata.csv` counts more.
    """)
    return


@app.cell
def _():
    # The dataset lists of 04, 08 and 07
    healthy_atlases = ['1K1K', 'AIDA', 'CIMA', 'ImmOfAging', 'HIHA']
    covid_cohorts = ['COVID_SC4', 'COVID_Cambridge', 'COVID_COMBAT', 'COVID_ZSFG', 'COVID_Pediatric']
    autoimmune_cohorts = ['SLE_CLUES', 'InflammationAtlas', 'RA_ALTRA', 'SLE_Pediatric']
    # 07 keeps lupus and RA, pools these five InflammationAtlas diagnoses into one
    # other-autoimmune group, and drops the rest (cancers, COPD, asthma). It must stay in
    # step with 07's v_estimates_reg cell.
    autoimmune_diagnoses = ['SLE', 'RA', 'PSA', 'PS', 'CD', 'UC', 'cirrhosis']
    autoimmune_control_labels = ['Healthy', 'Control']
    # The screen condition 05 reports
    screen_condition = 'Rest'
    return (
        autoimmune_cohorts,
        autoimmune_control_labels,
        autoimmune_diagnoses,
        covid_cohorts,
        healthy_atlases,
        screen_condition,
    )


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
def _(
    autoimmune_cohorts,
    autoimmune_control_labels,
    autoimmune_diagnoses,
    covid_cohorts,
    estimated_individuals,
    healthy_atlases,
):
    def count_individuals(datasets, diseases):
        _rows = estimated_individuals.Dataset.isin(datasets) & estimated_individuals.disease.isin(diseases)
        return int(_rows.sum())

    cohort_counts = {
        'healthy_individuals': count_individuals(healthy_atlases, ['Healthy']),
        'covid_patients': count_individuals(covid_cohorts, ['COVID']),
        'covid_controls': count_individuals(covid_cohorts, ['Healthy']),
        'autoimmune_patients': count_individuals(autoimmune_cohorts, autoimmune_diagnoses),
        'autoimmune_controls': count_individuals(autoimmune_cohorts, autoimmune_control_labels),
    }
    cohort_counts
    return (cohort_counts,)


@app.cell
def _(pd, screen_condition):
    _screen = pd.read_parquet('../../data/v_estimates_perturb.parquet', columns=['KO_gene', 'donor', 'stim'])
    _screen = _screen[_screen.stim == screen_condition].drop_duplicates()
    # 05's filter: the non-targeting guides are labelled '<stim>-Healthy'
    _screen = _screen[~_screen.KO_gene.str.contains('Healthy')]
    screen_counts = {'knockdowns': _screen.KO_gene.nunique(), 'donors': _screen.donor.nunique()}
    screen_counts
    return (screen_counts,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Figure layout

    The panels sit where they were sketched: what variability is (a) above how it is inferred (b) on the left, and the data (c) above what is done with it (d) on the right.
    """)
    return


@app.cell
def _(plt):
    # [[sec:overview.figure]] Figure 1: variability, its inference, the data and the comparisons
    overview_fig = plt.figure(figsize=(7.2, 7.6))
    _left, _right = overview_fig.subfigures(1, 2, width_ratios=[1.15, 1], wspace=0)
    sub_a, sub_b = _left.subfigures(2, 1, height_ratios=[0.53, 0.47], hspace=0)
    sub_c, sub_d = _right.subfigures(2, 1, height_ratios=[0.3, 0.7], hspace=0)
    for _letter, _sub in zip('abcd', [sub_a, sub_b, sub_c, sub_d]):
        _sub.text(0.01, 0.99, _letter, fontsize=11, fontweight='bold', ha='left', va='top')
    return overview_fig, sub_a, sub_b, sub_c, sub_d


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Panel a: cell-to-cell variability

    Each individual is a single-cell dataset: a (synthetic) UMAP of their PBMCs, coloured by cell type. The panel zooms into one (unnamed) cell type and shades each of those cells by its expression of gene A. Both individuals have the same mean expression. In individual 1 every cell sits at the mean; in individual 2 the cells are drawn from a wider distribution. Below each, the distribution across cells is drawn as a normal curve: the variable individual's area is shaded with the same map, so a cell's shade can be read off the x-axis, and the uniform individual's is filled flat in its cells' one shade.
    """)
    return


@app.cell
def _(np):
    # Hand-placed cluster centres in a PBMC-like arrangement (T and NK cells in one
    # continent, B cells and monocytes on islands of their own), each type's share of
    # cells, and the angle its cluster is stretched along. The zoomed cluster sits at the
    # bottom centre so the zoom below it runs clear of the other clusters.
    umap_layout = {
        'Naive CD4 T cell': ((-1.2, -0.6), 0.20, 20),
        'Memory CD4 T cell': ((0.3, -1.0), 0.17, -10),
        'Naive CD8 T cell': ((-1.1, 0.8), 0.08, 70),
        'Memory CD8 T cell': ((0.5, 0.6), 0.10, 30),
        'NK cell': ((1.8, 0.2), 0.09, -40),
        'Naive B cell': ((-2.8, 2.0), 0.07, 10),
        'Memory B cell': ((-1.9, 2.6), 0.04, -20),
        'CD14 monocyte': ((2.4, 2.2), 0.20, 60),
        'CD16 monocyte': ((3.4, 1.2), 0.05, 0),
    }
    umap_cells_per_individual = 900
    # Spread of each cluster along and across its long axis, in UMAP units
    _cluster_sds = (0.4, 0.2)

    def fake_umap(rng):
        '''Embedding coordinates and cell type of one individual's cells.'''
        _coords, _types = [], []
        for _cell_type, (_center, _share, _angle) in umap_layout.items():
            _theta = np.deg2rad(_angle)
            _rotation = np.array([[np.cos(_theta), -np.sin(_theta)], [np.sin(_theta), np.cos(_theta)]])
            _n = int(_share * umap_cells_per_individual)
            _coords.append(_center + (rng.normal(0, 1, (_n, 2)) * _cluster_sds) @ _rotation.T)
            _types += [_cell_type] * _n
        return np.vstack(_coords), np.array(_types)

    # Fixed plot limits, from the layout rather than each draw, so both individuals' UMAPs are the same size
    _centers = np.array([_center for _center, _, _ in umap_layout.values()])
    _margin = 3 * _cluster_sds[0]
    umap_limits = (_centers.min(axis=0) - _margin, _centers.max(axis=0) + _margin)
    return fake_umap, umap_limits


@app.cell
def _(
    LinearSegmentedColormap,
    expression_sds,
    mean_expression,
    np,
    tint,
    to_rgb,
):
    _widest_sd = max(expression_sds.values())
    # The curves span three of the wider individual's SDs either side of the mean
    expression_range = (mean_expression - 3 * _widest_sd, mean_expression + 3 * _widest_sd)
    # The colour scale saturates at two of them: the variable individual's cells span most of
    # it, while only its rare extremes reach the two ends
    _shade_range = (mean_expression - 2 * _widest_sd, mean_expression + 2 * _widest_sd)

    def expression_shade(values, hue):
        '''Colour for each expression value: near white when low, a light tint at the mean, a deep shade when high.'''
        # The mean sits at a light tint so the uniform individual's cells read as pale and even
        _scale = LinearSegmentedColormap.from_list('expression', [
            (0, tint(hue, 0.05)), (0.5, tint(hue, 0.5)), (0.8, hue), (1, 0.6 * np.array(to_rgb(hue)))])
        _position = (np.asarray(values) - _shade_range[0]) / (_shade_range[1] - _shade_range[0])
        return [_scale(_p)[:3] for _p in np.clip(_position, 0, 1)]

    def cell_centers(rng, radius=0.9, spacing=0.36, jitter=0.03):
        '''Jittered hexagonal packing inside a disk, so the cells never overlap.'''
        _steps = np.arange(-3, 4)
        _x, _y = np.meshgrid(_steps * spacing, _steps * spacing * np.sqrt(3) / 2)
        _x = _x + (_steps[:, None] % 2) * spacing / 2
        _centers = np.column_stack([_x.ravel(), _y.ravel()])
        _centers = _centers[np.hypot(*_centers.T) <= radius]
        return _centers + rng.uniform(-jitter, jitter, _centers.shape)

    def cell_outline(center, radius, rng):
        '''A cell membrane: a circle with a gentle random wobble, so no two cells are alike.'''
        _theta = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        _wobble = sum(_amplitude * np.sin(_frequency * _theta + rng.uniform(0, 2 * np.pi))
                      for _frequency, _amplitude in [(2, 0.06), (3, 0.04), (5, 0.015)])
        _r = radius * (1 + _wobble)
        return np.asarray(center) + np.column_stack([_r * np.cos(_theta), _r * np.sin(_theta)])

    return cell_centers, cell_outline, expression_range, expression_shade


@app.cell
def _(
    Circle,
    ConnectionPatch,
    Ellipse,
    Polygon,
    cell_centers,
    cell_hue,
    cell_outline,
    cell_type_palette,
    expression_range,
    expression_sds,
    expression_shade,
    fake_umap,
    highlighted_cell_type,
    mean_expression,
    norm,
    np,
    rng,
    sub_a,
    umap_limits,
    uniform_individual,
):
    _gs = sub_a.add_gridspec(3, 2, height_ratios=[0.95, 1, 0.7], left=0.13, right=0.97, bottom=0.08, top=0.94,
                             wspace=0.15, hspace=0.3)
    _x = np.linspace(*expression_range, 400)
    # One y scale for both curves, so equal areas look equal; headroom for the labels
    _curve_top = 1.2 * norm.pdf(0, 0, min(expression_sds.values()))
    # Cell and lens radii, in the close-up's coordinates
    _cell_radius, _lens_radius = 0.15, 1.12
    panel_a_axes = []
    for _col, (_individual, _sd) in enumerate(expression_sds.items()):
        _ax_umap = sub_a.add_subplot(_gs[0, _col])
        _ax_cells = sub_a.add_subplot(_gs[1, _col])
        _ax_curve = sub_a.add_subplot(_gs[2, _col])

        # The individual's single-cell data, one point per cell, coloured by cell type
        _coords, _types = fake_umap(rng)
        _ax_umap.scatter(*_coords.T, s=1.2, c=[cell_type_palette[_t] for _t in _types], linewidths=0)
        _highlighted = _coords[_types == highlighted_cell_type]
        _cluster_center, _cluster_radius = _highlighted.mean(axis=0), 0.75
        _ax_umap.add_patch(Circle(_cluster_center, _cluster_radius, fill=False, edgecolor='0.25',
                                  linestyle='--', linewidth=0.7))
        _ax_umap.set_aspect('equal')
        _ax_umap.set_xlim(umap_limits[0][0], umap_limits[1][0])
        _ax_umap.set_ylim(umap_limits[0][1], umap_limits[1][1])
        _ax_umap.axis('off')
        # UMAP axes as short corner arrows, the usual convention, so the zoom lines below run clear
        for _end, _label, _rotation, _offset in [((0.22, 0), 'UMAP 1', 0, (0.11, -0.05)),
                                                 ((0, 0.22), 'UMAP 2', 90, (-0.04, 0.11))]:
            _ax_umap.annotate('', xy=_end, xytext=(0, 0), xycoords='axes fraction',
                              arrowprops=dict(arrowstyle='-|>', color='0.3', linewidth=0.6, mutation_scale=5))
            _ax_umap.text(*_offset, _label, transform=_ax_umap.transAxes, fontsize=5, color='0.3',
                          rotation=_rotation, ha='center', va='center')
        _ax_umap.set_title(_individual, fontsize=8)

        # The close-up: that cluster's cells, each shaded by its gene A expression
        _ax_cells.add_patch(Circle((0, 0), _lens_radius, facecolor='white', edgecolor='0.25', linewidth=0.7))
        _centers = cell_centers(rng)
        _cell_values = (np.full(len(_centers), mean_expression) if _individual == uniform_individual
                        else rng.normal(mean_expression, _sd, len(_centers)))
        for _center, _color in zip(_centers, expression_shade(_cell_values, cell_hue)):
            _ax_cells.add_patch(Polygon(cell_outline(_center, _cell_radius, rng), closed=True, facecolor=_color,
                                        edgecolor=cell_hue, linewidth=0.5))
            # Lymphocytes are mostly nucleus; drawn a darker version of the cell's own shade
            _ax_cells.add_patch(Ellipse(_center + rng.normal(0, 0.012, 2), 1.15 * _cell_radius, 0.95 * _cell_radius,
                                        angle=rng.uniform(0, 180), facecolor=0.82 * np.array(_color),
                                        edgecolor='none'))
        _ax_cells.set_xlim(-1.2, 1.2)
        _ax_cells.set_ylim(-1.2, 1.2)
        _ax_cells.set_aspect('equal')
        _ax_cells.axis('off')
        # Zoom lines from the circled cluster to the close-up
        for _angle in (np.deg2rad(200), np.deg2rad(340)):
            _direction = np.array([np.cos(_angle), np.sin(_angle)])
            _lens_point = _lens_radius * np.array([np.sign(_direction[0]) * 0.7, 0.71])
            sub_a.add_artist(ConnectionPatch(
                xyA=_cluster_center + _cluster_radius * _direction, coordsA=_ax_umap.transData,
                xyB=_lens_point, coordsB=_ax_cells.transData, color='0.25', linewidth=0.5))

        # The distribution across cells. Under the variable individual's curve, a gradient image
        # clipped to the area shows the shade each expression level gives a cell; the uniform
        # individual's cells all share one shade, so its curve is filled flat in that shade.
        _density = norm.pdf(_x, mean_expression, _sd)
        if _individual == uniform_individual:
            _ax_curve.fill_between(_x, _density, color=expression_shade([mean_expression], cell_hue)[0])
        else:
            _area = _ax_curve.fill_between(_x, _density, color='none')
            _gradient = _ax_curve.imshow([expression_shade(_x, cell_hue)], extent=(_x[0], _x[-1], 0, _density.max()),
                                         aspect='auto', origin='lower', interpolation='bilinear')
            _gradient.set_clip_path(_area.get_paths()[0], transform=_ax_curve.transData)
        _ax_curve.plot(_x, _density, color=cell_hue, linewidth=1)
        _ax_curve.axvline(mean_expression, color='0.3', linestyle='--', linewidth=0.6)
        _ax_curve.text(mean_expression + 0.6, _curve_top, 'Mean', color='0.3', va='top')
        _ax_curve.set_xlim(*expression_range)
        _ax_curve.set_ylim(0, _curve_top)
        _ax_curve.set_xticks([])
        _ax_curve.set_yticks([])
        _ax_curve.set_xlabel('Gene A expression')
        _ax_curve.spines[['top', 'right']].set_visible(False)

        sub_a.add_artist(ConnectionPatch(
            xyA=(0.5, -0.02), coordsA=_ax_cells.transAxes, xyB=(0.5, 1.05), coordsB=_ax_curve.transAxes,
            arrowstyle='-|>', mutation_scale=8, color='0.3', linewidth=0.8))
        _ax_cells.text(0.56, -0.07, 'Gene A\nper cell', transform=_ax_cells.transAxes, fontsize=5.5,
                       color='0.35', ha='left', va='center')
        panel_a_axes += [_ax_umap, _ax_cells, _ax_curve]
    panel_a_axes[2].set_ylabel('Fraction of cells')
    return (panel_a_axes,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Panel b: inferring bursting from a snapshot

    Sequencing reads each cell once, at a single moment, so what is observed is the distribution of counts across many cells (bars), which the model fits as its steady state (line). The dynamics are never observed: fitting the steady state infers the burst size and frequency that generate them, drawn here as one simulated cell over time. Both regimes have the same mean; one makes rare large bursts, the other frequent small ones.
    """)
    return


@app.cell
def _(
    cell_hue,
    mean_expression,
    mrna_trajectory,
    nbinom,
    np,
    snapshot_counts,
    sub_b,
    tint,
    trace_cells,
    trace_duration,
    trace_regimes,
):
    # Width of the snapshot histogram bins, in transcripts
    snapshot_bin_width = 2
    _trajectories = {_name: mrna_trajectory(*_cell, trace_duration) for _name, _cell in trace_cells.items()}
    # One count axis for both regimes, so their spreads compare directly
    _y_max = max(max(_counts.max() for _, _counts in _trajectories.values()),
                 max(np.percentile(_s, 99) for _s in snapshot_counts.values())) * 1.05
    _bins = np.arange(0, _y_max + snapshot_bin_width, snapshot_bin_width)

    _gs = sub_b.add_gridspec(2, 3, width_ratios=[1, 0.4, 2.4], left=0.13, right=0.98, bottom=0.1, top=0.8,
                             wspace=0.05, hspace=0.3)
    panel_b_axes = []
    for _row, (_name, (_b, _k)) in enumerate(trace_regimes.items()):
        _ax_hist = sub_b.add_subplot(_gs[_row, 0])
        _ax_arrow = sub_b.add_subplot(_gs[_row, 1])
        _ax_trace = sub_b.add_subplot(_gs[_row, 2], sharey=_ax_hist)

        # Observed: one count per cell, from a snapshot of many cells
        _frequency, _ = np.histogram(snapshot_counts[_name], bins=_bins)
        _ax_hist.barh(_bins[:-1], _frequency / _frequency.sum() / snapshot_bin_width, height=snapshot_bin_width,
                      align='edge', color=tint(cell_hue, 0.35), edgecolor=cell_hue, linewidth=0.3)
        _grid = np.arange(0, int(_y_max) + 1)
        _ax_hist.plot(nbinom.pmf(_grid, _k, 1 / (1 + _b)), _grid, color='black', linewidth=0.8)
        _ax_hist.axhline(mean_expression, color='0.3', linestyle='--', linewidth=0.6)
        _ax_hist.set_ylim(0, _y_max)
        _ax_hist.set_xticks([])
        _ax_hist.set_ylabel('mRNA per cell')
        _ax_hist.spines[['top', 'right']].set_visible(False)

        _ax_arrow.axis('off')
        _ax_arrow.annotate('', xy=(0.95, 0.5), xytext=(0.05, 0.5), xycoords='axes fraction',
                           arrowprops=dict(arrowstyle='-|>', color='0.3', linewidth=0.8, mutation_scale=8))
        _ax_arrow.text(0.5, 0.56, 'Infer', ha='center', va='bottom', color='0.3')

        # Inferred: what that steady state implies one cell does over time
        _times, _counts = _trajectories[_name]
        _ax_trace.step(_times, _counts, where='post', color='0.15', linewidth=0.8)
        _ax_trace.set_xlim(0, trace_duration)
        _ax_trace.set_xticks([])
        _ax_trace.tick_params(labelleft=False)
        _ax_trace.set_title(_name, loc='left', fontsize=7, pad=3)
        _ax_trace.spines[['top', 'right']].set_visible(False)
        panel_b_axes += [_ax_hist, _ax_arrow, _ax_trace]

    panel_b_axes[3].set_xlabel('Fraction of cells')
    panel_b_axes[5].set_xlabel('Time')
    # Column headers over the top row
    for _ax, _header in [(panel_b_axes[0], 'Observed:\none snapshot, many cells'),
                         (panel_b_axes[2], 'Inferred:\none cell over time')]:
        _ax.text(0.5, 1.22, _header, transform=_ax.transAxes, ha='center', va='bottom', fontsize=7.5)
    return (panel_b_axes,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Panel c: data sources

    Icons are drawn from matplotlib patches, so the figure has no image assets to keep track of.
    """)
    return


@app.cell
def _(Circle, Ellipse, FancyBboxPatch, np, tint):
    def draw_people(ax, x, y, size, color):
        '''A small crowd: two people behind, one in front.'''
        for _dx, _scale, _weight in [(-0.42, 0.8, 0.5), (0.42, 0.8, 0.5), (0, 1, 1)]:
            _cx, _s, _fill = x + _dx * size, size * _scale, tint(color, _weight)
            ax.add_patch(FancyBboxPatch((_cx - 0.4 * _s, y - 0.85 * _s), 0.8 * _s, 0.6 * _s,
                                        boxstyle=f'round,pad=0,rounding_size={0.3 * _s}',
                                        facecolor=_fill, edgecolor='white', linewidth=0.8))
            ax.add_patch(Circle((_cx, y - 0.02 * _s), 0.24 * _s, facecolor=_fill, edgecolor='white', linewidth=0.8))

    def draw_virus(ax, x, y, size, color):
        '''A virion: an envelope with club-tipped spike proteins.'''
        _radius = 0.55 * size
        for _angle in np.linspace(0, 2 * np.pi, 12, endpoint=False):
            _direction = np.array([np.cos(_angle), np.sin(_angle)])
            _base, _tip = np.array([x, y]) + _radius * _direction, np.array([x, y]) + (_radius + 0.25 * size) * _direction
            ax.plot(*np.column_stack([_base, _tip]), color=color, linewidth=1, solid_capstyle='round')
            ax.add_patch(Circle(_tip, 0.08 * size, facecolor=color, edgecolor='none'))
        ax.add_patch(Circle((x, y), _radius, facecolor=tint(color, 0.35), edgecolor=color, linewidth=1))
        for _dx, _dy in [(0.2, 0.18), (-0.22, 0.05), (0.02, -0.25)]:
            ax.add_patch(Circle((x + _dx * size, y + _dy * size), 0.07 * size, facecolor=color, edgecolor='none'))

    def draw_antibodies(ax, x, y, size, color):
        '''Antibodies, arms first, converging on one of the body's own cells.'''
        ax.add_patch(Circle((x, y), 0.4 * size, facecolor='0.88', edgecolor='0.55', linewidth=0.8))
        for _angle in np.deg2rad([90, 150, 210, 270, 330, 30]):
            _outward = np.array([np.cos(_angle), np.sin(_angle)])
            _tail = np.array([x, y]) + 0.98 * size * _outward
            _fork = np.array([x, y]) + 0.7 * size * _outward
            ax.plot(*np.column_stack([_tail, _fork]), color=color, linewidth=1.2, solid_capstyle='round')
            for _turn in np.deg2rad([35, -35]):
                _rotation = np.array([[np.cos(_turn), -np.sin(_turn)], [np.sin(_turn), np.cos(_turn)]])
                _arm_end = _fork - 0.2 * size * (_rotation @ _outward)
                ax.plot(*np.column_stack([_fork, _arm_end]), color=color, linewidth=1.2, solid_capstyle='round')

    def draw_crispri(ax, x, y, size, color):
        '''A DNA double helix with dCas9 sitting on it, blocking transcription.'''
        _wavelength = 0.9 * size
        _amplitude = 0.25 * size
        for _x_rung in np.linspace(x - size, x + size, 17)[1:-1]:
            _offset = _amplitude * np.sin(2 * np.pi * (_x_rung - x) / _wavelength)
            ax.plot([_x_rung, _x_rung], [y - _offset, y + _offset], color='0.7', linewidth=0.6)
        _x = np.linspace(x - size, x + size, 200)
        _strand = _amplitude * np.sin(2 * np.pi * (_x - x) / _wavelength)
        ax.plot(_x, y + _strand, color='0.35', linewidth=1.2)
        ax.plot(_x, y - _strand, color='0.6', linewidth=1.2)
        ax.add_patch(Ellipse((x + 0.1 * size, y + 0.15 * size), 0.95 * size, 0.75 * size,
                             facecolor=tint(color, 0.9), edgecolor='white', linewidth=0.8, zorder=3))
        ax.text(x + 0.1 * size, y + 0.15 * size, 'dCas9', ha='center', va='center', fontsize=5, color='white',
                zorder=4)

    return draw_antibodies, draw_crispri, draw_people, draw_virus


@app.cell
def _(
    ConnectionPatch,
    FancyBboxPatch,
    autoimmune_cohorts,
    cohort_colors,
    cohort_counts,
    covid_cohorts,
    draw_antibodies,
    draw_crispri,
    draw_people,
    draw_virus,
    healthy_atlases,
    screen_counts,
    sub_c,
    tint,
):
    # (title, icon, icon size, text lines). Icon sizes differ so the four read at one visual weight.
    _tiles = [
        ('Healthy', draw_people, 0.36, [
            f'{cohort_counts["healthy_individuals"]:,} individuals',
            f'{len(healthy_atlases)} atlases']),
        ('COVID-19', draw_virus, 0.3, [
            # Samples, not people: some COVID_SC4 and COVID_Cambridge donors gave more than one
            f'{cohort_counts["covid_patients"] + cohort_counts["covid_controls"]:,} samples:',
            f'{cohort_counts["covid_patients"]:,} patient',
            f'{cohort_counts["covid_controls"]:,} control',
            f'{len(covid_cohorts)} cohorts']),
        ('Autoimmune', draw_antibodies, 0.31, [
            f'{cohort_counts["autoimmune_patients"]:,} patients',
            f'{cohort_counts["autoimmune_controls"]:,} controls',
            f'{len(autoimmune_cohorts)} cohorts']),
        ('CRISPRi', draw_crispri, 0.36, [
            f'{screen_counts["knockdowns"]:,} knockdowns',
            f'{screen_counts["donors"]} donors',
            'CD4 T cells']),
    ]
    _gs = sub_c.add_gridspec(1, 4, left=0.03, right=0.99, bottom=0.02, top=0.92, wspace=0.08)
    panel_c_axes = []
    for _col, (_title, _draw, _icon_size, _lines) in enumerate(_tiles):
        _ax = sub_c.add_subplot(_gs[0, _col])
        _color = cohort_colors[_title]
        _ax.set_xlim(0, 1)
        _ax.set_ylim(0, 1.95)
        _ax.set_aspect('equal')
        _ax.axis('off')
        _ax.add_patch(FancyBboxPatch((0.02, 0.02), 0.96, 1.71, boxstyle='round,pad=0,rounding_size=0.08',
                                     facecolor=tint(_color, 0.08), edgecolor=tint(_color, 0.6), linewidth=0.6))
        _draw(_ax, 0.5, 1.33, _icon_size, _color)
        _ax.text(0.5, 0.85, _title, ha='center', va='center', fontweight='bold', color=_color, fontsize=7.5)
        for _i, _line in enumerate(_lines):
            _ax.text(0.5, 0.62 - 0.17 * _i, _line, ha='center', va='center', fontsize=6)
        panel_c_axes.append(_ax)

    # Group headers: the three atlas groups share a tissue and a cell typing; the screen does not
    _header_y = 1.82
    sub_c.add_artist(ConnectionPatch(xyA=(0.04, _header_y), coordsA=panel_c_axes[0].transData,
                                     xyB=(0.96, _header_y), coordsB=panel_c_axes[2].transData,
                                     color='0.5', linewidth=0.6))
    panel_c_axes[1].text(0.5, _header_y + 0.04, 'PBMC atlases, nine cell types', ha='center', va='bottom', color='0.35')
    panel_c_axes[3].plot([0.04, 0.96], [_header_y, _header_y], color='0.5', linewidth=0.6)
    panel_c_axes[3].text(0.5, _header_y + 0.04, 'Perturb-seq', ha='center', va='bottom', color='0.35')
    return (panel_c_axes,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Panel d: what is done with v

    Synthetic values that only illustrate the shape of the data and two kinds of comparison made with it; the box plots are schematic, drawn from stated quartiles rather than from the matrix. The estimates are one matrix of `v` (genes by individuals) per cell type, drawn as a stack of cards, one per cell type. Within a card, genes differ a little in their baseline `v`, and each disease moves its own modules of genes: COVID-19 raises one and lowers another, while autoimmune disease raises a different one, so the two diseases leave different patterns. Comparing rows asks which genes are variable; comparing column groups within a row asks how disease changes a gene.
    """)
    return


@app.cell
def _(np, rng):
    matrix_conditions = ['Healthy', 'COVID-19', 'Autoimmune']
    # Individuals per condition and genes in each synthetic matrix
    _individuals_per_condition = 15
    _n_genes = 10
    # The shift in v each disease gives a module of gene rows. The two diseases move different
    # modules, and rows 2-3 move in opposite directions, so each disease has its own pattern.
    _disease_modules = {
        'COVID-19': {(6, 7, 8): 2.5, (2, 3): -1.5},
        'Autoimmune': {(1, 2, 3): 2.5},
    }
    # Spread of v between individuals in the same condition
    _individual_sd = 0.3
    # Cards drawn in the stack, front first; enough to read as a stack, not one per cell type
    _n_cards = 4

    matrix_column_conditions = np.repeat(matrix_conditions, _individuals_per_condition)
    # Genes ordered from least to most variable; a gentle gradient, so the disease modules dominate
    _baselines = np.linspace(-1.5, 1.5, _n_genes)
    _shifts = np.zeros((_n_genes, len(matrix_column_conditions)))
    for _condition, _modules in _disease_modules.items():
        for _rows, _shift in _modules.items():
            _shifts[np.ix_(list(_rows), matrix_column_conditions == _condition)] = _shift
    v_matrices = [_baselines[:, None] + _shifts + rng.normal(0, _individual_sd, _shifts.shape)
                  for _ in range(_n_cards)]
    return matrix_column_conditions, matrix_conditions, v_matrices


@app.cell
def _(
    Rectangle,
    cell_type_palette,
    cohort_colors,
    matrix_column_conditions,
    matrix_conditions,
    np,
    overview_fig,
    sub_d,
    tint,
    v_matrices,
):
    _gs = sub_d.add_gridspec(2, 1, height_ratios=[1.2, 1], left=0.12, right=0.97, bottom=0.12, top=0.93, hspace=0.4)
    _gs_matrix = _gs[0].subgridspec(1, 2, width_ratios=[1, 0.03], wspace=0.04)
    _gs_boxes = _gs[1].subgridspec(1, 2, width_ratios=[2, 3], wspace=0.5)
    _ax_stack = sub_d.add_subplot(_gs_matrix[0, 0])
    _ax_colorbar = sub_d.add_subplot(_gs_matrix[0, 1])

    # The stack: one gene-by-individual card per cell type, each card behind the last
    # shifted right and down, in matrix columns and rows
    _n_genes, _n_individuals = v_matrices[0].shape
    _card_dx, _card_dy = 2.5, 0.9
    _n_back_cards = len(v_matrices) - 1
    _v_min = min(_matrix.min() for _matrix in v_matrices)
    _v_max = max(_matrix.max() for _matrix in v_matrices)
    for _depth, _matrix in reversed(list(enumerate(v_matrices))):
        _x0, _y0 = _depth * _card_dx, -_depth * _card_dy
        _zorder = 2 * (len(v_matrices) - _depth)
        _image = _ax_stack.imshow(_matrix, extent=(_x0, _x0 + _n_individuals, _y0, _y0 + _n_genes),
                                  cmap='viridis', vmin=_v_min, vmax=_v_max, aspect='auto', interpolation='nearest',
                                  zorder=_zorder)
        _ax_stack.add_patch(Rectangle((_x0, _y0), _n_individuals, _n_genes, fill=False, linewidth=1,
                                      edgecolor='black', zorder=_zorder + 1))

    # The front card's conditions: white column breaks, and a bar above naming each group
    _strip_bottom, _strip_height = _n_genes + 0.3, 1.3
    for _condition in matrix_conditions:
        _columns = np.flatnonzero(matrix_column_conditions == _condition)
        _ax_stack.add_patch(Rectangle((_columns[0], _strip_bottom), len(_columns), _strip_height,
                                      facecolor=cohort_colors[_condition], edgecolor='white', linewidth=0.8))
        _ax_stack.text(_columns.mean() + 0.5, _strip_bottom + _strip_height / 2, _condition, ha='center', va='center',
                       color='white', fontsize=6, fontweight='bold')
        if _columns[0] > 0:
            _ax_stack.plot([_columns[0], _columns[0]], [0, _n_genes], color='white', linewidth=1,
                           zorder=2 * len(v_matrices) + 2)

    # The depth axis, run just outside the cards' upper-right corners, where nothing covers it
    _card_step = np.array([_card_dx, -_card_dy])
    _depth_start = np.array([_n_individuals + 0.8, _n_genes + 0.5])
    _depth_end = _depth_start + _n_back_cards * _card_step
    _ax_stack.annotate('', xy=_depth_end, xytext=_depth_start,
                       arrowprops=dict(arrowstyle='-|>', color='0.3', linewidth=0.7, mutation_scale=7))
    _ax_stack.text(*((_depth_start + _depth_end) / 2 + [0.6, 0.6]), f'{len(cell_type_palette)} cell types',
                   rotation=np.degrees(np.arctan2(-_card_dy, _card_dx)), transform_rotates_text=True,
                   rotation_mode='anchor', ha='center', va='bottom', fontsize=6, color='0.3')

    _ax_stack.set_xlim(-0.3, _n_individuals + _n_back_cards * _card_dx + 1.5)
    _ax_stack.set_ylim(-_n_back_cards * _card_dy - 0.4, _strip_bottom + _strip_height + 0.4)
    _ax_stack.set_yticks([])
    _ax_stack.set_xticks([])
    _ax_stack.tick_params(length=2)
    _ax_stack.spines[:].set_visible(False)
    _ax_stack.set_xlabel('Individuals')
    _ax_stack.set_ylabel('Genes')
    _ax_stack.set_title('One v per gene, individual, and cell type', fontsize=7)
    _colorbar = overview_fig.colorbar(_image, cax=_ax_colorbar, ticks=[_v_min, _v_max])
    _colorbar.ax.set_yticklabels(['Low', 'High'])
    _colorbar.set_label('Variability (v)', labelpad=-4)
    _colorbar.outline.set_linewidth(0.4)

    # The comparisons, as schematic boxes drawn from stated quartiles rather than from the
    # matrix: rows against rows, and one row across conditions
    def _box(median):
        '''Box-plot statistics of one schematic group, centred on its median v.'''
        return dict(med=median, q1=median - 0.5, q3=median + 0.55, whislo=median - 1.2, whishi=median + 1.3,
                    fliers=[])

    # (question, group labels, median v per group, colour per group)
    _comparisons = [
        ('Which genes\nare variable?', ['Gene A', 'Gene B'], [1.0, 3.6], ['0.45', '0.45']),
        ('How does disease\nchange Gene A?', matrix_conditions, [1.0, 3.3, 2.2],
         [cohort_colors[_c] for _c in matrix_conditions]),
    ]
    panel_d_axes = [_ax_stack, _ax_colorbar]
    for _col, (_question, _labels, _medians, _colors) in enumerate(_comparisons):
        _ax = sub_d.add_subplot(_gs_boxes[0, _col])
        _boxes = _ax.bxp([_box(_median) for _median in _medians], positions=range(len(_medians)), widths=0.6,
                         patch_artist=True, medianprops=dict(color='black', linewidth=0.8),
                         whiskerprops=dict(linewidth=0.6), capprops=dict(linewidth=0.6))
        for _patch, _color in zip(_boxes['boxes'], _colors):
            _patch.set(facecolor=tint(_color, 0.35), edgecolor=_color, linewidth=0.6)
        _ax.set_xticks(range(len(_labels)), _labels, rotation=35, ha='right')
        _ax.set_yticks([])
        _ax.set_ylabel('Variability (v)')
        _ax.set_title(_question, fontsize=7)
        _ax.spines[['top', 'right']].set_visible(False)
        panel_d_axes.append(_ax)
    return (panel_d_axes,)


@app.cell
def _(overview_fig, panel_a_axes, panel_b_axes, panel_c_axes, panel_d_axes):
    # The panel axes are parameters only so marimo draws every panel before saving
    _ = (panel_a_axes, panel_b_axes, panel_c_axes, panel_d_axes)
    overview_fig.savefig('../figures/main/overview.pdf', format='pdf', bbox_inches='tight')
    overview_fig
    return


if __name__ == "__main__":
    app.run()
