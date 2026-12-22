# Code for "Regulation of cell-to-cell gene expression variability in human immune cells across health and disease"
## Thomas Karl Atkins and Julien F. Ayroles

Code for an atlas of transcriptional *variability* in single-cell PBMC data from ~5000
individuals across public datasets, covering healthy cohorts, autoimmune disease,
COVID-19 and a CRISPRi perturbation screen in primary CD4 T cells.

This repository is a release copy. It changes only when a version of the paper is
released, and each commit is tagged with the release it belongs to.

## The variability metric

Expression is modelled as bursty transcription: mRNA arrives in Poisson bursts of size
`b` at frequency `k` and degrades at rate 1, which gives a negative-binomial steady state.
Binomial thinning models the sampling of a cell's transcriptome by sequencing. The metric
throughout is

```
v = log(b) - log(k)
```

the balance of burst size against burst frequency at a fixed mean expression
`log_mu = log(b) + log(k)`. At equal mean, a gene with high `v` is spread unevenly across
the cells of one sample and a gene with low `v` is spread evenly. `v` is estimated per
gene × cell type × individual by a grid search over its posterior.

## Layout

| Path | Contents |
|------|----------|
| `main_code/` | the pipeline (`00`–`03`), the analysis notebooks (`04`–`09`, plus `overview_figure.py` and `schematic_panels.py` for the schematic panels), and `notebook_utils.py` |
| `supp_code/` | supplementary analyses and QC plots |
| `figures/main/`, `figures/supplementary/` | every figure in the paper and its supplement, as the notebooks wrote them |
| `tables/` | the supplementary tables |
| `manuscript/values/` | every number the paper quotes, as JSON, keyed by the notebook that computed it |
| `data/` | the small curated inputs the code reads (see below) |
| `environment.yml` | the conda environment |

`00`–`03` turn raw count matrices into `v_estimates.parquet`, the per-individual
variability estimates that every later notebook reads. `04`–`09` are
[marimo](https://marimo.io) notebooks. Open them with `marimo edit`, or run them as plain
scripts with `python`.

| Notebook | Question |
|----------|----------|
| `04_healthy_variability.py` | which genes are variable in healthy people, and does sequence explain it? |
| `05_perturb_synthesis.py` | which knockdowns move variability across the transcriptome? |
| `06_true_links.py` | which single (knockdown, gene) links change variability beyond a permutation null? |
| `07_autoimmune_changes.py` | how does variability change across autoimmune diseases? |
| `08_COVID_changes.py` | how does it change in COVID-19? |
| `09_variability_regulators.py` | which knockdowns reconstruct the disease shifts in variability? |

`01a` runs once per dataset and `02a` once per sample. Both take their inputs as arguments:

```sh
cd main_code
mkdir -p ../../data/adatas_counts/1K1K ../../data/lost_cells ../../data/v_estimates \
    ../../figures/preprocessing/1K1K
python 01a_preprocess_data.py ../../data/adatas/1K1K.h5ad ../../data/adatas_counts/1K1K \
    ../../figures/preprocessing/1K1K ../../data/lost_cells/1K1K.csv
python 02a_run_variance_analysis_binom.py <dataset> <sample>
```

The atlas has thousands of samples, so run `02a` in parallel on a cluster.

## Data

Every script changes to its own directory and reads `../../data/...`, so the code
expects the data in a `data/` directory *beside* the repository, not inside it:

```
workdir/
├── sc-immune-variability/  ← this repository
└── data/                   ← the atlas
```

Copy this repository's small inputs there first:

```sh
cd workdir
cp -rn sc-immune-variability/data .
```

These inputs are:

| File | Contents |
|------|----------|
| `data/cell_annotations/annotations.csv` | the hand-curated map from Leiden cluster to the nine cell types |
| `data/ct_count_ratios/N.csv` | the transcriptome size `N` per cell type; the `CD4 T cell` row is the screen's |
| `data/ct_count_ratios/n_cells_downsample.csv` | the cell count each (dataset, cell type) is downsampled to |
| `data/gene_counts/gene_counts.csv` | protein-coding genes ranked by their share of UMIs, summed over samples; written by `01e` for reference. It does not limit which genes get a `v` |
| `data/gene_counts/protein_coding_genes.csv` | the protein-coding gene list that `01e` and the CRISPRi screen's formatting step in `00` filter to |
| `data/palette/palette.csv` | the cell-type colours |

Donor metadata is not included as a separate file. `v_estimates.parquet` carries age, sex and
disease with each estimate. The scripts that read `data/metadata/metadata.csv` (`03` and
`supp_code/plot_sample_metadata.py`) need the copy that `01e` writes from the source
datasets. `plot_sample_metadata.py` also needs `data/metadata/COVID_severity.csv`, the
severity and outcome per COVID-19 sample, which must be assembled from the source studies.

The count matrices are not included; they run to several terabytes. The source
datasets are public:

| Name | Source | Condition |
|------|--------|-----------|
| 1K1K | Yazar et al. 2022 | Healthy |
| AIDA | Kock et al. 2025 | Healthy (Asian populations) |
| CIMA | Yin et al. 2026 | Healthy (Chinese populations) |
| ImmOfAging | Gong et al. 2025 | Healthy aging cohort |
| HIHA | Gong et al. 2025 | Healthy atlas cohort |
| SLE_CLUES | Perez et al. 2025 | SLE |
| InflammationAtlas | Jiménez-Gracia et al. 2026 | Autoimmune (various) |
| RA_ALTRA | He et al. 2025 | Rheumatoid arthritis |
| SLE_Pediatric | Nehar-Belaid et al. 2020 | SLE (adult and pediatric) |
| COVID_SC4 | Ren et al. 2021 | COVID-19 |
| COVID_Cambridge | Stephenson et al. 2021 | COVID-19 |
| COVID_COMBAT | Ahern et al. 2022 | COVID-19 |
| COVID_ZSFG | van der Wijst et al. 2021 | COVID-19 |
| COVID_Pediatric | Yoshida et al. 2022 | COVID-19 (pediatric) |

`00_format_data.py` reads each dataset from `data/adatas_raw/` in the form its authors
released it. Cell typing in `01a` also needs the Allen Institute for Immunology's L2
CellTypist model at
`data/celltypist/ref_pbmc_clean_celltypist_model_AIFI_L2_2024-04-19.pkl`.

## Environment

```sh
conda env create -f environment.yml
conda activate scv-code
```

## Licence

The code is released under the MIT licence; see [LICENSE](LICENSE). The source datasets keep
the terms of their authors.
