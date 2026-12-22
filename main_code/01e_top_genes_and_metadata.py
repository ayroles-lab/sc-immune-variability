import marimo

__generated_with = "0.23.9"
app = marimo.App()


@app.cell
def _():
    import scanpy as sc
    import numpy as np
    import pandas as pd
    from tqdm import tqdm
    import os
    import gc

    return gc, np, os, pd, sc, tqdm


@app.cell
def _(os):
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    return


@app.cell
def _(np, os):
    np.random.seed(0)
    paths = []
    for _d in os.listdir('../../data/adatas_counts'):
        if '_1' in _d or '_2' in _d or '_3' in _d or ('_4' in _d):
            continue
        try:
            for f in os.listdir(f'../../data/adatas_counts/{_d}'):
                paths.append(f'../../data/adatas_counts/{_d}/{f}')
        except:
            pass
    np.random.shuffle(paths)
    return (paths,)


@app.cell
def _():
    cell_types = ['Memory B cell','Naive B cell','CD16 monocyte','CD14 monocyte',
    'NK cell','Memory CD8 T cell','Memory CD4 T cell',
    'Naive CD4 T cell','Naive CD8 T cell', 'CD4 T cell']
    return (cell_types,)


@app.cell
def _(cell_types, gc, np, paths, pd, sc, tqdm):
    metadata = []
    ct_ratios = []
    gene_count_dict = {}
    for p in tqdm(paths):
        adata = sc.read_h5ad(p)
        metadata.append(adata.obs[['SampleID', 'Dataset', 'age', 'sex', 'disease']].iloc[0])
        _d = p.split('/')[-2]
        metadata[-1].Dataset = _d
        labels = pd.read_csv('../../data/cell_annotations/annotations.csv')
        labels = labels[labels.dataset == adata.obs.Dataset.iloc[0]]
        labels = labels[labels.label != '-']
        adata.obs.leiden = adata.obs.leiden.astype(str)
        adata.obs.cell_type = adata.obs.cell_type.astype(str)
        for c, l in zip(labels.cluster, labels.label):
            adata.obs.loc[adata.obs.leiden == str(c), 'cell_type'] = l
        adata.obs.loc[adata.obs.cell_type == 'Other', 'cell_type'] = 'Uncalled'
        adata = adata[adata.obs.cell_type != 'Uncalled']
        gene_var = adata.var.copy()
        gene_var['counts'] = np.array(np.sum(adata.X, axis=0))[0]
        gene_var = gene_var[gene_var.counts > 0]
        gene_var['counts'] = gene_var['counts'] / np.sum(gene_var['counts'])
        for g, c in zip(gene_var.index, gene_var.counts):
            if g.endswith('_protein'):
                continue
            if g in gene_count_dict.keys():
                gene_count_dict[g] = gene_count_dict[g] + c
            else:
                gene_count_dict[g] = c
        ct_counts = adata.obs.cell_type.value_counts()
        valid_cts = ct_counts.index[ct_counts.values > 10]
        if len(valid_cts) < 9:
            continue
        ct_means = []
        for ct in cell_types:
            ct_means.append(np.mean(np.sum(adata[adata.obs.cell_type == ct].X, axis=1)))
        ct_ratios.append(np.array(ct_means) / np.mean(ct_means))
        gc.collect()
    return ct_ratios, gene_count_dict, metadata


@app.cell
def _(metadata, pd):
    metadata_df = pd.DataFrame(metadata)
    metadata_df.index = range(len(metadata_df))
    metadata_df
    return (metadata_df,)


@app.cell
def _(metadata_df):
    metadata_df_1 = metadata_df.sort_values(['Dataset', 'SampleID'])
    return (metadata_df_1,)


@app.cell
def _(metadata_df_1, pd):
    metadata_df_1.age = pd.to_numeric(metadata_df_1.age, errors='coerce')
    return


@app.cell
def _(metadata_df_1, pd):
    metadata_df_1.loc[metadata_df_1.sex == 'male', 'sex'] = 'Male'
    metadata_df_1.loc[metadata_df_1.sex == 'M', 'sex'] = 'Male'
    metadata_df_1.loc[metadata_df_1.sex == 'female', 'sex'] = 'Female'
    metadata_df_1.loc[metadata_df_1.sex == 'F', 'sex'] = 'Female'
    metadata_df_1.loc[~metadata_df_1.sex.isin(['Male', 'Female']), 'sex'] = pd.NA
    return


@app.cell
def _(metadata_df_1):
    metadata_df_1.loc[metadata_df_1.disease == 'normal', 'disease'] = 'Healthy'
    metadata_df_1.loc[metadata_df_1.disease == 'healthy', 'disease'] = 'Healthy'
    metadata_df_1.loc[metadata_df_1.disease == 'Control (HC1)-nan', 'disease'] = 'Healthy'
    metadata_df_1.loc[metadata_df_1.disease == 'Control', 'disease'] = 'Healthy'
    metadata_df_1.loc[metadata_df_1.disease == 'post-COVID-19 disorder', 'disease'] = 'Healthy'
    metadata_df_1.loc[metadata_df_1.disease == 'ACPA+ At-risk (ARI)-No Progression (NONC)', 'disease'] = 'Healthy'
    metadata_df_1.loc[metadata_df_1.disease == 'COVID-19', 'disease'] = 'COVID'
    metadata_df_1.loc[metadata_df_1.disease == 'Covid', 'disease'] = 'COVID'
    metadata_df_1.loc[metadata_df_1.disease == 'systemic lupus erythematosus', 'disease'] = 'SLE'
    metadata_df_1.loc[metadata_df_1.disease == 'LPS', 'disease'] = 'Stim_LPS'
    metadata_df_1.loc[metadata_df_1.disease == 'Non_covid', 'disease'] = 'Other_resp'
    metadata_df_1.loc[metadata_df_1.disease == 'respiratory system disorder', 'disease'] = 'Other_resp'
    metadata_df_1.loc[metadata_df_1.disease == 'ACPA+ Early RA (ERA)-nan', 'disease'] = 'RA'
    metadata_df_1.loc[metadata_df_1.disease == 'ACPA+ At-risk (ARI)-Progression (CONV)', 'disease'] = 'RA'
    metadata_df_1.loc[metadata_df_1.disease == 'ACPA+ At-risk (ARI)-Progression (CONV)', 'disease'] = 'RA'
    return


@app.cell
def _(metadata_df_1):
    metadata_df_1.to_csv('../../data/metadata/metadata.csv', index=False)
    return


@app.cell
def _(pd):
    # [[sec:01e.gene-selection]] Protein-coding genes ranked by summed UMI share (reference table; does not limit the genes 02a fits)
    protein_coding_genes = pd.read_csv('../../data/gene_counts/protein_coding_genes.csv').gene.values
    return (protein_coding_genes,)


@app.cell
def _(gene_count_dict, pd, protein_coding_genes):
    gene_counts = pd.DataFrame(pd.Series(gene_count_dict))
    gene_counts = gene_counts[gene_counts.index.isin(protein_coding_genes)]
    gene_counts.columns = ['counts']
    gene_counts.index.name = 'gene'
    gene_counts = gene_counts.sort_values('counts')[::-1]
    return (gene_counts,)


@app.cell
def _(gene_counts):
    gene_counts.to_csv('../../data/gene_counts/gene_counts.csv')
    return


@app.cell
def _(cell_types, ct_ratios, pd):
    # [[sec:01e.n-factors]] Per-cell-type transcriptome size N used by the thinning model
    ratios = pd.DataFrame(ct_ratios)
    ratios.columns = cell_types
    ratios
    return (ratios,)


@app.cell
def _(ratios):
    ratios.to_csv('../../data/ct_count_ratios/full.csv', index=False)
    return


@app.cell
def _(np, pd, ratios):
    # The distribution behind these medians is drawn by
    # supp_code/plot_transcriptome_size.py from full.csv, so a figure never requires
    # rerunning this script (which would also rewrite N.csv, an input to 02a).
    N_df =pd.DataFrame(np.round(ratios.median(axis=0)*100_000).astype(int)).reset_index()
    N_df.columns = ['cell_type', 'N']
    N_df.to_csv('../../data/ct_count_ratios/N.csv', index=False)
    return


if __name__ == "__main__":
    app.run()
