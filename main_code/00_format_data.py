import marimo

__generated_with = "0.23.9"
app = marimo.App()


@app.cell
def _():
    import numpy as np
    import scanpy as sc
    import anndata as ad
    import pandas as pd
    import os
    from tqdm import tqdm
    import warnings
    import matplotlib.pyplot as plt
    import seaborn as sns
    import sys
    from scipy.sparse import csr_matrix, hstack, vstack
    import gseapy
    import gc
    import h5py
    from anndata.io import read_elem, write_elem

    return (
        ad,
        csr_matrix,
        gc,
        gseapy,
        h5py,
        np,
        os,
        pd,
        read_elem,
        sc,
        tqdm,
        write_elem,
    )


@app.cell
def _(os):
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    return


@app.cell
def _(sc):
    adata = sc.read_h5ad('../../data/adatas_raw/1K1K.h5ad')
    return (adata,)


@app.cell
def _(adata):
    adata.X = adata.X.astype(int)
    return


@app.cell
def _(adata):
    del adata.obsm
    del adata.varm
    del adata.uns
    return


@app.cell
def _(adata):
    adata.var.index = adata.var.feature_name
    return


@app.cell
def _(adata):
    adata.obs['SampleID'] = adata.obs['donor_id']
    adata.obs['Dataset'] = '1K1K'
    adata.obs = adata.obs[['SampleID', 'Dataset', 'age', 'sex', 'disease']]
    return


@app.cell
def _(adata):
    adata.var = adata.var[[]]
    adata.var.index = adata.var.index.astype(str)
    return


@app.cell
def _(adata):
    adata.write_h5ad('../../data/adatas/1K1K.h5ad')
    return


@app.cell
def _(adata, gc):
    del adata
    gc.collect()
    return


@app.cell
def _(sc):
    adata_1 = sc.read_h5ad('../../data/adatas_raw/AIDA.h5ad')
    return (adata_1,)


@app.cell
def _(adata_1, gc, np):
    adata_1.X = adata_1.X.astype(np.float32)
    gc.collect()
    return


@app.cell
def _(adata_1, np, tqdm):
    counts = []
    for _i in tqdm(range(1 + len(adata_1) // 1000)):
        counts.append(((np.exp(adata_1.X[_i * 1000:(_i + 1) * 1000].toarray()) - 1).T * adata_1.obs['nCount_RNA'].values[_i * 1000:(_i + 1) * 1000] / 10000.0).T.astype(np.uint16))
    return (counts,)


@app.cell
def _(adata_1, counts, csr_matrix, np):
    adata_1.X = csr_matrix(np.vstack(counts))
    return


@app.cell
def _(counts, gc):
    del counts
    gc.collect()
    return


@app.cell
def _(adata_1):
    adata_1.var.index = adata_1.var.feature_name
    adata_1.var.index = adata_1.var.index.astype(str)
    adata_1.var = adata_1.var[[]]
    return


@app.cell
def _(adata_1):
    del adata_1.obsm
    del adata_1.uns
    return


@app.cell
def _(adata_1):
    adata_1.obs['age'] = adata_1.obs['development_stage'].str.split('-').str[0].astype(int)
    return


@app.cell
def _(adata_1):
    adata_1.obs['SampleID'] = adata_1.obs['donor_id']
    adata_1.obs['Dataset'] = '1K1K'
    adata_1.obs = adata_1.obs[['SampleID', 'Dataset', 'age', 'sex', 'disease']]
    return


@app.cell
def _(adata_1):
    adata_1.write_h5ad('../../data/adatas/AIDA.h5ad')
    return


@app.cell
def _(adata_1, gc):
    del adata_1
    gc.collect()
    return


@app.cell
def _(sc):
    adata_5 = sc.read_mtx('../../data/adatas_raw/GSE158055_covid19_matrix.mtx')
    return (adata_5,)


@app.cell
def _(pd):
    barcodes_1 = pd.read_csv('../../data/adatas_raw/GSE158055_covid19_barcodes.tsv', header=None)
    features_1 = pd.read_csv('../../data/adatas_raw/GSE158055_covid19_features.tsv', header=None)
    return barcodes_1, features_1


@app.cell
def _(adata_5, barcodes_1, features_1):
    adata_6 = adata_5.T
    adata_6.obs = barcodes_1
    adata_6.obs.columns = ['barcode']
    adata_6.obs.index = adata_6.obs.barcode
    adata_6.obs = adata_6.obs[[]]
    adata_6.var['gene_name'] = features_1[0].tolist()
    adata_6.var.index = adata_6.var['gene_name']
    return (adata_6,)


@app.cell
def _(pd):
    cell_metadata = pd.read_csv('../../data/adatas_raw/GSE158055_cell_annotation.csv.gz')
    sample_metadata = pd.read_csv('../../data/adatas_raw/GSE158055_sample_metadata.tsv', sep='\t')
    return cell_metadata, sample_metadata


@app.cell
def _(cell_metadata, pd, sample_metadata):
    metadata_3 = pd.merge(cell_metadata, sample_metadata, on='sampleID', how='left')
    metadata_3.index = metadata_3.cellName
    return (metadata_3,)


@app.cell
def _(adata_6, metadata_3):
    adata_6.obs = metadata_3.loc[adata_6.obs.index]
    return


@app.cell
def _(adata_6):
    adata_6.obs['SampleID'] = adata_6.obs.sampleID
    adata_6.obs['age'] = adata_6.obs['characteristics: Age']
    adata_6.obs['sex'] = adata_6.obs['characteristics: Sex']
    adata_6.obs['disease'] = ['COVID' if x == 'positive' else 'healthy' for x in adata_6.obs['characteristics: SARS-CoV-2']]
    adata_6.obs['Dataset'] = 'COVID_atlas'
    adata_6.obs = adata_6.obs[['SampleID', 'Dataset', 'age', 'sex', 'disease']]
    return


@app.cell
def _(adata_6):
    adata_6.obs
    return


@app.cell
def _(adata_6):
    adata_6.write_h5ad('../../data/adatas/COVID_SC4.h5ad')
    return


@app.cell
def _(adata_6, gc):
    del adata_6
    gc.collect()
    return


@app.cell
def _(sc):
    adata_7 = sc.read_h5ad('../../data/adatas_raw/COMBAT.h5ad')
    return (adata_7,)


@app.cell
def _(adata_7):
    adata_7.X = adata_7.raw.X.copy()
    return


@app.cell
def _(adata_7):
    del adata_7.obsm
    del adata_7.uns
    del adata_7.raw
    return


@app.cell
def _(adata_7):
    adata_7.var.index = adata_7.var.feature_name
    adata_7.var.index = adata_7.var.index.astype(str)
    adata_7.var = adata_7.var[[]]
    return


@app.cell
def _(adata_7):
    adata_7.obs['SampleID'] = adata_7.obs.donor_id
    adata_7.obs['age'] = adata_7.obs['Age'].str.split('-').str[0].str.replace('>=', '').astype(int) + 5
    adata_7.obs['Dataset'] = 'COMBAT'
    # CELLxGENE labels COMBAT's sepsis arm COVID-19. Source holds the authors' own groups.
    _is_sepsis = adata_7.obs.Source == 'Sepsis'
    if not _is_sepsis.any():
        raise ValueError("COMBAT has no cells with Source 'Sepsis', so its sepsis patients would stay labelled COVID-19")
    adata_7.obs['disease'] = adata_7.obs['disease'].astype(str)
    adata_7.obs.loc[_is_sepsis, 'disease'] = 'sepsis'
    adata_7.obs = adata_7.obs[['SampleID', 'Dataset', 'age', 'sex', 'disease']]
    return


@app.cell
def _(adata_7):
    adata_7.obs
    return


@app.cell
def _(adata_7):
    adata_7.write_h5ad('../../data/adatas/COVID_COMBAT.h5ad')
    return


@app.cell
def _(sc):
    adata_8 = sc.read_h5ad('../../data/adatas_raw/lupus.h5ad')
    return (adata_8,)


@app.cell
def _(adata_8):
    adata_8.X = adata_8.raw.X.copy()
    return


@app.cell
def _(adata_8):
    del adata_8.uns
    del adata_8.obsm
    return


@app.cell
def _(adata_8):
    adata_8.var.index = adata_8.var.feature_name
    adata_8.var.index = adata_8.var.index.astype(str)
    adata_8.var = adata_8.var[[]]
    return


@app.cell
def _(adata_8):
    adata_8.obs['SampleID'] = adata_8.obs.donor_id
    adata_8.obs['age'] = adata_8.obs['development_stage'].str.split('-').str[0].astype(int)
    adata_8.obs['Dataset'] = 'SLE'
    adata_8.obs = adata_8.obs[['SampleID', 'Dataset', 'age', 'sex', 'disease']]
    return


@app.cell
def _(adata_8):
    del adata_8.raw
    return


@app.cell
def _(adata_8):
    adata_8.write_h5ad('../../data/adatas/SLE_CLUES.h5ad')
    return


@app.cell
def _(sc):
    adata_9 = sc.read_h5ad('../../data/adatas_raw/COMET.h5ad')
    return (adata_9,)


@app.cell
def _(adata_9):
    adata_9.X = adata_9.raw.X.copy()
    del adata_9.raw
    return


@app.cell
def _(adata_9):
    del adata_9.uns
    del adata_9.obsm
    return


@app.cell
def _(adata_9):
    adata_9.var.index = adata_9.var.feature_name
    adata_9.var.index = adata_9.var.index.astype(str)
    adata_9.var = adata_9.var[[]]
    return


@app.cell
def _(adata_9):
    adata_9.obs.columns
    return


@app.cell
def _(adata_9, pd):
    adata_9.obs.development_stage[adata_9.obs.development_stage == 'adult stage'] = pd.NA
    return


@app.cell
def _(adata_9, pd):
    adata_9.obs['SampleID'] = adata_9.obs.donor_id
    adata_9.obs['age'] = pd.to_numeric(adata_9.obs['development_stage'].str.split('-').str[0], errors='coerce')
    adata_9.obs['Dataset'] = 'COMET'
    adata_9.obs = adata_9.obs[['SampleID', 'Dataset', 'age', 'sex', 'disease']]
    return


@app.cell
def _(adata_9):
    adata_9.write_h5ad('../../data/adatas/COVID_ZSFG.h5ad')
    return


@app.cell
def _(sc):
    adata_10 = sc.read_h5ad('../../data/adatas_raw/COVID_Yoshida.h5ad')
    return (adata_10,)


@app.cell
def _(adata_10):
    adata_10.X = adata_10.raw.X.copy()
    del adata_10.raw
    del adata_10.uns
    del adata_10.obsm
    return


@app.cell
def _(adata_10):
    adata_10.var.index = adata_10.var.name
    adata_10.var.index = adata_10.var.index.astype(str)
    adata_10.var = adata_10.var[[]]
    return


@app.cell
def _(adata_10):
    adata_10.obs.development_stage = adata_10.obs.development_stage.astype(str)
    adata_10.obs.development_stage[adata_10.obs.development_stage == 'newborn stage (0-28 days)'] = '0-year-old stage'
    return


@app.cell
def _(adata_10, pd, sc):
    # One cell with the obs rewrite below: the checks read donor_id and sample_id, which
    # that rewrite drops, and marimo does not order cells by in-place mutation.
    # Yoshida et al.'s adult COVID-19 donors AP1-AP12 (no AP7) are also in the Cambridge
    # release (Stephenson et al.) under the same IDs, as the same libraries: 87-97% of each
    # Cambridge AP sample's cell barcodes reappear here. Kept once, in COVID_Cambridge.
    # Only obs is read (backed mode); the matrix is never loaded.
    _cambridge_ids = set(sc.read_h5ad('../../data/adatas_raw/Haniffa21COVID.h5ad',
                                      backed='r').obs.SampleID.astype(str))
    yoshida_keep = ~adata_10.obs.donor_id.astype(str).isin(_cambridge_ids).to_numpy()

    # SampleID is the donor, so a donor's acute and post-COVID samples would be pooled into
    # one sample with whichever disease label comes first. Dropping the Cambridge donors
    # removes every such donor today; raise if one ever returns.
    _samples_per_donor = (adata_10.obs.loc[yoshida_keep]
                          .groupby('donor_id', observed=True).sample_id.nunique())
    if (_samples_per_donor > 1).any():
        raise ValueError('COVID_Yoshida donors with more than one sample would be pooled: '
                         f'{_samples_per_donor[_samples_per_donor > 1].index.tolist()}')

    adata_10.obs['SampleID'] = adata_10.obs.donor_id
    adata_10.obs['age'] = pd.to_numeric(adata_10.obs['development_stage'].str.split('-').str[0], errors='coerce')
    adata_10.obs['Dataset'] = 'COVID_Yoshida'
    adata_10.obs = adata_10.obs[['SampleID', 'Dataset', 'age', 'sex', 'disease']]
    return (yoshida_keep,)


@app.cell
def _(adata_10, yoshida_keep):
    adata_10[yoshida_keep].copy().write_h5ad('../../data/adatas/COVID_Pediatric.h5ad')
    return


@app.cell
def _(sc):
    adata_11 = sc.read_h5ad('../../data/adatas_raw/Haniffa21COVID.h5ad')
    return (adata_11,)


@app.cell
def _(adata_11):
    adata_12 = adata_11[:, adata_11.var.feature_types == 'Gene Expression']
    return (adata_12,)


@app.cell
def _(adata_12):
    adata_12.var.index = adata_12.var.index.astype(str)
    adata_12.var = adata_12.var[[]]
    return


@app.cell
def _(adata_12, pd):
    adata_12.obs['age'] = pd.to_numeric(adata_12.obs.Age_interval.str[1:].str.split(',').str[0], errors='coerce') + 5
    adata_12.obs['sex'] = adata_12.obs.Sex
    adata_12.obs['disease'] = adata_12.obs.Status
    adata_12.obs['Dataset'] = 'COVID_Haniffa'
    adata_12.obs = adata_12.obs[['SampleID', 'Dataset', 'age', 'sex', 'disease']]
    return


@app.cell
def _(adata_12):
    adata_12.write_h5ad('../../data/adatas/COVID_Cambridge.h5ad')
    return


@app.cell
def _(sc):
    adata_13 = sc.read_h5ad('../../data/adatas_raw/HIHA.h5ad')
    return (adata_13,)


@app.cell
def _(adata_13):
    adata_13
    return


@app.cell
def _(ad, adata_13):
    new_adata = ad.AnnData(adata_13.raw.X.copy())
    new_adata.obs = adata_13.obs.copy()
    new_adata.var = adata_13.raw.var.copy()
    return (new_adata,)


@app.cell
def _(adata_13, gc, new_adata):
    del adata_13
    adata_14 = new_adata
    gc.collect()
    return (adata_14,)


@app.cell
def _(adata_14):
    adata_14.obs['SampleID'] = 'HIHA-' + adata_14.obs['subject.subjectGuid'].astype(str)
    adata_14.obs['age'] = adata_14.obs['subject.ageAtFirstDraw']
    adata_14.obs['sex'] = adata_14.obs['subject.biologicalSex']
    adata_14.obs['disease'] = 'healthy'
    adata_14.obs['Dataset'] = 'HIHA'
    adata_14.obs = adata_14.obs[['SampleID', 'Dataset', 'age', 'sex', 'disease']]
    return


@app.cell
def _(adata_14):
    adata_14.write_h5ad('../../data/adatas/HIHA.h5ad')
    return


@app.cell
def _(sc):
    adata_15 = sc.read_h5ad('../../data/adatas_raw/ALTRA.h5ad')
    return (adata_15,)


@app.cell
def _(adata_15):
    adata_15.X = adata_15.raw.X.copy()
    return


@app.cell
def _(adata_15):
    del adata_15.raw
    del adata_15.uns
    del adata_15.obsm
    del adata_15.obsp
    return


@app.cell
def _(adata_15):
    adata_15.obs['SampleID'] = 'ALTRA-' + adata_15.obs['subject.subjectGuid'].astype(str)
    adata_15.obs['age'] = adata_15.obs['sample.subjectAgeAtDraw']
    adata_15.obs['sex'] = adata_15.obs['subject.biologicalSex']
    adata_15.obs['disease'] = adata_15.obs['subject.diseaseGroup'].astype(str) + '-' + adata_15.obs['subject.progressionGroup'].astype(str)
    adata_15.obs['Dataset'] = 'ALTRA'
    adata_15.obs = adata_15.obs[['SampleID', 'Dataset', 'age', 'sex', 'disease']]
    return


@app.cell
def _(adata_15):
    adata_15.write_h5ad('../../data/adatas/ALTRA.h5ad')
    return


@app.cell
def _(gc):
    gc.collect()
    return


@app.cell
def _(sc):
    adata_16 = sc.read_h5ad('../../data/adatas_raw/ImmOfAging.h5ad')
    return (adata_16,)


@app.cell
def _(adata_16):
    adata_16
    return


@app.cell
def _(adata_16):
    del adata_16.uns
    del adata_16.obsm
    return


@app.cell
def _(adata_16):
    adata_16.obs['subject.ageAtFirstDraw'] = adata_16.obs['subject.ageAtFirstDraw'].astype(str)
    adata_16.obs.loc[adata_16.obs['subject.ageAtFirstDraw'] == '89+', 'subject.ageAtFirstDraw'] = '90'
    return


@app.cell
def _(adata_16):
    adata_16.obs['SampleID'] = adata_16.obs['subject.subjectGuid'].astype(str)
    adata_16.obs['age'] = adata_16.obs['subject.ageAtFirstDraw'].astype(int)
    adata_16.obs['sex'] = adata_16.obs['subject.biologicalSex']
    adata_16.obs['disease'] = 'healthy'
    adata_16.obs['Dataset'] = 'ImmOfAging'
    adata_16.obs = adata_16.obs[['SampleID', 'Dataset', 'age', 'sex', 'disease']]
    return


@app.cell
def _(adata_16, np):
    _sids = adata_16.obs.SampleID.unique()
    _assignments = np.array(range(len(_sids))) % 3
    sids_0 = _sids[_assignments == 0]
    sids_1 = _sids[_assignments == 1]
    sids_2 = _sids[_assignments == 2]
    return sids_0, sids_1, sids_2


@app.cell
def _(adata_16, sids_0, sids_1, sids_2):
    adata_16[adata_16.obs.SampleID.isin(sids_0)].write_h5ad('../../data/adatas/ImmOfAging_1.h5ad')
    adata_16[adata_16.obs.SampleID.isin(sids_1)].write_h5ad('../../data/adatas/ImmOfAging_2.h5ad')
    adata_16[adata_16.obs.SampleID.isin(sids_2)].write_h5ad('../../data/adatas/ImmOfAging_3.h5ad')
    return


@app.cell
def _(adata_16, gc):
    del adata_16
    gc.collect()
    return


@app.cell
def _(os, pd, sc, tqdm):
    metadata_4 = pd.read_csv('../../data/adatas_raw/cSLE/metadata.csv')
    dir_files = pd.Series(sorted(os.listdir('../../data/adatas_raw/cSLE/')))
    adatas = []
    for row in tqdm(metadata_4.iterrows(), total=len(metadata_4)):
        row = row[1]
        fname = dir_files[dir_files.str.startswith(row.samplename)].iloc[0]
        fname = fname.split('_b')[0] + '_'
        adata_17 = sc.read_10x_mtx(path='../../data/adatas_raw/cSLE/', prefix=fname)
        adata_17.obs['SampleID'] = row.Names
        adata_17.obs['age'] = row.Age
        adata_17.obs['sex'] = row.Gender
        adata_17.obs['disease'] = 'healthy'
        adata_17.obs.loc[adata_17.obs.SampleID.str.contains('SLE'), 'disease'] = 'SLE'
        adata_17.obs['Dataset'] = 'cSLE'
        adatas.append(adata_17)
    return (adatas,)


@app.cell
def _(ad, adatas):
    adata_18 = ad.concat(adatas)
    del adatas
    return (adata_18,)


@app.cell
def _(adata_18):
    adata_18.write_h5ad('../../data/adatas/cSLE.h5ad')
    return


@app.cell
def _(sc):
    adata_19 = sc.read_h5ad('../../data/adatas_raw/InflammationAtlas.h5ad')
    return (adata_19,)


@app.cell
def _(adata_19, gc):
    adata_20 = adata_19[adata_19.obs.sampleID.str.startswith('SCGT')]
    gc.collect()
    return (adata_20,)


@app.cell
def _(sc):
    adata_val = sc.read_h5ad('../../data/adatas_raw/InflammationAtlasVal.h5ad')
    return (adata_val,)


@app.cell
def _(adata_val, gc):
    adata_val_1 = adata_val[adata_val.obs.sampleID.str.startswith('SCGT')]
    gc.collect()
    return (adata_val_1,)


@app.cell
def _(pd):
    metadata_5 = pd.read_csv('../../data/adatas_raw/InflammationAtlasMetadata.csv')
    metadata_5 = metadata_5[['studyID', 'sampleID', 'patientID', 'disease', 'sex', 'age']]
    metadata_5 = metadata_5[metadata_5.studyID.str.startswith('SCGT')]
    return (metadata_5,)


@app.cell
def _(ad, adata_20, adata_val_1):
    adata_21 = ad.concat([adata_20, adata_val_1])
    return (adata_21,)


@app.cell
def _(metadata_5):
    metadata_5
    return


@app.cell
def _(adata_21, metadata_5, pd):
    adata_21.obs = pd.merge(adata_21.obs, metadata_5, on='sampleID', how='left')
    return


@app.cell
def _(adata_21):
    adata_21.obs['Dataset'] = 'InflammationAtlas'
    adata_21.obs = adata_21.obs[['sampleID', 'Dataset', 'age', 'sex', 'disease']]
    adata_21.obs.columns = ['SampleID', 'Dataset', 'age', 'sex', 'disease']
    return


@app.cell
def _(adata_21, gseapy):
    queries = {'ensembl_gene_id': adata_21.var.index.tolist()}
    results = gseapy.Biomart().query(dataset='hsapiens_gene_ensembl', attributes=['ensembl_gene_id', 'external_gene_name'], filters=queries)
    results = results.set_index('ensembl_gene_id')
    return (results,)


@app.cell
def _(results):
    results_1 = results.dropna()
    return (results_1,)


@app.cell
def _(adata_21, results_1):
    adata_22 = adata_21[:, adata_21.var.index.isin(results_1.index)]
    return (adata_22,)


@app.cell
def _(adata_22):
    adata_22.var.insert(0, 'ensembl_gene', adata_22.var.index.tolist())
    return


@app.cell
def _(adata_22, results_1):
    adata_22.var = adata_22.var.set_index(results_1.loc[adata_22.var.index].external_gene_name.values)
    return


@app.cell
def _(adata_22):
    adata_22.write_h5ad('../../data/adatas/InflammationAtlas.h5ad')
    return


@app.cell
def _(sc):
    adata_23 = sc.read_h5ad('../../data/adatas_raw/CIMA_RNA_6484974cells_36326genes_compressed.h5ad')
    return (adata_23,)


@app.cell
def _(adata_23):
    adata_23.obs['Dataset'] = 'CIMA'
    adata_23.obs['disease'] = 'healthy'
    adata_23.obs = adata_23.obs[['sample', 'Dataset', 'age', 'sex', 'disease']]
    return


@app.cell
def _(adata_23):
    adata_23.obs.columns = ['SampleID', 'Dataset', 'age', 'sex', 'disease']
    return


@app.cell
def _(adata_23):
    adata_23.var = adata_23.var[[]]
    return


@app.cell
def _(adata_23):
    del adata_23.obsm
    del adata_23.obsp
    del adata_23.uns
    return


@app.cell
def _(adata_23, gc):
    del adata_23.X
    gc.collect()
    adata_23.X = adata_23.layers['counts']
    del adata_23.layers['counts']
    return


@app.cell
def _(adata_23, np):
    _sids = adata_23.obs.SampleID.unique()
    _assignments = np.array(range(len(_sids))) % 4
    sids_0_1 = _sids[_assignments == 0]
    sids_1_1 = _sids[_assignments == 1]
    sids_2_1 = _sids[_assignments == 2]
    sids_3 = _sids[_assignments == 3]
    return sids_0_1, sids_1_1, sids_2_1, sids_3


@app.cell
def _(adata_23, sids_0_1, sids_1_1, sids_2_1, sids_3):
    adata_23[adata_23.obs.SampleID.isin(sids_0_1)].write_h5ad('../../data/adatas/CIMA_1.h5ad')
    adata_23[adata_23.obs.SampleID.isin(sids_1_1)].write_h5ad('../../data/adatas/CIMA_2.h5ad')
    adata_23[adata_23.obs.SampleID.isin(sids_2_1)].write_h5ad('../../data/adatas/CIMA_3.h5ad')
    adata_23[adata_23.obs.SampleID.isin(sids_3)].write_h5ad('../../data/adatas/CIMA_4.h5ad')
    return


@app.cell
def _(csr_matrix, h5py, np, os, pd, read_elem, tqdm, write_elem):
    # [[sec:00.perturb-ingest]] CRISPRi screen ingest
    # The marson2025 perturb files are ~130 GB each (12 donor x condition files,
    # ~3M cells x 18k genes) and cannot be loaded into memory. We stream through X
    # in contiguous row-blocks read straight from the source CSR (h5py) and split
    # each file into shards small enough for the downstream v-estimation pipeline.
    #
    # Splitting rule: each guide (perturbed_gene_name) is one SampleID and MUST
    # stay whole (all its cells in one shard) so its v estimate is computed from
    # the complete sample. Targeting guides are balanced across N_TARGET_BINS
    # shards by kept-cell count; NTC (the control, disease='Healthy') is one
    # sample too and gets its own dedicated shard.
    #
    # Genes are filtered to protein-coding only (var index is the HGNC gene_name).
    # This drops columns, so each cell's post-filter nnz differs from the source;
    # a cheap indices-only counting pass computes the filtered nnz per cell so the
    # output can still be preallocated at its exact size.
    #
    # Speed: each output CSR is preallocated at its exact (post-filter) nnz and
    # written into fixed slots -- no resizing, no indptr accumulation, and a
    # contiguous on-disk layout that reads back fast. Column indices are int32
    # (<18k genes) rather than the source int64, cutting output size by a third.

    MIN_GUIDE_CELLS = 100      # drop guides with <=20 cells (existing filter)
    N_TARGET_BINS = 3        # targeting-guide shards per input file (NTC extra)
    CELL_BLOCK = 50_000       # rows read per streaming step; bounds peak memory

    perturb_dir = '../../data/adatas_raw/marson2025_tcell_perturb'
    out_dir = '../../data/adatas/CD4_Perturb'
    protein_coding = set(pd.read_csv('../../data/gene_counts/protein_coding_genes.csv')['gene'])
    os.makedirs(out_dir, exist_ok=True)

    for f in os.listdir(perturb_dir):
        print(f)
        base = f.split('.')[0]
        src = h5py.File(f'{perturb_dir}/{f}', 'r')

        obs = read_elem(src['obs'])
        n_obs = len(obs)
        indptr = src['X/indptr'][:]          # small (n_obs+1 int64); read once

        # Column filter: keep only protein-coding genes and build the old->new
        # column-index map (-1 = dropped) used to remap X during streaming.
        gene_names = read_elem(src['var']).gene_name.astype(str).values
        keep_gene = np.array([g in protein_coding for g in gene_names])
        col_map = np.full(len(gene_names), -1, dtype='int32')
        col_map[keep_gene] = np.arange(int(keep_gene.sum()), dtype='int32')
        n_genes = int(keep_gene.sum())
        var_df = pd.DataFrame(index=gene_names[keep_gene])

        # Counting pass: post-filter nnz per cell (reads only the indices array).
        row_nnz = np.empty(n_obs, dtype='int64')
        for start in tqdm(range(0, n_obs, CELL_BLOCK), desc=f'{base} count'):
            stop = min(start + CELL_BLOCK, n_obs)
            p0, p1 = int(indptr[start]), int(indptr[stop])
            kept = keep_gene[src['X/indices'][p0:p1]]
            entry_csum = np.concatenate([[0], np.cumsum(kept)])
            local_indptr = indptr[start:stop + 1] - p0
            row_nnz[start:stop] = entry_csum[local_indptr[1:]] - entry_csum[local_indptr[:-1]]

        gene = obs.perturbed_gene_name.astype(str)
        valid_genes = obs.perturbed_gene_name.value_counts()
        valid_genes = valid_genes.index[valid_genes > MIN_GUIDE_CELLS]
        keep = (
            (~obs.low_quality)
            & (obs.guide_group == 'targeting single sgRNA')
            & (obs.perturbed_gene_name.isin(valid_genes))
        ).values

        # Greedy balance: assign each targeting guide (largest first) to the
        # currently-lightest shard, so shards end up ~equal in cell count.
        target_counts = gene[keep & (gene != 'NTC').values].value_counts()
        bin_load = np.zeros(N_TARGET_BINS, dtype='int64')
        gene_bin = {}
        for guide_name, guide_count in target_counts.items():
            b = int(bin_load.argmin())
            gene_bin[guide_name] = b
            bin_load[b] += guide_count

        # Per-cell shard label: 0..N_TARGET_BINS-1 = targeting bins, N_TARGET_BINS
        # = NTC shard, -1 = dropped by the filter.
        labels = np.full(n_obs, -1, dtype='int32')
        labels[keep & (gene == 'NTC').values] = N_TARGET_BINS
        target_mask = keep & (gene != 'NTC').values
        labels[target_mask] = gene.map(gene_bin).values[target_mask].astype('int32')

        # Shared metadata for every shard (matches the schema of the other datasets).
        disease = np.where(gene.values == 'NTC', 'Healthy', 'Perturb_' + gene.values)
        proc_obs = pd.DataFrame(index=obs.index)
        proc_obs['SampleID'] = base + '-' + disease
        proc_obs['Dataset'] = 'CD4_Perturb'
        proc_obs['age'] = pd.to_numeric(pd.Series(pd.NA, index=obs.index), errors='coerce')
        proc_obs['sex'] = pd.Series(pd.NA, index=obs.index).astype(str)
        proc_obs['disease'] = disease

        # Preallocate each non-empty shard at its exact final nnz. shard_indptr is
        # built directly from row_nnz (no streaming needed for it), and data/indices
        # are contiguous fixed-size datasets we fill by advancing a per-shard cursor.
        shards = {}
        for label in np.unique(labels[labels >= 0]):
            positions = np.where(labels == label)[0]
            shard_indptr = np.concatenate([[0], np.cumsum(row_nnz[positions])]).astype('int64')
            total_nnz = int(shard_indptr[-1])
            name = f'{base}_NTC' if label == N_TARGET_BINS else f'{base}_{label}'
            fh = h5py.File(f'{out_dir}/{name}.h5ad', 'w')
            fh.attrs['encoding-type'] = 'anndata'
            fh.attrs['encoding-version'] = '0.1.0'
            write_elem(fh, 'obs', proc_obs.iloc[positions])
            write_elem(fh, 'var', var_df)
            for empty_key in ('layers', 'obsm', 'varm', 'obsp', 'varp', 'uns'):
                write_elem(fh, empty_key, {})
            x_group = fh.create_group('X')
            x_group.attrs['encoding-type'] = 'csr_matrix'
            x_group.attrs['encoding-version'] = '0.1.0'
            x_group.attrs['shape'] = np.array([len(positions), n_genes], dtype='int64')
            x_group.create_dataset('indptr', data=shard_indptr)
            x_group.create_dataset('data', shape=(total_nnz,), dtype='int32')     # int UMI counts
            x_group.create_dataset('indices', shape=(total_nnz,), dtype='int32')  # <18k genes
            shards[label] = {'fh': fh, 'cursor': 0}

        # Main pass: read a contiguous row-block from the source CSR, drop the
        # non-protein-coding entries and remap the surviving columns to the new
        # gene axis, then split per shard and write into the preallocated slots in
        # original cell order (so it aligns with the obs written above).
        for start in tqdm(range(0, n_obs, CELL_BLOCK), desc=f'{base} write'):
            stop = min(start + CELL_BLOCK, n_obs)
            p0, p1 = int(indptr[start]), int(indptr[stop])
            src_indices = src['X/indices'][p0:p1]
            entry_keep = keep_gene[src_indices]                 # protein-coding entries
            local_indptr = indptr[start:stop + 1] - p0
            new_local_indptr = np.concatenate([[0], np.cumsum(entry_keep)])[local_indptr]
            block = csr_matrix(
                (np.rint(src['X/data'][p0:p1][entry_keep]),     # counts -> integers
                 col_map[src_indices[entry_keep]],              # remap to new gene axis
                 new_local_indptr),
                shape=(stop - start, n_genes),
            )
            block_labels = labels[start:stop]

            for label, shard in shards.items():
                rows = np.where(block_labels == label)[0]
                if len(rows) == 0:
                    continue
                sub = block[rows]
                m = sub.data.shape[0]
                cursor = shard['cursor']
                x_group = shard['fh']['X']
                x_group['data'][cursor:cursor + m] = sub.data        # float -> int32 on write
                x_group['indices'][cursor:cursor + m] = sub.indices  # int64 -> int32 on write
                shard['cursor'] = cursor + m

        for shard in shards.values():
            shard['fh'].close()
        src.close()
    return (obs,)


@app.cell
def _(sc):
    adata_test = sc.read_h5ad('../../data/adatas/CD4_Perturb/D1_Rest_2.h5ad')
    return (adata_test,)


@app.cell
def _(adata_test):
    adata_test.obs.SampleID.value_counts()
    return


if __name__ == "__main__":
    app.run()
