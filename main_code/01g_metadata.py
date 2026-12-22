import marimo

__generated_with = "0.23.6"
app = marimo.App()


@app.cell
def _():
    import scanpy as sc
    import numpy as np
    import pandas as pd
    import os
    import gc

    return gc, os, pd, sc


@app.cell
def _(os):
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    return


@app.cell
def _(gc, os, sc):
    metadatas = []

    for f in sorted(os.listdir('../../data/adatas')):
        print(f)
        adata = sc.read_h5ad('../../data/adatas/'+f, backed=True)
        if 'AIDA' in f:
            adata.obs.Dataset = 'AIDA'
        metadatas.append(adata.obs)
        del adata
        gc.collect()
    return (metadatas,)


@app.cell
def _(metadatas, pd):
    metadata = pd.concat(metadatas)
    return (metadata,)


@app.cell
def _(metadata):
    metadata.Dataset.value_counts()
    return


@app.cell
def _(metadata):
    metadata_1 = metadata.groupby('SampleID').first()
    return (metadata_1,)


@app.cell
def _(metadata_1):
    metadata_1.sex.value_counts()
    return


@app.cell
def _(metadata_1, pd):
    metadata_1.loc[metadata_1.sex == 'M', 'sex'] = 'male'
    metadata_1.loc[metadata_1.sex == 'Male', 'sex'] = 'male'
    metadata_1.loc[metadata_1.sex == 'F', 'sex'] = 'female'
    metadata_1.loc[metadata_1.sex == 'Female', 'sex'] = 'female'
    metadata_1.loc[metadata_1.sex == 'unknown', 'sex'] = pd.NA
    metadata_1.loc[metadata_1.sex == '', 'sex'] = pd.NA
    return


@app.cell
def _(metadata_1, pd):
    metadata_1.age = pd.to_numeric(metadata_1.age, errors='coerce')
    return


@app.cell
def _(metadata_1):
    metadata_1[['disease']].value_counts()
    return


@app.cell
def _(metadata_1, pd):
    metadata_1.loc[metadata_1.disease == 'normal', 'disease'] = 'Healthy'
    metadata_1.loc[metadata_1.disease == 'healthy', 'disease'] = 'Healthy'
    metadata_1.loc[metadata_1.disease == 'Control (HC1)-nan', 'disease'] = 'Healthy'
    metadata_1.loc[metadata_1.disease == 'ACPA+ At-risk (ARI)-No Progression (NONC)', 'disease'] = 'Healthy'
    metadata_1.loc[metadata_1.disease == 'ACPA+ At-risk (ARI)-Progression (CONV)', 'disease'] = pd.NA
    metadata_1.loc[metadata_1.disease == 'ACPA+ Early RA (ERA)-nan', 'disease'] = 'RA'
    metadata_1.loc[metadata_1.disease == 'COVID-19', 'disease'] = 'COVID'
    metadata_1.loc[metadata_1.disease == 'Covid', 'disease'] = 'COVID'
    metadata_1.loc[metadata_1.disease == 'Non_covid', 'disease'] = pd.NA
    metadata_1.loc[metadata_1.disease == 'systemic lupus erythematosus', 'disease'] = 'SLE'
    return


@app.cell
def _(metadata_1):
    metadata_1.loc[metadata_1.Dataset == 'ALTRA', 'Dataset'] = 'RA_ALTRA'
    metadata_1.loc[metadata_1.Dataset == 'COMBAT', 'Dataset'] = 'COVID_COMBAT'
    metadata_1.loc[metadata_1.Dataset == 'COVID_atlas', 'Dataset'] = 'COVID_SC4'
    metadata_1.loc[metadata_1.Dataset == 'COVID_Haniffa', 'Dataset'] = 'COVID_Cambridge'
    metadata_1.loc[metadata_1.Dataset == 'COVID_Yoshida', 'Dataset'] = 'COVID_Pediatric'
    metadata_1.loc[metadata_1.Dataset == 'COMET', 'Dataset'] = 'COVID_ZSFG'
    metadata_1.loc[metadata_1.Dataset == 'SLE', 'Dataset'] = 'SLE_CLUES'
    metadata_1.loc[metadata_1.Dataset == 'cSLE', 'Dataset'] = 'SLE_Pediatric'
    sorted(metadata_1.Dataset.unique())
    return


@app.cell
def _(metadata_1):
    metadata_1[['disease']].value_counts()
    return


@app.cell
def _(metadata_1):
    # [[sec:01g.sample-metadata]] One row of harmonized age, sex, disease and dataset labels per sample
    metadata_1.to_csv('../../data/metadata/metadata.csv')
    return


if __name__ == "__main__":
    app.run()
