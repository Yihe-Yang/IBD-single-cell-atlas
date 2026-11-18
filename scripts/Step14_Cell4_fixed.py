"""Run from the Step14 notebook with %run -i after Cells 1–3."""
import gc
import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad
import scanpy as sc
from sklearn.neighbors import KNeighborsTransformer
from importlib.metadata import version

class CSRNeighborsTransformer(KNeighborsTransformer):
    def fit_transform(self, X, y=None):
        return sp.csr_matrix(super().fit_transform(X, y))


def graph_and_leiden(obj):
    transformer = CSRNeighborsTransformer(
        n_neighbors=15, mode="distance", algorithm="brute",
        metric="euclidean", n_jobs=4,
    )
    sc.pp.neighbors(obj, n_neighbors=15, n_pcs=30, use_rep="X_pca",
                    transformer=transformer, random_state=42)
    for key in ("distances", "connectivities"):
        graph = sp.csr_matrix(obj.obsp[key])
        assert graph.shape == (obj.n_obs, obj.n_obs)
        assert graph.nnz > 0 and np.isfinite(graph.data).all()
        obj.obsp[key] = graph
    print("Neighbors: PASS", flush=True)
    sc.tl.leiden(obj, resolution=0.6, key_added="cluster", random_state=42,
                 flavor="igraph", directed=False, n_iterations=2)
    obj.uns["neighbors_backend"] = "sklearn exact KNN; CSR matrix output"
    obj.uns["leiden_backend"] = "igraph; undirected; modularity; 2 iterations"
    assert obj.obs["cluster"].notna().all()
    print("Leiden: PASS", flush=True)


# Fail fast on a small synthetic dataset before the expensive full run.
required = ("files", "qc", "markers", "ANALYSIS")
for name in required:
    if name not in globals():
        raise RuntimeError(f"Missing {name}: run Step14 Cells 1–3 first.")
assert len(files) == 11 and len(qc) == 60110
rng = np.random.default_rng(42)
probe = ad.AnnData(sp.csr_matrix(rng.poisson(1, (100, 60)), dtype=np.float32))
probe.obsm["X_pca"] = rng.normal(size=(100, 40)).astype(np.float32)
graph_and_leiden(probe)
sc.tl.umap(probe, random_state=42)
assert np.isfinite(probe.obsm["X_umap"]).all()
del probe
print("Synthetic graph / Leiden / UMAP compatibility test: PASS", flush=True)

# Clear residues of an interrupted run, but preserve Cells 1–3.
for name in ("work", "parts", "a"):
    globals().pop(name, None)
gc.collect()
all_clusters = []
all_markers = []
all_expression = []
all_coverage = []
lookup = qc.set_index("cell_uid", verify_integrity=True)
panel = sorted({gene for genes in markers.values() for gene in genes})

for compartment in ("IEL", "LPL"):
    print(f"\nProcessing: {compartment}", flush=True)
    parts = []
    for path in files:
        a = ad.read_h5ad(path)
        groups = a.obs["tissue_compartment"].astype(str)
        if not groups.eq(compartment).any():
            del a
            continue
        assert groups.eq(compartment).all(), path
        a.obs["original_cell_id"] = a.obs_names.astype(str)
        a.obs_names = pd.Index(a.obs["sample_uid"].astype(str) + ":" + a.obs["barcode"].astype(str))
        assert a.obs_names.is_unique and a.obs_names.isin(lookup.index).all()
        mask = lookup.loc[a.obs_names, "qc_pass_provisional"].to_numpy(dtype=bool)
        a = a[mask].copy()
        a.X = sp.csr_matrix(a.X, dtype=np.float32)
        assert np.isfinite(a.X.data).all()
        assert (a.X.data >= 0).all()
        assert np.allclose(a.X.data, np.round(a.X.data), rtol=0, atol=0)
        if a.n_obs:
            parts.append(a)
        del a
    assert parts, compartment
    reference = parts[0].var.copy()
    work = ad.concat(parts, join="inner", merge="same")
    assert work.obs_names.is_unique
    assert work.var_names.equals(reference.index)
    work.var["gene_name"] = reference["gene_name"].astype(str)
    del parts
    gc.collect()
    work.X = sp.csr_matrix(work.X, dtype=np.float32)
    sc.pp.normalize_total(work, target_sum=1e4)
    sc.pp.log1p(work)
    work.X = sp.csr_matrix(work.X, dtype=np.float32)
    sc.pp.highly_variable_genes(work, n_top_genes=3000, flavor="seurat")
    symbols = work.var["gene_name"].astype(str)
    work.var.loc[symbols.str.startswith(("MT-", "RPS", "RPL")), "highly_variable"] = False
    assert work.var["highly_variable"].sum() > 40
    sc.tl.pca(work, n_comps=40, mask_var="highly_variable", svd_solver="arpack", random_state=42)
    print("PCA: PASS", flush=True)
    graph_and_leiden(work)
    sc.tl.umap(work, random_state=42)
    print("UMAP: PASS", flush=True)
    sc.tl.rank_genes_groups(work, groupby="cluster", method="wilcoxon", n_genes=50, use_raw=False)
    de = sc.get.rank_genes_groups_df(work, group=None)
    de["gene_symbol"] = de["names"].map(work.var["gene_name"])
    de["tissue_compartment"] = compartment
    cluster_obs = work.obs[["sample_id", "sample_uid", "donor_id", "disease", "tissue_compartment", "inflammation", "original_cell_id", "barcode", "cluster"]].copy()
    cluster_obs["cluster_uid"] = compartment + "_" + cluster_obs["cluster"].astype(str)
    cluster_obs["UMAP1"] = work.obsm["X_umap"][:, 0]
    cluster_obs["UMAP2"] = work.obsm["X_umap"][:, 1]
    cluster_obs.index.name = "cell_uid"
    expression_rows = []
    coverage_rows = []
    cluster_masks = {str(c): work.obs["cluster"].eq(c).to_numpy() for c in work.obs["cluster"].unique()}
    for gene in panel:
        positions = np.flatnonzero(symbols.eq(gene).to_numpy())
        coverage_rows.append({"tissue_compartment": compartment, "gene_symbol": gene, "n_matching_features": len(positions)})
        if len(positions) != 1:
            continue
        expression = work.X[:, positions[0]]
        if sp.issparse(expression):
            expression = expression.toarray()
        expression = np.asarray(expression).ravel()
        for cluster, mask in cluster_masks.items():
            values = expression[mask]
            expression_rows.append({"tissue_compartment": compartment, "cluster": cluster, "cluster_uid": compartment + "_" + cluster, "gene_symbol": gene, "n_cells": len(values), "mean_log_expression": float(values.mean()), "fraction_expressing": float((values > 0).mean())})
    work.uns["expression_status"] = "Log-normalized annotation working copy; not raw counts"
    work.uns["annotation_software_versions"] = {pkg: version(pkg) for pkg in ("scanpy", "anndata", "scipy", "numpy", "scikit-learn", "umap-learn", "igraph")}
    work.write_h5ad(ANALYSIS / f"GSE157477_{compartment}_working_v1.h5ad", compression="gzip")
    all_clusters.append(cluster_obs)
    all_markers.append(de)
    all_expression.extend(expression_rows)
    all_coverage.extend(coverage_rows)
    print(f"{compartment} | Cells: {work.n_obs} | Clusters: {work.obs['cluster'].nunique()} | PASS", flush=True)
    sc.pl.umap(work, color=["cluster", "donor_id", "disease", "inflammation"], ncols=2)
    del work
    gc.collect()

assert len(all_clusters) == len(all_markers) == 2
expected = set(qc.loc[qc["qc_pass_provisional"], "cell_uid"])
combined = pd.concat(all_clusters)
assert combined.index.is_unique and set(combined.index) == expected
print("Compartment clustering: COMPLETE", flush=True)
print(f"Total QC-passed cells clustered: {len(combined)}", flush=True)
print("Ready for original Cell 5", flush=True)
