#!/usr/bin/env python
"""
IBD_integration_pipeline.py
===========================
One script for the whole integration workflow, following the standard scanpy order:

    load raw counts -> QC -> normalize_total + log1p (on ALL genes of each dataset)
    -> highly variable genes -> scale -> PCA (elbow plot) -> [Harmony]
    -> neighbors (euclidean) -> Louvain/Leiden -> UMAP -> evaluation

Three modes
-----------
reproduce : Re-run GSE266546 (Nat Commun 2024, "LND" Crohn's disease paper) with the
            parameters reported in the paper and check whether we recover the authors'
            cell types. Endoscopic TI + AC cells are analysed together, as in the paper.
            Paper parameters (Methods): drop cells with >40% mito reads, <500 UMI,
            <200 or >=6,000 genes; drop samples with <100 cells; normalize to 10,000;
            top 2,000 HVGs (variance-mean fit); scale; PCA; top 10 PCs; kNN k=20;
            Louvain resolution 0.8; no batch correction reported.
genes     : Gene-overlap diagnostic. How many genes does each dataset have, how many are
            shared, and how much does each dataset (e.g. GSE125527) shrink the shared set?
perdataset: Embed each dataset on its own (no batch correction) and check whether the authors'
            labels separate. Answers: is a messy integrated UMAP caused by the method or by the labels?
atlas     : Global multi-dataset integration (all cell types, not one lineage) with a
            small parameter grid: HVG 1500/2000/3000, PCs from the elbow plot (25-50),
            Harmony batch = none / dataset / donor, n_neighbors 15/30/50, euclidean.

Environment (tested on Cayuga, Python 3.11)
-------------------------------------------
pip install scanpy==1.11.5 "scipy<1.16" "umap-learn<0.6" "pynndescent<0.6" harmonypy python-igraph leidenalg scikit-misc tabulate
(newer scipy / umap-learn / pynndescent break scanpy 1.11's neighbors step)

Examples (on Cayuga)
--------------------
python IBD_integration_pipeline.py reproduce --base /path/to/IBD --out results/reproduce_GSE266546
python IBD_integration_pipeline.py reproduce --base /path/to/IBD --out results/reproduce_GSE266546_subcluster \
       --variants paper --subcluster --cache-dir results/reproduce_GSE266546/cache
python IBD_integration_pipeline.py genes     --base /path/to/IBD --out results/gene_check
python IBD_integration_pipeline.py perdataset --base /path/to/IBD --out results/perdataset_check
python IBD_integration_pipeline.py atlas     --base /path/to/IBD --out results/atlas_v1

Quick test with fewer cells / fewer settings:
python IBD_integration_pipeline.py reproduce --base . --out test_repro --tissue AC --variants paper
python IBD_integration_pipeline.py atlas --base . --out test_atlas --max-cells-per-sample 100 \
       --hvg 2000 --batch none dataset --neighbors 30
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import anndata as ad
import scanpy as sc
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

SEED = 0
sc.settings.verbosity = 1
sc.settings.n_jobs = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 1  # CPUs given by SLURM
sc.settings.figdir = "."

# Canonical markers: used for the gene check and for marker dot plots.
MARKERS = {
    "T/NK": ["PTPRC", "CD3E", "CD4", "CD8A", "IL7R", "NKG7", "GNLY"],
    "B/Plasma": ["MS4A1", "CD79A", "JCHAIN", "MZB1"],
    "Myeloid": ["LYZ", "CD14", "CD68", "C1QA", "S100A8", "CD1C"],
    "Mast": ["KIT", "TPSAB1"],
    "Epithelial": ["EPCAM", "KRT8", "KRT20", "MUC2", "TFF3", "LGR5", "OLFM4"],
    "Stromal": ["COL1A1", "COL3A1", "PECAM1", "VWF"],
    "Cycling": ["MKI67", "TOP2A"],
}

# GSE266546 author cell types -> broad compartments (for broad-level agreement).
GSE266546_BROAD = {
    "T": "T/NK", "T Proliferating": "T/NK", "NK": "T/NK",
    "B": "B/Plasma", "B Proliferating": "B/Plasma", "Plasma": "B/Plasma",
    "Recruited Macro.": "Myeloid", "Resident Macro.": "Myeloid", "Neutrophils": "Myeloid",
    "Mast": "Mast", "Fibro.": "Stromal", "Endo.": "Stromal",
}  # everything else in this dataset is epithelial

# The 17 labels of the paper's Fig 1C UMAP ("Annotation"); the GEO Celltypes column has 28 finer labels.
GSE266546_FIG1C = {
    "Stem": "Stem", "Cycling TA": "Cycling TA",
    "Early Colonocyte": "Colonocyte", "Intermediate Colonocyte": "Colonocyte", "Mature Colonocyte": "Colonocyte",
    "Early Enterocyte": "Enterocyte", "Intermediate Enterocyte": "Enterocyte", "Mature Enterocyte": "Enterocyte",
    "Goblet Proliferating": "Goblet Proliferating",
    "Early Goblet": "Goblet", "Mature Goblet": "Goblet",
    "BEST4/OTOP2": "BEST4/OTOP2", "EEC": "EEC", "Tuft": "Tuft", "Paneth": "Paneth",
    "B": "B", "B Proliferating": "B", "Plasma": "Plasma",
    "Recruited Macro.": "Myeloid", "Resident Macro.": "Myeloid", "Neutrophils": "Myeloid",
    "NK": "NK", "T": "T", "T Proliferating": "T", "Mast": "Mast",
    "Fibro.": "Stromal", "Endo.": "Stromal",
}
FIG1C_ORDER = ["Stem", "Cycling TA", "Colonocyte", "Enterocyte", "Goblet Proliferating", "Goblet", "BEST4/OTOP2",
               "EEC", "Tuft", "Paneth", "B", "Plasma", "Myeloid", "NK", "T", "Mast", "Stromal"]


# Colours read off the Fig 1C legend (snapped to the ColorBrewer "Paired" colours where they match)
FIG1C_COLORS = {
    "Stem": "#ff7f00", "Cycling TA": "#fdbf6f", "Colonocyte": "#73abc7", "Enterocyte": "#a29cbe",
    "Goblet Proliferating": "#b2df8a", "Goblet": "#33a02c", "BEST4/OTOP2": "#979c31", "EEC": "#851e4f",
    "Tuft": "#33238b", "Paneth": "#651208", "B": "#bc862c", "Plasma": "#826ab1", "Myeloid": "#fb9a99",
    "NK": "#3087b6", "T": "#68c1a3", "Mast": "#bf5e16", "Stromal": "#aa5a2a",
}


LOCATION_COLORS = {"Ileum": "#ff7f0e", "Colon": "#1f77b4", "Blood": "#d62728", "Lymph node": "#2ca02c", "NA": "#bdbdbd"}


def location_from(obs):
    """Collapse intestinal_region / tissue to four locations, like the Tissue column of GSE266546."""
    reg = obs.get("intestinal_region", pd.Series("", index=obs.index)).astype(str).str.lower()
    tis = obs.get("tissue", pd.Series("", index=obs.index)).astype(str).str.lower()
    loc = pd.Series("NA", index=obs.index)
    loc[reg.str.contains("colon|rect|sigmoid")] = "Colon"
    loc[reg.str.contains("ileum")] = "Ileum"
    loc[tis.str.contains("blood")] = "Blood"
    loc[tis.str.contains("lymph")] = "Lymph node"
    cats = [c for c in LOCATION_COLORS if c in set(loc)]
    return pd.Categorical(loc, categories=cats)


def set_location_colors(h):
    if "location" in h.obs:
        h.obs["location"] = h.obs["location"].astype("category")
        h.uns["location_colors"] = [LOCATION_COLORS.get(c, "#bdbdbd") for c in h.obs["location"].cat.categories]


def many_colors(n, seed=SEED):
    """n distinguishable colours (scanpy falls back to plain grey above 102 categories)."""
    import colorsys
    rng = np.random.default_rng(seed)
    cols = []
    for i in range(n):
        hue = (i * 0.618033988749895) % 1.0
        light = (0.35, 0.5, 0.65)[i % 3]
        sat = (0.9, 0.65)[(i // 3) % 2]
        cols.append(matplotlib.colors.to_hex(colorsys.hls_to_rgb(hue, light, sat)))
    return list(rng.permutation(cols))


def set_many_colors(h, cols):
    """Give every categorical column with more than 102 categories its own random colours."""
    for c in cols:
        if c in h.obs:
            h.obs[c] = h.obs[c].astype("category")
            k = len(h.obs[c].cat.categories)
            if k > 102:
                h.uns[f"{c}_colors"] = many_colors(k)


def set_fig1c_colors(h, col="Celltypes_Fig1C"):
    """Give the Fig 1C labels the paper's colours (scanpy reads adata.uns['<col>_colors'])."""
    if col in h.obs:
        h.obs[col] = h.obs[col].astype("category")
        h.uns[f"{col}_colors"] = [FIG1C_COLORS.get(c, "#bdbdbd") for c in h.obs[col].cat.categories]


def fig1c_labels(obs):
    """Collapse the 28 GEO labels to the 17 of Fig 1C. LND (not shown in Fig 1C) is absorptive
    epithelium: counted as Enterocyte in ileum and Colonocyte in colon."""
    ct = obs["Celltypes"].astype(str)
    lab = ct.map(GSE266546_FIG1C)
    is_lnd = ct.eq("LND")
    ileum = obs["Tissue"].astype(str).str.lower().str.contains("ile")
    lab[is_lnd & ileum] = "Enterocyte"
    lab[is_lnd & ~ileum] = "Colonocyte"
    lab = lab.fillna(ct)                       # any label not in the table is kept as is
    cats = [c for c in FIG1C_ORDER if c in set(lab)] + sorted(set(lab) - set(FIG1C_ORDER))
    return pd.Categorical(lab, categories=cats)


def log(*msg):
    print(time.strftime("[%H:%M:%S]"), *msg, flush=True)


# ---------------------------------------------------------------------------
# Core steps (shared by all modes)
# ---------------------------------------------------------------------------
def add_qc(a):
    """QC metrics computed on ALL genes of the dataset (before any gene intersection)."""
    a.var["mt"] = np.asarray(a.var_names.astype(str).str.upper().str.startswith("MT-"), dtype=bool)
    sc.pp.calculate_qc_metrics(a, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
    return a


def filter_cells(a, min_counts, min_genes, max_genes, max_pct_mt, sample_key, min_cells_per_sample):
    n0 = a.n_obs
    keep = ((a.obs.total_counts >= min_counts) & (a.obs.n_genes_by_counts >= min_genes)
            & (a.obs.n_genes_by_counts < max_genes) & (a.obs.pct_counts_mt <= max_pct_mt))
    size = a.obs[sample_key].map(a.obs[sample_key][keep].value_counts()).fillna(0)
    keep = (keep & (size >= min_cells_per_sample)).to_numpy()
    if not keep.all():                      # avoid copying a large matrix when nothing is removed
        a = a[keep].copy()
    log(f"QC: {n0} -> {a.n_obs} cells")
    return a


def lognorm_from_library_size(counts, library_size, target=1e4):
    """normalize_total + log1p, using a library size measured on ALL genes."""
    scale = (target / np.maximum(np.asarray(library_size, dtype=np.float64), 1)).astype(np.float32)
    x = sp.csr_matrix(counts, dtype=np.float32, copy=True)   # one copy, then edit in place
    x.data *= np.repeat(scale, np.diff(x.indptr))
    np.log1p(x.data, out=x.data)
    return x


def choose_n_pcs(var_ratio, lo, hi):
    """Elbow = point farthest from the line joining the first and last PC; clipped to [lo, hi]."""
    y = np.asarray(var_ratio)
    x = np.arange(len(y))
    dx, dy = len(y) - 1, y[-1] - y[0]
    d = np.abs(dy * x - dx * (y - y[0])) / np.hypot(dx, dy)   # distance to the first-last line
    return int(np.clip(int(np.argmax(d)) + 1, lo, hi))


def elbow_plot(var_ratio, chosen, path, title):
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(np.arange(1, len(var_ratio) + 1), var_ratio, "o-", ms=3)
    ax.axvline(chosen, color="red", ls="--", label=f"n_pcs = {chosen}")
    ax.set_xlabel("PC"); ax.set_ylabel("variance ratio"); ax.set_title(title); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def hvg_scale_pca(a, n_hvg, batch_key=None, n_comps=50):
    """HVG on raw counts (seurat_v3 = Seurat 'vst'), then scale and PCA on HVGs only."""
    log(f"HVG (seurat_v3, n={n_hvg}, batch_key={batch_key})")
    sc.pp.highly_variable_genes(a, n_top_genes=n_hvg, flavor="seurat_v3", layer="counts",
                                batch_key=batch_key, subset=False)
    h = a[:, a.var.highly_variable.to_numpy()].copy()
    log("Scale + PCA")
    sc.pp.scale(h, max_value=10)
    h.X = h.X.astype(np.float32)            # halves memory of the dense scaled matrix
    sc.pp.pca(h, n_comps=n_comps, svd_solver="arpack", random_state=SEED)
    return h


HARMONY_MAX_ITER = int(os.environ.get("HARMONY_MAX_ITER", "30"))   # harmonypy default is 10; it stops early once converged


def run_harmony(h, key, n_pcs):
    import harmonypy as hm
    x = h.obsm["X_pca"][:, :n_pcs]
    ho = hm.run_harmony(x, h.obs[[key]].astype(str), vars_use=[key], random_state=SEED,
                        max_iter_harmony=HARMONY_MAX_ITER)
    z = np.asarray(ho.Z_corr)
    return z.T if z.shape[0] != h.n_obs else z


class _KNNAsMatrix:
    """Same approximate kNN scanpy uses by default for large data (PyNNDescent, euclidean, scanpy's
    n_trees/n_iters), but returned as a scipy csr_matrix: pynndescent >= 0.8 returns a csr_array,
    which scanpy 1.11 cannot read ("'csr_array' object has no attribute 'getnnz'")."""
    def __init__(self, n_obs, n_neighbors):
        from pynndescent import PyNNDescentTransformer
        self.t = PyNNDescentTransformer(n_neighbors=n_neighbors, metric="euclidean", random_state=SEED,
                                        n_jobs=sc.settings.n_jobs, n_trees=min(64, 5 + round(n_obs ** 0.5 / 20.0)),
                                        n_iters=max(5, round(np.log2(n_obs))))
    def get_params(self, deep=True):
        return self.t.get_params(deep)
    def fit(self, X, y=None):
        self.t.fit(X); return self
    def transform(self, X):
        return sp.csr_matrix(self.t.transform(X))
    def fit_transform(self, X, y=None):
        return sp.csr_matrix(self.t.fit_transform(X))


def graph_cluster_umap(h, rep, n_neighbors, method, resolution, cluster_key="cluster"):
    """Scanpy neighbors (euclidean, approximate kNN like scanpy's default, no brute force for big data),
    then clustering and UMAP."""
    transformer = _KNNAsMatrix(h.n_obs, n_neighbors) if h.n_obs >= 8192 else None  # small data: scanpy default
    sc.pp.neighbors(h, n_neighbors=n_neighbors, use_rep=rep, random_state=SEED, transformer=transformer)
    if method == "louvain":
        # Louvain via igraph (the 'louvain' pip package often segfaults with new igraph builds)
        import igraph as ig, random
        random.seed(SEED)
        c = h.obsp["connectivities"].tocoo()
        m = c.row < c.col
        gr = ig.Graph(n=h.n_obs, edges=list(zip(c.row[m], c.col[m])), edge_attrs={"weight": c.data[m]})
        part = gr.community_multilevel(weights="weight", resolution=resolution)
        h.obs[cluster_key] = pd.Categorical(np.asarray(part.membership).astype(str))
    else:
        sc.tl.leiden(h, resolution=resolution, flavor="igraph", n_iterations=2, directed=False,
                     random_state=SEED, key_added=cluster_key)
    sc.tl.umap(h, random_state=SEED)
    return h


UNRESOLVED = {"unresolved", "unknown", "nan", "", "none", "na"}


def evaluate(h, rep, label_key, batch_key=None, cluster_key="cluster", max_sil=20000):
    """Simple, transparent metrics.
    ARI/NMI    : agreement between our clusters and the reference labels.
    purity     : fraction of cells that carry the majority label of their cluster.
    label_asw  : silhouette of reference labels in the embedding (euclidean; higher = better separated).
    cross_batch: fraction of kNN neighbours from another batch, and that fraction divided by
                 what perfect random mixing would give (1 = fully mixed, 0 = no mixing).
    """
    out = {"n_cells": int(h.n_obs), "n_clusters": int(h.obs[cluster_key].nunique())}
    lab = h.obs[label_key].astype(str)
    ok = ~lab.str.strip().str.lower().isin(UNRESOLVED)
    if ok.sum() == 0:                       # no usable reference labels
        return {**out, "ARI": np.nan, "NMI": np.nan, "purity": np.nan}
    out["ARI"] = adjusted_rand_score(lab[ok], h.obs[cluster_key][ok])
    out["NMI"] = normalized_mutual_info_score(lab[ok], h.obs[cluster_key][ok])
    # purity: share of cells whose label equals the most common label of their cluster
    tab = pd.crosstab(h.obs[cluster_key][ok], lab[ok])
    out["purity"] = float(tab.max(axis=1).sum() / tab.to_numpy().sum())
    rng = np.random.default_rng(SEED)
    idx = np.flatnonzero(ok.to_numpy())
    if len(idx) > max_sil:
        idx = rng.choice(idx, max_sil, replace=False)
    emb = h.obsm[rep] if rep in h.obsm else h.X
    if lab.iloc[idx].nunique() > 1:
        out["label_asw"] = float(silhouette_score(emb[idx], lab.iloc[idx].to_numpy()))
    if batch_key is not None and h.obs[batch_key].nunique() > 1:
        g = h.obsp["distances"].tocsr()
        b = pd.Categorical(h.obs[batch_key]).codes
        rows = np.repeat(np.arange(h.n_obs), np.diff(g.indptr))
        frac = np.bincount(rows, weights=(b[rows] != b[g.indices]), minlength=h.n_obs) / np.maximum(np.diff(g.indptr), 1)
        p = np.bincount(b) / len(b)
        expected = 1 - np.sum(p ** 2)
        out[f"cross_{batch_key}_neighbors"] = float(frac.mean())
        out[f"cross_{batch_key}_mixing_ratio"] = float(frac.mean() / expected)
    return out


def umap_panel(h, colors, path, title):
    set_fig1c_colors(h); set_many_colors(h, colors); set_location_colors(h)
    ncol = min(3, len(colors)); nrow = int(np.ceil(len(colors) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.5 * ncol, 6 * nrow))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[len(colors):]:
        ax.axis("off")
    for ax, c in zip(axes, colors):
        many = h.obs[c].nunique() > 80
        sc.pl.umap(h, color=c, ax=ax, show=False, frameon=False, size=max(120000 / h.n_obs, 0.5),
                   legend_loc=None if many else "right margin", legend_fontsize=6,
                   title=f"{c}" + (" (legend hidden)" if many else ""))
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


def save_current(path):
    plt.gcf().savefig(path, dpi=150, bbox_inches="tight"); plt.close("all")


def scanpy_standard_figures(a, h, out, colors):
    """The figures of the scanpy clustering tutorial: QC violins, highly variable genes,
    PCA variance ratio (elbow) and PCA coloured by metadata."""
    fig_dir = out / "scanpy_figures"; fig_dir.mkdir(exist_ok=True)
    sc.pl.violin(a, ["n_genes_by_counts", "total_counts", "pct_counts_mt"], jitter=False, multi_panel=True, show=False)
    save_current(fig_dir / "1_qc_violin.png")
    sc.pl.highly_variable_genes(a, show=False)
    save_current(fig_dir / "2_highly_variable_genes.png")
    sc.pl.pca_variance_ratio(h, n_pcs=50, log=True, show=False)
    save_current(fig_dir / "3_pca_variance_ratio_elbow.png")
    sc.pl.pca(h, color=colors, ncols=2, show=False, legend_fontsize=6, wspace=0.5)
    save_current(fig_dir / "4_pca_by_metadata.png")


def umap_before_after(before, after, colors, path, titles):
    """Rows = embeddings (e.g. PCA only vs Harmony), columns = metadata, every panel with its legend."""
    set_fig1c_colors(before); set_fig1c_colors(after)
    set_many_colors(before, colors); set_many_colors(after, colors)
    set_location_colors(before); set_location_colors(after)
    n = len(colors)
    fig, axes = plt.subplots(2, n, figsize=(9 * n, 14))
    for r, (g, rt) in enumerate(zip([before, after], titles)):
        for c, col in enumerate(colors):
            k = g.obs[col].nunique()
            many = k > 80
            sc.pl.umap(g, color=col, ax=axes[r, c], show=False, frameon=False,
                       size=max(120000 / g.n_obs, 0.5), legend_loc=None if many else "right margin",
                       legend_fontsize=5 if k > 30 else 7,
                       title=f"{rt}\ncoloured by {col} ({k})" + ("\none colour per category; legend hidden" if many else ""))
    fig.tight_layout(); fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


def contingency(h, cluster_key, label_key, out_prefix):
    tab = pd.crosstab(h.obs[cluster_key], h.obs[label_key])
    tab = tab.loc[sorted(tab.index, key=lambda c: (0, int(c)) if str(c).isdigit() else (1, str(c)))]
    frac = tab.div(tab.sum(axis=1), axis=0)
    summary = pd.DataFrame({"n_cells": tab.sum(axis=1), "dominant_label": frac.idxmax(axis=1),
                            "purity": frac.max(axis=1)}).sort_values("n_cells", ascending=False)
    tab.to_csv(f"{out_prefix}_counts.csv"); summary.to_csv(f"{out_prefix}_cluster_summary.csv")
    fig, ax = plt.subplots(figsize=(0.35 * tab.shape[1] + 3, 0.3 * tab.shape[0] + 2))
    im = ax.imshow(frac.to_numpy(), aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(tab.shape[1])); ax.set_xticklabels(tab.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(tab.shape[0])); ax.set_yticklabels(tab.index, fontsize=7)
    ax.set_xlabel(f"author label ({label_key})"); ax.set_ylabel("our cluster")
    fig.colorbar(im, ax=ax, label="fraction of cluster"); fig.tight_layout()
    fig.savefig(f"{out_prefix}_heatmap.png", dpi=150); plt.close(fig)
    return summary


# ---------------------------------------------------------------------------
# Mode 1: reproduce GSE266546
# ---------------------------------------------------------------------------
def read_gse266546(base, tissue, cache_dir):
    """Dense GEO text matrix (genes x cells) -> sparse AnnData.
    The slow text read is cached as counts-only h5ad right away; the author annotation is
    joined afterwards, so a later problem never forces the slow read again."""
    cache = cache_dir / f"GSE266546_{tissue}_Endoscopy_counts.h5ad"
    if cache.exists():
        log("Using cached", cache.name); a = ad.read_h5ad(cache)
    else:
        raw = base / "data_raw" / f"GSE266546_Raw_counts_{tissue}_Endoscopy.txt.gz"
        log("Reading", raw.name, "(slow the first time; cached afterwards)")
        genes, blocks = [], []
        for chunk in pd.read_csv(raw, sep="\t", chunksize=1000):  # first column becomes the gene index
            genes.extend(chunk.index.astype(str)); blocks.append(sp.csr_matrix(chunk.to_numpy(np.float32)))
            barcodes = chunk.columns
        x = sp.vstack(blocks).T.tocsr()  # cells x genes
        del blocks
        a = ad.AnnData(X=x, obs=pd.DataFrame(index=pd.Index(np.asarray(barcodes, dtype=object).astype(str))),
                       var=pd.DataFrame(index=pd.Index(np.asarray(genes, dtype=object))))
        a.var_names_make_unique()
        cache_dir.mkdir(parents=True, exist_ok=True); a.write_h5ad(cache, compression="gzip")
        log(f"Cached {a.n_obs} cells x {a.n_vars} genes ->", cache.name)
    ann = pd.read_csv(base / "data_raw" / f"GSE266546_Annotation_{tissue}_Endoscopy.txt.gz", sep="\t", dtype=str)
    ann = ann.astype(object).set_index("Barcodes")
    has = a.obs_names.isin(ann.index)
    log(f"{tissue}: {a.n_obs} cells in count matrix, {int(has.sum())} with author annotation "
        f"({len(ann)} annotated cells in total); keeping annotated cells only")
    a = a[has].copy()
    a.obs = ann.loc[a.obs_names].copy()
    a.obs_names = tissue + "_" + a.obs_names   # keep barcodes unique across TI and AC
    return a


def mode_reproduce(args):
    base, out = Path(args.base), Path(args.out); out.mkdir(parents=True, exist_ok=True)
    tissues = ["TI", "AC"] if args.tissue == "both" else [args.tissue]
    cache_dir = Path(args.cache_dir) if args.cache_dir else out / "cache"
    parts = [read_gse266546(base, t, cache_dir) for t in tissues]
    a = parts[0] if len(parts) == 1 else ad.concat(parts, join="inner")
    del parts
    a.obs["broad_author"] = a.obs.Celltypes.map(GSE266546_BROAD).fillna("Epithelial")
    a.obs["Celltypes_Fig1C"] = fig1c_labels(a.obs)
    log(f"Loaded {a.n_obs} cells x {a.n_vars} genes ({'+'.join(tissues)} endoscopy)")

    # QC exactly as reported
    a = add_qc(a)
    a = filter_cells(a, min_counts=500, min_genes=200, max_genes=6000, max_pct_mt=40,
                     sample_key="SampleID", min_cells_per_sample=100)
    a.layers["counts"] = a.X.copy()
    a.X = lognorm_from_library_size(a.layers["counts"], a.obs.total_counts)

    h = hvg_scale_pca(a, n_hvg=2000)
    if not args.subcluster:
        del a.layers["counts"]              # not needed any more; frees memory
    elbow_plot(h.uns["pca"]["variance_ratio"], 10, out / "elbow_plot.png", "GSE266546 PCA (paper uses 10 PCs)")
    meta_cols = ["Tissue", "PatientID", "Histology", "Celltypes_Fig1C"]
    log("scanpy standard figures")
    scanpy_standard_figures(a, h, out, meta_cols)

    variants = {
        "paper":          dict(n_pcs=10, harmony=None, k=20, res=0.8),
        "pcs30":          dict(n_pcs=30, harmony=None, k=20, res=0.8),
        "harmony_sample": dict(n_pcs=30, harmony="SampleID", k=20, res=0.8),
    }
    rows = []
    paper_clusters = None
    kept = {}
    for name in args.variants:
        v = variants[name]; log("Variant", name, v)
        g = ad.AnnData(obs=h.obs.copy())
        g.obsm["rep"] = (run_harmony(h, v["harmony"], v["n_pcs"]) if v["harmony"]
                         else h.obsm["X_pca"][:, :v["n_pcs"]])
        graph_cluster_umap(g, "rep", v["k"], "louvain", v["res"])
        m_fine = evaluate(g, "rep", "Celltypes", batch_key="SampleID")
        m_broad = evaluate(g, "rep", "broad_author")
        m_fig = evaluate(g, "rep", "Celltypes_Fig1C")
        rows.append({"variant": name, **v, **{f"fine_{k}": val for k, val in m_fine.items()},
                     **{f"fig1c_{k}": m_fig[k] for k in ["ARI", "NMI", "purity", "label_asw"] if k in m_fig},
                     "broad_purity": m_broad["purity"], "broad_label_asw": m_broad.get("label_asw")})
        if name == "paper":
            paper_clusters = g.obs["cluster"].copy()
        umap_panel(g, ["Tissue", "PatientID", "Histology", "Celltypes_Fig1C", "Celltypes", "cluster"],
                   out / f"umap_{name}.png", f"GSE266546 endoscopy - {name}")
        s = contingency(g, "cluster", "Celltypes", str(out / f"contingency_{name}"))
        pd.DataFrame(g.obsm["X_umap"], index=g.obs_names, columns=["UMAP1", "UMAP2"]).join(g.obs).to_csv(
            out / f"cells_{name}.csv.gz")
        kept[name] = ad.AnnData(obs=g.obs.copy(), obsm={"X_umap": g.obsm["X_umap"]})
        log(name, "ARI", round(m_fine["ARI"], 3), "| clusters with purity >= 0.8:",
            int((s.purity >= 0.8).sum()), "/", len(s))
    met = pd.DataFrame(rows); met.to_csv(out / "metrics.csv", index=False)

    # Harmony before/after: same 30 PCs, k and resolution; the only difference is Harmony (batch = SampleID)
    if "pcs30" in kept and "harmony_sample" in kept:
        log("Harmony before/after figure")
        umap_before_after(kept["pcs30"], kept["harmony_sample"], meta_cols + ["cluster"],
                          out / "umap_harmony_before_after.png",
                          ["PCA only (30 PCs, no Harmony)", "Harmony on SampleID (30 PCs)"])
    if "paper" in kept:
        umap_panel(kept["paper"], ["Tissue", "PatientID", "Celltypes_Fig1C"], out / "umap_paper_by_location_patient_celltype.png",
                   "GSE266546 with the paper's parameters (10 PCs, no Harmony)")

    # Marker sanity check on the author labels (do canonical markers look right?)
    present = [gname for gl in MARKERS.values() for gname in gl if gname in a.var_names]
    sc.pl.dotplot(a, present, groupby="Celltypes", standard_scale="var", show=False)
    plt.savefig(out / "dotplot_author_labels.png", dpi=150, bbox_inches="tight"); plt.close("all")

    sub_md = ""
    if args.subcluster:
        if paper_clusters is None:
            raise ValueError("--subcluster needs the 'paper' variant (it defines the global clusters)")
        sub_md = subcluster_reproduce(a, paper_clusters, out, args.sub_resolution)

    (out / "README.md").write_text(
        "# GSE266546 reproduction\n\n"
        f"Cells after QC: {a.n_obs} (paper: 155,093 endoscopic cells for TI+AC)\n\n"
        "Paper parameters: QC mito<=40%, UMI>=500, 200<=genes<6000, samples>=100 cells; "
        "normalize 1e4 + log1p; 2,000 HVG; scale; PCA; 10 PCs; k=20; Louvain res 0.8; no batch correction.\n\n"
        "Note: Seurat FindNeighbors (SNN) and scanpy neighbors (UMAP connectivities) are not identical, "
        "so cluster numbers will not match exactly; compare cell-type agreement instead.\n\n"
        + met.to_markdown(index=False) + "\n\n"
        "Figures: scanpy_figures/ (QC violins, highly variable genes, PCA elbow, PCA by metadata); "
        "umap_harmony_before_after.png (PCA-only vs Harmony on SampleID, same 30 PCs, coloured by location, "
        "patient, histology, author cell type and cluster); umap_paper_by_location_patient_celltype.png.\n"
        + sub_md)
    log("Done. Results in", out)


# Marker sets used ONLY to decide which compartment each global cluster belongs to
# (the author labels are never used to define compartments; they are only used for evaluation).
COMPARTMENT_MARKERS = {
    "Epithelial": ["EPCAM", "KRT8", "KRT18", "KRT19", "CDH1", "CLDN7", "OLFM4"],
    "T_NK": ["CD3E", "CD3D", "CD2", "CD7", "NKG7", "GNLY"],
    "B_Plasma": ["MS4A1", "CD79A", "JCHAIN", "MZB1", "IGKC"],
    "Myeloid_Mast": ["LYZ", "CD68", "C1QA", "S100A8", "CSF3R", "FCGR3B", "KIT", "TPSAB1", "CPA3"],
    "Stromal": ["COL1A1", "COL3A1", "DCN", "PECAM1", "VWF", "PLVAP"],
}


def label_recovery(labels, clusters):
    """Majority-vote mapping: every cluster takes the most common reference label of its cells.
    Per label: recall (share of its cells that end up in clusters named after it), precision and F1.
    Splitting one cell type into several clusters is not penalised; a label that is never the
    majority of any cluster gets recall 0, i.e. it was not found. Recovered = F1 >= 0.5."""
    labels = np.asarray(labels).astype(str); clusters = np.asarray(clusters).astype(str)
    tab = pd.crosstab(clusters, labels)
    name_of = tab.idxmax(axis=1)
    pred = pd.Series(clusters).map(name_of).to_numpy()
    rows = []
    for lab in tab.columns:
        tp = np.sum((pred == lab) & (labels == lab)); n = np.sum(labels == lab); n_pred = np.sum(pred == lab)
        recall = tp / n; precision = tp / n_pred if n_pred else 0.0
        rows.append({"label": lab, "n_cells": int(n), "n_clusters": int((name_of == lab).sum()),
                     "recall": recall, "precision": precision,
                     "F1": 2 * recall * precision / (recall + precision) if tp else 0.0})
    return pd.DataFrame(rows).set_index("label")


def assign_compartments(a, cluster_key):
    """Mean log-expression of each compartment's markers per cluster, scaled to 0-1 across clusters
    (so compartments with generally higher expression do not dominate), then the best compartment."""
    means = {}
    for comp, genes in COMPARTMENT_MARKERS.items():
        g = [x for x in genes if x in a.var_names]
        x = a[:, g].X
        means[comp] = pd.Series(np.asarray(x.mean(axis=1)).ravel(), index=a.obs_names).groupby(
            a.obs[cluster_key].to_numpy()).mean()
    m = pd.DataFrame(means)
    scaled = (m - m.min()) / (m.max() - m.min())
    return scaled.idxmax(axis=1), m.assign(compartment=scaled.idxmax(axis=1))


def subcluster_reproduce(a, global_clusters, out, resolution):
    """Two-step strategy used in the paper: global clusters -> compartments -> re-run HVG/PCA/
    clustering inside each compartment."""
    sub_dir = out / "subcluster"; sub_dir.mkdir(exist_ok=True)
    a.obs["global_cluster"] = global_clusters.reindex(a.obs_names).astype(str).to_numpy()
    comp_of, table = assign_compartments(a, "global_cluster")
    table.round(3).to_csv(sub_dir / "global_cluster_compartments.csv")
    a.obs["compartment"] = a.obs.global_cluster.map(comp_of).to_numpy()
    log("Compartments:", a.obs.compartment.value_counts().to_dict())

    final = pd.Series("", index=a.obs_names, dtype=object)
    rows = []
    for comp in COMPARTMENT_MARKERS:
        cells = a.obs_names[a.obs.compartment.to_numpy() == comp]
        if len(cells) < 200:
            final[cells] = comp + "_0"; continue
        log(f"Subcluster {comp}: {len(cells)} cells")
        sub = a[cells].copy()
        h = hvg_scale_pca(sub, n_hvg=2000); del sub
        n_pcs = choose_n_pcs(h.uns["pca"]["variance_ratio"], 10, 30)
        elbow_plot(h.uns["pca"]["variance_ratio"], n_pcs, sub_dir / f"elbow_{comp}.png", comp)
        g = ad.AnnData(obs=h.obs.copy()); g.obsm["rep"] = h.obsm["X_pca"][:, :n_pcs]; del h
        graph_cluster_umap(g, "rep", 20, "louvain", resolution)
        m = evaluate(g, "rep", "Celltypes", batch_key="SampleID")
        rows.append({"compartment": comp, "n_pcs": n_pcs, **m,
                     "author_labels_inside": ", ".join(g.obs.Celltypes.value_counts().index[:8])})
        umap_panel(g, ["Celltypes", "cluster", "Tissue", "Histology"], sub_dir / f"umap_{comp}.png",
                   f"GSE266546 {comp}: re-clustered on its own")
        contingency(g, "cluster", "Celltypes", str(sub_dir / f"contingency_{comp}"))
        final[g.obs_names] = comp + "_" + g.obs.cluster.astype(str)
        log(comp, f"ARI {m['ARI']:.2f}, purity {m['purity']:.2f}, {m['n_clusters']} subclusters")
    a.obs["subcluster"] = final.to_numpy()
    a.obs[["global_cluster", "compartment", "subcluster", "Celltypes", "Tissue"]].to_csv(sub_dir / "cells_subcluster.csv.gz")

    lab = a.obs.Celltypes.astype(str)
    rec = label_recovery(lab, a.obs.global_cluster).add_prefix("global_").join(
        label_recovery(lab, a.obs.subcluster).add_prefix("sub_").drop(columns="sub_n_cells"))
    rec["compartment"] = pd.crosstab(lab, a.obs.compartment).idxmax(axis=1).reindex(rec.index)
    rec = rec.rename(columns={"global_n_cells": "n_cells"}).sort_values("n_cells", ascending=False)
    rec["recovered_global"] = rec.global_F1 >= 0.5
    rec["recovered_after_subcluster"] = rec.sub_F1 >= 0.5
    rec.round(3).to_csv(sub_dir / "label_recovery.csv")
    overall = pd.DataFrame({
        "step": ["global (paper parameters)", "after subclustering"],
        "n_clusters": [a.obs.global_cluster.nunique(), a.obs.subcluster.nunique()],
        "ARI": [adjusted_rand_score(lab, a.obs.global_cluster), adjusted_rand_score(lab, a.obs.subcluster)],
        "NMI": [normalized_mutual_info_score(lab, a.obs.global_cluster), normalized_mutual_info_score(lab, a.obs.subcluster)],
        "purity": [pd.crosstab(a.obs.global_cluster, lab).max(axis=1).sum() / len(lab),
                   pd.crosstab(a.obs.subcluster, lab).max(axis=1).sum() / len(lab)],
        "labels_recovered_F1>=0.5": [int(rec.recovered_global.sum()), int(rec.recovered_after_subcluster.sum())],
    })
    overall.to_csv(sub_dir / "overall.csv", index=False)
    pd.DataFrame(rows).to_csv(sub_dir / "compartment_metrics.csv", index=False)
    log("Labels recovered (F1>=0.5): global", int(rec.recovered_global.sum()), "->",
        int(rec.recovered_after_subcluster.sum()), "after subclustering, of", len(rec))
    return ("\n## Two-step subclustering (global -> compartment -> re-cluster)\n\n"
            "Compartments are assigned to the paper-parameter global clusters by marker-gene scores "
            "(author labels are not used to define them).\n\n"
            + overall.round(3).to_markdown(index=False) + "\n\n### Per-label recovery (majority-vote F1; recovered = F1 >= 0.5)\n\n"
            + rec[["n_cells", "compartment", "global_F1", "sub_F1", "recovered_global", "recovered_after_subcluster"]].round(2).to_markdown()
            + "\n\n### Per compartment\n\n" + pd.DataFrame(rows).round(3).to_markdown(index=False) + "\n")


# ---------------------------------------------------------------------------
# Atlas helpers: load cells from the existing Step17C/17D1 index + Step17D2 gene maps
# ---------------------------------------------------------------------------
OBS_COLS = ["dataset", "source_h5ad", "source_row", "sample_uid", "dataset_donor_uid", "donor_id",
            "disease", "tissue", "intestinal_region", "inflammation", "atlas_level1", "atlas_lineage", "atlas_level2",
            "cell_type_original", "annotation_source"]


def read_h5ad_rows(path, rows, block=20000):
    """Read selected rows of X from an h5ad file without loading the whole matrix.
    Works for sparse (CSR) and dense X; returns a float32 CSR matrix. rows must be sorted."""
    b = ad.read_h5ad(path, backed="r")
    try:
        parts = []
        for i in range(0, len(rows), block):
            r = rows[i:i + block]
            x = b.X[r]                                    # backed sparse -> CSR, backed dense -> ndarray
            parts.append(sp.csr_matrix(x, dtype=np.float32))
        return sp.vstack(parts).tocsr() if parts else sp.csr_matrix((0, b.n_vars), dtype=np.float32)
    finally:
        b.file.close()


def gene_maps(base):
    d = base / "metadata/Step17D2_gene_vocab_v1/feature_maps"
    maps = {p.name.split("_strict_gene_map")[0]: pd.read_csv(p, dtype=str, keep_default_na=False)
            for p in sorted(d.glob("*_strict_gene_map_v1.csv.gz"))}
    if not maps:
        raise FileNotFoundError(f"No gene maps in {d}")
    return maps


def sample_index(base, datasets, max_per_sample, query):
    d = base / "metadata/Step17D1_harmonized_v1/cell_index"
    parts = []
    for ds in datasets:
        df = pd.read_csv(d / f"{ds}_harmonized_v1.csv.gz", dtype=str, keep_default_na=False,
                         usecols=lambda c: c in OBS_COLS)
        if query:
            df = df.query(query)
        df = df.sample(frac=1, random_state=SEED)                       # shuffle, then
        df = df[df.groupby("sample_uid").cumcount() < max_per_sample]   # keep <= N per sample
        parts.append(df); log(ds, "cells selected:", len(df))
    idx = pd.concat(parts, ignore_index=True)
    idx["source_row"] = idx.source_row.astype(np.int64)
    return idx


def load_counts(base, idx, maps):
    """Read the selected rows from each source h5ad; library size on ALL genes; then map genes to
    strict HGNC symbols. Returns one AnnData per dataset (raw counts + lognorm)."""
    per_ds = {}
    for ds, dsi in idx.groupby("dataset", sort=True):
        gm = maps[ds].set_index("gene_id_original").gene_symbol_standardized
        blocks = []
        for path, s in dsi.groupby("source_h5ad", sort=False):
            s = s.sort_values("source_row")
            x = read_h5ad_rows(base / path, s.source_row.to_numpy())
            var_names = pd.Index(ad.read_h5ad(base / path, backed="r").var_names.astype(str))
            sub = ad.AnnData(X=x, obs=s.set_index(pd.Index(ds + "|" + path + "|" + s.source_row.astype(str))).copy(),
                             var=pd.DataFrame(index=var_names))
            sub.var["symbol"] = gm.reindex(sub.var_names).to_numpy()
            blocks.append(sub)
        a = ad.concat(blocks, join="inner", merge="same")
        x = a.X if sp.issparse(a.X) else sp.csr_matrix(a.X)
        probe = x.data[:100000]
        if not np.allclose(probe, np.round(probe)):
            raise ValueError(f"{ds}: X does not look like raw counts")
        a.X = sp.csr_matrix(x, dtype=np.float32)
        a.var_names = a.var.symbol.fillna("").where(a.var.symbol.fillna("") != "", "__unmapped__" + a.var_names)
        a.var_names_make_unique()
        a = add_qc(a)                              # on ALL genes of this dataset
        keep = ~np.asarray(a.var_names.astype(str).str.startswith("__unmapped__"), dtype=bool)
        a = a[:, keep].copy()                      # strict HGNC symbols only
        a.layers["counts"] = a.X.copy()
        a.X = lognorm_from_library_size(a.layers["counts"], a.obs.total_counts)
        per_ds[ds] = a
        log(ds, f"{a.n_obs} cells, {a.n_vars} mapped genes")
    return per_ds


# ---------------------------------------------------------------------------
# Mode 2: gene-overlap diagnostic
# ---------------------------------------------------------------------------
def mode_genes(args):
    base, out = Path(args.base), Path(args.out); out.mkdir(parents=True, exist_ok=True)
    maps = gene_maps(base)
    sets = {ds: set(m.gene_symbol_standardized) for ds, m in maps.items()}
    names = sorted(sets)
    per = pd.DataFrame({"dataset": names, "n_strict_genes": [len(sets[d]) for d in names]})
    allshared = set.intersection(*sets.values())
    per["shared_without_this_dataset"] = [len(set.intersection(*[sets[o] for o in names if o != d])) for d in names]
    per["gain_if_removed"] = per.shared_without_this_dataset - len(allshared)
    per.to_csv(out / "genes_per_dataset.csv", index=False)
    pair = pd.DataFrame([[len(sets[i] & sets[j]) for j in names] for i in names], index=names, columns=names)
    pair.to_csv(out / "genes_pairwise_overlap.csv")
    mk = pd.DataFrame({ds: {g: g in sets[ds] for gl in MARKERS.values() for g in gl} for ds in names})
    mk.insert(0, "compartment", [c for c, gl in MARKERS.items() for _ in gl])
    mk.to_csv(out / "marker_presence.csv")
    missing = mk.drop(columns="compartment").apply(lambda c: ", ".join(mk.index[~c.astype(bool)]))
    (out / "README.md").write_text(
        f"# Gene overlap check\n\nGenes shared by all {len(names)} datasets: {len(allshared)}\n\n"
        + per.to_markdown(index=False) + "\n\n## Canonical markers missing per dataset\n\n"
        + "\n".join(f"- **{d}**: {missing[d] or 'none'}" for d in names) + "\n")
    print(per.to_string(index=False)); print("\nMissing markers:\n" + missing.to_string())


# ---------------------------------------------------------------------------
# Mode 3: global atlas integration with a parameter grid
# ---------------------------------------------------------------------------
def region_check(g, label, prefix):
    """Epithelial clusters: which datasets and which intestinal regions they come from.
    Tells whether a dataset-specific epithelial cluster is a location (e.g. ileum) or a leftover batch effect."""
    e = g.obs[g.obs[label].astype(str) == "Epithelial"]
    if e.empty:
        return
    region = "intestinal_region" if "intestinal_region" in e else ("tissue" if "tissue" in e else None)
    tabs = [pd.crosstab(e["cluster"], e["dataset"]).add_prefix("dataset:")]
    if region:
        tabs.append(pd.crosstab(e["cluster"], e[region]).add_prefix(f"{region}:"))
    t = pd.concat(tabs, axis=1)
    t.insert(0, "n_cells", t.filter(like="dataset:").sum(axis=1))
    t = t[t["n_cells"] >= 100].sort_values("n_cells", ascending=False)
    frac = t.drop(columns="n_cells").copy()
    for pre in ["dataset:", f"{region}:"] if region else ["dataset:"]:
        cols = [c for c in frac if c.startswith(pre)]
        frac[cols] = frac[cols].div(frac[cols].sum(axis=1), axis=0).round(2)
    frac.insert(0, "n_cells", t["n_cells"])
    frac.to_csv(f"{prefix}_cluster_by_dataset_and_region.csv")


def mode_replot(args):
    """Redraw the reproduce figures from the saved cells_<variant>.csv.gz (UMAP coordinates + metadata),
    with the cell types collapsed to the 17 labels of the paper's Fig 1C. Nothing is recomputed."""
    d, out = Path(args.dir), Path(args.out or args.dir); out.mkdir(parents=True, exist_ok=True)
    kept, rows = {}, []
    for name in ["paper", "pcs30", "harmony_sample"]:
        f = d / f"cells_{name}.csv.gz"
        if not f.exists():
            log("missing", f); continue
        df = pd.read_csv(f, index_col=0, low_memory=False)
        obs = df.drop(columns=["UMAP1", "UMAP2"])
        obs["Celltypes_Fig1C"] = fig1c_labels(obs)
        for c in ["Tissue", "PatientID", "Histology", "Celltypes", "cluster"]:
            if c in obs:
                obs[c] = obs[c].astype(str).astype("category")
        g = ad.AnnData(obs=obs, obsm={"X_umap": df[["UMAP1", "UMAP2"]].to_numpy()})
        kept[name] = g
        lab, cl = g.obs["Celltypes_Fig1C"].astype(str), g.obs["cluster"]
        tab = pd.crosstab(cl, lab)
        rows.append({"variant": name, "n_cells": g.n_obs, "n_clusters": cl.nunique(), "n_labels": lab.nunique(),
                     "ARI_fig1c": adjusted_rand_score(lab, cl), "NMI_fig1c": normalized_mutual_info_score(lab, cl),
                     "purity_fig1c": float(tab.max(axis=1).sum() / tab.to_numpy().sum())})
        contingency(g, "cluster", "Celltypes_Fig1C", str(out / f"contingency_fig1c_{name}"))
        log(name, "loaded", g.n_obs, "cells")
    pd.DataFrame(rows).to_csv(out / "metrics_fig1c_labels.csv", index=False)
    if "paper" in kept:
        umap_panel(kept["paper"], ["Tissue", "PatientID", "Celltypes_Fig1C"],
                   out / "umap_paper_by_location_patient_celltype_fig1c.png",
                   "GSE266546 with the paper's parameters (10 PCs, no Harmony)")
    if "pcs30" in kept and "harmony_sample" in kept:
        umap_before_after(kept["pcs30"], kept["harmony_sample"],
                          ["Tissue", "PatientID", "Histology", "Celltypes_Fig1C", "cluster"],
                          out / "umap_harmony_before_after_fig1c.png",
                          ["PCA only (30 PCs, no Harmony)", "Harmony on SampleID (30 PCs)"])
    if args.highlight:
        highlight_figure(kept, args.highlight, args.highlight_color, out)
    log("Done. Results in", out)


GLIA_CHECK_GENES = {
    "Glia": ["S100B", "PLP1", "SOX10", "CDH19", "GFAP", "NRXN1"],
    "Neuron": ["PHOX2B", "ELAVL4", "SNAP25"],
    "Fibroblast": ["COL1A1", "COL3A1", "DCN", "PDGFRA"],
    "Epithelial": ["EPCAM", "KRT8"],
    "Immune": ["PTPRC"],
}


def mode_glia_check(args):
    """Do the cells in the glia cluster that were NOT labelled Neural express glial markers?
    Reads only the needed cells straight from the source matrices (same normalisation as the atlas)."""
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    base = Path(args.base)
    d = pd.read_csv(args.cells, index_col=0, low_memory=False)
    d["cluster"] = d["cluster"].astype(str)
    glia_cl = d.loc[d.atlas_lineage == "Neural", "cluster"].value_counts().index[0]
    log("glia cluster =", glia_cl)
    inc = d.cluster == glia_cl
    rng = np.random.default_rng(SEED)
    def pick(mask, n):
        ids = d.index[mask].to_numpy()
        return list(rng.permutation(ids)[:n]) if len(ids) > n else list(ids)
    groups = {
        "Glia cluster: labelled Neural": pick(inc & (d.atlas_lineage == "Neural"), 600),
        "Glia cluster: GSE231993 (Stromal_unresolved)": pick(inc & (d.dataset == "GSE231993"), 10**6),
        "Glia cluster: GSE190564 Unresolved": pick(inc & (d.dataset == "GSE190564") & (d.atlas_level2 == "Unresolved"), 10**6),
        "GSE231993 Stromal_unresolved, other clusters": pick(~inc & (d.dataset == "GSE231993") & (d.atlas_lineage == "Stromal")
                                                            & (d.atlas_level2 == "Unresolved"), 600),
        "Fibroblast (reference)": pick(d.atlas_level2 == "Fibroblast", 600),
        "Epithelial (reference)": pick(d.atlas_lineage == "Epithelial", 400),
        "T/NK (reference)": pick(d.atlas_lineage == "T/NK", 400),
    }
    rows = [(cid, g) for g, ids in groups.items() for cid in ids]
    sel = pd.DataFrame(rows, columns=["cell_id", "check_group"])
    parts = sel.cell_id.str.split("|", n=2, expand=True)
    sel["dataset"], sel["source_h5ad"], sel["source_row"] = parts[0], parts[1], parts[2].astype(np.int64)
    sel = sel.drop_duplicates("cell_id")
    for g, n in sel.check_group.value_counts().items():
        log(f"{g}: {n} cells")
    maps = gene_maps(base)
    per_ds = load_counts(base, sel.drop(columns="cell_id"), maps)
    a = ad.concat(per_ds, join="inner")
    a.obs["check_group"] = pd.Categorical(a.obs["check_group"], categories=[g for g in groups if g in set(a.obs.check_group)])
    genes = {k: [x for x in v if x in a.var_names] for k, v in GLIA_CHECK_GENES.items()}
    genes = {k: v for k, v in genes.items() if v}
    sc.pl.dotplot(a, genes, groupby="check_group", standard_scale="var", show=False)
    save_current(out / "dotplot_glia_check.png")
    flat = [x for v in genes.values() for x in v]
    x = a[:, flat].X
    x = x.toarray() if sp.issparse(x) else np.asarray(x)
    tab = pd.DataFrame(x, columns=flat, index=a.obs_names).groupby(a.obs.check_group.values, observed=True)
    frac = (tab.agg(lambda v: (v > 0).mean()) * 100).round(1)
    frac.insert(0, "n_cells", a.obs.check_group.value_counts().reindex(frac.index).to_numpy())
    frac.to_csv(out / "glia_check_percent_expressing.csv")
    log("Done. Results in", out)


def mode_label_map(args):
    """How do the authors' original labels map onto atlas_lineage?
    (1) every cell of each dataset: original label -> atlas_level2 -> atlas_lineage (counts + heatmap);
    (2) cells used in the atlas: does the integrated cluster agree with the lineage each label was given?"""
    base, out = Path(args.base), Path(args.out); out.mkdir(parents=True, exist_ok=True)
    d = base / "metadata/Step17D1_harmonized_v1/cell_index"
    use = ["dataset", "source_h5ad", "source_row", "cell_type_original", "atlas_level2", "atlas_lineage", "annotation_source"]
    lineages = ["Epithelial", "T/NK", "B/Plasma", "Myeloid", "Stromal", "Endothelial", "Neural", "Unresolved"]
    cells = pd.read_csv(args.cells, index_col=0, low_memory=False) if args.cells else None
    if cells is not None:
        cells["cluster"] = cells["cluster"].astype(str)
        maj = cells[cells.atlas_lineage != "Unresolved"].groupby("cluster").atlas_lineage.agg(lambda x: x.value_counts().index[0])
        cells["cluster_lineage"] = cells.cluster.map(maj)
    summary, agree_rows = [], []
    for f in sorted(d.glob("*_harmonized_v1.csv.gz")):
        ds = f.name.split("_harmonized_v1")[0]
        if ds in args.exclude:
            continue
        x = pd.read_csv(f, dtype=str, keep_default_na=False, usecols=lambda c: c in use)
        x["cell_type_original"] = x["cell_type_original"].replace("", "(no author label)")
        src = x["annotation_source"].value_counts().index[0] if "annotation_source" in x else ""
        tab = pd.crosstab(x.cell_type_original, x.atlas_lineage).reindex(columns=[l for l in lineages if l in set(x.atlas_lineage)])
        top = tab.idxmax(axis=1)
        l2 = x.groupby("cell_type_original").atlas_level2.agg(lambda v: v.value_counts().index[0])
        t = pd.DataFrame({"n_cells": tab.sum(axis=1), "atlas_lineage": top,
                          "share_in_that_lineage": (tab.max(axis=1) / tab.sum(axis=1)).round(3),
                          "atlas_level2": l2.reindex(tab.index)})
        t = t.join(tab)
        order = sorted(t.index, key=lambda i: (lineages.index(t.loc[i, "atlas_lineage"]) if t.loc[i, "atlas_lineage"] in lineages else 99,
                                                -t.loc[i, "n_cells"]))
        t = t.loc[order]
        t.to_csv(out / f"label_map_{ds}.csv")
        summary.append({"dataset": ds, "annotation_source": src, "n_cells": len(x), "n_original_labels": len(t),
                        "labels_split_over_lineages": int((t.share_in_that_lineage < 0.99).sum()),
                        "cells_unresolved_pct": round(100 * (x.atlas_lineage == "Unresolved").mean(), 1)})
        frac = tab.loc[order].div(tab.loc[order].sum(axis=1), axis=0)
        fig, ax = plt.subplots(figsize=(0.6 * frac.shape[1] + 5, 0.22 * frac.shape[0] + 2))
        ax.imshow(frac.to_numpy(), aspect="auto", cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(frac.shape[1])); ax.set_xticklabels(frac.columns, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(frac.shape[0]))
        ax.set_yticklabels([f"{i} (n={int(t.loc[i, 'n_cells'])})" for i in frac.index], fontsize=6)
        ax.set_title(f"{ds}: original label -> atlas_lineage ({src})", fontsize=9)
        fig.tight_layout(); fig.savefig(out / f"label_map_{ds}.png", dpi=150, bbox_inches="tight"); plt.close(fig)
        if cells is not None:
            ids = ds + "|" + x.source_h5ad + "|" + x.source_row.astype(str)
            x.index = ids
            c = cells[cells.dataset == ds].join(x[["cell_type_original"]], how="inner")
            if len(c):
                c = c[c.atlas_lineage != "Unresolved"]
                g = c.groupby("cell_type_original")
                a = pd.DataFrame({"n_cells_in_atlas": g.size(),
                                  "atlas_lineage": g.atlas_lineage.agg(lambda v: v.value_counts().index[0]),
                                  "pct_in_cluster_of_same_lineage": (g.apply(lambda v: (v.atlas_lineage == v.cluster_lineage).mean()) * 100).round(1)})
                a.insert(0, "dataset", ds)
                agree_rows.append(a.sort_values("n_cells_in_atlas", ascending=False))
        log(ds, f"{len(t)} original labels")
    pd.DataFrame(summary).to_csv(out / "label_map_summary.csv", index=False)
    if agree_rows:
        pd.concat(agree_rows).to_csv(out / "label_vs_integrated_cluster.csv")
    log("Done. Results in", out)


LINEAGE_MARKERS = {          # dot-plot columns; the key is the lineage the markers point to
    "Epithelial": ["EPCAM", "KRT8", "KRT19", "CDH1"],
    "Tuft": ["POU2F3", "LRMP", "SH2D6", "TRPM5"],
    "T/NK": ["CD3E", "CD3D", "NKG7", "GNLY"],
    "B": ["MS4A1", "CD79A", "CD19"],
    "Plasma": ["JCHAIN", "MZB1", "IGHA1"],
    "Myeloid": ["CD68", "C1QA", "LYZ", "CD14"],
    "Mast": ["TPSAB1", "CPA3", "KIT"],
    "Stromal": ["COL1A1", "COL3A1", "DCN", "PDGFRA"],
    "Endothelial": ["PECAM1", "VWF", "CDH5"],
    "Neural": ["S100B", "PLP1", "CDH19"],
    "Cycling": ["MKI67", "TOP2A"],
}
SCORE_TO_LINEAGE = {"Epithelial": "Epithelial", "Tuft": "Epithelial", "T/NK": "T/NK", "B": "B/Plasma", "Plasma": "B/Plasma",
                    "Myeloid": "Myeloid", "Mast": "Myeloid", "Stromal": "Stromal", "Endothelial": "Endothelial",
                    "Neural": "Neural"}


def mode_annotate(args):
    """Lineage annotation of the integrated clusters.
    Per cluster: majority of the existing labels + canonical marker scores (+ a proliferation check).
    Cells keep the lineage of their original label. Unresolved cells take the annotation of their cluster
    (cluster majority share >= --min-share), or, in a mixed cluster, the lineage of their own best marker score.
    Labelled cells that disagree with their cluster are counted, not changed.
    Output: cluster table, marker dot plot, annotated cell table and UMAPs."""
    base, out = Path(args.base), Path(args.out); out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(args.cells, index_col=0, low_memory=False)
    d["cluster"] = d["cluster"].astype(str)
    res = d[d.atlas_lineage != "Unresolved"]
    maj = res.groupby("cluster").atlas_lineage.agg(lambda x: x.value_counts().index[0])
    share = res.groupby("cluster").atlas_lineage.agg(lambda x: x.value_counts(normalize=True).iloc[0])
    mixed = set(share.index[share < args.min_share])
    log("mixed clusters (label majority <", args.min_share, "):", sorted(mixed, key=int))
    # cells to read: all cells of mixed / small clusters, a sample of the others
    rng = np.random.default_rng(SEED)
    pick = []
    for c, ids in d.groupby("cluster").groups.items():
        ids = np.asarray(ids)
        pick += list(ids) if (c in mixed or len(ids) <= args.per_cluster) else list(rng.permutation(ids)[:args.per_cluster])
    sel = pd.DataFrame({"cell_id": pick})
    parts = sel.cell_id.str.split("|", n=2, expand=True)
    sel["dataset"], sel["source_h5ad"], sel["source_row"] = parts[0], parts[1], parts[2].astype(np.int64)
    sel["cluster"] = d.loc[sel.cell_id, "cluster"].to_numpy()
    sel["atlas_lineage"] = d.loc[sel.cell_id, "atlas_lineage"].to_numpy()
    log("reading", len(sel), "cells")
    a = ad.concat(load_counts(base, sel.drop(columns="cell_id"), gene_maps(base)), join="inner")
    genes = {k: [g for g in v if g in a.var_names] for k, v in LINEAGE_MARKERS.items()}
    genes = {k: v for k, v in genes.items() if v}
    for k, v in genes.items():
        if k != "Cycling":
            sc.tl.score_genes(a, v, score_name=f"score_{k}", random_state=SEED)
    a.obs["cycling_pos"] = np.asarray((a[:, genes.get("Cycling", [])].X > 0).sum(axis=1)).ravel() > 0 if "Cycling" in genes else False
    score_cols = [f"score_{k}" for k in genes if k != "Cycling"]
    best = a.obs[score_cols].idxmax(axis=1).str.replace("score_", "", regex=False)
    a.obs["marker_lineage"] = best.map(SCORE_TO_LINEAGE).fillna(best)
    a.obs["marker_type"] = best
    rows = []
    base_cyc = 100 * a.obs.groupby("cluster", observed=True).cycling_pos.mean().median()
    cyc_cut = max(args.cycling_pct, 2 * base_cyc)       # well above the typical cluster, not just above a fixed bar
    log(f"cycling threshold: {cyc_cut:.1f}% MKI67/TOP2A-positive (median cluster {base_cyc:.1f}%)")
    for c, o in a.obs.groupby("cluster", observed=True):
        mt = o.marker_type.value_counts(normalize=True)
        row = {"cluster": c, "n_cells": int((d.cluster == c).sum()), "label_majority": maj.get(c, "Unresolved"),
               "label_majority_share": round(float(share.get(c, np.nan)), 3),
               "marker_top": mt.index[0], "marker_top_share": round(float(mt.iloc[0]), 3),
               "pct_cycling": round(100 * float(o.cycling_pos.mean()), 1),
               "pct_unresolved_before": round(100 * float((d.loc[d.cluster == c, "atlas_lineage"] == "Unresolved").mean()), 1)}
        if c in mixed:
            row["call"] = "Cycling" if row["pct_cycling"] >= cyc_cut else "mixed: per-cell markers"
        else:
            row["call"] = maj.get(c, SCORE_TO_LINEAGE.get(mt.index[0], mt.index[0]))
        row["markers_agree"] = SCORE_TO_LINEAGE.get(row["marker_top"], row["marker_top"]) == row["label_majority"]
        rows.append(row)
    ct = pd.DataFrame(rows).set_index("cluster")
    ct = ct.loc[sorted(ct.index, key=int)]
    ct.to_csv(out / "cluster_annotation.csv")
    # per-cell lineage (Shujun 12/02): a cell that has a lineage from its original label keeps it;
    # an Unresolved cell (lineage or level2 'Unresolved') takes its cluster's annotation, or, in a mixed
    # cluster, the lineage of its own best marker score. Disagreements are reported, not overwritten.
    call = ct["call"].to_dict()
    unres = (d.atlas_lineage == "Unresolved") | (d.get("atlas_level2", pd.Series("", index=d.index)) == "Unresolved")
    mk = a.obs["marker_lineage"].reindex(d.index)
    mt = a.obs["marker_type"].reindex(d.index)
    cl_call = d.cluster.map(call)
    d["integrated_lineage"] = d["atlas_lineage"]
    d["integrated_detail"] = d.get("atlas_level2", d["atlas_lineage"])
    d["annotation_rule"] = "original label"
    by_cluster = unres & ~cl_call.isin(["mixed: per-cell markers", "Cycling"])
    d.loc[by_cluster, "integrated_lineage"] = cl_call[by_cluster]
    d.loc[by_cluster, "integrated_detail"] = cl_call[by_cluster]
    d.loc[by_cluster, "annotation_rule"] = "Unresolved -> cluster annotation"
    by_marker = unres & cl_call.isin(["mixed: per-cell markers", "Cycling"])
    d.loc[by_marker, "integrated_lineage"] = mk[by_marker].fillna("Unresolved")
    d.loc[by_marker, "integrated_detail"] = mt[by_marker].fillna("Unresolved")
    d.loc[by_marker, "annotation_rule"] = "Unresolved -> own markers (mixed cluster)"
    # where a labelled cell disagrees with its (non-mixed) cluster, keep the label but report it
    lab_ok = ~unres & ~cl_call.isin(["mixed: per-cell markers", "Cycling"])
    d["disagrees_with_cluster"] = lab_ok & (d.atlas_lineage != cl_call)
    ct["n_labelled_disagree"] = d[d.disagrees_with_cluster].groupby("cluster").size().reindex(ct.index).fillna(0).astype(int)
    ct["n_unresolved_filled"] = d[unres].groupby("cluster").size().reindex(ct.index).fillna(0).astype(int)
    # rename lineages (e.g. Neural -> Glia: 99% of these cells are enteric glia, only 17 are neurons)
    for pair in args.rename:
        old_name, new_name = pair.split("=", 1)
        for col in ["integrated_lineage", "integrated_detail"]:
            d[col] = d[col].replace(old_name, new_name)
        ct["call"] = ct["call"].replace(old_name, new_name)
        call = {k: (new_name if v == old_name else v) for k, v in call.items()}
    ct.to_csv(out / "cluster_annotation.csv")
    d.to_csv(out / "cells_annotated.csv.gz")
    changed = pd.crosstab(d.atlas_lineage, d.integrated_lineage)
    changed.to_csv(out / "before_vs_after_lineage.csv")
    # dot plot: clusters ordered by their call
    a.obs["cluster_call"] = [f"{c} {call[c]}" for c in a.obs.cluster]
    order = [f"{c} {call[c]}" for c in ct.sort_values(["call"]).index]
    a.obs["cluster_call"] = pd.Categorical(a.obs.cluster_call, categories=order)
    sc.pl.dotplot(a, genes, groupby="cluster_call", standard_scale="var", show=False)
    save_current(out / "dotplot_clusters_lineage_markers.png")
    # UMAPs
    g = ad.AnnData(obs=d[["dataset", "atlas_lineage", "integrated_lineage", "cluster"]].astype(str).astype("category"),
                   obsm={"X_umap": d[["UMAP1", "UMAP2"]].to_numpy()})
    if "intestinal_region" in d and "tissue" in d:
        g.obs["location"] = location_from(d)
    umap_panel(g, ["integrated_lineage", "atlas_lineage", "cluster"] + (["location"] if "location" in g.obs else []),
               out / "umap_integrated_lineage.png", "Integrated lineage annotation (Harmony on sample)")
    log("Done. Results in", out)


def _read_selected(base, groups):
    """groups: {group name: [atlas cell ids]} -> AnnData (lognorm, HGNC symbols) with obs['check_group'] and QC."""
    rows = [(cid, g) for g, ids in groups.items() for cid in ids]
    sel = pd.DataFrame(rows, columns=["cell_id", "check_group"]).drop_duplicates("cell_id")
    parts = sel.cell_id.str.split("|", n=2, expand=True)
    sel["dataset"], sel["source_h5ad"], sel["source_row"] = parts[0], parts[1], parts[2].astype(np.int64)
    for g, n in sel.check_group.value_counts().items():
        log(f"{g}: {n} cells")
    a = ad.concat(load_counts(base, sel.drop(columns="cell_id"), gene_maps(base)), join="inner")
    a.obs["check_group"] = pd.Categorical(a.obs["check_group"], categories=[g for g in groups if g in set(a.obs.check_group)])
    return a


def _pct_table(a, genes, path):
    flat = list(dict.fromkeys(x for v in genes.values() for x in v))
    x = a[:, flat].X
    x = x.toarray() if sp.issparse(x) else np.asarray(x)
    tab = pd.DataFrame(x > 0, columns=flat, index=a.obs_names).groupby(a.obs.check_group.values, observed=True).mean() * 100
    tab.insert(0, "n_cells", a.obs.check_group.value_counts().reindex(tab.index).to_numpy())
    tab.round(1).to_csv(path)


STROMAL_CHECK_GENES = {
    "Fibroblast": ["COL1A1", "COL3A1", "DCN", "PDGFRA", "C3"],
    "Pericyte": ["RGS5", "NOTCH3", "PDGFRB", "MCAM"],
    "Smooth muscle": ["ACTA2", "MYH11", "DES", "CNN1"],
    "Endothelial": ["PECAM1", "VWF", "CDH5"],
}


def mode_stromal_check(args):
    """Fibroblast / pericyte / smooth-muscle markers for the stromal blocks of the integrated UMAP,
    including the pericytes that sit inside the endothelial cluster (real pericytes or doublets?)."""
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(args.cells, index_col=0, low_memory=False)
    d["cluster"] = d["cluster"].astype(str)
    lin = d[args.lineage_col] if args.lineage_col in d else d["atlas_lineage"]
    rng = np.random.default_rng(SEED)
    def pick(mask, n=600):
        ids = d.index[mask].to_numpy()
        return list(rng.permutation(ids)[:n]) if len(ids) > n else list(ids)
    st = lin == "Stromal"
    main = st.groupby(d.cluster).sum().sort_values(ascending=False)
    groups = {}
    for c in main.index[:3]:
        for l2 in ["Fibroblast", "Pericyte", "Smooth muscle cell", "Myofibroblast"]:
            m = st & (d.cluster == c) & (d.atlas_level2 == l2)
            if m.sum() >= 20:
                groups[f"cluster {c}: {l2}"] = pick(m)
    endo_cl = d.loc[lin == "Endothelial", "cluster"].value_counts().index[0]
    groups[f"cluster {endo_cl}: endothelial (reference)"] = pick((lin == "Endothelial") & (d.cluster == endo_cl), 400)
    a = _read_selected(Path(args.base), groups)
    genes = {k: [g for g in v if g in a.var_names] for k, v in STROMAL_CHECK_GENES.items()}
    genes = {k: v for k, v in genes.items() if v}
    sc.pl.dotplot(a, genes, groupby="check_group", standard_scale="var", show=False)
    save_current(out / "dotplot_stromal_check.png")
    _pct_table(a, genes, out / "stromal_check_percent_expressing.csv")
    log("Done. Results in", out)


LOWQ_LINEAGES = {
    "Epithelial": ["EPCAM", "KRT8"], "T/NK": ["CD3E", "CD3D", "NKG7"], "B": ["MS4A1", "CD79A"],
    "Plasma": ["JCHAIN", "MZB1"], "Myeloid": ["C1QA", "LYZ", "CD68"], "Stromal": ["COL1A1", "DCN"],
    "Endothelial": ["PECAM1", "VWF"],
}


def mode_lowq_check(args):
    """Is a cluster low quality or doublets? Compare its QC (genes, counts, % mito) and how many cells
    express markers of two or more lineages at once, against every other cluster."""
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(args.cells, index_col=0, low_memory=False)
    d["cluster"] = d["cluster"].astype(str)
    rng = np.random.default_rng(SEED)
    groups = {}
    for c, ids in d.groupby("cluster").groups.items():
        ids = np.asarray(ids)
        n = len(ids) if c in args.clusters else args.per_cluster
        groups[f"cluster {c}" + (" (checked)" if c in args.clusters else "")] = list(rng.permutation(ids)[:n])
    groups = dict(sorted(groups.items(), key=lambda kv: (0 if "(checked)" in kv[0] else 1, int(kv[0].split()[1]))))
    a = _read_selected(Path(args.base), groups)
    pos = {}
    for k, v in LOWQ_LINEAGES.items():
        v = [g for g in v if g in a.var_names]
        if v:
            x = a[:, v].X
            pos[k] = np.asarray((x > 0).sum(axis=1)).ravel() >= max(1, len(v) - 1)   # most of the markers
    P_ = pd.DataFrame(pos, index=a.obs_names)
    if {"B", "Plasma"} <= set(P_):
        P_["B/Plasma"] = P_.pop("B") | P_.pop("Plasma")
    a.obs["n_lineages"] = P_.sum(axis=1).to_numpy()
    o = a.obs
    tab = o.groupby("check_group", observed=True).agg(
        n_cells=("n_lineages", "size"), median_genes=("n_genes_by_counts", "median"),
        median_counts=("total_counts", "median"), median_pct_mt=("pct_counts_mt", "median"),
        pct_no_lineage=("n_lineages", lambda v: 100 * (v == 0).mean()),
        pct_two_plus_lineages=("n_lineages", lambda v: 100 * (v >= 2).mean()))
    tab.round(1).to_csv(out / "lowq_check_by_cluster.csv")
    sc.pl.violin(a, ["n_genes_by_counts", "total_counts", "pct_counts_mt"], groupby="check_group",
                 rotation=90, jitter=False, multi_panel=True, show=False)
    save_current(out / "violin_qc_by_cluster.png")
    flagged = d.index[d.cluster.isin(args.clusters)]
    pd.Series(flagged, name="cell_id").to_csv(out / "cells_in_checked_clusters.csv", index=False)
    log("Done. Results in", out)


DISEASE_GROUP = {"CD": "CD", "UC": "UC", "non-IBD control": "Control", "Healthy": "Control", "CPI control": "Control",
                 "CPI-colitis": "Other colitis", "Microscopic colitis": "Other colitis", "Infectious colitis": "Other colitis"}
META_COLORS = {
    "disease_group": {"CD": "#e41a1c", "UC": "#377eb8", "Control": "#4daf4a", "Other colitis": "#984ea3"},
    "sex": {"F": "#e377c2", "M": "#1f77b4"},
    "age_group": {"<30": "#fdd49e", "30-49": "#fc8d59", ">=50": "#b30000"},
    "anti_TNF_timepoint": {"Baseline": "#ff7f0e", "Follow-up": "#9467bd"},
    "anti_TNF_response": {"Remission": "#2ca02c", "Non-remission": "#d62728"},
}


def mode_meta_umap(args):
    """UMAPs coloured by sample metadata: disease (CD / UC / control / other colitis), sex, age and, for the
    anti-TNF cohort, timepoint and response. Cells without the information are grey and drawn underneath."""
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(args.cells, index_col=0, low_memory=False)
    m = pd.read_csv(args.metadata, low_memory=False).drop_duplicates("sample_uid").set_index("sample_uid")
    clean = lambda v: v.astype(str).where(~v.astype(str).isin(["unknown", "nan", "Not applicable", "NA", ""]))
    d["disease_group"] = d["disease"].map(DISEASE_GROUP)
    d["sex"] = clean(d.sample_uid.map(m["gender"])) if "gender" in m else np.nan
    d["age"] = pd.to_numeric(d.sample_uid.map(m["age"]), errors="coerce") if "age" in m else np.nan
    d["age_group"] = pd.cut(d["age"], [0, 30, 50, 200], right=False, labels=["<30", "30-49", ">=50"]).astype(object)
    if "timepoint" in m and "response" in m:
        d["anti_TNF_timepoint"] = clean(d.sample_uid.map(m["timepoint"]))
        d["anti_TNF_response"] = clean(d.sample_uid.map(m["response"]))
    cols = [c for c in ["disease_group", "sex", "age", "age_group", "anti_TNF_timepoint", "anti_TNF_response"] if c in d]
    lin = "integrated_lineage" if "integrated_lineage" in d else "atlas_lineage"
    rows = []
    for c in cols:
        known = d[c].notna()
        rows.append({"field": c, "n_cells_with_value": int(known.sum()), "pct_cells": round(100 * known.mean(), 1),
                     "datasets_with_value": ", ".join(sorted(d.loc[known, "dataset"].unique()))})
    pd.DataFrame(rows).to_csv(out / "metadata_coverage.csv", index=False)
    pd.crosstab(d[lin], d["disease_group"].fillna("NA")).to_csv(out / "cells_by_lineage_and_disease.csv")
    xy = d[["UMAP1", "UMAP2"]].to_numpy()
    panels = [lin] + cols
    ncol = 3; nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(8 * ncol, 7 * nrow), squeeze=False)
    for ax in axes.ravel()[len(panels):]:
        ax.axis("off")
    size = max(120000 / len(d), 0.5)
    for ax, c in zip(axes.ravel(), panels):
        v = d[c]
        known = v.notna().to_numpy()
        ax.scatter(xy[~known, 0], xy[~known, 1], s=size, c="#e0e0e0", linewidths=0, rasterized=True)
        if c == "age":
            sc_ = ax.scatter(xy[known, 0], xy[known, 1], s=size, c=v[known].astype(float), cmap="viridis",
                             linewidths=0, rasterized=True)
            fig.colorbar(sc_, ax=ax, fraction=0.03, label="age (years)")
        else:
            cats = list(META_COLORS.get(c, {}).keys()) or sorted(v[known].astype(str).unique())
            cats = [k for k in cats if k in set(v[known].astype(str))]
            pal = META_COLORS.get(c, {})
            fallback = many_colors(len(cats)) if len(cats) > 10 else [matplotlib.colors.to_hex(plt.cm.tab10(i)) for i in range(len(cats))]
            idx = np.flatnonzero(known)
            idx = idx[np.random.default_rng(SEED).permutation(len(idx))]           # no category always on top
            vv = v.astype(str).to_numpy()
            colors = {k: pal.get(k, fallback[i]) for i, k in enumerate(cats)}
            ax.scatter(xy[idx, 0], xy[idx, 1], s=size, c=[colors.get(vv[i], "#999999") for i in idx],
                       linewidths=0, rasterized=True)
            for k in cats:
                n = int((vv[known] == k).sum())
                ax.scatter([], [], c=colors[k], s=30, label=f"{k} ({n:,})")
            ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False, fontsize=8)
        pct = 100 * known.mean()
        ax.set_title(f"{c}" + ("" if c == lin else f"  ({pct:.0f}% of cells have a value; grey = not available)"), fontsize=10)
        ax.set_xticks([]); ax.set_yticks([]); [sp_.set_visible(False) for sp_ in ax.spines.values()]
    fig.suptitle("Integrated atlas (Harmony on sample): UMAP coloured by sample metadata", fontsize=13, y=1.02)
    fig.tight_layout(); fig.savefig(out / "umap_by_metadata.png", dpi=150, bbox_inches="tight")
    (out / "panels").mkdir(exist_ok=True)
    for ax, c in zip(axes.ravel(), panels):           # one PNG per panel, for slides
        ext = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted())
        for cb in fig.axes:                               # include a colourbar that belongs to this panel
            if cb is not ax and cb.get_label() == "<colorbar>" and ax.get_position().x1 < cb.get_position().x0 < ax.get_position().x1 + 0.1 \
                    and abs(cb.get_position().y0 - ax.get_position().y0) < 0.2:
                ext = matplotlib.transforms.Bbox.union([ext, cb.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted())])
        fig.savefig(out / "panels" / f"umap_{c}.png", dpi=150, bbox_inches=ext.expanded(1.02, 1.04))
    plt.close(fig)
    log("Done. Results in", out)


def save_single_umaps(g, cols, prefix, title_prefix=""):
    """One PNG per colouring (same colours as the multi-panel figures), for slides."""
    set_fig1c_colors(g); set_many_colors(g, cols); set_location_colors(g)
    for col in cols:
        k = g.obs[col].nunique()
        fig, ax = plt.subplots(figsize=(7.5, 6))
        sc.pl.umap(g, color=col, ax=ax, show=False, frameon=False, size=max(120000 / g.n_obs, 0.5),
                   legend_loc=None if k > 80 else "right margin", legend_fontsize=8,
                   title=f"{title_prefix}{col} ({k})")
        fig.savefig(f"{prefix}_{col}.png", dpi=150, bbox_inches="tight"); plt.close(fig)


GLOBAL_FROM_LEVEL2 = {"B cell": "B", "Plasma cell": "Plasma", "Plasmablast": "Plasma",
                      "Fibroblast": "Fibroblast", "Myofibroblast": "Fibroblast",
                      "Pericyte": "Pericyte/SMC", "Smooth muscle cell": "Pericyte/SMC"}
GLOBAL_SPLIT = {"B/Plasma", "Stromal"}            # lineages split into finer global labels
GLOBAL_COLORS = {"Epithelial": "#2ca02c", "T/NK": "#e377c2", "B": "#1f77b4", "Plasma": "#9edae5",
                 "Myeloid": "#9467bd", "Fibroblast": "#8c564b", "Pericyte/SMC": "#c49c94",
                 "Endothelial": "#ff7f0e", "Glia": "#d62728"}


def mode_global_labels(args):
    """Global label = integrated lineage, with B/Plasma split into B and Plasma and Stromal split into
    Fibroblast and Pericyte/SMC. Labelled cells use their original level-2 label; unresolved cells (and generic
    'Stromal cell') take the majority finer label of the labelled cells of the same lineage in their cluster.
    Also flags the low-quality cluster(s) and the endothelial-pericyte doublet candidates."""
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(args.cells, index_col=0, low_memory=False)
    d["cluster"] = d["cluster"].astype(str)
    lin = d["integrated_lineage"].astype(str)
    fine = d["atlas_level2"].map(GLOBAL_FROM_LEVEL2)
    fine = fine.where(lin.isin(GLOBAL_SPLIT) & (d.annotation_rule == "original label"))
    d["global_label"] = np.where(lin.isin(GLOBAL_SPLIT), fine, lin)
    d["global_label_rule"] = np.where(lin.isin(GLOBAL_SPLIT) & fine.notna(), "original level-2 label", "lineage")
    known = d[lin.isin(GLOBAL_SPLIT) & fine.notna()]
    maj = known.groupby(["cluster", "integrated_lineage"]).global_label.agg(lambda v: v.value_counts().index[0])
    lin_default = known.groupby("integrated_lineage").global_label.agg(lambda v: v.value_counts().index[0])
    todo = lin.isin(GLOBAL_SPLIT) & d.global_label.isna()
    keys = list(zip(d.loc[todo, "cluster"], lin[todo]))
    d.loc[todo, "global_label"] = [maj.get(k, lin_default.get(k[1], k[1])) for k in keys]
    d.loc[todo, "global_label_rule"] = "cluster majority (unresolved or generic label)"
    # quality flags (not removed here)
    d["qc_flag"] = ""
    d.loc[d.cluster.isin(args.low_quality_clusters), "qc_flag"] = "low-quality cluster"
    endo_cl = d.loc[lin == "Endothelial", "cluster"].value_counts().index[0]
    dbl = (d.cluster == endo_cl) & (d.global_label == "Pericyte/SMC")
    d.loc[dbl, "qc_flag"] = "possible endothelial-pericyte doublet"
    d.to_csv(out / "cells_global_labels.csv.gz")
    order = [k for k in GLOBAL_COLORS if k in set(d.global_label)]
    tab = pd.crosstab(d.global_label, d.qc_flag.replace("", "ok")).reindex(order)
    tab.insert(0, "n_cells", d.global_label.value_counts().reindex(order))
    tab.to_csv(out / "global_label_counts.csv")
    pd.crosstab(d.global_label, d.global_label_rule).reindex(order).to_csv(out / "global_label_rules.csv")
    # UMAPs: global label, and the same with flagged cells highlighted
    g = ad.AnnData(obs=pd.DataFrame({"global_label": pd.Categorical(d.global_label, categories=order),
                                     "qc_flag": pd.Categorical(d.qc_flag.replace("", "ok"))}, index=d.index),
                   obsm={"X_umap": d[["UMAP1", "UMAP2"]].to_numpy()})
    g.uns["global_label_colors"] = [GLOBAL_COLORS[k] for k in order]
    flag_cols = {"ok": "#e0e0e0", "low-quality cluster": "#d62728", "possible endothelial-pericyte doublet": "#1f77b4"}
    g.uns["qc_flag_colors"] = [flag_cols.get(k, "#999999") for k in g.obs.qc_flag.cat.categories]
    size = max(120000 / g.n_obs, 0.5)
    for col, fname, title in [("global_label", "umap_global_label.png", "Global label"),
                              ("qc_flag", "umap_qc_flags.png", "Cells flagged for removal / checking")]:
        fig, ax = plt.subplots(figsize=(8, 6.5))
        sc.pl.umap(g, color=col, ax=ax, show=False, frameon=False, size=size, legend_loc="right margin",
                   legend_fontsize=9, title=title)
        fig.savefig(out / fname, dpi=150, bbox_inches="tight"); plt.close(fig)
    log("Done. Results in", out)


def mode_replot_atlas(args):
    """Redraw the atlas Harmony before/after figure from the saved cells_<run>.csv.gz (no recomputation)."""
    d, out = Path(args.dir), Path(args.out or args.dir)
    runs = sorted(d.glob("cells_*_harmony-none_*.csv.gz"))
    for f0 in runs:
        for f1 in sorted(d.glob(f0.name.replace("harmony-none", "harmony-*"))):
            if f1 == f0:
                continue
            gs = []
            for f in (f0, f1):
                df = pd.read_csv(f, index_col=0, low_memory=False)
                obs = df.drop(columns=["UMAP1", "UMAP2"])
                for c in obs:
                    obs[c] = obs[c].astype(str).replace({"nan": "NA"}).astype("category")
                obs["location"] = location_from(obs)
                gs.append(ad.AnnData(obs=obs, obsm={"X_umap": df[["UMAP1", "UMAP2"]].to_numpy()}))
            cols = [c for c in ["dataset", "location", args.label, "intestinal_region", "tissue", "disease", "inflammation",
                                "sample_key", "cluster"] if c in gs[0].obs]
            batch = f1.name.split("harmony-")[1].split("_")[0]
            name = f1.name.replace("cells_", "").replace(".csv.gz", "")
            umap_before_after(gs[0], gs[1], cols, out / f"umap_before_after_{name}.png",
                              ["PCA only (no Harmony)", f"Harmony on {batch}"])
            if args.single_panels:
                (out / "panels").mkdir(exist_ok=True)
                save_single_umaps(gs[0], cols, str(out / "panels" / "before"), "no Harmony: ")
                save_single_umaps(gs[1], cols, str(out / "panels" / f"after_{batch}"), f"Harmony on {batch}: ")
            log("wrote", f"umap_before_after_{name}.png")


def mode_umap_tune(args):
    """Try UMAP layouts (min_dist x neighbours used for the layout) for one reproduce variant.
    The PCA / Harmony embedding, the k = 20 clustering graph and the clusters stay the same; only the
    2-D drawing changes. Scores how cleanly each label occupies its own area of the picture."""
    from sklearn.neighbors import NearestNeighbors
    base, out = Path(args.base), Path(args.out); out.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir) if args.cache_dir else out / "cache"
    a = ad.concat([read_gse266546(base, t, cache_dir) for t in ["TI", "AC"]], join="inner")
    a.obs["Celltypes_Fig1C"] = fig1c_labels(a.obs)
    a = add_qc(a)
    a = filter_cells(a, min_counts=500, min_genes=200, max_genes=6000, max_pct_mt=40,
                     sample_key="SampleID", min_cells_per_sample=100)
    a.layers["counts"] = a.X.copy()
    a.X = lognorm_from_library_size(a.layers["counts"], a.obs.total_counts)
    h = hvg_scale_pca(a, n_hvg=2000); del a
    v = {"paper": (10, None), "pcs30": (30, None), "harmony_sample": (30, "SampleID")}[args.variant]
    g = ad.AnnData(obs=h.obs[["Tissue", "PatientID", "SampleID", "Celltypes", "Celltypes_Fig1C"]].copy())
    g.obsm["rep"] = run_harmony(h, v[1], v[0]) if v[1] else h.obsm["X_pca"][:, :v[0]]
    del h
    log(f"Variant {args.variant}: {v[0]} PCs, Harmony on {v[1]}; {g.n_obs} cells")
    graph_k = {}
    rows, panels = [], []
    lab = g.obs["Celltypes_Fig1C"].astype(str).to_numpy()
    focus = ["Stem", "Cycling TA", "Colonocyte", "Enterocyte"]
    for k in args.umap_neighbors:
        key = f"nn{k}"
        tr = _KNNAsMatrix(g.n_obs, k) if g.n_obs >= 8192 else None
        sc.pp.neighbors(g, n_neighbors=k, use_rep="rep", random_state=SEED, transformer=tr, key_added=key)
        for md in args.min_dist:
            for sp_ in args.spread:
                name = f"k{k}_mindist{md}_spread{sp_}"; log("UMAP", name)
                sc.tl.umap(g, neighbors_key=key, min_dist=md, spread=sp_, random_state=SEED)
                xy = g.obsm["X_umap"].copy()
                nn = NearestNeighbors(n_neighbors=16).fit(xy)
                idx = nn.kneighbors(xy, return_distance=False)[:, 1:]
                same = (lab[idx] == lab[:, None]).mean(axis=1)    # share of picture-neighbours with the same label
                row = {"layout": name, "umap_neighbors": k, "min_dist": md, "spread": sp_,
                       "label_consistency_all": float(same.mean())}
                for f in focus:
                    row[f"label_consistency_{f.replace(' ', '_')}"] = float(same[lab == f].mean())
                rows.append(row)
                pd.DataFrame(xy, index=g.obs_names, columns=["UMAP1", "UMAP2"]).join(
                    g.obs[["Tissue", "Celltypes", "Celltypes_Fig1C"]]).to_csv(out / f"cells_{args.variant}_{name}.csv.gz")
                panels.append((name, xy))
                pd.DataFrame(rows).to_csv(out / f"umap_tune_{args.variant}_metrics.csv", index=False)
    # one grid: Fig 1C colours, Stem in red on top
    n = len(panels); ncol = min(3, n); nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(9 * ncol, 8 * nrow), squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    order = np.argsort(np.isin(lab, args.highlight), kind="stable")
    for ax, (name, xy), row in zip(axes.ravel(), panels, rows):
        p = ad.AnnData(obs=g.obs.iloc[order][["Celltypes_Fig1C"]].copy(), obsm={"X_umap": xy[order]})
        set_fig1c_colors(p)
        p.uns["Celltypes_Fig1C_colors"] = [args.highlight_color if c in args.highlight else FIG1C_COLORS.get(c, "#bdbdbd")
                                           for c in p.obs["Celltypes_Fig1C"].cat.categories]
        sc.pl.umap(p, color="Celltypes_Fig1C", ax=ax, show=False, frameon=False, size=max(120000 / p.n_obs, 0.5),
                   legend_loc="right margin", legend_fontsize=7,
                   title=f"{name}\nlabel consistency {row['label_consistency_all']:.2f} "
                         f"(Stem {row['label_consistency_Stem']:.2f})")
    fig.suptitle(f"GSE266546 {args.variant}: UMAP layout only (same embedding and clusters); "
                 f"{', '.join(args.highlight)} in red (k20_mindist0.5 = the current figure)", fontsize=14, y=1.02)
    fig.tight_layout(); fig.savefig(out / f"umap_tune_{args.variant}.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    log("Done. Results in", out)


CANONICAL_FIG1C = {
    "Stem": ["LGR5", "OLFM4", "ASCL2", "SMOC2"],
    "Cycling TA": ["MKI67", "TOP2A", "PCNA"],
    "Colonocyte": ["CA1", "CA2", "SLC26A3", "AQP8", "CEACAM7"],
    "Enterocyte": ["APOA4", "APOB", "FABP6", "RBP2", "SLC10A2"],
    "Goblet Proliferating": ["MUC2", "MKI67"],
    "Goblet": ["MUC2", "TFF3", "SPINK4", "ZG16"],
    "BEST4/OTOP2": ["BEST4", "OTOP2", "CA7", "SPIB"],
    "EEC": ["CHGA", "CHGB", "PYY", "GCG"],
    "Tuft": ["POU2F3", "TRPM5", "SH2D6", "LRMP"],
    "Paneth": ["DEFA5", "DEFA6", "REG3A"],
    "B": ["MS4A1", "CD79A", "CD19"],
    "Plasma": ["JCHAIN", "MZB1", "IGHA1"],
    "Myeloid": ["CD68", "C1QA", "CD14", "LYZ"],
    "NK": ["NKG7", "GNLY", "KLRD1", "KLRF1"],
    "T": ["CD3E", "CD3D", "CD4", "CD8A", "IL7R"],
    "Mast": ["TPSAB1", "CPA3", "KIT"],
    "Stromal": ["COL1A1", "COL3A1", "PECAM1", "VWF"],
}


def mode_markers(args):
    """Marker dot plots for GSE266546 at the Fig 1C level: rows = cell types, columns = marker genes.
    (1) canonical markers from the literature; (2) the top genes scanpy finds for each type (Wilcoxon)."""
    base, out = Path(args.base), Path(args.out); out.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir) if args.cache_dir else out / "cache"
    a = ad.concat([read_gse266546(base, t, cache_dir) for t in ["TI", "AC"]], join="inner")
    a.obs["Celltypes_Fig1C"] = fig1c_labels(a.obs)
    a = add_qc(a)
    a = filter_cells(a, min_counts=500, min_genes=200, max_genes=6000, max_pct_mt=40,
                     sample_key="SampleID", min_cells_per_sample=100)
    a.X = lognorm_from_library_size(a.X, a.obs.total_counts)
    set_fig1c_colors(a)
    log(f"{a.n_obs} cells, {a.n_vars} genes")
    present = {k: [x for x in v if x in a.var_names] for k, v in CANONICAL_FIG1C.items()}
    present = {k: v for k, v in present.items() if v and k in set(a.obs["Celltypes_Fig1C"].astype(str))}
    sc.pl.dotplot(a, present, groupby="Celltypes_Fig1C", standard_scale="var", show=False)
    save_current(out / "dotplot_fig1c_canonical_markers.png")
    # data-driven markers on a balanced subsample (max N cells per type) for speed
    rng = np.random.default_rng(SEED)
    keep = np.concatenate([rng.permutation(np.flatnonzero(a.obs["Celltypes_Fig1C"].to_numpy() == c))[:args.max_cells_per_type]
                           for c in a.obs["Celltypes_Fig1C"].cat.categories])
    b = a[np.sort(keep)].copy()
    genes = b.var_names.astype(str)
    b = b[:, ~(genes.str.startswith("MT-") | genes.str.match(r"^RP[SL]\d"))].copy()   # skip mito / ribosomal genes
    sc.tl.rank_genes_groups(b, "Celltypes_Fig1C", method="wilcoxon")
    sc.get.rank_genes_groups_df(b, group=None).groupby("group", observed=True).head(25).to_csv(
        out / "top_markers_fig1c.csv", index=False)
    sc.pl.rank_genes_groups_dotplot(b, n_genes=args.n_genes, standard_scale="var", show=False)
    save_current(out / "dotplot_fig1c_top_markers.png")
    log("Done. Results in", out)


def highlight_figure(kept, labels, color, out):
    """Same UMAPs, with chosen Fig 1C labels (e.g. Stem) recoloured and drawn on top so they are easy to find.
    Left: all 17 types (highlighted ones in `color`); right: highlighted types only, everything else grey."""
    names = [n for n in ["paper", "pcs30", "harmony_sample"] if n in kept]
    titles = {"paper": "Paper parameters (10 PCs, no Harmony)", "pcs30": "30 PCs, no Harmony",
              "harmony_sample": "Harmony on SampleID (30 PCs)"}
    fig, axes = plt.subplots(len(names), 2, figsize=(20, 8 * len(names)), squeeze=False)
    for r, n in enumerate(names):
        g = kept[n]
        lab = g.obs["Celltypes_Fig1C"].astype(str)
        g = g[np.argsort(lab.isin(labels).to_numpy(), kind="stable")].copy()   # highlighted cells drawn last
        set_fig1c_colors(g)
        cats = list(g.obs["Celltypes_Fig1C"].cat.categories)
        g.uns["Celltypes_Fig1C_colors"] = [color if c in labels else FIG1C_COLORS.get(c, "#bdbdbd") for c in cats]
        size = max(120000 / g.n_obs, 0.5)
        sc.pl.umap(g, color="Celltypes_Fig1C", ax=axes[r, 0], show=False, frameon=False, size=size,
                   legend_loc="right margin", legend_fontsize=8,
                   title=f"{titles[n]}\n{', '.join(labels)} highlighted")
        sc.pl.umap(g, color="Celltypes_Fig1C", groups=[l for l in labels if l in cats], ax=axes[r, 1], show=False,
                   frameon=False, size=size, legend_loc="right margin", legend_fontsize=8,
                   title=f"{titles[n]}\nonly {', '.join(labels)}")
    fig.tight_layout()
    fig.savefig(out / f"umap_highlight_{'_'.join(l.replace(' ', '') for l in labels)}_fig1c.png",
                dpi=150, bbox_inches="tight")
    plt.close(fig)


def mode_atlas(args):
    base, out = Path(args.base), Path(args.out); out.mkdir(parents=True, exist_ok=True)
    maps = gene_maps(base)
    datasets = [d for d in sorted(maps) if d not in set(args.exclude)]
    log("Datasets:", datasets, "| excluded:", args.exclude)
    idx = sample_index(base, datasets, args.max_cells_per_sample, args.obs_query)
    per_ds = load_counts(base, idx, maps)
    a = ad.concat(per_ds, join="inner", label="dataset_check")  # shared genes only, AFTER normalisation
    a.obs["donor_key"] = a.obs["dataset"].astype(str) + "|" + a.obs["donor_id"].astype(str)
    a.obs["sample_key"] = a.obs["dataset"].astype(str) + "|" + a.obs["sample_uid"].astype(str)
    log(f"Combined: {a.n_obs} cells x {a.n_vars} shared genes")
    a = filter_cells(a, args.min_counts, args.min_genes, args.max_genes, args.max_pct_mt,
                     sample_key="sample_uid", min_cells_per_sample=1)
    pd.crosstab(a.obs.dataset, a.obs[args.label]).to_csv(out / "cells_per_dataset_and_label.csv")
    batch_cols = {"none": None, "dataset": "dataset", "donor": "donor_key", "sample": "sample_key"}

    # Metadata to colour by (location first, as the teachers asked); only columns with information.
    meta = [c for c in ["dataset", args.label, "intestinal_region", "tissue", "disease", "inflammation"]
            if c in a.obs and a.obs[c].astype(str).replace({"nan": np.nan, "": np.nan}).notna().any()]
    a.obs["location"] = location_from(a.obs)       # Ileum / Colon / Blood / Lymph node
    meta.insert(1, "location")
    meta.append("sample_key")                     # batch-effect check: are samples mixed after Harmony?
    for c in meta:
        a.obs[c] = a.obs[c].astype(str).replace({"nan": "NA", "": "NA"}).astype("category")
    for c in ["intestinal_region", "tissue"]:
        if c in a.obs:
            pd.crosstab(a.obs.dataset, a.obs[c]).to_csv(out / f"cells_per_dataset_and_{c}.csv")
    keep_embeddings = {}

    rows = []
    for n_hvg in args.hvg:
        h = hvg_scale_pca(a, n_hvg=n_hvg, batch_key="dataset")
        n_pcs = args.n_pcs or choose_n_pcs(h.uns["pca"]["variance_ratio"], 25, 50)
        elbow_plot(h.uns["pca"]["variance_ratio"], n_pcs, out / f"elbow_hvg{n_hvg}.png", f"HVG {n_hvg}")
        log(f"HVG {n_hvg}: using {n_pcs} PCs")
        for batch in args.batch:
            rep = (run_harmony(h, batch_cols[batch], n_pcs) if batch_cols[batch]
                   else h.obsm["X_pca"][:, :n_pcs])
            for k in args.neighbors:
                name = f"hvg{n_hvg}_pc{n_pcs}_harmony-{batch}_k{k}"; log("Run", name)
                g = ad.AnnData(obs=h.obs.copy()); g.obsm["rep"] = rep
                graph_cluster_umap(g, "rep", k, "leiden", args.resolution)
                m = evaluate(g, "rep", args.label, batch_key="dataset")
                rows.append({"run": name, "n_hvg": n_hvg, "n_pcs": n_pcs, "harmony_batch": batch,
                             "n_neighbors": k, **m})
                umap_panel(g, meta + ["cluster"], out / f"umap_{name}.png", name)
                extra = [c for c in ["sample_uid", "donor_key", "atlas_level2"] if c in g.obs]
                pd.DataFrame(g.obsm["X_umap"], index=g.obs_names, columns=["UMAP1", "UMAP2"]).join(
                    g.obs[list(dict.fromkeys(meta + extra + ["cluster"]))]).to_csv(out / f"cells_{name}.csv.gz")
                region_check(g, args.label, out / f"epithelium_{name}")
                keep_embeddings[(n_hvg, batch, k)] = ad.AnnData(obs=g.obs.copy(), obsm={"X_umap": g.obsm["X_umap"]})  # small copy, no graph
                pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)  # write as we go
    met = pd.DataFrame(rows)
    # Before/after Harmony figure (same HVG and k), every panel with its legend
    for (n_hvg, batch, k), g in keep_embeddings.items():
        if batch != "none" and (n_hvg, "none", k) in keep_embeddings:
            before = keep_embeddings[(n_hvg, "none", k)]
            umap_before_after(before, g, meta + ["cluster"], out / f"umap_before_after_harmony-{batch}_hvg{n_hvg}_k{k}.png",
                              [f"PCA only (HVG {n_hvg}, k {k}, no Harmony)", f"Harmony on {batch} (HVG {n_hvg}, k {k})"])
    (out / "README.md").write_text(
        "# Global atlas integration grid\n\n"
        f"Datasets: {', '.join(datasets)} (excluded: {', '.join(args.exclude) or 'none'})\n\n"
        f"Cells: {a.n_obs}; shared genes: {a.n_vars}; label used for evaluation: {args.label}\n\n"
        "Look for runs where cross_dataset_mixing_ratio is high AND ARI / label_asw stay high.\n\n"
        + met.to_markdown(index=False) + "\n")
    log("Done. Results in", out)


# ---------------------------------------------------------------------------
# Mode 4: per-dataset check (are the authors' labels separable inside ONE dataset?)
# ---------------------------------------------------------------------------
def mode_perdataset(args):
    """Within a single dataset there is (almost) no cross-study batch effect. If the authors'
    labels do not separate here, the problem is the labels, not the integration method."""
    base, out = Path(args.base), Path(args.out); out.mkdir(parents=True, exist_ok=True)
    maps = gene_maps(base)
    datasets = args.datasets or sorted(maps)
    rows = []
    for ds in datasets:
        log("=" * 20, ds)
        d_out = out / ds; d_out.mkdir(exist_ok=True)
        done = d_out / "metrics.json"
        if done.exists() and not args.rerun:                 # resume: keep datasets finished earlier
            rows.append(json.loads(done.read_text())); log(ds, "already done - skipped (use --rerun to redo)")
            continue
        idx = sample_index(base, [ds], args.max_cells_per_sample, args.obs_query)
        a = load_counts(base, idx, maps)[ds]
        a = filter_cells(a, args.min_counts, args.min_genes, args.max_genes, args.max_pct_mt,
                         sample_key="sample_uid", min_cells_per_sample=1)
        def resolved_share(col):
            if col not in a.obs:
                return 0.0
            v = a.obs[col].astype(str).str.strip().str.lower()
            return float((~v.isin(UNRESOLVED)).mean())
        # Use the authors' label if at least 20% of cells have one; otherwise this dataset was
        # annotated by us (de novo), so check our own harmonized label instead.
        label = args.label if resolved_share(args.label) >= 0.2 else "atlas_level2"
        share = resolved_share(label)
        log(ds, f"label checked: {label} (resolved in {share:.0%} of cells)")
        h = hvg_scale_pca(a, n_hvg=args.hvg)
        del a
        n_pcs = args.n_pcs or choose_n_pcs(h.uns["pca"]["variance_ratio"], 25, 50)
        elbow_plot(h.uns["pca"]["variance_ratio"], n_pcs, d_out / "elbow.png", f"{ds} (HVG {args.hvg})")
        g = ad.AnnData(obs=h.obs.copy()); g.obsm["rep"] = h.obsm["X_pca"][:, :n_pcs]; del h
        graph_cluster_umap(g, "rep", args.neighbors, "leiden", args.resolution)
        m = evaluate(g, "rep", label, batch_key="sample_uid")
        m2 = evaluate(g, "rep", "atlas_level2")
        rows.append({"dataset": ds, "label_used": label, "label_resolved_share": share,
                     "n_labels": int(g.obs[label].nunique()),
                     "n_samples": int(g.obs.sample_uid.nunique()), "n_pcs": n_pcs, **m,
                     "atlas_level2_ARI": m2["ARI"], "atlas_level2_purity": m2["purity"],
                     "atlas_level2_asw": m2.get("label_asw")})
        done.write_text(json.dumps(rows[-1], default=lambda v: v.item() if hasattr(v, "item") else str(v)))
        umap_panel(g, [label, "atlas_level2", "cluster", "sample_uid", "disease"], d_out / "umap.png",
                   f"{ds}: single-dataset embedding (no batch correction)")
        contingency(g, "cluster", label, str(d_out / "contingency"))
        # per-label separability: silhouette of each label in this dataset's PCA space
        from sklearn.metrics import silhouette_samples
        lab = g.obs[label].astype(str); ok = ~lab.str.strip().str.lower().isin(UNRESOLVED)
        idx2 = np.flatnonzero(ok.to_numpy())
        if len(idx2) > 20000:
            idx2 = np.random.default_rng(SEED).choice(idx2, 20000, replace=False)
        if lab.iloc[idx2].nunique() > 1:
            sil = pd.Series(silhouette_samples(g.obsm["rep"][idx2], lab.iloc[idx2].to_numpy()), index=lab.iloc[idx2].to_numpy())
            per = sil.groupby(level=0).agg(["mean", "size"]).rename(columns={"mean": "silhouette", "size": "n_cells"})
            per.sort_values("silhouette").to_csv(d_out / "per_label_silhouette.csv")
        pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
        log(ds, f"{label}: ARI {m['ARI']:.2f}, purity {m['purity']:.2f}, ASW {m.get('label_asw', float('nan')):.2f}")
    met = pd.DataFrame(rows)
    (out / "README.md").write_text(
        "# Per-dataset label check\n\nEach dataset is embedded on its own (HVG -> scale -> PCA -> kNN -> Leiden -> UMAP, "
        "no batch correction). If the authors' labels do not separate inside one dataset, the labels themselves are "
        "unreliable and integration cannot fix them.\n\n"
        "How to read: purity/ARI = agreement of our clusters with the labels; label_asw > 0 means labels form "
        "separate groups; per_label_silhouette.csv lists the worst-separated labels (e.g. 'T cell' vs 'CD4 T cell').\n\n"
        + met.to_markdown(index=False) + "\n")
    log("Done. Results in", out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)

    r = sub.add_parser("reproduce", help="re-run GSE266546 with the paper's parameters")
    r.add_argument("--base", required=True, help="IBD project folder (contains data_raw/)")
    r.add_argument("--out", required=True)
    r.add_argument("--tissue", choices=["both", "TI", "AC"], default="both")
    r.add_argument("--variants", nargs="+", default=["paper", "pcs30", "harmony_sample"],
                   choices=["paper", "pcs30", "harmony_sample"])
    r.add_argument("--subcluster", action="store_true",
                   help="after the global 'paper' clustering, re-cluster each compartment on its own (as in the paper)")
    r.add_argument("--sub-resolution", type=float, default=1.0)
    r.add_argument("--cache-dir", default="", help="where the h5ad copy of the GEO text matrices lives (default OUT/cache)")

    rp = sub.add_parser("replot", help="redraw reproduce figures with the paper's Fig 1C labels (no recomputation)")
    rp.add_argument("--dir", required=True, help="reproduce output folder containing cells_<variant>.csv.gz")
    rp.add_argument("--out", default="", help="default: same folder")
    rp.add_argument("--highlight", nargs="*", default=[], help="Fig 1C labels to recolour and draw on top, e.g. Stem")
    rp.add_argument("--highlight-color", default="#e41a1c")

    u = sub.add_parser("umap_tune", help="try UMAP min_dist / spread / neighbours for one reproduce variant")
    u.add_argument("--base", required=True); u.add_argument("--out", required=True)
    u.add_argument("--cache-dir", default="")
    u.add_argument("--variant", default="harmony_sample", choices=["paper", "pcs30", "harmony_sample"])
    u.add_argument("--min-dist", type=float, nargs="+", default=[0.05, 0.2, 0.5])
    u.add_argument("--spread", type=float, nargs="+", default=[1.0])
    u.add_argument("--umap-neighbors", type=int, nargs="+", default=[20, 50])
    u.add_argument("--highlight", nargs="*", default=["Stem"])
    u.add_argument("--highlight-color", default="#e41a1c")

    gc = sub.add_parser("glia_check", help="glial / fibroblast markers for cells in the atlas glia cluster")
    gc.add_argument("--base", required=True); gc.add_argument("--out", required=True)
    gc.add_argument("--cells", required=True, help="atlas cells_<run>.csv.gz with cluster, dataset and labels")

    lm = sub.add_parser("label_map", help="authors' original labels vs atlas_lineage, per dataset")
    lm.add_argument("--base", required=True); lm.add_argument("--out", required=True)
    lm.add_argument("--cells", default="", help="optional atlas cells_<run>.csv.gz to check agreement with integrated clusters")
    lm.add_argument("--exclude", nargs="*", default=["GSE125527"])

    an = sub.add_parser("annotate", help="lineage annotation of the integrated clusters (markers + labels)")
    an.add_argument("--base", required=True); an.add_argument("--out", required=True)
    an.add_argument("--cells", required=True, help="atlas cells_<run>.csv.gz")
    an.add_argument("--min-share", type=float, default=0.7, help="label majority below this = mixed cluster")
    an.add_argument("--cycling-pct", type=float, default=30, help="mixed cluster with >= this % MKI67/TOP2A+ = Cycling")
    an.add_argument("--per-cluster", type=int, default=1500, help="cells read per large cluster for the markers")
    an.add_argument("--rename", nargs="*", default=["Neural=Glia"], help="OLD=NEW lineage names in the output")

    stc = sub.add_parser("stromal_check", help="fibroblast / pericyte / smooth-muscle markers in the stromal blocks")
    stc.add_argument("--base", required=True); stc.add_argument("--out", required=True)
    stc.add_argument("--cells", required=True, help="annotate/cells_annotated.csv.gz (or an atlas cells table)")
    stc.add_argument("--lineage-col", default="integrated_lineage")

    lq = sub.add_parser("lowq_check", help="QC and multi-lineage marker check of suspicious clusters")
    lq.add_argument("--base", required=True); lq.add_argument("--out", required=True)
    lq.add_argument("--cells", required=True)
    lq.add_argument("--clusters", nargs="+", default=["3"], help="cluster(s) to check")
    lq.add_argument("--per-cluster", type=int, default=400)

    mu = sub.add_parser("meta_umap", help="UMAPs coloured by disease group, sex, age and anti-TNF metadata")
    mu.add_argument("--out", required=True); mu.add_argument("--cells", required=True)
    mu.add_argument("--metadata", required=True, help="IBD_Sample_Metadata_Master_*.csv (one row per sample_uid)")

    gl = sub.add_parser("global_labels", help="global label: lineages with B / Plasma and Fibroblast / Pericyte-SMC split")
    gl.add_argument("--out", required=True)
    gl.add_argument("--cells", required=True, help="annotate/cells_annotated.csv.gz")
    gl.add_argument("--low-quality-clusters", nargs="*", default=["3"])

    ra = sub.add_parser("replot_atlas", help="redraw atlas before/after figures from saved cells_*.csv.gz")
    ra.add_argument("--dir", required=True); ra.add_argument("--out", default="")
    ra.add_argument("--label", default="atlas_lineage")
    ra.add_argument("--single-panels", action="store_true", help="also save one PNG per colouring")

    mk = sub.add_parser("markers", help="GSE266546 marker dot plots at the Fig 1C level")
    mk.add_argument("--base", required=True); mk.add_argument("--out", required=True)
    mk.add_argument("--cache-dir", default="")
    mk.add_argument("--n-genes", type=int, default=3, help="top genes per cell type in the data-driven dot plot")
    mk.add_argument("--max-cells-per-type", type=int, default=2000)

    g = sub.add_parser("genes", help="gene-overlap diagnostic across datasets")
    g.add_argument("--base", required=True); g.add_argument("--out", required=True)

    t = sub.add_parser("atlas", help="global multi-dataset integration grid")
    t.add_argument("--base", required=True); t.add_argument("--out", required=True)
    t.add_argument("--exclude", nargs="*", default=["GSE125527"],
                   help="datasets to leave out (default GSE125527: immune-only 10,160-gene matrix)")
    t.add_argument("--obs-query", default="", help="pandas query on the cell index, e.g. \"tissue != 'Blood'\"")
    t.add_argument("--max-cells-per-sample", type=int, default=300)
    t.add_argument("--label", default="atlas_lineage", help="reference label for evaluation")
    t.add_argument("--hvg", type=int, nargs="+", default=[1500, 2000, 3000])
    t.add_argument("--n-pcs", type=int, default=0, help="0 = choose from elbow (clipped to 25-50)")
    t.add_argument("--batch", nargs="+", default=["none", "dataset", "donor"],
                   choices=["none", "dataset", "donor", "sample"])
    t.add_argument("--neighbors", type=int, nargs="+", default=[15, 30, 50])
    t.add_argument("--resolution", type=float, default=0.5)
    t.add_argument("--min-counts", type=int, default=500)
    t.add_argument("--min-genes", type=int, default=200)
    t.add_argument("--max-genes", type=int, default=6000)
    t.add_argument("--max-pct-mt", type=float, default=40)

    q = sub.add_parser("perdataset", help="embed each dataset alone and check the authors' labels")
    q.add_argument("--base", required=True); q.add_argument("--out", required=True)
    q.add_argument("--datasets", nargs="*", default=[], help="default: all datasets with a gene map")
    q.add_argument("--label", default="cell_type_original", help="author label column (falls back to atlas_level2)")
    q.add_argument("--obs-query", default="")
    q.add_argument("--max-cells-per-sample", type=int, default=500)
    q.add_argument("--hvg", type=int, default=2000)
    q.add_argument("--n-pcs", type=int, default=0)
    q.add_argument("--neighbors", type=int, default=30)
    q.add_argument("--resolution", type=float, default=1.0)
    q.add_argument("--min-counts", type=int, default=500)
    q.add_argument("--min-genes", type=int, default=200)
    q.add_argument("--max-genes", type=int, default=6000)
    q.add_argument("--max-pct-mt", type=float, default=40)
    q.add_argument("--rerun", action="store_true", help="redo datasets that already have results")

    args = p.parse_args()
    np.random.seed(SEED)
    {"reproduce": mode_reproduce, "replot": mode_replot, "umap_tune": mode_umap_tune, "markers": mode_markers, "replot_atlas": mode_replot_atlas, "glia_check": mode_glia_check, "label_map": mode_label_map, "annotate": mode_annotate, "stromal_check": mode_stromal_check, "lowq_check": mode_lowq_check, "meta_umap": mode_meta_umap, "global_labels": mode_global_labels, "genes": mode_genes, "atlas": mode_atlas,
     "perdataset": mode_perdataset}[args.mode](args)


if __name__ == "__main__":
    main()
