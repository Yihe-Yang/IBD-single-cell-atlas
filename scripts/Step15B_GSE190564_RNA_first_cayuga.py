"""GSE190564 Step15B: uncorrected RNA baseline and library-stratified ADT evidence.
Run on a Slurm CPU compute node; no changes to original h5ad/metadata.
"""
from pathlib import Path
import argparse, gc, json, importlib.util
from importlib.metadata import version, PackageNotFoundError
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scanpy as sc
import anndata as ad
from sklearn.neighbors import KNeighborsTransformer

PANEL = {
    "Epithelial": "EPCAM KRT8 KRT18 KRT19 KRT20",
    "Enterocyte": "FABP1 ALPI APOA1 CA1 CA2",
    "Goblet": "MUC2 SPINK4 CLCA1 TFF3",
    "Stem_TA": "LGR5 OLFM4 ASCL2 MKI67 TOP2A",
    "Enteroendocrine": "CHGA CHGB NEUROD1",
    "Tuft": "POU2F3 TRPM5",
    "BEST4": "BEST4 OTOP2",
    "Immune": "PTPRC",
    "T": "CD3D CD3E TRAC CD2",
    "CD4_memory": "CD4 IL7R CCR7 TCF7 SELL",
    "CD8_cytotoxic": "CD8A CD8B NKG7 GZMB GZMK PRF1 CCL5 IFNG",
    "Treg": "FOXP3 IL2RA CTLA4 TIGIT",
    "Type17": "RORC CCR6 KLRB1 IL17A IL17F",
    "Tfh": "CXCL13 CXCR5 PDCD1 BCL6 ICOS",
    "Trm": "ITGAE CD69 CXCR6 CD160",
    "gd_MAIT": "TRDC TRGC1 TRGC2 SLC4A10 ZBTB16",
    "NK": "NCR1 KLRD1 GNLY FCGR3A",
    "Checkpoint": "PDCD1 CTLA4 LAG3 HAVCR2 TNFRSF9 TOX",
    "B": "MS4A1 CD79A CD19 CD74",
    "Plasma": "MZB1 JCHAIN SDC1 IGHA1 IGHG1",
    "Myeloid": "LYZ LST1 TYROBP ITGAM ITGAX",
    "Monocyte_macro": "S100A8 S100A9 FCN1 CD14 C1QA C1QB CD163 APOE IL1B",
    "DC": "FCER1A CD1C CLEC9A XCR1 LILRA4",
    "Mast": "TPSAB1 TPSB2 KIT",
    "Neutrophil": "FCGR3B CSF3R CXCR2",
    "Stromal": "COL1A1 COL1A2 DCN COL3A1 PDGFRA",
    "Pericyte_smooth_muscle": "RGS5 CSPG4 ACTA2 TAGLN MYH11",
    "Endothelial": "PECAM1 VWF EMCN KDR ACKR1",
    "Lymphatic": "PROX1 LYVE1 PDPN",
    "Neural_glial": "S100B SOX10 PLP1",
    "Cycling_stress": "MKI67 TOP2A STMN1 FOS JUN HSPA1A",
    "Platelet_erythroid": "PPBP PF4 HBB HBA1"
}
ADT_RNA = {
    "CD4":"CD4", "CD8":"CD8A", "CD45RO":"PTPRC", "PD1":"PDCD1",
    "NKp46":"NCR1", "CCR6":"CCR6", "CD103":"ITGAE", "CTLA-4":"CTLA4",
    "LAG3":"LAG3", "TIM3":"HAVCR2", "TNFRSF9":"TNFRSF9",
    "CD11B":"ITGAM", "CD11C":"ITGAX"
}
GROUPS = {"Epithelial-enriched":"EPI", "Stromal/immune-enriched":"STR", "PBMC":"PBMC"}
EXPECTED = {"EPI":8851, "STR":15465, "PBMC":21017}
FIELDS = ["library_id","barcode","sample_uid","sample_id","donor_id",
          "cell_selection","tissue","intestinal_region","disease","inflammation",
          "treatment","timepoint","response"]
SEED = 42

class CSRNeighborsTransformer(KNeighborsTransformer):
    def fit_transform(self, X, y=None):
        return sp.csr_matrix(super().fit_transform(X, y))

def graph(work, flavor):
    sc.pp.neighbors(work, n_neighbors=15, n_pcs=30, use_rep="X_pca",
                    transformer=CSRNeighborsTransformer(n_neighbors=15, mode="distance",
                        algorithm="brute", metric="euclidean", n_jobs=4),
                    random_state=SEED)
    for name in ("distances","connectivities"):
        work.obsp[name] = sp.csr_matrix(work.obsp[name])
        assert work.obsp[name].nnz > 0
    kw = dict(resolution=0.6, random_state=SEED, key_added="cluster", flavor=flavor)
    if flavor == "igraph":
        kw.update(directed=False, n_iterations=2)
    sc.tl.leiden(work, **kw)
    sc.tl.umap(work, random_state=SEED)

def choose_flavor():
    if importlib.util.find_spec("igraph") is None:
        raise RuntimeError("python-igraph missing in remote environment; do not install over existing scGPT environment automatically.")
    return "igraph"

def save_csv(frame, dest, **kw):
    temp = dest.with_name(dest.name + ".part")
    frame.to_csv(temp, index=False, **kw)
    temp.replace(dest)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    args = parser.parse_args()
    base = args.base.resolve()
    meta = base / "metadata" / "GSE190564"
    input_dir = base / "processed" / "standardized" / "GSE190564" / "consensus_v2"
    out = meta / "RNA_first_v1"
    out.mkdir(parents=True, exist_ok=True)
    identity = pd.read_csv(meta / "GSE190564_Local_Cell_Identity_ADT_v1.csv.gz",
                           keep_default_na=False, dtype={"cell_uid":str,"barcode":str})
    assert len(identity)==58525 and identity.cell_uid.is_unique
    flag = identity.primary_candidate.astype(str).str.lower()
    assert flag.isin(["true","false"]).all()
    qc = identity.loc[flag.eq("true")].set_index("cell_uid", verify_integrity=True)
    assert len(qc)==45333
    assert identity.library_id.nunique()==16 and identity.sample_uid.nunique()==52 and identity.donor_id.nunique()==31
    genes = pd.read_csv(meta / "GSE190564_Gene_Reference_v1.csv.gz", dtype=str, keep_default_na=False)
    assert len(genes)==33538 and genes.gene_id_original.is_unique
    gene_lookup = genes.set_index("gene_id_original").gene_symbol_original
    files = sorted(input_dir.glob("*_consensus_v2.h5ad"))
    assert len(files)==16
    adt_cols = ["adt_raw_"+m for m in ADT_RNA]
    assert (identity[adt_cols].sum(axis=1)==identity.adt_total_counts).all()
    # Relative percentiles within the library's RNA-QC-passed population only.
    # These are not positive/negative calls, and not a batch correction.
    ranks = qc.groupby("library_id", observed=True)[adt_cols].rank(method="average", pct=True)
    flavor = choose_flavor()
    test = ad.AnnData(np.random.default_rng(SEED).poisson(2, (100,50)).astype("float32"))
    sc.pp.pca(test, n_comps=30, random_state=SEED)
    graph(test, flavor)
    del test
    print("Synthetic PCA / KNN / Leiden / UMAP: PASS", flush=True)
    versions = {}
    for pkg in ["scanpy","anndata","scipy","numpy","scikit-learn","igraph","umap-learn"]:
        try: versions[pkg]=version(pkg)
        except PackageNotFoundError: versions[pkg]="not installed"
    run_info = dict(versions=versions, seed=SEED, n_pcs=30, n_pca=40,
                    n_neighbors=15, leiden_resolution=0.6, leiden_flavor=flavor,
                    hvg=3000, batch_key="library_id for HVG selection only",
                    correction="none", adt="not used for graph; library-stratified descriptive evidence",
                    qc="existing primary_candidate flag", note="not final biological annotation")
    (out/"run_parameters.json").write_text(json.dumps(run_info,indent=2))
    panel = sorted(set(" ".join(PANEL.values()).split()) | set(ADT_RNA.values()))
    all_cells, all_markers, all_expr, all_coverage, all_adt, all_comp = [],[],[],[],[],[]
    seen = set()
    for group, code in GROUPS.items():
        print("\nProcessing",group,flush=True)
        parts = []
        libraries = set(qc.loc[qc.cell_selection.eq(group),"library_id"])
        for path in files:
            library = path.name.removesuffix("_consensus_v2.h5ad")
            if library not in libraries: continue
            a = ad.read_h5ad(path)
            ids = a.obs_names.astype(str)
            assert a.n_vars==33538 and ids.is_unique
            assert set(ids)==set(identity.loc[identity.library_id.eq(library),"cell_uid"]),library
            selected = ids.isin(qc.index)
            z = a[selected].copy()
            del a
            ref = qc.loc[z.obs_names]
            for field in FIELDS:
                assert np.array_equal(z.obs[field].astype(str),ref[field].astype(str)),(library,field)
            x = sp.csr_matrix(z.X,dtype=np.float32)
            assert np.isfinite(x.data).all() and (x.data>=0).all() and np.equal(x.data,np.floor(x.data)).all()
            x.eliminate_zeros()
            np.testing.assert_array_equal(np.asarray(x.sum(axis=1)).ravel(),pd.to_numeric(ref.total_counts).to_numpy())
            np.testing.assert_array_equal(x.getnnz(axis=1),pd.to_numeric(ref.n_genes_by_counts).to_numpy())
            # Verify feature IDs against actual prior gene inventory, not by row order alone.
            candidates = [z.var.index.astype(str)] + [
                z.var[k].astype(str) for k in ("gene_ids","gene_id","gene_id_original","ensembl_id")
                if k in z.var]
            gid = next((pd.Index(v) for v in candidates if pd.Index(v).is_unique
                        and set(v)==set(gene_lookup.index)),None)
            assert gid is not None,(library,"cannot validate Ensembl IDs; inspect var columns",list(z.var.columns))
            v = pd.DataFrame({"gene_symbol":gene_lookup.loc[gid].to_numpy()},index=gid)
            if "gene_name" in z.var:
                # Preserve reference as the primary mapping, check available reported symbols.
                if not np.array_equal(z.var["gene_name"].astype(str).to_numpy(),v.gene_symbol.to_numpy()):
                    print(library, "gene_name differs from inventory; using validated Ensembl-ID mapping",flush=True)
            ob = ref[FIELDS].copy()
            ob.index = z.obs_names
            parts.append(ad.AnnData(X=x,obs=ob,var=v))
            del z,x,ob
            gc.collect()
        assert len(parts)==len(libraries)
        work=ad.concat(parts,join="inner",merge="same",index_unique=None)
        del parts
        assert work.n_vars==33538 and work.n_obs==EXPECTED[code] and work.obs_names.is_unique
        assert not seen.intersection(work.obs_names)
        seen.update(work.obs_names)
        work.X=sp.csr_matrix(work.X,dtype=np.float32)
        sc.pp.normalize_total(work,target_sum=1e4)
        sc.pp.log1p(work)
        sc.pp.highly_variable_genes(work,n_top_genes=3000,flavor="seurat",batch_key="library_id")
        symbols=work.var.gene_symbol.astype(str)
        tech=symbols.str.startswith(("MT-","RPS","RPL"))
        work.var.loc[tech,"highly_variable"]=False
        assert work.var.highly_variable.sum()>40
        sc.pp.pca(work,n_comps=40,mask_var="highly_variable",svd_solver="arpack",random_state=SEED)
        graph(work,flavor)
        print(code,"RNA clustering:",work.n_obs,"cells",work.obs.cluster.nunique(),"clusters",flush=True)
        sc.tl.rank_genes_groups(work,groupby="cluster",method="wilcoxon",n_genes=50,use_raw=False)
        de=sc.get.rank_genes_groups_df(work,group=None)
        de["gene_symbol"]=de["names"].map(work.var.gene_symbol)
        de["cluster_uid"]=code+"_"+de["group"].astype(str)
        de["cell_selection"]=group
        all_markers.append(de)
        obs=work.obs.copy()
        obs["cluster_uid"]=code+"_"+obs.cluster.astype(str)
        obs["UMAP1"]=work.obsm["X_umap"][:,0]
        obs["UMAP2"]=work.obsm["X_umap"][:,1]
        obs.index.name="cell_uid"
        all_cells.append(obs.reset_index())
        all_comp.append(obs.groupby(["cluster_uid","library_id","sample_uid","donor_id","disease","inflammation"],
                                    observed=True).size().reset_index(name="n_cells"))
        # Panel expression: only unambiguous gene symbols.
        em={}
        for symbol in panel:
            pos=np.flatnonzero(symbols.eq(symbol).to_numpy())
            all_coverage.append(dict(cell_selection=group,gene_symbol=symbol,n_matching_features=len(pos)))
            if len(pos)==1:
                em[symbol]=np.asarray(work.X[:,pos[0]].toarray()).ravel()
        expr=pd.DataFrame(em,index=work.obs_names)
        if not expr.shape[1]: raise RuntimeError("Marker panel mapping failed")
        for cluster, ix in obs.groupby("cluster_uid",observed=True).groups.items():
            e=expr.loc[ix]
            for symbol in e:
                x=e[symbol]
                all_expr.append(dict(cluster_uid=cluster,gene_symbol=symbol,n_cells=len(x),
                                     mean_log_expression=x.mean(),fraction_expressing=(x>0).mean()))
        # ADT stratified by cluster AND library; no global threshold.
        for (cluster,lib),ix in obs.groupby(["cluster_uid","library_id"],observed=True).groups.items():
            e=expr.loc[ix]
            d=qc.loc[ix]
            r=ranks.loc[ix]
            for m,rna in ADT_RNA.items():
                col="adt_raw_"+m
                x=d[col]
                status=("sparse_epi_not_for_primary_annotation" if code=="EPI" else
                        "hold_PBMC_S1_CD11B_CD11C" if lib=="PBMC_S1" and m in ("CD11B","CD11C") else
                        "PD1_drug_binding_caution" if m=="PD1" else "exploratory_only")
                all_adt.append(dict(cluster_uid=cluster,library_id=lib,cell_selection=group,marker=m,
                    paired_rna_gene=rna,n_cells=len(d),fraction_nonzero=(x>0).mean(),
                    median_raw=x.median(),p90_raw=x.quantile(.9),
                    median_within_library_percentile=r[col].median(),
                    paired_rna_fraction=(e[rna]>0).mean() if rna in e else np.nan,
                    paired_rna_mean_log=e[rna].mean() if rna in e else np.nan,
                    interpretation_status=status))
        del work,obs,expr,em
        gc.collect()
    cells=pd.concat(all_cells,ignore_index=True)
    assert len(cells)==45333 and cells.cell_uid.is_unique and seen==set(qc.index)
    composition=pd.concat(all_comp,ignore_index=True)
    assert composition.n_cells.sum()==45333
    assert composition.groupby("cluster_uid").n_cells.sum().to_dict()==cells.groupby("cluster_uid").size().to_dict()
    for name,frame,kw in [
        ("GSE190564_RNA_Cell_Clusters_v1.csv.gz",cells,{"compression":"gzip"}),
        ("GSE190564_RNA_Cluster_Markers_v1.csv",pd.concat(all_markers,ignore_index=True),{}),
        ("GSE190564_RNA_Marker_Expression_v1.csv",pd.DataFrame(all_expr),{}),
        ("GSE190564_RNA_Marker_Coverage_v1.csv",pd.DataFrame(all_coverage),{}),
        ("GSE190564_RNA_Cluster_Composition_v1.csv",composition,{}),
        ("GSE190564_Cluster_ADT_Evidence_v1.csv",pd.DataFrame(all_adt),{})]:
        save_csv(frame,out/name,**kw)
    print(cells.groupby("cell_selection").agg(n_cells=("cell_uid","size"),n_clusters=("cluster_uid","nunique")))
    print("GSE190564 RNA baseline and ADT evidence: PASS")
    print("No final cell labels assigned; original 58525 cells retained.")

if __name__=="__main__":
    main()
