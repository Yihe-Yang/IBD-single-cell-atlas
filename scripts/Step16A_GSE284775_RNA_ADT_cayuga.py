"""Step16A: GSE284775 RNA-first MLN baseline, with raw AbSeq verification.
Run on Cayuga CPU, not Windows. Source files are read-only.
"""
from pathlib import Path
import argparse, json
from importlib.metadata import version
import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad
import scanpy as sc
from sklearn.neighbors import KNeighborsTransformer

SEED=42
PANEL="""PTPRC CD3D CD3E TRAC CD4 CD8A CD8B CD2 TRDC TRGC1 TRGC2
MS4A1 CD79A CD19 CD74 MZB1 JCHAIN SDC1
NKG7 GNLY PRF1 GZMB GZMK KLRD1 NCR1 NCAM1 FCGR3A KLRF1
IL7R KLRB1 KIT RORC AHR IL23R IL1R1 CCR6 IL22 IL17A GATA3 IL1RL1
TBX21 EOMES CXCR6 ITGAE CD69 IFNG
LYZ LST1 TYROBP FCN1 CD14 S100A8 S100A9 VCAN CTSS FCGR1A FCAR
C1QA C1QB C1QC CD163 MRC1 SIGLEC1 APOE MARCO TREM2 IL1B CXCL8
HLA-DRA HLA-DPA1 CD1C FCER1A CLEC10A CLEC9A XCR1 BATF3
AXL SIGLEC6 LILRA4 CLEC4C IL3RA TCF4 GZMB
CCR7 LAMP3 FSCN1 CCL19 IL22RA2 LTB S100B
TPSAB1 TPSB2 MS4A2 FCGR3B CSF3R CXCR2
EPCAM KRT8 KRT18 COL1A1 DCN PECAM1 VWF PPBP PF4 HBB HBA1
MKI67 TOP2A STMN1 FOS JUN HSPA1A"""
ADT=["CD103|ITGAE|AHS0001|pAbO","CD14:M5E2|CD14|AHS0173|pAbO",
"CD163|CD163|AHS0062|pAbO","CD169|SIGLEC1|AHS0133|pAbO",
"CD197|CCR7|AHS0007|pAbO","CD1c|CD1C|AHS0088|pAbO",
"CD206|MRC1|AHS0072|pAbO","CD64:10.1|FCGR1A|AHS0055|pAbO",
"CD89|FCAR|AHS0199|pAbO"]
class CSRNeighborsTransformer(KNeighborsTransformer):
    def fit_transform(self,X,y=None):
        return sp.csr_matrix(super().fit_transform(X,y))

def graph(a):
    sc.pp.neighbors(a,n_neighbors=15,n_pcs=30,use_rep="X_pca",
        transformer=CSRNeighborsTransformer(n_neighbors=15,mode="distance",
         algorithm="brute",metric="euclidean",n_jobs=4),random_state=SEED)
    for k in ("distances","connectivities"):
        a.obsp[k]=sp.csr_matrix(a.obsp[k])
        assert a.obsp[k].nnz>0
    sc.tl.leiden(a,resolution=.6,random_state=SEED,key_added="cluster",
                 flavor="igraph",directed=False,n_iterations=2)
    sc.tl.umap(a,random_state=SEED)

def save(df,p):
    tmp=p.with_name(p.name+".part")
    df.to_csv(tmp,index=False,compression="gzip" if p.suffix==".gz" else None)
    tmp.replace(p)

def main():
    pa=argparse.ArgumentParser()
    pa.add_argument("base",type=Path)
    base=pa.parse_args().base.resolve()
    meta=base/"metadata/GSE284775"
    EXPECTED = pd.read_csv(meta/"GSE284775_Sample_Metadata_v1.csv").set_index("sample_id", verify_integrity=True)["n_cells"].astype(int).to_dict()
    out=meta/"RNA_first_v1"
    out.mkdir(parents=True,exist_ok=True)
    source=base/"processed/standardized/GSE284775/GSE284775_standardized_v1.h5ad"
    raw=base/"data_raw/GSE284775/GSM8693206_Combined_SAR19144_DBEC_MolsPerCell.csv.gz"
    for p in (source,raw,meta/"GSE284775_Cell_Sample_Tags_v1.csv",meta/"GSE284775_Sample_Metadata_v1.csv"):
        assert p.is_file(),p
    a=ad.read_h5ad(source)
    assert a.shape==(3417,23118) and a.obs_names.is_unique and a.var_names.is_unique
    fields=["sample_id","sample_uid","donor_id","disease","tissue","inflammation","treatment","timepoint","response"]
    o=a.obs[fields].astype(str).copy()
    assert o.sample_id.value_counts().to_dict()==EXPECTED
    assert o.donor_id.nunique()==6
    sample=pd.read_csv(meta/"GSE284775_Sample_Metadata_v1.csv",dtype=str,keep_default_na=False).set_index("sample_id",verify_integrity=True)
    for field in fields[1:]:
        assert np.array_equal(o[field].to_numpy(),sample.loc[o.sample_id,field].to_numpy()),field
    tags=pd.read_csv(meta/"GSE284775_Cell_Sample_Tags_v1.csv",dtype=str,keep_default_na=False).set_index("Cell_Index",verify_integrity=True)
    assert len(tags)==4382 and tags.Sample_Name.value_counts().to_dict()=={**EXPECTED,"Multiplet":26,"Undetermined":939}
    valid=tags[tags.Sample_Name.isin(EXPECTED)]
    barcode=None
    for v in [a.obs["barcode"].astype(str),pd.Series(a.obs_names.astype(str),index=a.obs_names)]:
        if v.is_unique and set(v)==set(valid.index):
            barcode=v
            break
    assert barcode is not None,"No exact Cell_Index match; inspect obs_names and barcode without guessing"
    assert np.array_equal(valid.loc[barcode,"Sample_Name"].to_numpy(),o.sample_id.to_numpy())
    o["barcode"]=barcode.to_numpy()
    o["cell_uid"]=["GSE284775:"+x for x in o.barcode]
    o["original_cell_id"]=a.obs_names.astype(str)
    assert o.cell_uid.is_unique
    # Read protein columns directly from the original DBEC header, never infer names by order.
    protein=pd.read_csv(raw,comment="#",usecols=["Cell_Index"]+ADT,dtype={"Cell_Index":str}).set_index("Cell_Index",verify_integrity=True)
    assert len(protein)==4382 and set(protein.index)==set(tags.index)
    P=protein.loc[o.barcode,ADT].to_numpy(dtype=float)
    assert np.isfinite(P).all() and (P>=0).all() and np.equal(P,np.floor(P)).all()
    assert "protein_counts" in a.obsm
    stored=a.obsm["protein_counts"]
    S=stored.toarray() if sp.issparse(stored) else np.asarray(stored)
    assert S.shape==P.shape
    matches=[[j for j in range(9) if np.array_equal(S[:,j],P[:,k])] for k in range(9)]
    # Counts must agree as a multiset of column vectors even if the stored names/order differ.
    from collections import Counter
    assert Counter(tuple(S[:,j].astype(float)) for j in range(9))==Counter(tuple(P[:,j]) for j in range(9)), "Stored protein counts differ from raw DBEC"
    save(pd.DataFrame({"protein_feature":ADT,"matching_stored_column_indices":[",".join(map(str,m)) for m in matches]}),out/"GSE284775_ADT_Feature_Alignment_v1.csv")
    x=sp.csr_matrix(a.X,dtype=np.float32)
    x.sum_duplicates();x.eliminate_zeros()
    assert np.isfinite(x.data).all() and (x.data>=0).all() and np.equal(x.data,np.floor(x.data)).all()
    genes=pd.Index(a.var_names.astype(str))
    assert not genes.str.contains(r"\|pAbO",regex=True).any()
    totals=np.asarray(x.sum(axis=1)).ravel()
    detected=x.getnnz(axis=1)
    mt=genes.str.upper().str.startswith("MT-")
    assert mt.any()
    mito=100*np.divide(np.asarray(x[:,mt].sum(axis=1)).ravel(),totals,out=np.zeros_like(totals),where=totals>0)
    np.testing.assert_array_equal(totals,pd.to_numeric(a.obs.total_counts))
    np.testing.assert_array_equal(detected,pd.to_numeric(a.obs.n_genes_by_counts))
    np.testing.assert_allclose(mito,pd.to_numeric(a.obs.pct_counts_mt),atol=1e-4)
    o["total_counts"]=totals
    o["n_genes_by_counts"]=detected
    o["pct_counts_mt"]=mito
    o["adt_total_counts"]=P.sum(axis=1)
    o["adt_detected_markers"]=(P>0).sum(axis=1)
    for j,name in enumerate(ADT):
        o["adt_raw_"+name]=P[:,j].astype(np.int64)
    basic=(totals>=500)&(detected>=200)
    for threshold in (10,15,20,25,30,40):
        o[f"qc_mt{threshold}_pass"]=basic&(mito<threshold)
    o["qc_pass_provisional"]=o.qc_mt25_pass
    summary=o.groupby(["sample_id","disease"],observed=True).agg(
        n_cells=("cell_uid","size"),median_counts=("total_counts","median"),
        median_genes=("n_genes_by_counts","median"),median_mt=("pct_counts_mt","median"),
        median_adt=("adt_total_counts","median"),
        **{f"n_mt{t}_pass":(f"qc_mt{t}_pass","sum") for t in (10,15,20,25,30,40)}).reset_index()
    save(o.reset_index(drop=True),out/"GSE284775_Cell_QC_ADT_v1.csv.gz")
    save(summary,out/"GSE284775_QC_Sensitivity_v1.csv")
    print(summary.to_string(index=False),flush=True)
    qc=o.qc_pass_provisional.to_numpy()
    assert qc.sum()>100
    # The graph uses RNA only. No donor correction or forced author cluster count.
    test=ad.AnnData(np.random.default_rng(SEED).poisson(2,(100,50)).astype("float32"))
    sc.pp.pca(test,n_comps=30,random_state=SEED)
    graph(test)
    print("Synthetic graph test: PASS",flush=True)
    obs=o.loc[qc].copy().set_index("cell_uid",drop=False)
    work=ad.AnnData(X=x[qc].copy(),obs=obs.copy(),var=pd.DataFrame(index=genes))
    sc.pp.normalize_total(work,target_sum=1e4)
    sc.pp.log1p(work)
    sc.pp.highly_variable_genes(work,n_top_genes=3000,flavor="seurat")
    work.var.loc[genes.str.startswith(("MT-","RPS","RPL")),"highly_variable"]=False
    assert work.var.highly_variable.sum()>40
    sc.pp.pca(work,n_comps=40,mask_var="highly_variable",svd_solver="arpack",random_state=SEED)
    graph(work)
    obs["cluster_uid"]="MLN_"+work.obs.cluster.astype(str)
    obs["UMAP1"]=work.obsm["X_umap"][:,0];obs["UMAP2"]=work.obsm["X_umap"][:,1]
    sc.tl.rank_genes_groups(work,groupby="cluster",method="wilcoxon",n_genes=50,use_raw=False)
    de=sc.get.rank_genes_groups_df(work,group=None)
    de["gene_symbol"]=de["names"].astype(str)
    de["cluster_uid"]="MLN_"+de.group.astype(str)
    save(de,out/"GSE284775_RNA_Cluster_Markers_v1.csv")
    save(obs.reset_index(drop=True),out/"GSE284775_RNA_Cell_Clusters_v1.csv.gz")
    comp=obs.groupby(["cluster_uid","sample_uid","donor_id","disease"],observed=True).size().reset_index(name="n_cells")
    assert comp.n_cells.sum()==qc.sum()
    save(comp,out/"GSE284775_RNA_Cluster_Composition_v1.csv")
    panel=sorted(set(PANEL.split())|{n.split("|")[1] for n in ADT})
    coverage=pd.DataFrame({"gene_symbol":panel,"n_matching_features":[int(g in genes) for g in panel]})
    save(coverage,out/"GSE284775_RNA_Marker_Coverage_v1.csv")
    available=[g for g in panel if g in genes]
    ex=pd.DataFrame(work[:,available].X.toarray(),index=work.obs_names,columns=available)
    expr=[]
    for c,ids in obs.groupby("cluster_uid").groups.items():
        for g in available:
            v=ex.loc[ids,g]
            expr.append(dict(cluster_uid=c,gene_symbol=g,n_cells=len(v),mean_log_expression=v.mean(),fraction_expressing=(v>0).mean()))
    save(pd.DataFrame(expr),out/"GSE284775_RNA_Marker_Expression_v1.csv")
    cols=["adt_raw_"+n for n in ADT]
    ranks=obs[cols].rank(pct=True,method="average") # single pooled library, not positivity or background correction
    evidence=[]
    for (c,s),ids in obs.groupby(["cluster_uid","sample_id"]).groups.items():
        for n,col in zip(ADT,cols):
            v=obs.loc[ids,col];g=n.split("|")[1]
            evidence.append(dict(cluster_uid=c,sample_id=s,protein_feature=n,paired_rna_gene=g,n_cells=len(v),
                fraction_nonzero=(v>0).mean(),median_raw=v.median(),p90_raw=v.quantile(.9),
                median_pooled_library_percentile=ranks.loc[ids,col].median(),
                paired_rna_fraction=(ex.loc[ids,g]>0).mean() if g in ex else np.nan))
    save(pd.DataFrame(evidence),out/"GSE284775_Cluster_ADT_Evidence_v1.csv")
    (out/"run_parameters.json").write_text(json.dumps(dict(versions={k:version(k) for k in ["scanpy","anndata","numpy","scipy","scikit-learn","igraph"]},
      seed=SEED,qc="DBEC RNA molecules >=500, genes >=200, MT <25%; sensitivity only",
      n_pca=40,n_pcs=30,n_neighbors=15,hvg=3000,leiden_resolution=.6,
      correction="none",adt="not used in graph; raw counts and pooled-library percentile, stratified by sample",
      note="MLN only, provisional baseline, not author labels"),indent=2))
    print("GSE284775 RNA baseline and ADT evidence: PASS",flush=True)
    print("QC passed:",int(qc.sum()),"Clusters:",obs.cluster_uid.nunique(),"All assigned cells retained:",len(o),flush=True)
if __name__=="__main__":
    main()
