"""Finalize provisional MLN labels on Cayuga. No RNA matrix loading or mutation."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

FIELDS = ["sample_id","sample_uid","donor_id","disease","tissue","inflammation","treatment","timepoint","response","barcode","original_cell_id"]
def read(path):
    return pd.read_csv(path, keep_default_na=False, dtype={"barcode":str,"original_cell_id":str,"cell_uid":str})

def build(meta):
    EXPECTED = pd.read_csv(meta/"GSE284775_Sample_Metadata_v1.csv").set_index("sample_id", verify_integrity=True)["n_cells"].astype(int).to_dict()
    out=meta/"RNA_first_v1"
    q=read(out/"GSE284775_Cell_QC_ADT_v1.csv.gz")
    c=read(out/"GSE284775_RNA_Cell_Clusters_v1.csv.gz")
    w=read(meta/"GSE284775_Cluster_Crosswalk_v2.csv")
    assert len(q)==3417 and len(c)==2752 and len(w)==9
    assert q.cell_uid.is_unique and c.cell_uid.is_unique and w.cluster_uid.is_unique
    assert q.sample_id.value_counts().to_dict()==EXPECTED
    assert q.donor_id.nunique()==6 and q.original_cell_id.is_unique and q.barcode.is_unique
    assert (q.cell_uid=="GSE284775:"+q.barcode).all()
    qc=q.qc_pass_provisional.astype(str).str.lower().map({"true":True,"false":False})
    assert qc.notna().all()
    np.testing.assert_array_equal(qc,(q.total_counts>=500)&(q.n_genes_by_counts>=200)&(q.pct_counts_mt<25))
    assert set(c.cell_uid)==set(q.loc[qc,"cell_uid"])
    idx=q.set_index("cell_uid")
    # Check all fields and raw counts, not row order.
    pd.testing.assert_frame_equal(c.set_index("cell_uid")[idx.columns].sort_index(),idx.loc[c.cell_uid].sort_index(),check_dtype=False)
    assert c.cluster_uid.value_counts().to_dict()==w.set_index("cluster_uid").n_cells.to_dict()
    raw_cols=[k for k in q if k.startswith("adt_raw_")]
    assert len(raw_cols)==9
    assert (q[raw_cols].sum(axis=1)==q.adt_total_counts).all()
    assert ((q[raw_cols]>0).sum(axis=1)==q.adt_detected_markers).all()
    z=q.merge(c[["cell_uid","cluster_uid","UMAP1","UMAP2"]],on="cell_uid",how="left",validate="one_to_one",sort=False)
    z=z.merge(w.drop(columns=["n_cells"]),on="cluster_uid",how="left",validate="many_to_one",sort=False)
    assert z.cell_uid.equals(q.cell_uid)
    missing=~qc
    assert z.loc[~missing,"cell_type_level1"].eq("Immune").all()
    for field in ["cell_type_level1","cell_lineage","cell_type_level2","cell_type_level3","candidate_subtype"]:
        z.loc[missing,field]="Unresolved"
    z.loc[missing,"annotation_confidence"]="not_assessed"
    z.loc[missing,"annotation_status"]="qc_not_passed"
    z.loc[missing,"annotation_source"]="not_annotated"
    z.loc[missing,"annotation_evidence"]="Not included in provisional RNA graph; retained."
    z.loc[missing,"cluster_uid"]="Unresolved"
    for field in ["include_primary_lineage_candidate","donor_dominated_90pct"]:
        z[field]=z[field].astype("boolean").fillna(False).astype(bool)
    z["cell_type_original"]="unknown"
    assert z.cell_type_level1.value_counts().to_dict()=={"Immune":2752,"Unresolved":665}
    assert z.cell_type_level2.value_counts().to_dict()=={"Unresolved":1264,"T cell":1194,"Dendritic cell":814,"Monocyte":145}
    return z, raw_cols

def audit_source(base,z,raw_cols):
    import h5py
    from anndata.experimental import read_elem
    import scipy.sparse as sp
    path=base/"processed/standardized/GSE284775/GSE284775_standardized_v1.h5ad"
    with h5py.File(path,"r") as f:
        obs=read_elem(f["obs"])
        var=read_elem(f["var"])
        prot=read_elem(f["obsm/protein_counts"])
        # Only obs, var and 9 protein features; never materialize RNA X.
        assert len(obs)==3417 and len(var)==23118
        assert obs.index.is_unique
        ordered=z.set_index("original_cell_id",verify_integrity=True).loc[obs.index.astype(str)]
        for field in FIELDS[:-1]:
            np.testing.assert_array_equal(obs[field].astype(str).to_numpy(),ordered[field].astype(str).to_numpy(),err_msg=field)
        for field in ["total_counts","n_genes_by_counts","pct_counts_mt"]:
            np.testing.assert_allclose(pd.to_numeric(obs[field]),pd.to_numeric(ordered[field]),rtol=1e-6,atol=1e-4,err_msg=field)
        alignment=read(base/"metadata/GSE284775/RNA_first_v1/GSE284775_ADT_Feature_Alignment_v1.csv")
        assert len(alignment)==9 and alignment.protein_feature.is_unique
        assert set(alignment.matching_stored_column_indices.astype(str))==set(map(str,range(9)))
        mat=prot.toarray() if sp.issparse(prot) else np.asarray(prot)
        assert mat.shape==(3417,9)
        for row in alignment.itertuples(index=False):
            col="adt_raw_"+row.protein_feature
            assert col in raw_cols
            np.testing.assert_array_equal(mat[:,int(row.matching_stored_column_indices)],ordered[col].to_numpy(),err_msg=col)
    report=z.groupby(["sample_id","donor_id","disease"],sort=True).agg(
        n_cells=("cell_uid","size"),n_qc_pass=("qc_pass_provisional","sum"),
        n_level1_immune=("cell_type_level1",lambda x:(x=="Immune").sum()),
        n_level2_resolved=("cell_type_level2",lambda x:(x!="Unresolved").sum()),
        n_level2_unresolved=("cell_type_level2",lambda x:(x=="Unresolved").sum())).reset_index()
    report["identity_alignment"]="PASS"
    report["adt_alignment"]="PASS"
    report["source_shape"]="3417 x 23118 (whole cohort)"
    return report

def save(df,path):
    tmp=path.with_name(path.name+".part")
    df.to_csv(tmp,index=False,compression="gzip" if path.suffix==".gz" else None)
    tmp.replace(path)

def main():
    base=Path(sys.argv[1]).resolve()
    meta=base/"metadata/GSE284775"
    z,raw_cols=build(meta)
    report=audit_source(base,z,raw_cols)
    save(z,meta/"GSE284775_Cell_Annotation_v2.csv.gz")
    save(report,meta/"GSE284775_Final_Annotation_Alignment_v2.csv")
    print(report.to_string(index=False))
    print(z.cell_type_level1.value_counts().to_string())
    print(z.cell_type_level2.value_counts().to_string())
    print("GSE284775 provisional annotation and identity alignment: PASS")
    print("No source h5ad modified; author labels unavailable; MLN only.")

if __name__=="__main__":
    main()
