from pathlib import Path
import sys
import pandas as pd
import numpy as np

N=58525
Q=45333
SHARED="library_id barcode sample_uid sample_id donor_id cell_selection tissue intestinal_region disease inflammation treatment timepoint response".split()
LABELS="cell_type_level1 cell_lineage cell_type_level2 cell_type_level3 candidate_subtype annotation_status annotation_source marker_evidence mapping_note adt_evidence dominant_donor dominant_donor_fraction donor_dominated_90pct include_primary_annotation_candidate".split()

def flag(s):
    x=s.astype(str).str.lower()
    assert x.isin(["true","false"]).all()
    return x.eq("true")

def load_annotations(meta):
    identity=pd.read_csv(meta/"GSE190564_Local_Cell_Identity_ADT_v1.csv.gz",keep_default_na=False)
    clusters=pd.read_csv(meta/"RNA_first_v1/GSE190564_RNA_Cell_Clusters_v1.csv.gz",keep_default_na=False)
    cross=pd.read_csv(meta/"GSE190564_Cluster_Crosswalk_v2.csv",keep_default_na=False)
    assert len(identity)==N and identity.cell_uid.is_unique
    assert len(clusters)==Q and clusters.cell_uid.is_unique
    assert len(cross)==41 and cross.cluster_uid.is_unique
    qc=flag(identity.primary_candidate)
    assert qc.sum()==Q and set(identity.loc[qc,"cell_uid"])==set(clusters.cell_uid)
    assert set(cross.cluster_uid)==set(clusters.cluster_uid)
    assert clusters.groupby("cluster_uid").size().to_dict()==cross.set_index("cluster_uid").n_cells.to_dict()
    ref=identity.set_index("cell_uid").loc[clusters.cell_uid]
    for k in SHARED:
        assert np.array_equal(ref[k].astype(str).to_numpy(),clusters[k].astype(str).to_numpy()),k
    merged=identity.merge(clusters[["cell_uid","cluster_uid","UMAP1","UMAP2"]],on="cell_uid",how="left",validate="one_to_one")
    merged=merged.merge(cross[["cluster_uid"]+LABELS],on="cluster_uid",how="left",validate="many_to_one")
    qc=flag(merged.primary_candidate)
    assert merged.loc[qc,"cell_type_level1"].notna().all()
    assert merged.loc[~qc,"cell_type_level1"].isna().all()
    for k in ["cluster_uid","cell_type_level1","cell_lineage","cell_type_level2","cell_type_level3","candidate_subtype"]:
        merged.loc[~qc,k]="Unresolved"
    merged.loc[~qc,"annotation_status"]="rna_qc_not_passed"
    merged.loc[~qc,"annotation_source"]="Not clustered; retained original consensus record"
    for k in ["marker_evidence","mapping_note","adt_evidence"]:
        merged.loc[~qc,k]="Not evaluated"
    merged.loc[~qc,"dominant_donor"]="unknown"
    for k in ["donor_dominated_90pct","include_primary_annotation_candidate"]:
        merged[k]=merged[k].eq(True)
    merged["cell_type_original"]="unknown"
    merged["broad_cell_type_original"]="unknown"
    merged["dataset"]="GSE190564"
    assert merged.cell_uid.is_unique and len(merged)==N
    expected={"Endothelial":2671,"Epithelial":8552,"Immune":21881,"Neural":1330,"Stromal":7377,"Unresolved":16714}
    assert merged.groupby("cell_type_level1").size().to_dict()==expected
    assert merged.sample_uid.nunique()==52 and merged.donor_id.nunique()==31
    return merged

def main(base):
    import h5py
    from anndata.io import read_elem
    meta=base/"metadata/GSE190564"
    cells=load_annotations(meta)
    refs=cells.set_index("cell_uid",verify_integrity=True)
    master=pd.read_csv(base/"metadata/IBD_Sample_Metadata_Master_v11_draft.csv",keep_default_na=False)
    cohort=master.loc[master.dataset.eq("GSE190564")].set_index("sample_uid",verify_integrity=True)
    assert cells.groupby("sample_uid").size().to_dict()==pd.to_numeric(cohort.n_cells).to_dict()
    files=sorted((base/"processed/standardized/GSE190564/consensus_v2").glob("*_consensus_v2.h5ad"))
    assert len(files)==16
    reports=[]
    seen=set()
    for path in files:
        with h5py.File(path,"r") as h:
            obs=read_elem(h["obs"])
            ids=obs.index.astype(str)
            assert ids.is_unique and not seen.intersection(ids)
            assert ids.isin(refs.index).all()
            seen.update(ids)
            r=refs.loc[ids]
            assert obs.library_id.nunique()==1
            library=str(obs.library_id.iloc[0])
            assert set(ids)==set(refs.index[refs.library_id.eq(library)])
            for k in SHARED+["primary_candidate"]:
                assert np.array_equal(obs[k].astype(str).to_numpy(),r[k].astype(str).to_numpy()),(library,k)
            x=h["X"]
            shape=tuple(x.shape if isinstance(x,h5py.Dataset) else x.attrs["shape"])
            assert shape==(len(ids),33538)
            nqc=int(flag(r.primary_candidate).sum())
            nresolved=int(r.cell_type_level1.ne("Unresolved").sum())
            reports.append(dict(library_id=library,file_name=path.name,n_cells=len(ids),n_genes=shape[1],n_qc_pass=nqc,n_level1_resolved=nresolved,n_level1_unresolved=len(ids)-nresolved,n_qc_pass_unresolved=nqc-nresolved,status="PASS"))
            print(library,len(ids),nqc,nresolved,"PASS",flush=True)
    assert seen==set(refs.index)
    report=pd.DataFrame(reports)
    assert report.n_cells.sum()==N and report.n_qc_pass.sum()==Q
    assert report.n_level1_resolved.sum()==41811 and report.n_level1_unresolved.sum()==16714
    # All reads and assertions precede writing; RNA and ADT source matrices unchanged.
    for frame,name,compression in [(cells,"GSE190564_Cell_Annotation_v2.csv.gz","gzip"),(report,"GSE190564_Final_Annotation_Alignment_v2.csv",None)]:
        dest=meta/name
        tmp=meta/(name+".part")
        frame.to_csv(tmp,index=False,compression=compression)
        tmp.replace(dest)
    print(cells.groupby("cell_type_level1").size().to_string())
    print("GSE190564 provisional annotation and identity alignment: PASS")
    print("No source h5ad modified; author labels still unavailable.")
if __name__=="__main__":
    if len(sys.argv)!=2:
        raise SystemExit("Usage: python Step15C_finalize_GSE190564_cayuga.py /path/to/IBD")
    main(Path(sys.argv[1]).resolve())
