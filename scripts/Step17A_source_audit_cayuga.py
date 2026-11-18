"""Step17A: read-only source census; no expression values are read.
Run on a Cayuga compute node. This is not a cell-identity alignment test."""
from pathlib import Path
import sys
import pandas as pd
import h5py
from anndata.io import read_elem

BASE = Path(sys.argv[1]).resolve()
OUT = BASE / "metadata" / "Step17A"
OUT.mkdir(parents=True, exist_ok=True)
manifest = pd.read_csv(OUT / "IBD_Source_Manifest_v1.csv", keep_default_na=False)
master = pd.read_csv(BASE / "metadata/IBD_Sample_Metadata_Master_v11_draft.csv", keep_default_na=False, dtype={"sample_id":str,"sample_uid":str,"donor_id":str})
assert master.sample_uid.is_unique and len(master)==546 and master.n_cells.sum()==1600649
assert manifest.dataset.is_unique and set(manifest.dataset)==set(master.dataset)

labels = ["cell_type_level1","cell_lineage","cell_type_level2","cell_type_level3","cell_type_original","cell_type_broad_v1","broad_cell_type_original","annotation_status","annotation_mapping_status"]
fields = ["sample_id","sample_uid","donor_id","disease","cell_uid","barcode"] + labels
file_rows, cohort_rows, sample_rows, label_rows = [], [], [], []

def flat(series):
    return series.astype("string").fillna("").str.strip()

def read_obs(path, matrix=False):
    with h5py.File(path,"r") as f:
        obs=f["obs"]
        idx=obs.attrs["_index"]
        idx=idx.decode() if isinstance(idx,bytes) else idx
        index=read_elem(obs[idx])
        n=len(index)
        df=pd.DataFrame({k:read_elem(obs[k]) for k in fields if k in obs})
        if not len(df.columns):
            df=pd.DataFrame(index=range(n))
        assert len(df)==n, "obs lengths disagree"
        unique=pd.Index(index).is_unique
        genes=None
        if matrix:
            x=f["X"]
            shape=tuple(x.shape) if isinstance(x,h5py.Dataset) else tuple(x.attrs["shape"])
            assert shape[0]==n, "X shape differs from obs"
            genes=int(shape[1])
        return df,n,genes,unique

def read_csv_sidecar(path):
    df=pd.read_csv(path,keep_default_na=False,dtype=str,usecols=lambda c:c in fields)
    return df,len(df),None,bool(df.cell_uid.is_unique and flat(df.cell_uid).ne("").all()) if "cell_uid" in df else None

def audit_group(dataset, role, paths, expected, expected_genes, reference):
    counts={}
    errors=[]
    n_rows=0
    n_good=0
    have_samples=True
    if len(paths)!=expected:
        errors.append(f"expected {expected} files, found {len(paths)}")
    for path in paths:
        row={"dataset":dataset,"role":role,"path":str(path.relative_to(BASE)),"bytes":path.stat().st_size,"status":"READ"}
        try:
            df,n,genes,unique = read_csv_sidecar(path) if path.name.endswith(".csv.gz") else read_obs(path,role=="matrix")
            row.update(n_cells=n,n_genes=genes,index_or_cell_uid_unique=unique,fields=" | ".join(df.columns))
            if unique is False:
                errors.append(f"{path.name}: nonunique index/cell_uid")
            if role=="matrix" and genes!=expected_genes:
                errors.append(f"{path.name}: unexpected gene count")
            # Prefer exact master sample_uid if present, otherwise exact within-study sample_id.
            key="sample_uid" if "sample_uid" in df and flat(df.sample_uid).ne("").all() else "sample_id"
            if key not in df:
                have_samples=False
                row["sample_key"]="missing"
            else:
                lookup=reference.set_index(key)
                ids=flat(df[key])
                row["sample_key"]=key
                uids=ids.map(lookup.sample_uid if key=="sample_id" else pd.Series(lookup.index,index=lookup.index))
                row["unmatched_sample_rows"]=int(uids.isna().sum())
                if uids.isna().any():
                    errors.append(f"{path.name}: sample keys absent from master")
                for uid,nc in uids.dropna().value_counts().items():
                    counts[uid]=counts.get(uid,0)+int(nc)
                for c in ["donor_id","disease"]:
                    if c in df:
                        exp=ids.map(lookup[c])
                        row[f"{c}_disagreement"]=int((exp.notna() & flat(df[c]).ne(exp.astype("string"))).sum())
            for k in labels:
                if k in df:
                    for value,nc in flat(df[k]).value_counts(dropna=False).items():
                        label_rows.append({"dataset":dataset,"role":role,"path":row["path"],"field":k,"label":value,"n_cells":int(nc)})
            n_rows+=n
            n_good+=1
            del df
        except Exception as exc:
            row["status"]="ERROR"
            row["error"]=repr(exc)
            errors.append(f"{path.name}: {exc}")
        file_rows.append(row)
    complete=(len(paths)==expected and n_good==expected)
    sample_match=complete and have_samples and counts==reference.set_index("sample_uid").n_cells.astype(int).to_dict()
    if complete and n_rows!=reference.n_cells.sum():
        errors.append("total cell count differs from master")
    if complete and not sample_match:
        errors.append("sample-level count alignment not established")
    for ref in reference.itertuples():
        sample_rows.append({"dataset":dataset,"role":role,"sample_uid":ref.sample_uid,"expected_cells":ref.n_cells,"observed_cells":counts.get(ref.sample_uid,0),"source_complete":complete})
    status="PASS_COUNTS_ONLY" if complete and sample_match and not errors else ("MISSING_OR_PARTIAL" if len(paths)<expected else "REVIEW")
    cohort_rows.append({"dataset":dataset,"role":role,"expected_files":expected,"found_files":len(paths),"readable_files":n_good,"expected_cells":int(reference.n_cells.sum()),"observed_cells":n_rows,"sample_counts_match":sample_match,"status":status,"notes":"; ".join(errors)})
    print(dataset,role,status,f"{n_good}/{expected} readable; {n_rows} cells",flush=True)

for row in manifest.itertuples():
    ref=master[master.dataset.eq(row.dataset)]
    paths=sorted(BASE.glob(row.matrix_pattern))
    audit_group(row.dataset,"matrix",paths,int(row.expected_files),int(row.expected_genes),ref)
    if row.sidecar:
        path=BASE/row.sidecar
        audit_group(row.dataset,"sidecar",[path] if path.is_file() else [],1,None,ref)

for name,rows in [("IBD_Source_File_Audit_v1.csv",file_rows),("IBD_Source_Cohort_Audit_v1.csv",cohort_rows),("IBD_Source_Sample_Count_Audit_v1.csv",sample_rows),("IBD_Source_Label_Inventory_v1.csv",label_rows)]:
    pd.DataFrame(rows).to_csv(OUT/name,index=False,encoding="utf-8")
print("Census completed. PASS_COUNTS_ONLY does not validate cell identity, gene equivalence, QC eligibility or biological annotations.")
print("Reports:",OUT)
