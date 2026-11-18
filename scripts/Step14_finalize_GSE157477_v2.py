from pathlib import Path
import pandas as pd
import numpy as np
import anndata as ad

BASE = Path(r"D:\IBD")
OUT = BASE / "metadata" / "GSE157477"
INPUT = BASE / "processed" / "standardized" / "GSE157477"

def require(condition, message):
    if not condition:
        raise ValueError(message)

qc = pd.read_csv(OUT / "GSE157477_Cell_QC_v1.csv.gz", keep_default_na=False, dtype={"cell_uid": str})
ann = pd.read_csv(OUT / "GSE157477_Clustered_Cell_Annotation_v2.csv.gz", keep_default_na=False, dtype={"cell_uid": str})
require(len(qc)==60110 and qc.cell_uid.is_unique, "QC identity")
require(len(ann)==60009 and ann.cell_uid.is_unique, "Annotation identity")
flag = qc.qc_pass_provisional.astype(str).str.lower()
require(flag.isin(["true","false"]).all(), "QC flag format")
passed = flag.eq("true")
require(set(qc.loc[passed,"cell_uid"])==set(ann.cell_uid), "QC-pass identity mismatch")

shared = ["sample_id","sample_uid","donor_id","disease","tissue_compartment","inflammation","barcode","original_cell_id"]
lookup = ann.set_index("cell_uid", verify_integrity=True)
aligned = lookup.loc[qc.loc[passed,"cell_uid"]]
for col in shared:
    require(np.array_equal(qc.loc[passed,col].astype(str).to_numpy(), aligned[col].astype(str).to_numpy()), "Identity mismatch: "+col)

fields = ["cluster_uid","cell_type_level1","cell_lineage","cell_type_level2","cell_type_level3","candidate_subtype","annotation_status","annotation_source","donor_dominated_90pct","include_primary_t_candidate"]
full = qc.merge(ann[["cell_uid"]+fields], on="cell_uid", how="left", validate="one_to_one")
full["qc_pass_provisional"] = passed.to_numpy()
for col in ["cell_type_level1","cell_lineage","cell_type_level2","cell_type_level3"]:
    full[col] = full[col].fillna("Unresolved")
for col in ["cluster_uid","candidate_subtype"]:
    full[col] = full[col].fillna("unknown")
full["annotation_status"] = full.annotation_status.fillna("not_clustered_qc_fail")
full["annotation_source"] = full.annotation_source.fillna("Not clustered")
for col in ["donor_dominated_90pct","include_primary_t_candidate"]:
    full[col] = full[col].fillna(False).astype(str).str.lower().eq("true")
full["dataset"] = "GSE157477"
full["cell_type_original"] = "unknown"
require(full.cell_type_level1.eq("Immune").sum()==59788, "Immune count")
require(full.cell_type_level1.eq("Unresolved").sum()==322, "Unresolved count")

byid=full.set_index("cell_uid", verify_integrity=True)
files=sorted(INPUT.glob("*_standardized_v1.h5ad"))
require(len(files)==11, "Expected 11 original matrices")
seen=set()
records=[]
for path in files:
    a=ad.read_h5ad(path, backed="r")
    try:
        ids=pd.Index(a.obs["sample_uid"].astype(str)+":"+a.obs["barcode"].astype(str))
        require(ids.is_unique and not seen.intersection(ids) and ids.isin(byid.index).all(), str(path)+" cell identity")
        b=byid.loc[ids]
        require(np.array_equal(a.obs_names.astype(str).to_numpy(), b.original_cell_id.astype(str).to_numpy()), str(path)+" original cell ID")
        for col in shared[:-1]:
            require(np.array_equal(a.obs[col].astype(str).to_numpy(), b[col].astype(str).to_numpy()), str(path)+" "+col)
        seen.update(ids)
        records.append(dict(file_name=path.name,sample_id=b.sample_id.iloc[0],n_cells=a.n_obs,n_genes=a.n_vars,n_qc_pass=int(b.qc_pass_provisional.sum()),n_t_candidate=int(b.include_primary_t_candidate.sum()),n_unresolved=int(b.cell_type_level1.eq("Unresolved").sum()),status="PASS"))
    finally:
        a.file.close()
require(seen==set(full.cell_uid), "Global identity")
report=pd.DataFrame(records)
require(report.n_cells.sum()==60110 and report.n_qc_pass.sum()==60009 and report.n_t_candidate.sum()==59788 and report.n_unresolved.sum()==322, "Final totals")
full.to_csv(OUT/"GSE157477_Cell_Annotation_v2.csv.gz",index=False,compression="gzip")
report.to_csv(OUT/"GSE157477_Final_Annotation_Alignment_v2.csv",index=False)
print(report.to_string(index=False))
print("GSE157477 Annotation Alignment: PASS")
