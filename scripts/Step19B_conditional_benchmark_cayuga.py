"""Step19B: conditional evaluation of EXISTING Step19A representations.
Run on Cornell CPU. No refitting, no GPU, no expression matrix read.
"""
from pathlib import Path
import sys, json, hashlib
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_samples

METHODS = ["PCA", "Harmony", "scGPT"]
K = 30
MIN_CELLS = 20
MIN_DONORS = 2

def require(condition, message):
    if not condition:
        raise ValueError(message)

def digest(ids):
    return hashlib.sha256(json.dumps(list(ids), ensure_ascii=False,
                        separators=(",", ":")).encode()).hexdigest()

def cross_metrics(z, obs):
    # Restricted search, in full-dimensional embeddings, not UMAP.
    ds = obs.dataset.to_numpy(str)
    donor = obs.dataset_donor_uid.to_numpy(str)
    idx = NearestNeighbors(n_neighbors=min(K, len(z)-1),
                           metric="cosine", algorithm="brute", n_jobs=4
                           ).fit(z).kneighbors(return_distance=False)
    cross = (ds[idx] != ds[:, None]).mean(axis=1)
    counts = pd.Series(ds).value_counts()
    expected = (len(ds) - pd.Series(ds).map(counts).to_numpy()) / (len(ds)-1)
    per_donor = pd.DataFrame({"donor":donor,"cross":cross,"expected":expected}
                             ).groupby("donor").mean()
    sil = silhouette_samples(z, ds, metric="cosine")
    return dict(other_dataset_fraction=cross.mean(),
                random_pool_expected=expected.mean(),
                mixing_ratio=cross.mean()/expected.mean(),
                donor_macro_other_dataset_fraction=per_donor.cross.mean(),
                donor_macro_random_expected=per_donor.expected.mean(),
                donor_macro_mixing_ratio=per_donor.cross.mean()/per_donor.expected.mean(),
                batch_asw_macro_1_minus_abs=pd.Series(1-np.abs(sil)).groupby(ds).mean().mean())

def make_groups(obs, field):
    groups = []
    for key,g in obs.groupby([field,"disease","intestinal_region"], sort=True):
        if field=="atlas_level2" and key[0] not in ["CD4 T cell","CD8 T cell"]:
            continue
        if field=="benchmark_broad" and key[0]!="T cell":
            continue
        if key[2].lower() in {"colon unspecified","unknown","nan","not applicable"}:
            continue
        support = g.groupby("dataset").dataset_donor_uid.agg(["size","nunique"])
        eligible = support.index[(support["size"]>=MIN_CELLS)&
                                 (support["nunique"]>=MIN_DONORS)]
        if len(eligible)>=2:
            groups.append((field,key,g[g.dataset.isin(eligible)]))
    return groups

def biological_groups(obs):
    # Within study, same disease and region, distinguish explicit CD4/CD8 only.
    q = obs[obs.atlas_level2.isin(["CD4 T cell","CD8 T cell"])]
    for key,g in q.groupby(["dataset","disease","intestinal_region"],sort=True):
        if key[2].lower() in {"colon unspecified","unknown","nan","not applicable"}:
            continue
        support = g.groupby("atlas_level2").dataset_donor_uid.agg(["size","nunique"])
        if len(support)==2 and (support["size"]>=MIN_CELLS).all() and (support["nunique"]>=MIN_DONORS).all():
            yield key,g

def main(base):
    src = base/"final_results/Step19A_benchmark_v1"
    rpt = src/"reports"
    out = base/"final_results/Step19B_conditional_v1"
    require((src/"COMPLETE.txt").is_file(),"Step19A is not complete")
    require(not out.exists(),f"Existing output: {out}; inspect, do not overwrite")
    params=json.loads((rpt/"run_parameters.json").read_text())
    c = pd.read_csv(rpt/"IBD_Benchmark_UMAP_Cells_v1.csv.gz",
                    dtype={"atlas_cell_uid":str})
    fields=["atlas_cell_uid","dataset","dataset_donor_uid","disease",
            "atlas_level2","benchmark_broad","intestinal_region","timepoint"]
    obs=c.loc[c.method.eq("PCA"),fields].reset_index(drop=True)
    require(len(obs)==10581 and obs.atlas_cell_uid.is_unique and not obs.isna().any().any(),"Invalid cell metadata")
    require(digest(obs.atlas_cell_uid)==params["cell_order_sha256"],"Cell order digest mismatch")
    reps={}
    for method,dim in zip(METHODS,[50,50,512]):
        q=c.loc[c.method.eq(method),fields].reset_index(drop=True)
        require(q.equals(obs),f"{method}: report cell order/metadata differs")
        z=np.load(src/f"{method}_representation.npy",allow_pickle=False)
        require(z.shape==(len(obs),dim) and np.isfinite(z).all() and
                (np.linalg.norm(z,axis=1)>0).all(),f"{method}: invalid representation")
        reps[method]=z
    groups=make_groups(obs,"benchmark_broad")+make_groups(obs,"atlas_level2")
    require(len(groups)>0,"No matched strata")
    rows=[]; support=[]; bio=[]
    for field,key,g in groups:
        label,dis,region=key
        info=dict(label_field=field,cell_type=label,disease=dis,region=region,
                  n_cells=len(g),n_datasets=g.dataset.nunique(),n_donors=g.dataset_donor_uid.nunique())
        for dataset,t in g.groupby("dataset"):
            support.append(dict(**info,dataset=dataset,cohort_cells=len(t),cohort_donors=t.dataset_donor_uid.nunique()))
        for method,z in reps.items():
            rows.append(dict(method=method,**info,**cross_metrics(z[g.index],g)))
    for key,g in biological_groups(obs):
        ds,dis,region=key
        labels=g.atlas_level2.to_numpy(str)
        for method,z in reps.items():
            sil=silhouette_samples(z[g.index],labels,metric="cosine")
            bio.append(dict(method=method,dataset=ds,disease=dis,region=region,
                            n_cells=len(g),n_donors=g.dataset_donor_uid.nunique(),
                            CD4_cells=int((labels=="CD4 T cell").sum()),
                            CD8_cells=int((labels=="CD8 T cell").sum()),
                            CD4_CD8_macro_asw=float(pd.Series(sil).groupby(labels).mean().mean())))
    out.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(out/"IBD_Region_Matched_Metrics_v1.csv",index=False)
    pd.DataFrame(support).to_csv(out/"IBD_Region_Matched_Support_v1.csv",index=False)
    pd.DataFrame(bio).to_csv(out/"IBD_Within_Study_CD4_CD8_v1.csv",index=False)
    report=(pd.DataFrame(rows).groupby(["label_field","method"])[
        ["mixing_ratio","donor_macro_mixing_ratio","batch_asw_macro_1_minus_abs"]].mean())
    print(report.to_string())
    (out/"run_parameters.json").write_text(json.dumps(dict(
        input_cell_order_sha256=params["cell_order_sha256"],k=K,min_cells_per_cohort=MIN_CELLS,
        min_donors_per_cohort=MIN_DONORS,
        note="Restricted-neighbor evaluation of original embeddings, no refitting; exact region/disease/label only, residual study/treatment/label confounding. Donor macro is descriptive, not inference. Neither independent validation nor official scIB LISI."
    ),indent=2))
    (out/"COMPLETE.txt").write_text("PASS_CONDITIONAL_EVALUATION\n")
    print("Step19B: PASS_CONDITIONAL_EVALUATION",flush=True)

if __name__=="__main__":
    main(Path(sys.argv[1]))
