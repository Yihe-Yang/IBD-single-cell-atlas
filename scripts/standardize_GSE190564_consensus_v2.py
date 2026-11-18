from pathlib import Path
import argparse
import gc
import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=r"D:\IBD")
    args = parser.parse_args()
    base = Path(args.base)
    meta = base / "metadata"
    root = base / "processed" / "standardized" / "GSE190564"
    source = root / "library_level"
    dest = root / "consensus_v2"
    dest.mkdir(parents=True, exist_ok=True)
    calls = pd.read_csv(meta / "GSE190564_Cell_Assignment_Consensus_v2.csv.gz",
                        keep_default_na=False, dtype={"cell_uid": str, "barcode": str})
    assert calls.cell_uid.is_unique and len(calls) == 154320
    for k in ["analysis_candidate", "primary_candidate", "qc_pass_provisional"]:
        assert pd.api.types.is_bool_dtype(calls[k]), k
    assert calls.analysis_candidate.sum() == 58525
    assert calls.primary_candidate.sum() == 45333
    assert (calls.analysis_candidate == calls.assignment_status.eq("Consensus")).all()
    assert not calls.loc[calls.analysis_candidate, "sample_uid"].eq("unknown").any()
    expected = pd.read_csv(meta / "GSE190564_Sample_Metadata_v2.csv",
                           keep_default_na=False)
    assert len(expected) == 52 and expected.sample_uid.is_unique
    assert expected.n_cells.sum() == 58525
    files = sorted(source.glob("*_multimodal_v1.h5ad"))
    assert len(files) == 17
    hto = [f"HTO{i}" for i in range(1, 6)]
    adt = ["CD4","CD8","CD45RO","PD1","NKp46","CCR6","CD103",
           "CTLA-4","LAG3","TIM3","TNFRSF9","CD11B","CD11C"]
    results = []
    sample_counts = []
    seen = set()
    for path in files:
        a = ad.read_h5ad(path)
        library = str(a.obs["library_id"].iloc[0])
        assert library not in seen
        seen.add(library)
        assert a.obs.library_id.astype(str).eq(library).all()
        assert a.obs_names.is_unique
        t = calls.loc[calls.library_id.eq(library)].set_index("cell_uid")
        assert set(t.index) == set(a.obs_names), library
        t = t.loc[a.obs_names].copy()
        assert np.array_equal(t.barcode.astype(str), a.obs.barcode.astype(str))
        mask = t.analysis_candidate.to_numpy()
        if not mask.any():
            assert library == "STR_CD45_S3"
            print(library, "held for review; original retained")
            del a, t
            continue
        ft = a.var.feature_types.astype(str)
        rna = ft.eq("Gene Expression").to_numpy()
        assert rna.sum() == 33538
        assert set(a.var_names[~rna]) == set(hto + adt)
        assert ft[~rna].eq("Antibody Capture").all()
        z = a[mask, rna].copy()
        obs = t.loc[z.obs_names].copy()
        # Numeric QC columns may be inferred as strings if the full CSV has blanks.
        for k in ["total_counts", "n_genes_by_counts", "pct_counts_mt"]:
            obs[k] = pd.to_numeric(obs[k], errors="raise")
        assert sp.issparse(z.X)
        z.X = z.X.tocsr()
        z.X.eliminate_zeros()
        assert np.isfinite(z.X.data).all() and (z.X.data >= 0).all()
        assert (z.X.data == np.floor(z.X.data)).all()
        np.testing.assert_array_equal(
            np.asarray(z.X.sum(axis=1, dtype=np.int64)).ravel(),
            obs.total_counts.to_numpy())
        np.testing.assert_array_equal(z.X.getnnz(axis=1), obs.n_genes_by_counts.to_numpy())
        for k in ["cell_type_original","cell_type_level1","cell_lineage",
                  "cell_type_level2","cell_type_level3"]:
            obs[k] = "Unresolved"
        obs["annotation_mapping_status"] = "Pending RNA and ADT annotation"
        z.obs = obs
        for key, names in [("hto_counts", hto), ("protein_counts", adt)]:
            mat = a[mask, names].X
            if sp.issparse(mat):
                mat = mat.toarray()
            z.obsm[key] = pd.DataFrame(mat, index=z.obs_names, columns=names)
        z.uns["expression_matrix_type"] = "Cell Ranger filtered RNA counts; not normalized"
        z.uns["sample_assignment_method"] = "Stable Python and Seurat HTO concordance"
        z.uns["qc_rule_provisional"] = "RNA counts >=500; genes >=200; MT <25%; flags only"
        z.uns["source_file"] = path.name
        target = dest / f"{library}_consensus_v2.h5ad"
        tmp = dest / f"{library}_consensus_v2.tmp.h5ad"
        z.write_h5ad(tmp, compression="gzip")
        check = ad.read_h5ad(tmp, backed="r")
        try:
            assert check.shape == z.shape
            assert check.obs_names.equals(z.obs_names)
            assert check.var_names.equals(z.var_names)
            assert check.obsm["hto_counts"].shape == (z.n_obs,5)
            assert check.obsm["protein_counts"].shape == (z.n_obs,13)
            assert np.array_equal(check.obs.sample_uid.astype(str), z.obs.sample_uid.astype(str))
            assert int(check.obs.primary_candidate.sum()) == int(z.obs.primary_candidate.sum())
        finally:
            check.file.close()
        tmp.replace(target)
        results.append({"library_id":library,"n_cells":z.n_obs,"n_genes":z.n_vars,
                        "n_qc25":int(z.obs.primary_candidate.sum()),"output_file":str(target)})
        sample_counts.append(z.obs.groupby("sample_uid", observed=True)
                             .agg(n_cells=("sample_uid","size"),n_qc25=("primary_candidate","sum")))
        print(library, z.shape, "PASS", flush=True)
        del a,z,t,obs,check,mat
        gc.collect()
    assert seen == set(calls.library_id)
    result = pd.DataFrame(results)
    assert len(result)==16 and result.n_cells.sum()==58525 and result.n_qc25.sum()==45333
    compare = pd.concat(sample_counts).groupby(level=0).sum().sort_index()
    expected_counts = expected.set_index("sample_uid")[["n_cells","n_qc25"]].sort_index()
    pd.testing.assert_frame_equal(compare, expected_counts, check_dtype=False)
    result.to_csv(meta / "GSE190564_Standardized_Import_Summary_v2.csv", index=False)
    print("GSE190564 consensus standardization: PASS")
    # Master table retains counts before provisional RNA QC, matching the saved matrices.
    master_path = meta / "IBD_Sample_Metadata_Master_v7.csv"
    if not master_path.exists():
        print("Master v7 not found; build it before merging v8.")
        return
    old = pd.read_csv(master_path, keep_default_na=False)
    old = old.loc[old.dataset.ne("GSE190564")].copy()
    old["n_cells"] = pd.to_numeric(old.n_cells, errors="raise")
    assert old.dataset.nunique()==8 and len(old)==488 and old.n_cells.sum()==1525053
    master = pd.concat([old,expected], ignore_index=True, sort=False)
    assert master.sample_uid.is_unique and master.dataset.nunique()==9
    assert len(master)==540 and master.n_cells.sum()==1583578
    master.to_csv(meta / "IBD_Sample_Metadata_Master_v8.csv",index=False)
    print(master.groupby("dataset").agg(n_samples=("sample_uid","nunique"),
          n_donors=("donor_id","nunique"),n_cells=("n_cells","sum")).to_string())
    print("Nine-dataset Metadata Master: PASS")

if __name__ == "__main__":
    main()
