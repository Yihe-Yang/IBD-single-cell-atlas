"""Restore the author-annotated GSE214695 baseline (18 samples).

Run with the existing ibd_scrna_env: python restore_GSE214695_author_v2.py
No network or GPU; no original files or master tables are overwritten.
"""
import re
import gzip
import hashlib
from pathlib import Path
import gc
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread

BASE = Path(r"D:\IBD")
DATASET = "GSE214695"

def barcode_core(value):
    hits = re.findall(r"(?<![ACGT])[ACGT]{16}(?![ACGT])", str(value).upper())
    return hits[0] if len(hits) == 1 else ""

def prepare_author(frame):
    """One author key per sample+core. Quarantine incompatible duplicate rows."""
    a = frame.reset_index(drop=True).copy()
    a["author_row"] = np.arange(len(a))
    a["barcode_core"] = a["cell_id"].map(barcode_core)
    a["status"] = "pending"
    a.loc[a["barcode_core"].eq(""), "status"] = "invalid_author_barcode"
    a.loc[a["annotation"].str.strip().eq("") & a.status.eq("pending"), "status"] = "missing_author_label"
    pending = a[a.status.eq("pending")]
    fields = ["cell_id", "annotation", "nanostring_reference"]
    for _, sub in pending[pending.duplicated(["sample", "barcode_core"], keep=False)].groupby(["sample", "barcode_core"], sort=False):
        if len(sub[fields].drop_duplicates()) != 1:
            a.loc[sub.index, "status"] = "conflicting_author_key"
        else:
            a.loc[sub.index[1:], "status"] = "duplicate_identical_author_row"
    return a

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def scan_barcodes(path, targets):
    """Stream a potentially very large barcode file; keep only needed keys."""
    found = {}
    ambiguous = set()
    n = 0
    with gzip.open(path, "rt", encoding="ascii") as f:
        for i, line in enumerate(f):
            raw = line.strip().split("\t")[0]
            if i < 10 and not re.fullmatch(r"[ACGT]{16}(?:-\d+)?", raw):
                raise ValueError(f"Unexpected raw barcode format: {raw!r} in {path}")
            key = raw.split("-", 1)[0]
            if key in targets:
                if not re.fullmatch(r"[ACGT]{16}(?:-\d+)?", raw):
                    raise ValueError(f"Unexpected matched raw barcode: {raw!r}")
                if key in found:
                    ambiguous.add(key)
                else:
                    found[key] = (i, raw)
            n = i + 1
    return n, found, ambiguous

def extract_selected_counts(path, n_barcodes, n_genes, positions):
    mat = mmread(str(path))
    if not sparse.issparse(mat):
        raise ValueError("Expected sparse Matrix Market data")
    mat = mat.tocoo(copy=False)
    if mat.shape != (n_genes, n_barcodes):
        raise ValueError(f"Matrix shape {mat.shape} != expected {(n_genes, n_barcodes)}")
    positions = np.asarray(positions, dtype=np.int64)
    assert len(np.unique(positions)) == len(positions)
    # Map original matrix columns (barcodes) to selected output rows.
    rowmap = np.full(n_barcodes, -1, dtype=np.int32)
    rowmap[positions] = np.arange(len(positions), dtype=np.int32)
    selected = rowmap[mat.col]
    keep = selected >= 0
    values = mat.data[keep]
    assert np.isfinite(values).all() and (values >= 0).all()
    assert np.equal(values, np.rint(values)).all()
    X = sparse.csr_matrix(
        (values.astype(np.int64), (selected[keep], mat.row[keep])),
        shape=(len(positions), n_genes)
    )
    X.sum_duplicates()
    X.eliminate_zeros()
    return X

def main():
    import anndata as ad
    md = BASE / "metadata"
    raw_dir = BASE / "data_raw" / "GSE214695_RAW"
    out = BASE / "processed" / "standardized" / DATASET / "author_baseline_v2"
    audit_dir = md / "harmonization"
    out.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    author = pd.read_csv(BASE / "data_raw" / "GSE214695_cell_annotation.csv.gz",
                         dtype=str, keep_default_na=False)
    required = {"sample", "cell_id", "annotation", "nanostring_reference"}
    assert required.issubset(author.columns)
    assert len(author) == 46702 and author["sample"].nunique() == 18
    keys = prepare_author(author)
    print("Author barcode examples:", author.cell_id.head(5).tolist(), flush=True)
    print("Author key audit:", keys.status.value_counts().to_dict(), flush=True)

    master = pd.read_csv(md / "IBD_Sample_Metadata_Master_v9_draft.csv", keep_default_na=False)
    old_meta = master[master.dataset.eq(DATASET)].copy()
    assert len(old_meta) == 12 and old_meta.n_cells.sum() == 29627
    old_meta["patient_id_original"] = old_meta["donor_id"].str.removeprefix(DATASET + "_")
    cd = pd.read_csv(md / "GSE214695_CD_Metadata_v1.csv", keep_default_na=False)
    assert len(cd) == 6
    all_meta = pd.concat([old_meta, cd], ignore_index=True, sort=False)
    all_meta["condition"] = all_meta["patient_id_original"].str.extract(r"^(HC|UC|CD)")[0]
    all_meta["tissue_region"] = all_meta["intestinal_region"]
    assert all_meta["patient_id_original"].is_unique and all_meta["sample_uid"].is_unique
    assert set(all_meta.patient_id_original) == set(author["sample"])

    crosswalk = pd.read_csv(audit_dir / "IBD_Annotation_Crosswalk_Draft_v1.csv", keep_default_na=False)
    crosswalk = crosswalk[crosswalk.dataset.eq(DATASET)].set_index("original_label")
    assert crosswalk.index.is_unique
    assert set(author.annotation).issubset(crosswalk.index)
    levels = ["cell_type_level1", "cell_lineage", "cell_type_level2", "cell_type_level3"]

    old_path = BASE / "processed" / "GSE214695_harmonized_donor_annotated_v1.h5ad"
    old = ad.read_h5ad(old_path, backed="r")
    try:
        existing = old.obs[["sample_id", "barcode", "cell_type_original"]].copy()
        existing["barcode_core"] = existing["barcode"].map(barcode_core)
        old_genes = old.var_names.copy()
        old_symbols = old.var["gene_symbols"].astype(str).to_numpy()
    finally:
        old.file.close()
    assert len(existing) == 29627
    assert existing.barcode_core.ne("").all()
    assert not existing.duplicated(["sample_id", "barcode_core"]).any()
    assert existing.groupby("sample_id").size().to_dict() == old_meta.set_index("sample_id").n_cells.to_dict()

    targets = set(keys.loc[keys.status.eq("pending"), "barcode_core"])
    cache = {}
    reports = []
    labels_all = []
    old_comparison = []

    for _, meta in all_meta.iterrows():
        gsm = meta["sample_id"]
        sample = meta["patient_id_original"]
        print("\nProcessing", sample, gsm, flush=True)
        paths = {}
        for kind in ("barcodes.tsv.gz", "features.tsv.gz", "matrix.mtx.gz"):
            matches = list(raw_dir.rglob(f"*{gsm}*{kind}"))
            assert len(matches) == 1, (gsm, kind, matches)
            paths[kind] = matches[0]

        f = pd.read_csv(paths["features.tsv.gz"], sep="\t", header=None, dtype=str,
                        keep_default_na=False, compression="gzip")
        assert f.shape[1] in (2, 3)
        f.columns = ["gene_id", "gene_symbols"] + (["feature_types"] if f.shape[1] == 3 else [])
        if "feature_types" not in f:
            f["feature_types"] = "Gene Expression"
        assert f["feature_types"].eq("Gene Expression").all()
        var = f.set_index("gene_id")
        assert var.index.is_unique and len(var) == 33538
        gene_order = var.index.get_indexer(old_genes)
        assert (gene_order >= 0).all(), "Feature IDs differ from previous baseline; review before merging"
        var = var.iloc[gene_order].copy()
        assert var.index.equals(old_genes)
        assert np.array_equal(var["gene_symbols"].to_numpy(), old_symbols), "Gene symbols differ; review"

        sig = sha256(paths["barcodes.tsv.gz"])
        if sig not in cache:
            cache[sig] = scan_barcodes(paths["barcodes.tsv.gz"], targets)
        n_raw, found, ambiguous = cache[sig]

        rows = keys.index[keys["sample"].eq(sample)]
        pending = keys.loc[rows]
        pending = pending[pending.status.eq("pending")]
        amb = pending.barcode_core.isin(ambiguous)
        keys.loc[pending.index[amb], "status"] = "ambiguous_raw_barcode"
        absent = ~pending.barcode_core.isin(found)
        keys.loc[pending.index[absent], "status"] = "missing_raw_barcode"
        selected = pending.loc[~amb & ~absent].copy()
        assert len(selected) > 0, f"No matched cells for {sample}"
        selected["raw_barcode"] = selected.barcode_core.map(lambda x: found[x][1])
        positions = selected.barcode_core.map(lambda x: found[x][0]).to_numpy()
        X = extract_selected_counts(paths["matrix.mtx.gz"], n_raw, len(var), positions)
        X = X[:, gene_order].tocsr()
        totals = np.asarray(X.sum(axis=1)).ravel()
        nz = totals > 0
        keys.loc[selected.index[~nz], "status"] = "zero_RNA_counts"
        keys.loc[selected.index[nz], "status"] = "matched_nonzero"
        selected = selected.loc[nz].copy()
        X = X[nz].tocsr()
        assert len(selected) > 0
        keys.loc[selected.index, "raw_barcode"] = selected["raw_barcode"]
        selected["cell_uid"] = DATASET + ":" + gsm + ":" + selected["raw_barcode"]
        keys.loc[selected.index, "cell_uid"] = selected["cell_uid"]
        obs = pd.DataFrame(index=pd.Index(selected["cell_uid"], name="cell_uid"))
        obs["barcode"] = selected["raw_barcode"].to_numpy()
        obs["barcode_core"] = selected["barcode_core"].to_numpy()
        obs["author_cell_id"] = selected["cell_id"].to_numpy()
        obs["author_row"] = selected["author_row"].to_numpy()
        obs["sample"] = sample
        for col in ["dataset", "sample_id", "sample_uid", "donor_id", "patient_id_original",
                    "condition", "disease", "tissue", "tissue_region", "intestinal_region",
                    "inflammation", "treatment", "timepoint", "response", "sampling_method"]:
            value = meta.get(col, "unknown")
            obs[col] = str(value) if pd.notna(value) and str(value).strip() else "unknown"
        obs["cell_type_original"] = selected["annotation"].to_numpy()
        obs["broad_cell_type_original"] = selected["nanostring_reference"].to_numpy()
        for col in levels:
            obs[col] = obs["cell_type_original"].map(crosswalk[col])
        assert obs[levels].notna().all().all()
        obs["annotation_status"] = "Author-label crosswalk; marker validation pending"
        counts = np.asarray(X.sum(axis=1)).ravel()
        obs["total_counts"] = counts
        obs["n_genes_by_counts"] = X.getnnz(axis=1)
        var["mt"] = var["gene_symbols"].str.upper().str.startswith("MT-")
        assert var["mt"].any()
        obs["pct_counts_mt"] = 100 * np.asarray(X[:, var["mt"].to_numpy()].sum(axis=1)).ravel() / counts
        obs["qc_pass_provisional"] = (counts >= 500) & (obs["n_genes_by_counts"] >= 200) & (obs["pct_counts_mt"] < 25)
        obs["qc_status"] = "Author selected; uniform final QC pending"

        old_s = existing[existing.sample_id.eq(gsm)].set_index("barcode_core")
        new_s = obs.set_index("barcode_core")
        common = old_s.index.intersection(new_s.index)
        old_only = old_s.index.difference(new_s.index)
        new_only = new_s.index.difference(old_s.index)
        conflicts = int((old_s.loc[common, "cell_type_original"].astype(str) !=
                         new_s.loc[common, "cell_type_original"].astype(str)).sum())
        obs["in_previous_matrix"] = obs["barcode_core"].isin(old_s.index)
        for status, idx in [("old_only", old_only), ("new_only", new_only)]:
            if len(old_s):  # compare only the 12 preexisting samples
                old_comparison.extend({"sample_id":gsm,"sample":sample,"barcode_core":x,"status":status} for x in idx)
        if len(common):
            mismatches = old_s.loc[common, "cell_type_original"].astype(str) != new_s.loc[common, "cell_type_original"].astype(str)
            old_comparison.extend({"sample_id":gsm,"sample":sample,"barcode_core":x,"status":"label_conflict"} for x in common[mismatches.to_numpy()])

        a = ad.AnnData(X=X, obs=obs, var=var)
        a.uns["counts_provenance"] = "Original GEO Matrix Market integer counts; author-selected cells; .X is unnormalized"
        a.uns["barcode_matching"] = "Unique 16-base core within sample, raw and author originals preserved; ambiguous keys excluded"
        a.uns["qc_provisional_rule"] = "RNA counts >=500; detected genes >=200; MT<25%; no permanent filtering"
        output = out / f"{gsm}_author_baseline_v2.h5ad"
        a.write_h5ad(output, compression="gzip")
        check = ad.read_h5ad(output, backed="r")
        try:
            assert check.shape == a.shape
            assert check.obs_names.equals(a.obs_names)
            assert check.var_names.equals(a.var_names)
            assert check.obs["donor_id"].astype(str).eq(meta["donor_id"]).all()
        finally:
            check.file.close()

        status_counts = keys.loc[rows, "status"].value_counts()
        assert "pending" not in status_counts.index
        assert status_counts.sum() == len(rows)
        assert status_counts.get("matched_nonzero", 0) == a.n_obs
        report = {
            "dataset": DATASET, "sample_id":gsm, "sample":sample,
            "sample_uid":meta["sample_uid"], "donor_id":meta["donor_id"], "disease":meta["disease"],
            "n_author_rows":len(rows), "n_cells":a.n_obs, "n_raw_barcodes":n_raw,
            "n_genes":a.n_vars, "n_qc_provisional":int(obs.qc_pass_provisional.sum()),
            "n_old_cells":len(old_s), "n_old_matched":len(common),
            "n_old_only":len(old_only), "n_new_only":len(new_only),
            "n_old_label_conflicts":conflicts,
            "median_counts":float(obs.total_counts.median()),
            "median_genes":float(obs.n_genes_by_counts.median()),
            "median_mt_pct":float(obs.pct_counts_mt.median()),
            "output_file":str(output)
        }
        for status in ["invalid_author_barcode", "missing_author_label", "conflicting_author_key",
                       "duplicate_identical_author_row", "ambiguous_raw_barcode", "missing_raw_barcode",
                       "zero_RNA_counts"]:
            report["n_"+status] = int(status_counts.get(status, 0))
        reports.append(report)
        labels_all.append(obs.groupby(["dataset","sample_id","cell_type_level1","cell_lineage",
                                       "cell_type_level2","cell_type_level3"], dropna=False).size().reset_index(name="n_cells"))
        print(f"{sample}: author rows={len(rows)}, restored={a.n_obs}, old={len(old_s)}, old matched={len(common)}", flush=True)
        del a, X, check, obs, new_s, selected
        gc.collect()

    summary = pd.DataFrame(reports)
    assert len(summary) == 18 and summary.n_author_rows.sum() == 46702
    assert keys.status.ne("pending").all()
    assert keys.loc[keys.status.eq("matched_nonzero"), "cell_uid"].is_unique
    assert summary.n_cells.sum() == keys.status.eq("matched_nonzero").sum()
    summary.to_csv(md / "GSE214695_Restoration_Summary_v2.csv", index=False)
    keys.to_csv(md / "GSE214695_Author_Barcode_Audit_v2.csv.gz", index=False, compression="gzip")
    pd.concat(labels_all, ignore_index=True).to_csv(md / "GSE214695_Annotation_Summary_v2.csv", index=False)
    pd.DataFrame(old_comparison, columns=["sample_id","sample","barcode_core","status"]).to_csv(
        md / "GSE214695_Previous_Baseline_Comparison_v2.csv", index=False)
    print(summary.groupby("disease")[["n_author_rows","n_cells","n_qc_provisional"]].sum())
    print("Barcode status:", keys.status.value_counts().to_dict())
    print("GSE214695 restoration computational checks: PASS; final QC and master update pending")

if __name__ == "__main__":
    main()
