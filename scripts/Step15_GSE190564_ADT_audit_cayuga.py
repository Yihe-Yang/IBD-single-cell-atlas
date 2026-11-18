from pathlib import Path
import numpy as np
import pandas as pd
import sys
import h5py
from anndata.io import read_elem

if len(sys.argv) != 2:
    raise SystemExit("Usage: python Step15_GSE190564_ADT_audit_cayuga.py /path/to/IBD")
BASE = Path(sys.argv[1]).expanduser().resolve()
META = BASE / "metadata"
OUT = META / "GSE190564"
OUT.mkdir(parents=True, exist_ok=True)
INPUT = BASE / "processed" / "standardized" / "GSE190564" / "consensus_v2"

ADT = ["CD4", "CD8", "CD45RO", "PD1", "NKp46", "CCR6", "CD103",
       "CTLA-4", "LAG3", "TIM3", "TNFRSF9", "CD11B", "CD11C"]
fields = ["library_id", "barcode", "sample_uid", "sample_id", "donor_id",
          "patient_id_original", "sample_original", "hashtag", "cell_selection",
          "tissue", "intestinal_region", "disease", "inflammation", "treatment",
          "timepoint", "response", "primary_candidate", "total_counts",
          "n_genes_by_counts", "pct_counts_mt"]

calls = pd.read_csv(META / "GSE190564_Cell_Assignment_Consensus_v2.csv.gz",
                    dtype=str, keep_default_na=False)
assert calls.cell_uid.is_unique
expected = calls.loc[calls.analysis_candidate.str.lower().eq("true")].set_index("cell_uid")
assert len(expected) == 58525
assert expected.primary_candidate.str.lower().eq("true").sum() == 45333
files = sorted(INPUT.glob("*_consensus_v2.h5ad"))
assert len(files) == 16
frames, reports = [], []

for p in files:
    # Only deserialize obs, var and the small ADT table, not the RNA matrix.
    with h5py.File(p, "r") as h:
        raw_obs = read_elem(h["obs"])
        var = read_elem(h["var"])
        x = h["X"]
        shape = tuple(x.shape if isinstance(x, h5py.Dataset) else x.attrs["shape"])
        assert shape == (len(raw_obs), len(var))
        assert len(var) == 33538 and raw_obs.index.is_unique
        ids = raw_obs.index.astype(str)
        assert ids.isin(expected.index).all(), p.name
        obs = raw_obs[fields].copy()
        assert obs.library_id.nunique() == 1
        library = str(obs.library_id.iloc[0])
        assert library != "STR_CD45_S3"
        ref = expected.loc[ids]
        assert set(ids) == set(expected.index[expected.library_id.eq(library)])
        for f in fields[:-3]:
            assert np.array_equal(obs[f].astype(str).to_numpy(),
                                  ref[f].astype(str).to_numpy()), (library, f)
        for f in fields[-3:]:
            np.testing.assert_allclose(pd.to_numeric(obs[f]), pd.to_numeric(ref[f]),
                                       rtol=1e-6, atol=1e-6)
        protein = read_elem(h["obsm"]["protein_counts"])
        assert isinstance(protein, pd.DataFrame), "ADT column names required"
        assert protein.index.equals(raw_obs.index)
        assert protein.columns.is_unique and set(protein.columns) == set(ADT)
        arr = protein[ADT].to_numpy(dtype=np.float64)
        assert np.isfinite(arr).all() and (arr >= 0).all()
        assert (arr == np.floor(arr)).all()
        pass_qc = obs.primary_candidate.astype(str).str.lower()
        assert pass_qc.isin(["true", "false"]).all()
        mask = pass_qc.eq("true").to_numpy()
        obs["adt_total_counts"] = arr.sum(axis=1)
        obs["adt_detected_markers"] = (arr > 0).sum(axis=1)
        for i, marker in enumerate(ADT):
            obs["adt_raw_" + marker] = arr[:, i].astype(np.int64)
            for subset, sel in [("all_consensus", np.ones(len(obs), dtype=bool)),
                                ("rna_qc_pass", mask)]:
                x = arr[sel, i]
                assert len(x) > 0
                reports.append(dict(library_id=library, cell_selection=str(obs.cell_selection.iloc[0]),
                                    subset=subset, marker=marker, n_cells=len(x),
                                    fraction_nonzero=float((x>0).mean()),
                                    median_raw=float(np.median(x)),
                                    p90_raw=float(np.quantile(x, .9)),
                                    p99_raw=float(np.quantile(x, .99)),
                                    max_raw=float(x.max()),
                                    n_all_adt_zero=int((arr[sel].sum(axis=1)==0).sum())))
        obs.index = ids
        obs.index.name = "cell_uid"
        frames.append(obs)
        print(library, shape, "RNA QC:", mask.sum(), "PASS", flush=True)

cells = pd.concat(frames, verify_integrity=True)
assert len(cells) == 58525 and set(cells.index) == set(expected.index)
assert cells.library_id.nunique() == 16 and cells.sample_uid.nunique() == 52
assert cells.donor_id.nunique() == 31
assert cells.primary_candidate.astype(str).str.lower().eq("true").sum() == 45333
master = pd.read_csv(META / "IBD_Sample_Metadata_Master_v11_draft.csv", keep_default_na=False)
cohort = master.loc[master.dataset.eq("GSE190564")].set_index("sample_uid", verify_integrity=True)
assert len(cohort) == 52
assert cells.groupby("sample_uid", observed=True).size().to_dict() == pd.to_numeric(cohort.n_cells).to_dict()
report = pd.DataFrame(reports)
assert len(report) == 16*13*2
for frame, filename, kwargs in [(cells, "GSE190564_Local_Cell_Identity_ADT_v1.csv.gz", {"compression": "gzip"}), (report, "GSE190564_ADT_Library_Audit_v1.csv", {"index": False})]:
    dest = OUT / filename
    temp = OUT / (filename + ".part")
    frame.to_csv(temp, **kwargs)
    temp.replace(dest)
print(cells.groupby("cell_selection", observed=True).size())
print("GSE190564 identity and raw ADT audit: PASS")
print("Author matching and biological annotation pending")
