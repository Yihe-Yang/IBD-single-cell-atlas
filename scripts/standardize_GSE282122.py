"""Attach validated metadata without loading X. Optional independent h5ad copy."""
import argparse
import os
import shutil
from pathlib import Path
import h5py
import pandas as pd
import numpy as np
from anndata.io import read_elem, write_elem

parser = argparse.ArgumentParser()
parser.add_argument('--write-h5ad', action='store_true', help='Make a separate full h5ad copy (requires >=13 GB additional disk).')
args = parser.parse_args()
base = Path(os.environ['IBD'])
meta = base / 'metadata' / 'GSE282122'
src = base / 'data_raw' / 'GSE282122' / 'TAURUS_raw_counts_annotated_final.h5ad'
out = base / 'processed' / 'standardized' / 'GSE282122'
out.mkdir(parents=True, exist_ok=True)
s = pd.read_csv(meta / 'GSE282122_Sample_Metadata_v2.csv', keep_default_na=False)
c = pd.read_csv(meta / 'GSE282122_Annotation_Crosswalk_v2.csv', keep_default_na=False)
pairs = pd.read_csv(meta / 'GSE282122_Longitudinal_Pairs_v1.csv', keep_default_na=False)
keys = ['major','minor','bucket','sub_bucket','final_analysis']
assert s.sample_id.is_unique and len(s)==216 and s.n_cells.sum()==987743
assert len(c)==110 and not c.duplicated(keys).any() and c.n_cells.sum()==987743
assert len(pairs)==55 and pairs.pair_id.is_unique
with h5py.File(src, 'r') as f:
    obs = read_elem(f['obs'])
    shape = tuple(f['X'].attrs['shape'])
assert shape==(987743,33075) and obs.index.is_unique
# Match sample counts, and cross-check original clinical fields before mapping.
lookup = s.set_index('sample_id')
ids = obs.sample_id.astype(str)
assert ids.isin(lookup.index).all()
assert ids.value_counts().sort_index().equals(lookup.n_cells.sort_index())
for k in ['Patient','Disease','Site','Ileum_vs_Colon','Inflammation','Remission_status','Match']:
    assert np.array_equal(obs[k].astype(str).to_numpy(), ids.map(lookup[k]).to_numpy()), k
assert np.allclose(obs['Inflammation_score'].to_numpy(), ids.map(lookup['Inflammation_score']).to_numpy())
assert np.array_equal(obs['Treatment'].astype('string').fillna('unknown').to_numpy(), ids.map(lookup['Treatment']).to_numpy())
fields = ['dataset','sample_uid','patient_id_original','donor_id','disease','tissue','intestinal_region','tissue_region','tissue_original','region_group_original','inflammation','inflammation_score','treatment','treatment_class','timepoint','timepoint_detail','remission_status','response','response_endpoint','sampling_method','age','gender','ethnicity','sequencing_batch','author_pair_member','author_pair_category','pair_id','baseline_paper_eligible','qc_status','annotation_status','metadata_source']
for k in fields:
    v = ids.map(lookup[k])
    assert v.notna().all(), k
    obs[k] = pd.Categorical(v) if v.dtype==object else v.to_numpy()
# Preserve all five original author labels; align on full tuple, not final_analysis alone.
keyframe = obs[keys].astype(str)
actual = keyframe.value_counts(sort=False).sort_index()
expected = c.set_index(keys).n_cells.sort_index()
assert actual.index.equals(expected.index) and np.array_equal(actual.to_numpy(),expected.to_numpy())
aligned = c.set_index(keys).reindex(pd.MultiIndex.from_frame(keyframe))
ann = ['cell_type_level1','cell_lineage','cell_type_level2','cell_type_level3','cell_state_author','annotation_mapping_status','curation_confidence','annotation_source','annotation_note']
for k in ann:
    assert aligned[k].notna().all(), k
    obs[k] = pd.Categorical(aligned[k].to_numpy())
obs['cell_type_original'] = obs['final_analysis'].copy()
assert obs.author_pair_member.sum()==490999 and obs.baseline_paper_eligible.sum()==203350
assert obs.cell_state_author.nunique()==109
# Keep original row identity and order; no expression matrix read or change.
sidecar = out / 'GSE282122_cell_metadata_v2.h5'
with h5py.File(sidecar.with_suffix('.tmp'), 'w') as f:
    write_elem(f,'obs',obs)
    f.attrs['source_h5ad'] = str(src)
    f.attrs['source_md5'] = 'c1bd13b92cacb164a401c6c4a4e7912c'
    f.attrs['n_obs'] = shape[0]
    f.attrs['n_vars'] = shape[1]
os.replace(sidecar.with_suffix('.tmp'),sidecar)
with h5py.File(sidecar,'r') as f:
    test = read_elem(f['obs'])
assert test.index.equals(obs.index) and test.shape==obs.shape
print('Cell metadata sidecar:', sidecar)
print(obs.cell_type_level1.value_counts().to_string())
print('Metadata alignment and read-back: PASS')
if args.write_h5ad:
    target = out / 'GSE282122_standardized_v2.h5ad'
    temp = out / 'GSE282122_standardized_v2.tmp.h5ad'
    if target.exists() or temp.exists():
        raise FileExistsError('Output or temporary file exists; inspect it before rerunning.')
    required = src.stat().st_size + 1024**3
    if shutil.disk_usage(out).free < required:
        raise OSError('Insufficient filesystem free space; also check project quota.')
    shutil.copyfile(src,temp)
    with h5py.File(temp,'r+') as f:
        del f['obs']
        write_elem(f,'obs',obs)
        assert tuple(f['X'].attrs['shape'])==shape
        assert len(f['X']['data'])==1556795772
    with h5py.File(temp,'r') as f:
        check=read_elem(f['obs'])
        assert check.index.equals(obs.index) and check.shape==obs.shape
    os.replace(temp,target)
    print('Standardized h5ad:',target)
    print('H5AD metadata read-back: PASS (X copied, not re-audited)')
print('GSE282122 standardization: PASS')
