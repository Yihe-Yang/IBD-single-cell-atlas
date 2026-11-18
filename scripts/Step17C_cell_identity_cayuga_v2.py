"""Step17C v2: exact cell identity audit and per-cohort draft index.
No RNA X values are read. Existing source matrices/sidecars are read-only.
Usage: python Step17C_cell_identity_cayuga.py /path/to/IBD
Optional second argument: a NEW output directory (for reruns).
"""
from pathlib import Path
import sys
import gc
import traceback
import numpy as np
import pandas as pd

LEVELS = ['cell_type_level1','cell_lineage','cell_type_level2','cell_type_level3']
LABELS = LEVELS + ['cell_type_original','broad_cell_type_original','cell_type_broad_v1','cell_state_author','candidate_subtype','annotation_status','annotation_mapping_status','annotation_source','annotation_confidence','curation_confidence','cluster_uid']
CLIN = ['donor_id','disease','tissue','intestinal_region','inflammation','treatment','timepoint','response','sampling_method','cell_selection','tissue_compartment','control_source','pair_id','baseline_paper_eligible','author_pair_member','qc_status']
QC = ['qc_pass_provisional','primary_candidate','annotation_primary_candidate','include_primary_t_candidate','include_primary_annotation_candidate','include_primary_lineage_candidate','donor_dominated_90pct','total_counts','n_genes_by_counts','pct_counts_mt']
RAW = ['Patient','Disease','Site','Ileum_vs_Colon','Inflammation','Remission_status','Treatment','Match','major','minor','bucket','sub_bucket','final_analysis']
FIELDS = list(dict.fromkeys(['dataset','sample_id','sample_uid','cell_uid','barcode','original_cell_id','library_id']+CLIN+LABELS+QC+RAW))
UNKNOWN = {'','unknown','unresolved','nan','none','<na>','na','n/a','not available'}

def require(ok, msg):
    if not ok: raise ValueError(msg)

def strings(x):
    return x.astype('string').fillna('').astype(str)

def vals(df,k):
    return strings(df[k]).to_numpy() if k in df else np.full(len(df),'',dtype=object)

def read_csv(p):
    return pd.read_csv(p,dtype=str,keep_default_na=False,usecols=lambda c:c in FIELDS)

def read_obs(p, matrix=True):
    import h5py
    from anndata.io import read_elem
    with h5py.File(p,'r') as h:
        o=h['obs']; idx=o.attrs['_index']; idx=idx.decode() if isinstance(idx,bytes) else idx
        index=pd.Index(read_elem(o[idx])).astype(str)
        require(index.is_unique and not index.isna().any() and (index!='').all(),f'{p.name}: invalid obs index')
        d=pd.DataFrame({k:read_elem(o[k]) for k in FIELDS if k in o},index=index)
        # read_elem categorical/string encodings are decoded, never read X values.
        d=d.reset_index(drop=True)
        d['_obs_index']=index.to_numpy()
        if matrix:
            x=h['X']; shape=tuple(x.shape) if isinstance(x,h5py.Dataset) else tuple(x.attrs['shape'])
            require(shape[0]==len(d),f'{p.name}: X shape vs obs')
        else: shape=None
    return d,shape

def known(s):
    return ~pd.Series(s).astype(str).str.lower().isin(UNKNOWN).to_numpy()

def reconcile_sample(d, ref, context):
    """Exact sample mapping only; verify redundant sample identifiers if present."""
    if 'sample_uid' in d and known(vals(d,'sample_uid')).all():
        uid=vals(d,'sample_uid')
    else:
        require('sample_id' in d,context+': no complete sample key')
        uid=pd.Series(vals(d,'sample_id')).map(ref.set_index('sample_id').sample_uid).to_numpy()
    r=ref.set_index('sample_uid',verify_integrity=True)
    require(pd.Index(uid).isin(r.index).all(),context+': sample key missing from master')
    a=r.loc[uid].reset_index(drop=True)
    for k in ['dataset','sample_id','sample_uid','donor_id','disease']:
        if k not in d: continue
        exp=uid if k=='sample_uid' else vals(a,k)
        got=vals(d,k)
        require(not np.any(known(got)&(got!=exp)),context+': '+k+' disagreement with master')
    d=d.copy(); d['_sample_uid']=uid
    return d,a

def key(d, columns):
    if not all(k in d for k in columns): return None
    arrays=[vals(d,k) for k in columns]
    if not all(known(a).all() for a in arrays): return None
    if len(columns)==1:return pd.Index(arrays[0])
    return pd.MultiIndex.from_arrays(arrays)

# Explicit identity candidates; no truncation, suffix stripping, row-number matching or fuzzy joins.
# Both sample+barcode and stable IDs are compared if available.
CSV_KEYS={
 'GSE134809':[(('_sample_uid','barcode'),('_sample_uid','barcode')),(('cell_uid',),('cell_uid',)),(('_obs_index',),('cell_uid',))],
 'GSE157477':[(('_sample_uid','barcode'),('_sample_uid','barcode')),(('_obs_index',),('original_cell_id',)),(('cell_uid',),('cell_uid',))],
 'GSE190564':[(('_obs_index',),('cell_uid',)),(('cell_uid',),('cell_uid',)),(('library_id','barcode'),('library_id','barcode'))],
 'GSE284775':[(('_obs_index',),('original_cell_id',)),(('cell_uid',),('cell_uid',)),(('_sample_uid','barcode'),('_sample_uid','barcode'))],
 'GSE266546':[(('cell_uid',),('cell_uid',)),(('_sample_uid','barcode'),('_sample_uid','barcode')),(('_obs_index',),('cell_uid',)),(('_obs_index',),('original_cell_id',)),(('original_cell_id',),('original_cell_id',))],
 'GSE282122':[(('_obs_index',),('_obs_index',))],
}

def align(dataset,m,s):
    matches=[]; details=[]
    for mk,sk in CSV_KEYS[dataset]:
        left,right=key(m,mk),key(s,sk)
        name='+'.join(mk)+' -> '+'+'.join(sk)
        if left is None or right is None:
            details.append(name+': unavailable'); continue
        if not left.is_unique or not right.is_unique:
            details.append(name+': nonunique'); continue
        pos=right.get_indexer(left)
        if (pos<0).any():
            details.append(name+f': {(pos<0).sum()} unmatched'); continue
        matches.append((name,pos))
    require(bool(matches),'no exact unique sidecar key: '+'; '.join(details))
    first=matches[0][1]
    require(all(np.array_equal(first,p) for _,p in matches),'valid identity keys disagree')
    a=s.iloc[first].reset_index(drop=True)
    # GSE284775 Step16A defined its own UID from the raw BD Cell_Index,
    # while original_cell_id preserves the original matrix obs index.
    # Do not assume the two UID namespaces are identical.
    # Accept aliases only with complete, independent exact-key corroboration.
    if dataset=='GSE284775':
        required={'_obs_index -> original_cell_id','_sample_uid+barcode -> _sample_uid+barcode'}
        require(required.issubset({n for n,_ in matches}),
                'MLN requires BOTH exact original_obs_id and sample_uid+barcode matches')
        require(len(m)==len(s)==3417 and np.array_equal(np.sort(first),np.arange(len(s))),
                'MLN identity coverage is not a complete bijection')
        for k in ['_sample_uid','sample_id','sample_uid','donor_id','disease','barcode']:
            require(k in m and k in a and known(vals(m,k)).all() and known(vals(a,k)).all(),
                    'MLN required identity field absent/incomplete: '+k)
            require(np.array_equal(vals(m,k),vals(a,k)), 'MLN identity disagreement: '+k)
        require(np.array_equal(vals(m,'_obs_index'),vals(a,'original_cell_id')),
                'MLN original obs ID mismatch')
        x,y=vals(m,'cell_uid'),vals(a,'cell_uid')
        require(known(x).all() and pd.Index(x).is_unique and known(y).all() and pd.Index(y).is_unique,
                'MLN UID missing or duplicated')
        require(np.array_equal(y,np.char.add('GSE284775:',vals(a,'barcode').astype(str))),
                'MLN sidecar UID violates Step16A definition')
        # A UID string occurring in both namespaces must refer to the same cell.
        both=np.isin(x,y)
        require(np.array_equal(x[both],y[both]),'MLN overlapping UID strings identify different cells')
        for k in ['total_counts','n_genes_by_counts','pct_counts_mt']:
            require(k in m and k in a,'MLN required QC evidence absent: '+k)
            xx=pd.to_numeric(m[k],errors='raise').to_numpy(dtype=float)
            yy=pd.to_numeric(a[k],errors='raise').to_numpy(dtype=float)
            require(np.isfinite(xx).all() and np.isfinite(yy).all(),'MLN nonfinite QC: '+k)
            require(np.allclose(xx,yy,rtol=1e-6,atol=1e-4) if k=='pct_counts_mt' else np.array_equal(xx,yy),
                    'MLN QC evidence disagreement: '+k)
        n_alias=int((x!=y).sum())
        print('MLN UID aliases verified:',n_alias,'of',len(m),flush=True)
        if n_alias:
            j=np.flatnonzero(x!=y)[0]
            print('Example matrix UID:',x[j],'; sidecar UID:',y[j],flush=True)
    for k in ['_sample_uid','sample_id','sample_uid','donor_id','disease','barcode','library_id','cell_uid','original_cell_id']+RAW:
        if dataset=='GSE284775' and k=='cell_uid':
            continue # Verified above; both namespaces preserved in make_index.
        if k in m and k in a:
            x,y=vals(m,k),vals(a,k)
            require(not np.any(known(x)&known(y)&(x!=y)),f'sidecar identity/author field disagreement: {k}')
    if dataset=='GSE282122':
        require(len(m)==len(s) and np.array_equal(first,np.arange(len(m))),'TAURUS sidecar order mismatch')
        require('sample_id' in m and 'sample_id' in a,'TAURUS sample identity missing')
    return a,first,'; '.join(n for n,_ in matches) + (f'; verified_uid_aliases={n_alias}' if dataset=='GSE284775' else '')

def choose(m,s,k):
    if s is not None and k in s:return vals(s,k),'sidecar'
    if k in m:return vals(m,k),'matrix_obs'
    return np.full(len(m),'',dtype=object),'absent'

def make_index(ds,path,m,side,refrows,source,method):
    n=len(m); idx=vals(m,'_obs_index')
    out=pd.DataFrame({'dataset':ds,'source_h5ad':path,'source_obs_index':idx,'source_row':np.arange(n,dtype=np.int64),
        'atlas_cell_uid':ds+'|'+path+'|'+pd.Series(idx), 'matrix_cell_uid':vals(m,'cell_uid'),
        'sidecar_cell_uid':vals(side,'cell_uid') if side is not None else np.full(n,''),
        'sample_uid':vals(m,'_sample_uid'),'sample_id':vals(refrows,'sample_id'),
        'clinical_source':'Master_v11_draft','sidecar_path':source,'identity_match_method':method})
    for k in CLIN:
        # Master is versioned clinical reference, not an imputation. No unknown is recoded as negative.
        out[k]=vals(refrows,k)
    # A donor/sample may contribute to multiple enrichment libraries. Keep the actual cell-level selection.
    for k in ['cell_selection','tissue_compartment']:
        out['master_'+k]=out[k]
        v,origin=choose(m,side,k)
        out[k]=np.where(known(v),v,out[k])
        out[k+'_source']=np.where(known(v),origin,'master')
    out['dataset_donor_uid']=ds+'|'+out.donor_id
    for k in ['barcode','original_cell_id','library_id']+LABELS+QC:
        v,origin=choose(m,side,k)
        out[k]=v
        if k in LEVELS or k in ['qc_pass_provisional','primary_candidate']:
            out[k+'_source']=origin
    # Preserve embedded label variants for disagreement auditing. Never normalize away source labels here.
    for k in LEVELS+['cell_type_original']:
        out['matrix_'+k]=vals(m,k)
    # An absent harmonized label is unresolved, not a guessed translation of broad labels.
    for k in LEVELS:
        out[k]=out[k].where(known(out[k]),'Unresolved')
    out['annotation_stage']='draft_source_labels_not_biologically_validated'
    return out

def save(df,path):
    tmp=path.with_name(path.name+'.part')
    df.to_csv(tmp,index=False,compression='gzip' if path.suffix=='.gz' else None)
    tmp.replace(path)

def count_dict(d,k):
    return d.groupby(k,dropna=False).size().astype(int).to_dict()

def main():
    base=Path(sys.argv[1]).resolve()
    root=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else base/'metadata/Step17C_identity_v2'
    root.mkdir(parents=True,exist_ok=False)
    shards=root/'draft_cell_index'; shards.mkdir()
    reports=root/'reports';reports.mkdir()
    mf=pd.read_csv(base/'metadata/Step17A/IBD_Source_Manifest_v1.csv',keep_default_na=False)
    master=pd.read_csv(base/'metadata/IBD_Sample_Metadata_Master_v11_draft.csv',dtype=str,keep_default_na=False)
    master['n_cells']=pd.to_numeric(master.n_cells)
    require(mf.dataset.is_unique and master.sample_uid.is_unique and len(master)==546 and master.n_cells.sum()==1600649 and set(mf.dataset)==set(master.dataset),'input reference mismatch')
    all_cohorts=[];all_files=[];all_labels=[];all_qc=[];all_clin=[];schema_rows=[];clinical_checks=[]
    for r in mf.itertuples(index=False):
        ds=r.dataset; print('\nProcessing',ds,flush=True)
        cohort={'dataset':ds,'status':'REVIEW','expected_cells':int(r.candidate_cells),'n_cells':0,'index_file':'','error':''}
        file_records=[]; parts=[]; side=None; seen=[]
        try:
            ref=master.loc[master.dataset.eq(ds)].copy().reset_index(drop=True)
            require(ref.sample_id.is_unique and ref.n_cells.sum()==int(r.candidate_cells),'master cohort counts')
            require(len(ref)==int(r.samples) and ref.donor_id.nunique()==int(r.dataset_donors),'master sample/donor counts')
            files=sorted(base.glob(r.matrix_pattern)); require(len(files)==int(r.expected_files),'matrix file count')
            if r.sidecar:
                p=base/r.sidecar
                side=read_csv(p) if p.name.endswith('.csv.gz') else read_obs(p,False)[0]
                require(len(side)==int(r.candidate_cells),'sidecar row count')
                side,_=reconcile_sample(side,ref,ds+' sidecar')
                schema_rows.append({'dataset':ds,'role':'sidecar','path':r.sidecar,'selected_fields':' | '.join(side.columns)})
            for f in files:
                rel=str(f.relative_to(base)); rec={'dataset':ds,'path':rel,'status':'REVIEW','n_cells':0,'match_method':'','error':''}
                try:
                    m,shape=read_obs(f); rec['n_cells']=shape[0];rec['n_genes']=shape[1]
                    require(shape[1]==int(r.expected_genes),'unexpected gene count')
                    schema_rows.append({'dataset':ds,'role':'matrix','path':rel,'selected_fields':' | '.join(m.columns)})
                    m,refrows=reconcile_sample(m,ref,rel)
                    a=None; method='embedded_obs_index'
                    if side is not None:
                        a,pos,method=align(ds,m,side);seen.append(pos)
                    # Differences in non-key clinical fields are reported rather than silently erased.
                    for role, src in [('matrix',m),('sidecar',a)]:
                        if src is None:continue
                        for k in ['tissue','intestinal_region','inflammation','treatment','timepoint','response','sampling_method']:
                            if k not in src:continue
                            x,y=vals(src,k),vals(refrows,k)
                            comparable=known(x)&known(y)
                            clinical_checks.append({'dataset':ds,'path':rel,'role':role,'field':k,'n_comparable':int(comparable.sum()),'n_disagree':int((comparable&(x!=y)).sum()),'master_known_source_unknown':int((known(y)&~known(x)).sum())})
                    ix=make_index(ds,rel,m,a,refrows,r.sidecar,method)
                    rec['match_method']=method;rec['status']='PASS_IDENTITY';parts.append(ix)
                    print(f.name,len(ix),method,flush=True)
                except Exception as e:
                    rec['error']=str(e);raise
                finally:file_records.append(rec)
            if side is not None:
                positions=np.concatenate(seen)
                require(len(positions)==len(side) and np.array_equal(np.sort(positions),np.arange(len(side))),'sidecar coverage not exactly one-to-one over cohort')
            combined=pd.concat(parts,ignore_index=True); del parts[:]
            require(len(combined)==int(r.candidate_cells) and combined.atlas_cell_uid.is_unique,'cohort index count or uniqueness')
            require(count_dict(combined,'sample_uid')==ref.set_index('sample_uid').n_cells.to_dict(),'sample counts')
            # Physical locator is always unique. Repeated biological cell keys are blocked if they can be assessed.
            for k in ['matrix_cell_uid','sidecar_cell_uid']:
                v=combined.loc[known(combined[k]),k]
                require(v.is_unique,k+' repeated across files')
            if ds in ('GSE134809','GSE157477','GSE214695') and known(combined.barcode).all():
                require(not combined.duplicated(['sample_uid','barcode']).any(),'repeated sample+barcode')
            labels=[]
            for k in LABELS:
                for value,n in combined[k].value_counts(dropna=False).items():labels.append({'dataset':ds,'field':k,'label':value,'n_cells':int(n)})
            qrows=[]
            for k in ['qc_pass_provisional','primary_candidate','annotation_primary_candidate','include_primary_t_candidate','include_primary_annotation_candidate','include_primary_lineage_candidate']:
                for value,n in combined[k].value_counts(dropna=False).items():qrows.append({'dataset':ds,'field':k,'value':value if value else 'not available','n_cells':int(n)})
            crows=[]
            for (t,d,i),n in combined.groupby(['tissue','disease','inflammation'],dropna=False).size().items():crows.append({'dataset':ds,'tissue':t,'disease':d,'inflammation':i,'n_cells':int(n)})
            dest=shards/(ds+'_draft_index_v1.csv.gz');save(combined,dest)
            cohort.update(status='PASS_IDENTITY_DRAFT',n_cells=len(combined),index_file=str(dest.relative_to(root)),n_level1_resolved=int(combined.cell_type_level1.ne('Unresolved').sum()),n_level2_resolved=int(combined.cell_type_level2.ne('Unresolved').sum()))
            all_labels.extend(labels);all_qc.extend(qrows);all_clin.extend(crows)
            print(ds,cohort['status'],len(combined),flush=True)
            del combined
        except Exception as e:
            cohort['error']=str(e); print(ds,'REVIEW:',e,flush=True); traceback.print_exc()
        all_files.extend(file_records);all_cohorts.append(cohort)
        # Write incremental reports so even a failed cohort provides diagnostics.
        for name,rows in [('IBD_Cell_Identity_Cohort_Audit_v1.csv',all_cohorts),('IBD_Cell_Identity_File_Audit_v1.csv',all_files),('IBD_Draft_Label_Inventory_v1.csv',all_labels),('IBD_QC_Flag_Inventory_v1.csv',all_qc),('IBD_Draft_Clinical_Composition_v1.csv',all_clin),('IBD_Identity_Field_Inventory_v1.csv',schema_rows),('IBD_Clinical_Disagreement_Audit_v1.csv',clinical_checks)]:
            save(pd.DataFrame(rows),reports/name)
        parts.clear();side=None;gc.collect()
    summary=pd.DataFrame(all_cohorts); print(summary.to_string(index=False));print('Reports:',reports)
    if not (summary.status.eq('PASS_IDENTITY_DRAFT').all() and summary.n_cells.sum()==1600649):
        raise SystemExit('REVIEW: NOT a complete atlas index; inspect reports before further analysis.')
    print('Step17C identity draft: PASS. No gene equivalence, uniform QC, or biological validation implied.')

if __name__=='__main__':main()
