"""Step18A: freeze a donor-capped five-cohort benchmark; then run scGPT smoke/full.
All modes on Slurm compute nodes. No source file modifications.
"""
import argparse, hashlib, json, random, sys
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
from scipy import sparse

EXPECTED = {'GSE125527':17643,'GSE214695':12121,'GSE231993':12930,'GSE266546':4065,'GSE282122':88923}
NSELECT = {'GSE125527':1500,'GSE214695':1800,'GSE231993':800,'GSE266546':2481,'GSE282122':4000}
SEED=42
COLS=['dataset','dataset_donor_uid','donor_id','sample_uid','atlas_cell_uid','source_h5ad','source_row','source_obs_index',
      'disease','tissue','intestinal_region','inflammation','treatment','timepoint','response','control_source',
      'atlas_level1','atlas_lineage','atlas_level2','atlas_subtype_source_label','atlas_stored_metric_screen25',
      'atlas_source_qc_flag','atlas_region_group','colorectal_TNK_screened_pool']
def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def digest(values):
    return hashlib.sha256(json.dumps(list(values),ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def axis(h,k):
    from anndata.io import read_elem
    g=h[k]; key=g.attrs['_index']
    if isinstance(key,bytes): key=key.decode()
    return pd.Index(read_elem(g[key])).astype(str)
def read_rows(x,rows,columns):
    # Sorted positional rows, columns in target panel order. Only requested rows read.
    rows=np.asarray(rows,dtype=np.int64); columns=np.asarray(columns,dtype=np.int64)
    shape=tuple(x.shape) if isinstance(x,h5py.Dataset) else tuple(x.attrs['shape'])
    require(len(rows)>0 and np.all(np.diff(rows)>0) and rows[0]>=0 and rows[-1]<shape[0],'invalid physical row indices')
    require(len(np.unique(columns))==len(columns) and columns.min()>=0 and columns.max()<shape[1],'invalid panel indices')
    lookup=np.full(shape[1],-1,dtype=np.int32); lookup[columns]=np.arange(len(columns))
    dat=[]; idx=[]; ptr=[0]
    if isinstance(x,h5py.Group):
        encoding=x.attrs.get('encoding-type','')
        if isinstance(encoding,bytes): encoding=encoding.decode()
        require(encoding=='csr_matrix',f'unsupported sparse X encoding: {encoding}; do not silently guess')
        indptr=x['indptr'][:]
        require(len(indptr)==shape[0]+1 and indptr[0]==0 and indptr[-1]==len(x['data'])==len(x['indices']),'bad CSR pointers')
    for r in rows:
        if isinstance(x,h5py.Dataset):
            v=np.asarray(x[int(r),:]); j=np.flatnonzero(v); v=v[j]
        else:
            a,b=map(int,indptr[r:r+2]); v=x['data'][a:b]; j=x['indices'][a:b]
        require(np.isfinite(v).all() and (v>=0).all() and np.equal(v,np.rint(v)).all() and (v<=2**24).all(),'X contains invalid/noninteger counts')
        require((j>=0).all() and (j<shape[1]).all(),'bad CSR column index')
        t=lookup[j]; keep=(t>=0)&(v>0)
        dat.append(v[keep].astype(np.float32)); idx.append(t[keep]); ptr.append(ptr[-1]+int(keep.sum()))
    y=sparse.csr_matrix((np.concatenate(dat),np.concatenate(idx),np.asarray(ptr)),shape=(len(rows),len(columns)))
    y.sum_duplicates(); y.eliminate_zeros(); y.sort_indices()
    return y
def sampling(d,cap):
    rng=np.random.default_rng(SEED)
    parts=[]
    for _,g in d.groupby(['dataset','dataset_donor_uid'],sort=True):
        g=g.sort_values('atlas_cell_uid')
        parts.append(g.iloc[np.sort(rng.choice(len(g),min(cap,len(g)),replace=False))])
    return pd.concat(parts,ignore_index=True).sort_values(['dataset','source_h5ad','source_row']).reset_index(drop=True)
def prepare(base,out):
    import anndata as ad
    d1=base/'metadata/Step17D1_harmonized_v1'; d2=base/'metadata/Step17D2_gene_vocab_v1'
    model=base/'models/scGPT_human'
    for root in [d1,d2]: require((root/'COMPLETE.txt').is_file(),f'Incomplete prerequisite {root}')
    cfg=json.loads((d2/'reports/run_parameters.json').read_text())
    for f,k in [('vocab.json','vocab_sha256'),('args.json','args_sha256')]:
        require(sha(model/f)==cfg[k],f'changed model {f}')
    require((model/'best_model.pt').stat().st_size==cfg['checkpoint_bytes'],'changed checkpoint size')
    cross=base/'metadata/harmonization/IBD_Gene_Crosswalk_HGNC_v2.csv.gz'
    require(sha(cross)==cfg['crosswalk_sha256'],'changed crosswalk')
    vocab=json.loads((model/'vocab.json').read_text())
    require(len(vocab)==60697 and cfg['embedding_size']==512,'unexpected model configuration')
    fa=pd.read_csv(d2/'reports/IBD_Gene_File_Audit_v1.csv')
    require(len(fa)==81 and fa.path.is_unique and fa.status.eq('PASS_EXACT_FEATURE_KEYS').all(),'incomplete feature audit')
    fa=fa.set_index('path')
    panel_path=d2/'panels/colorectal_five_strict_panel_v1.csv.gz'
    panel=pd.read_csv(panel_path,dtype=str,keep_default_na=False)
    panel=panel[panel.in_checkpoint_vocab.eq('True')].reset_index(drop=True)
    sy=panel.gene_symbol_standardized; ens=panel.gene_id_ensembl_strict
    require(len(panel)==9219 and sy.is_unique and ens.is_unique,'panel changed')
    require(sy.map(vocab).notna().all() and np.array_equal(sy.map(vocab).to_numpy(),panel.vocab_token_id.astype(int).to_numpy()),'token ID disagreement')
    # Read harmonized metadata in bounded chunks, not RNA.
    parts=[]
    for ds,n in EXPECTED.items():
        sub=[]
        for d in pd.read_csv(d1/'cell_index'/f'{ds}_harmonized_v1.csv.gz',dtype=str,keep_default_na=False,usecols=COLS,chunksize=50000):
            sub.append(d[d.colorectal_TNK_screened_pool.eq('True')])
        q=pd.concat(sub,ignore_index=True)
        require(len(q)==n and q.dataset.eq(ds).all(),ds+': screened pool differs')
        parts.append(q)
    pool=pd.concat(parts,ignore_index=True)
    require(pool.atlas_cell_uid.is_unique and (~pool.dataset_donor_uid.str.strip().str.lower().isin(['','unknown','unresolved','nan','none'])).all(),'invalid pool identities')
    require(pool.atlas_region_group.eq('Colorectal').all() and pool.tissue.eq('Gut mucosa').all(),'unexpected tissue')
    require(pool.atlas_lineage.eq('T/NK').all() and pool.atlas_stored_metric_screen25.eq('pass').all() and pool.atlas_source_qc_flag.ne('fail').all(),'unexpected eligibility')
    pool['source_row']=pd.to_numeric(pool.source_row,errors='raise').astype(np.int64)
    donor=pool.groupby(['dataset','dataset_donor_uid']).size().rename('eligible_cells')
    ref=pd.read_csv(d1/'reports/IBD_Colorectal_TNK_Pool_v1.csv')
    refs=ref.loc[ref.colorectal_TNK_screened_pool.astype(str).str.lower().eq('true')].groupby(['dataset','dataset_donor_uid']).n_cells.sum()
    require(donor.sort_index().equals(refs.sort_index()) and len(donor)==151,'donor counts differ from D1 report')
    sampled=sampling(pool,100)
    require(sampled.groupby('dataset').size().to_dict()==NSELECT and len(sampled)==10581,'sample census mismatch')
    out.mkdir(parents=True,exist_ok=False)
    mats=[]; obs=[]
    for ds,g in sampled.groupby('dataset',sort=True):
        mp=pd.read_csv(d2/'feature_maps'/f'{ds}_strict_gene_map_v1.csv.gz',dtype=str,keep_default_na=False)
        mp=mp.set_index('gene_id_ensembl_strict',verify_integrity=True).loc[ens].reset_index()
        require(mp.gene_symbol_standardized.tolist()==sy.tolist() and mp.in_checkpoint_vocab.eq('True').all() and mp.gene_id_original.is_unique,'gene map conflicts with panel')
        for path,s in g.groupby('source_h5ad',sort=True):
            s=s.sort_values('source_row').copy(); r=s.source_row.to_numpy()
            require(path in fa.index and fa.loc[path,'dataset']==ds,'unverified source path')
            require(s.source_row.is_unique and s.atlas_cell_uid.eq(ds+'|'+path+'|'+s.source_obs_index).all(),'locator mismatch')
            with h5py.File(base/path,'r',rdcc_nbytes=32*1024**2) as h:
                oi=axis(h,'obs'); vi=axis(h,'var'); x=h['X']
                require(oi.is_unique and vi.is_unique and digest(vi)==fa.loc[path,'feature_order_sha256'],'source axis changed')
                require(np.array_equal(oi.take(r).to_numpy(),s.source_obs_index.to_numpy()),'source row no longer matches cell identity')
                columns=vi.get_indexer(mp.gene_id_original)
                require((columns>=0).all(),'missing canonical panel column')
                shape=tuple(x.shape) if isinstance(x,h5py.Dataset) else tuple(x.attrs['shape'])
                require(shape==(len(oi),len(vi))==(fa.loc[path,'n_cells'],fa.loc[path,'n_genes']),'shape mismatch')
                y=read_rows(x,r,columns)
            s['panel_counts']=np.asarray(y.sum(axis=1)).ravel()
            s['panel_detected_genes']=y.getnnz(axis=1)
            s['panel_nonzero']=s.panel_counts.gt(0)
            mats.append(y); obs.append(s)
            print(ds,Path(path).name,len(s),'cells; nonzero',int(s.panel_nonzero.sum()),flush=True)
    obs=pd.concat(obs,ignore_index=True); x=sparse.vstack(mats,format='csr')
    require(len(obs)==x.shape[0]==10581 and obs.atlas_cell_uid.is_unique,'output identity mismatch')
    obs.to_csv(out/'sampled_cells_all.csv.gz',index=False)
    keep=obs.panel_nonzero.to_numpy()
    require(keep.any(),'no panel expression')
    obs=obs.loc[keep].copy().set_index('atlas_cell_uid',drop=False).rename_axis('benchmark_cell_index')
    var=panel.copy().set_index('gene_symbol_standardized',drop=False).rename_axis('benchmark_gene_index')
    var['gene_name']=var.gene_symbol_standardized
    a=ad.AnnData(X=x[keep],obs=obs,var=var)
    a.write_h5ad(out/'benchmark_counts.h5ad',compression='gzip')
    a.obs.to_csv(out/'benchmark_cells.csv.gz',index=False)
    dsrep=donor.to_frame().join(sampled.groupby(['dataset','dataset_donor_uid']).size().rename('sampled_cells')).join(obs.groupby(['dataset','dataset_donor_uid']).size().rename('retained_cells')).fillna(0).reset_index()
    dsrep.to_csv(out/'donor_sampling_audit.csv',index=False)
    obs.groupby(['dataset','disease','atlas_level2']).size().rename('n_cells').reset_index().to_csv(out/'benchmark_composition.csv',index=False)
    config={**cfg,'checkpoint_sha256':sha(model/'best_model.pt'),'panel_sha256':sha(panel_path),'counts_sha256':sha(out/'benchmark_counts.h5ad'),
            'seed':SEED,'donor_cap':100,'n_candidates':len(pool),'n_sampled':10581,'n_retained':len(obs),'n_genes':9219,
            'n_zero_panel_excluded':int((~keep).sum()),'n_over_1199_nonzero_genes':int(obs.panel_detected_genes.gt(1199).sum()),
            'policy':'same shared vocab panel and retained cells for every comparator; no biological conclusions'}
    (out/'prepare_parameters.json').write_text(json.dumps(config,indent=2))
    (out/'PREPARE_COMPLETE.txt').write_text('PASS_BENCHMARK_INPUT\n')
    print('Step18A prepare: PASS_BENCHMARK_INPUT',a.shape,flush=True)
def infer(base,out,mode,batch):
    import inspect
    import anndata as ad
    import torch
    from scgpt.tasks import embed_data
    from importlib.metadata import version
    require((out/'PREPARE_COMPLETE.txt').is_file(),'prepare incomplete')
    if mode=='full': require((out/'smoke'/'COMPLETE.txt').is_file(),'smoke must pass first')
    cfg=json.loads((out/'prepare_parameters.json').read_text())
    model=base/'models/scGPT_human'
    for f,k in [('vocab.json','vocab_sha256'),('args.json','args_sha256'),('best_model.pt','checkpoint_sha256')]:
        require(sha(model/f)==cfg[k],'checkpoint changed: '+f)
    require(sha(out/'benchmark_counts.h5ad')==cfg['counts_sha256'],'benchmark input changed')
    require(version('scgpt')=='0.2.5','unexpected scGPT version')
    require(torch.cuda.is_available(),'GPU not available')
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    a=ad.read_h5ad(out/'benchmark_counts.h5ad')
    require(a.shape==(cfg['n_retained'],9219) and a.obs_names.is_unique and a.obs_names.equals(pd.Index(a.obs.atlas_cell_uid)),'benchmark identity mismatch')
    if mode=='smoke':
        ix=a.obs.groupby('dataset',observed=True).head(8).index
        a=a[ix].copy()
    dest=out/mode; dest.mkdir(exist_ok=False)
    print('GPU:',torch.cuda.get_device_name(0),'scGPT:',version('scgpt'),'input:',a.shape,flush=True)
    print('embed_data signature:',inspect.signature(embed_data),flush=True)
    # Public inference API; X remains raw panel counts. No batch labels, training, or HVG selection.
    keys=a.obs_names.copy()
    result=embed_data(a,model,gene_col='gene_name',max_length=1200,batch_size=batch,device='cuda',
                      use_fast_transformer=False,return_new_adata=True,obs_to_save=['atlas_cell_uid'])
    require(result.obs_names.equals(keys) and result.obs.atlas_cell_uid.astype(str).tolist()==keys.tolist(),'embedding order mismatch')
    E=np.asarray(result.X)
    require(E.shape==(len(keys),512) and np.isfinite(E).all(),'invalid embedding output')
    require(np.allclose(np.linalg.norm(E,axis=1),1,atol=1e-4),'unexpected embedding norms')
    ad.AnnData(X=E.astype(np.float32),obs=a.obs.copy()).write_h5ad(dest/'scGPT_embeddings.h5ad',compression='gzip')
    a.obs[['atlas_cell_uid','dataset','dataset_donor_uid']].to_csv(dest/'embedding_cell_ids.csv.gz',index=False)
    report={'mode':mode,'n_cells':len(keys),'embedding_dim':512,'n_genes_panel':9219,'max_length':1200,
            'batch_size':batch,'seed':SEED,'version':version('scgpt'),'gpu':torch.cuda.get_device_name(0),
            'checkpoint_sha256':cfg['checkpoint_sha256'],'input_sha256':cfg['counts_sha256'],
            'cell_order_sha256':digest(keys),'status':'PASS_EMBEDDING'}
    (dest/'embedding_audit.json').write_text(json.dumps(report,indent=2))
    (dest/'COMPLETE.txt').write_text('PASS_EMBEDDING\n')
    print(mode,'PASS_EMBEDDING',E.shape,flush=True)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path); p.add_argument('mode',choices=['prepare','smoke','full'])
    p.add_argument('--out',type=Path); p.add_argument('--batch-size',type=int,default=8)
    a=p.parse_args()
    out=a.out or a.base/'final_results/Step18A_scGPT_five_v1'
    if a.mode=='prepare': prepare(a.base,out)
    else: infer(a.base,out,a.mode,a.batch_size)
if __name__=='__main__': main()
