"""Step19C: paired 4-cohort gene-panel sensitivity (same 9,081 cells).
Run only on Cayuga compute nodes. Uses existing Step18A and Step19A/B helpers.
Modes: prepare (CPU), smoke/full (GPU), evaluate (CPU).
Does not change source matrices, earlier outputs, or environment.
"""
import argparse, json, random, time, inspect
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
from scipy import sparse
from sklearn.preprocessing import normalize
from sklearn.metrics import silhouette_samples
from Step18A_scGPT_benchmark_cayuga import require, sha, digest, axis, read_rows
from Step19A_integration_benchmark_cayuga import MAP, nn, macro_sil
from Step19B_conditional_benchmark_cayuga import make_groups, biological_groups, cross_metrics

SEED=42
EXPECTED={'GSE214695':1800,'GSE231993':800,'GSE266546':2481,'GSE282122':4000}
PANELS={'narrow':9219,'wide':17053}
N=9081

def overlap_check(narrow,wide,small_names,large_names):
    ix=pd.Index(large_names).get_indexer(small_names)
    require((ix>=0).all() and len(np.unique(ix))==len(ix),'narrow panel is not a strict subset')
    require(narrow.shape==(wide.shape[0],len(ix)),'overlap shape mismatch')
    diff=sparse.csr_matrix(wide[:,ix])-sparse.csr_matrix(narrow)
    diff.eliminate_zeros()
    require(diff.nnz==0,'shared-gene count mismatch between paired panels')

def prepare(base,out):
    import anndata as ad
    src=base/'final_results/Step18A_scGPT_five_v1'
    d2=base/'metadata/Step17D2_gene_vocab_v1'
    model=base/'models/scGPT_human'
    require((src/'PREPARE_COMPLETE.txt').is_file() and (src/'full/COMPLETE.txt').is_file() and (d2/'COMPLETE.txt').is_file(),'incomplete prerequisite')
    cfg=json.loads((src/'prepare_parameters.json').read_text())
    for f,k in [('vocab.json','vocab_sha256'),('args.json','args_sha256'),('best_model.pt','checkpoint_sha256')]:
        require(sha(model/f)==cfg[k],'changed checkpoint: '+f)
    require(sha(src/'benchmark_counts.h5ad')==cfg['counts_sha256'],'changed original benchmark matrix')
    source=ad.read_h5ad(src/'benchmark_counts.h5ad')
    require(source.shape==(10581,9219) and source.obs_names.is_unique,'unexpected original matrix')
    a=source[source.obs.dataset.astype(str).isin(EXPECTED)].copy()
    del source
    require(a.shape==(N,9219) and a.obs.dataset.astype(str).value_counts().to_dict()==EXPECTED,'paired cell census mismatch')
    require(a.obs.atlas_cell_uid.astype(str).tolist()==a.obs_names.tolist(),'original cell UID mismatch')
    path=d2/'panels/colorectal_four_without_GSE125527_strict_panel_v1.csv.gz'
    panel=pd.read_csv(path,dtype=str,keep_default_na=False)
    panel=panel.loc[panel.in_checkpoint_vocab.eq('True')].reset_index(drop=True)
    sy=panel.gene_symbol_standardized; ens=panel.gene_id_ensembl_strict
    require(len(panel)==17053 and sy.is_unique and ens.is_unique,'wide panel invalid')
    vocab=json.loads((model/'vocab.json').read_text())
    require(sy.map(vocab).notna().all() and np.array_equal(sy.map(vocab).to_numpy(),panel.vocab_token_id.astype(int).to_numpy()),'wide token mismatch')
    narrow_var=a.var.reset_index(drop=True)
    bysym=panel.set_index('gene_symbol_standardized',verify_integrity=True)
    require(a.var_names.is_unique and a.var_names.isin(bysym.index).all(),'narrow features not all in wide panel')
    require(bysym.loc[a.var_names,'gene_id_ensembl_strict'].tolist()==narrow_var.gene_id_ensembl_strict.astype(str).tolist(),'shared Ensembl identity mismatch')
    fa=pd.read_csv(d2/'reports/IBD_Gene_File_Audit_v1.csv').set_index('path',verify_integrity=True)
    require(len(fa)==81 and fa.status.eq('PASS_EXACT_FEATURE_KEYS').all(),'incomplete feature audit')
    obs=a.obs.copy()
    obs['dataset']=obs.dataset.astype(str)
    obs['source_row']=pd.to_numeric(obs.source_row,errors='raise').astype(np.int64)
    mats=[]; keys=[]
    for ds,g in obs.groupby('dataset',sort=True):
        mp=pd.read_csv(d2/'feature_maps'/f'{ds}_strict_gene_map_v1.csv.gz',dtype=str,keep_default_na=False).set_index('gene_id_ensembl_strict',verify_integrity=True).loc[ens]
        require(mp.gene_symbol_standardized.tolist()==sy.tolist() and mp.gene_id_original.is_unique and mp.in_checkpoint_vocab.eq('True').all(),'feature map conflict: '+ds)
        for relative,t in g.groupby('source_h5ad',observed=True,sort=True):
            q=t.sort_values('source_row'); r=q.source_row.to_numpy()
            require(relative in fa.index and fa.loc[relative,'dataset']==ds,'unaudited source')
            require(q.source_row.is_unique and q.atlas_cell_uid.astype(str).eq(ds+'|'+relative+'|'+q.source_obs_index.astype(str)).all(),'locator conflict')
            with h5py.File(base/relative,'r',rdcc_nbytes=32*1024**2) as h:
                oi=axis(h,'obs'); vi=axis(h,'var'); x=h['X']
                require(oi.is_unique and vi.is_unique and digest(vi)==fa.loc[relative,'feature_order_sha256'],'source axis mismatch')
                require(np.array_equal(oi.take(r).to_numpy(),q.source_obs_index.astype(str).to_numpy()),'row identity mismatch')
                cols=vi.get_indexer(mp.gene_id_original)
                require((cols>=0).all(),'missing wide panel features')
                shape=tuple(x.shape) if isinstance(x,h5py.Dataset) else tuple(x.attrs['shape'])
                require(shape==(len(oi),len(vi))==(fa.loc[relative,'n_cells'],fa.loc[relative,'n_genes']),'source shape mismatch')
                y=read_rows(x,r,cols)
            mats.append(y); keys.extend(q.index.tolist())
            print(ds,Path(relative).name,len(q),'cells',flush=True)
    key=pd.Index(keys); require(key.is_unique and len(key)==N,'wide cell IDs not unique')
    take=key.get_indexer(a.obs_names)
    require((take>=0).all(),'wide panel missing original cells')
    wide=sparse.vstack(mats,format='csr')[take]
    narrow=sparse.csr_matrix(a.X)
    overlap_check(narrow,wide,a.var_names,sy)
    print('Paired shared-gene counts: EXACT MATCH',flush=True)
    out.mkdir(parents=True,exist_ok=False)
    var=panel.copy().set_index('gene_symbol_standardized',drop=False).rename_axis('benchmark_gene_index')
    var['gene_name']=var.gene_symbol_standardized
    cfgs={}
    for name,x,vv in [('narrow',narrow,a.var.copy()),('wide',wide,var)]:
        dest=out/name; dest.mkdir()
        require(x.shape==(N,PANELS[name]) and (np.asarray(x.sum(axis=1)).ravel()>0).all(),'invalid paired input')
        metadata=a.obs.copy()
        metadata['panel_counts']=np.asarray(x.sum(axis=1)).ravel()
        metadata['panel_detected_genes']=x.getnnz(axis=1)
        ad.AnnData(X=x,obs=metadata,var=vv).write_h5ad(dest/'counts.h5ad',compression='gzip')
        cfgs[name]={'n_genes':x.shape[1],'counts_sha256':sha(dest/'counts.h5ad'),
                    'n_over_1199_detected':int((x.getnnz(axis=1)>1199).sum()),
                    'median_detected':float(np.median(x.getnnz(axis=1)))}
    cfg={'original_input_sha256':cfg['counts_sha256'],'checkpoint_sha256':cfg['checkpoint_sha256'],
         'vocab_sha256':cfg['vocab_sha256'],'args_sha256':cfg['args_sha256'],
         'cell_order_sha256':digest(a.obs_names),'n_cells':N,'n_donors':int(a.obs.dataset_donor_uid.nunique()),
         'panels':cfgs,'seed':SEED,'wide_panel_sha256':sha(path),
         'policy':'same four-cohort cells, exact shared-count equality, no resampling; both panels refit separately'}
    (out/'prepare.json').write_text(json.dumps(cfg,indent=2))
    (out/'PREPARE_COMPLETE.txt').write_text('PASS_PAIRED_PANEL_INPUT\n')
    print(json.dumps(cfg,indent=2))
    print('Step19C prepare: PASS_PAIRED_PANEL_INPUT',flush=True)

def infer(base,out,mode,batch):
    import anndata as ad
    import torch
    from scgpt.tasks import embed_data
    from importlib.metadata import version
    require((out/'PREPARE_COMPLETE.txt').is_file(),'prepare incomplete')
    cfg=json.loads((out/'prepare.json').read_text())
    model=base/'models/scGPT_human'
    for f,k in [('vocab.json','vocab_sha256'),('args.json','args_sha256'),('best_model.pt','checkpoint_sha256')]:
        require(sha(model/f)==cfg[k],'checkpoint changed')
    require(torch.cuda.is_available() and version('scgpt')=='0.2.5','unexpected GPU/scGPT environment')
    for name,ng in PANELS.items():
        dest=out/name
        if mode=='full': require((dest/'smoke/COMPLETE.txt').is_file(),'smoke must pass: '+name)
        run=dest/mode
        # A completed panel may be reused on retry, with hash and metadata checked during evaluate.
        if (run/'COMPLETE.txt').is_file():
            print(name,mode,'already complete; preserving',flush=True); continue
        require(not run.exists(),f'partial output {run}; inspect and rename it before retry')
        require(sha(dest/'counts.h5ad')==cfg['panels'][name]['counts_sha256'],'counts changed')
        a=ad.read_h5ad(dest/'counts.h5ad')
        require(a.shape==(N,ng) and digest(a.obs_names)==cfg['cell_order_sha256'],'input identity mismatch')
        if mode=='smoke': a=a[a.obs.groupby('dataset',observed=True).head(8).index].copy()
        random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
        run.mkdir()
        keys=a.obs_names.copy()
        res=embed_data(a,model,gene_col='gene_name',max_length=1200,batch_size=batch,device='cuda',use_fast_transformer=False,return_new_adata=True,obs_to_save=['atlas_cell_uid'])
        E=np.asarray(res.X,dtype=np.float32)
        require(res.obs_names.equals(keys) and res.obs.atlas_cell_uid.astype(str).tolist()==keys.tolist(),'embedding identity mismatch')
        require(E.shape==(len(keys),512) and np.isfinite(E).all() and np.allclose(np.linalg.norm(E,axis=1),1,atol=1e-4),'invalid embeddings')
        ad.AnnData(X=E,obs=a.obs.copy()).write_h5ad(run/'embeddings.h5ad',compression='gzip')
        info={'mode':mode,'n_cells':len(keys),'n_genes':ng,'seed':SEED,'batch_size':batch,'max_length':1200,
              'cell_order_sha256':digest(keys),'input_sha256':cfg['panels'][name]['counts_sha256'],
              'checkpoint_sha256':cfg['checkpoint_sha256'],'embedding_sha256':sha(run/'embeddings.h5ad')}
        (run/'audit.json').write_text(json.dumps(info,indent=2))
        (run/'COMPLETE.txt').write_text('PASS_EMBEDDING\n')
        print(name,mode,'PASS_EMBEDDING',E.shape,flush=True)

def evaluate(out):
    import anndata as ad
    import scanpy as sc
    import harmonypy as hm
    from importlib.metadata import version
    cfg=json.loads((out/'prepare.json').read_text())
    require((out/'PREPARE_COMPLETE.txt').is_file(),'prepare incomplete')
    reports=out/'reports'; require(not reports.exists(),'reports exist; preserve before retry')
    rows=[]; conditional=[]; biology=[]; support=[]
    ref=None
    for name,ng in PANELS.items():
        dest=out/name; run=dest/'full'
        require((run/'COMPLETE.txt').is_file(),'full inference incomplete: '+name)
        audit=json.loads((run/'audit.json').read_text())
        require(audit['cell_order_sha256']==cfg['cell_order_sha256'] and audit['checkpoint_sha256']==cfg['checkpoint_sha256'],'inference provenance mismatch')
        require(sha(dest/'counts.h5ad')==audit['input_sha256']==cfg['panels'][name]['counts_sha256'] and sha(run/'embeddings.h5ad')==audit['embedding_sha256'],'input/output hash mismatch')
        a=ad.read_h5ad(dest/'counts.h5ad'); e=ad.read_h5ad(run/'embeddings.h5ad')
        require(a.shape==(N,ng) and e.shape==(N,512) and a.obs_names.equals(e.obs_names) and digest(a.obs_names)==cfg['cell_order_sha256'],'paired identity mismatch')
        fields=['atlas_cell_uid','dataset','dataset_donor_uid','disease','atlas_level2','intestinal_region','timepoint']
        obs=a.obs[fields].astype(str).reset_index(drop=True)
        require(obs.equals(e.obs[fields].astype(str).reset_index(drop=True)),'embedding metadata differed')
        obs['benchmark_broad']=obs.atlas_level2.map(MAP)
        require(obs.benchmark_broad.notna().all() and obs.dataset.value_counts().to_dict()==EXPECTED,'label/census mismatch')
        if ref is None: ref=obs.copy()
        else: require(obs.equals(ref),'paired metadata differed')
        a.X=sparse.csr_matrix(a.X,dtype=np.float32)
        sc.pp.normalize_total(a,target_sum=1e4); sc.pp.log1p(a)
        sc.pp.pca(a,n_comps=50,zero_center=True,svd_solver='arpack',random_state=SEED)
        P=np.asarray(a.obsm['X_pca'])
        kw={'random_state':SEED,'max_iter_harmony':20}
        if 'ncores' in inspect.signature(hm.run_harmony).parameters: kw['ncores']=4
        H=np.asarray(hm.run_harmony(P,obs[['dataset']].copy(),vars_use=['dataset'],**kw).Z_corr)
        if H.shape==P.T.shape: H=H.T
        require(H.shape==P.shape,'Harmony shape mismatch')
        groups=make_groups(obs,'benchmark_broad')+make_groups(obs,'atlas_level2')
        bio=list(biological_groups(obs))
        if name=='narrow':
            for field,key,g in groups:
                for ds,t in g.groupby('dataset'):
                    support.append(dict(label_field=field,cell_type=key[0],disease=key[1],region=key[2],dataset=ds,n_cells=len(t),n_donors=t.dataset_donor_uid.nunique()))
        for method,Z in [('PCA',P),('Harmony',H),('scGPT',np.asarray(e.X))]:
            require(np.isfinite(Z).all() and (np.linalg.norm(Z,axis=1)>0).all(),'invalid representation')
            z=normalize(Z.astype(np.float32))
            ix=nn(z); ds=obs.dataset.to_numpy(str); cross=(ds[ix]!=ds[:,None]).mean(axis=1)
            rows.append(dict(panel=name,n_genes=ng,method=method,n_cells=N,n_donors=obs.dataset_donor_uid.nunique(),
                 other_dataset_fraction=cross.mean(),donor_macro_other_dataset_fraction=pd.Series(cross).groupby(obs.dataset_donor_uid).mean().mean(),
                 broad_macro_asw=macro_sil(z,obs.benchmark_broad)))
            for field,key,g in groups:
                conditional.append(dict(panel=name,method=method,label_field=field,cell_type=key[0],disease=key[1],region=key[2],n_cells=len(g),n_datasets=g.dataset.nunique(),n_donors=g.dataset_donor_uid.nunique(),**cross_metrics(z[g.index],g)))
            for key,g in bio:
                labs=g.atlas_level2.to_numpy(str)
                sil=silhouette_samples(z[g.index],labs,metric='cosine')
                biology.append(dict(panel=name,method=method,dataset=key[0],disease=key[1],region=key[2],n_cells=len(g),n_donors=g.dataset_donor_uid.nunique(),CD4_CD8_macro_asw=pd.Series(sil).groupby(labs).mean().mean()))
            print(name,method,'evaluation PASS',flush=True)
    reports.mkdir()
    pd.DataFrame(rows).to_csv(reports/'IBD_Paired_Panel_Global_v1.csv',index=False)
    pd.DataFrame(conditional).to_csv(reports/'IBD_Paired_Panel_Region_v1.csv',index=False)
    pd.DataFrame(biology).to_csv(reports/'IBD_Paired_Panel_CD4_CD8_v1.csv',index=False)
    pd.DataFrame(support).to_csv(reports/'IBD_Paired_Panel_Support_v1.csv',index=False)
    (reports/'run_parameters.json').write_text(json.dumps({**cfg,'versions':{n:version(n) for n in ['scanpy','anndata','harmonypy','numpy','scipy','scikit-learn']},'metric':'cosine 30-NN; same Step19B strata; separate PCA/Harmony fits; no composite score','note':'panel sensitivity conditional on four cohorts; excludes GSE125527 in both arms; descriptive, no independent validation'},indent=2))
    (out/'COMPLETE.txt').write_text('PASS_PAIRED_PANEL_SENSITIVITY\n')
    print(pd.DataFrame(rows).to_string(index=False))
    print('Step19C: PASS_PAIRED_PANEL_SENSITIVITY',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('base',type=Path)
    ap.add_argument('mode',choices=['prepare','smoke','full','evaluate'])
    ap.add_argument('--batch-size',type=int,default=8)
    args=ap.parse_args()
    out=args.base/'final_results/Step19C_paired_panels_v1'
    if args.mode=='prepare': prepare(args.base,out)
    elif args.mode=='evaluate': evaluate(out)
    else: infer(args.base,out,args.mode,args.batch_size)

if __name__=='__main__': main()
