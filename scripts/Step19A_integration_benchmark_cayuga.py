"""Exploratory same-cell PCA/Harmony/scGPT comparison. Run on a Slurm CPU node.
Input: completed Step18A outputs. Never changes source files or environment.
"""
from pathlib import Path
import sys, json, hashlib, time, inspect
from importlib.metadata import version
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.neighbors import NearestNeighbors, KNeighborsTransformer
from sklearn.preprocessing import normalize
from sklearn.metrics import silhouette_samples, adjusted_rand_score, normalized_mutual_info_score

SEED=42
K=30
EXPECTED={'GSE125527':1500,'GSE214695':1800,'GSE231993':800,'GSE266546':2481,'GSE282122':4000}
MAP={'T cell':'T cell','CD4 T cell':'T cell','CD8 T cell':'T cell','Gamma delta T cell':'T cell','MAIT cell':'T cell','NK cell':'NK cell','Innate lymphoid cell':'Innate lymphoid cell'}

def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024**2),b''): h.update(b)
    return h.hexdigest()
def digest(v):
    return hashlib.sha256(json.dumps(list(v),ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
class CSRNeighborsTransformer(KNeighborsTransformer):
    def fit_transform(self,X,y=None):
        return sparse.csr_matrix(super().fit_transform(X,y))

def nn(z,k=K):
    return NearestNeighbors(n_neighbors=min(k,len(z)-1),metric='cosine',algorithm='brute',n_jobs=4).fit(z).kneighbors(return_distance=False)
def simpson(c,idx):
    codes=np.unique(c,return_inverse=True)[1]
    p=np.stack([(codes[idx]==j).mean(axis=1) for j in np.unique(codes)],axis=1)
    return 1/(p*p).sum(axis=1)
def macro_sil(z,labels):
    lab=np.asarray(labels,dtype=str)
    if len(np.unique(lab))<2 or len(lab)<=len(np.unique(lab)): return np.nan
    v=silhouette_samples(z,lab,metric='cosine')
    return float(pd.Series(v).groupby(lab).mean().mean())
def connectivity(inds,labels):
    n,k=inds.shape
    g=sparse.csr_matrix((np.ones(n*k),(np.repeat(np.arange(n),k),inds.ravel())),shape=(n,n)); g=g.maximum(g.T)
    vals=[]
    for label in sorted(set(labels)):
        ix=np.flatnonzero(labels==label)
        if len(ix)<2: continue
        _,c=connected_components(g[ix][:,ix],directed=False)
        vals.append(np.bincount(c).max()/len(ix))
    return float(np.mean(vals)) if vals else np.nan

def strata(obs):
    # Compare dataset mixing only when >=2 cohorts each have >=20 cells and >=2 donors.
    # Exact region and treatment are NOT controlled here; descriptive only.
    result=[]
    for (typ,dis),g in obs.groupby(['benchmark_broad','disease'],observed=True,sort=True):
        support=g.groupby('dataset',observed=True).agg(n=('atlas_cell_uid','size'),donors=('dataset_donor_uid','nunique'))
        good=support.index[(support.n>=20)&(support.donors>=2)]
        q=g[g.dataset.isin(good)]
        if len(good)>=2: result.append((str(typ),str(dis),q.index.to_numpy(dtype=int)))
    return result

def metrics(z,obs,cl,groups):
    ds=obs.dataset.to_numpy(str); donor=obs.dataset_donor_uid.to_numpy(str); broad=obs.benchmark_broad.to_numpy(str)
    fine=obs.atlas_level2.to_numpy(str)
    ix=nn(z); cross=(ds[ix]!=ds[:,None]).mean(axis=1)
    dmean=pd.DataFrame({'v':cross,'donor':donor}).groupby('donor').v.mean().mean()
    # Fine label metrics only on cohorts that have both CD4 and CD8 labels, and explicit CD4/CD8 cells.
    support=obs.groupby(['dataset','atlas_level2'],observed=True).size().unstack(fill_value=0)
    eligible=support.index[(support.get('CD4 T cell',0)>=20)&(support.get('CD8 T cell',0)>=20)] if {'CD4 T cell','CD8 T cell'}<=set(support.columns) else []
    fmask=obs.dataset.isin(eligible).to_numpy()&np.isin(fine,['CD4 T cell','CD8 T cell'])
    result={'other_dataset_neighbor_fraction':float(cross.mean()),'donor_macro_other_dataset_fraction':float(dmean),
            'knn_inverse_simpson_dataset':float(simpson(ds,ix).mean()),'knn_inverse_simpson_broad':float(simpson(broad,ix).mean()),
            'broad_label_macro_asw_raw':macro_sil(z,broad),'broad_graph_connectivity':connectivity(ix,broad),
            'broad_cluster_ARI':adjusted_rand_score(broad,cl),'broad_cluster_NMI':normalized_mutual_info_score(broad,cl),
            'CD4_CD8_macro_asw_raw':macro_sil(z[fmask],fine[fmask]) if fmask.sum()>2 else np.nan,
            'CD4_CD8_n_cells':int(fmask.sum()),'CD4_CD8_n_datasets':len(eligible),'n_clusters':len(np.unique(cl))}
    rows=[]
    for typ,dis,r in groups:
        a=ds[r]; q=z[r]; d=donor[r]; ni=nn(q)
        mix=(a[ni]!=a[:,None]).mean(axis=1)
        # Exact finite-pool random neighbor expectation, excluding self.
        counts=pd.Series(a).value_counts().to_numpy(); n=len(a)
        null=1-(counts*(counts-1)).sum()/(n*(n-1))
        bs=silhouette_samples(q,a,metric='cosine')
        rows.append({'broad_label':typ,'disease':dis,'n_cells':n,'n_datasets':len(counts),'n_donors':len(set(d)),
                     'other_dataset_fraction':mix.mean(),'random_pool_expected_fraction':null,
                     'mixing_ratio_to_random_pool':mix.mean()/null,
                     'batch_asw_macro_1_minus_abs':pd.Series(1-np.abs(bs)).groupby(a).mean().mean(),
                     'knn_inverse_simpson_dataset':simpson(a,ni).mean()})
    result['n_supported_strata']=len(rows)
    result['stratum_macro_batch_asw']=float(np.mean([r['batch_asw_macro_1_minus_abs'] for r in rows])) if rows else np.nan
    result['stratum_macro_mixing_ratio']=float(np.mean([r['mixing_ratio_to_random_pool'] for r in rows])) if rows else np.nan
    return result,rows

def main(base):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import anndata as ad
    import scanpy as sc
    import harmonypy as hm
    src=base/'final_results/Step18A_scGPT_five_v1'; out=base/'final_results/Step19A_benchmark_v1'
    require(not out.exists(),f'Output exists: {out}; preserve it and inspect before rerun')
    require((src/'PREPARE_COMPLETE.txt').is_file() and (src/'full/COMPLETE.txt').is_file(),'Step18A incomplete')
    prep=json.loads((src/'prepare_parameters.json').read_text()); audit=json.loads((src/'full/embedding_audit.json').read_text())
    p=src/'benchmark_counts.h5ad'; ep=src/'full/scGPT_embeddings.h5ad'
    require(sha(p)==prep['counts_sha256']==audit['input_sha256'] and prep['checkpoint_sha256']==audit['checkpoint_sha256'],'Input provenance mismatch')
    a=ad.read_h5ad(p); e=ad.read_h5ad(ep)
    require(a.shape==(10581,9219) and e.shape==(10581,512),'unexpected dimensions')
    require(a.obs_names.is_unique and a.obs_names.equals(e.obs_names) and digest(a.obs_names)==audit['cell_order_sha256'],'embedding identity mismatch')
    require(a.obs.atlas_cell_uid.astype(str).tolist()==a.obs_names.tolist(),'cell IDs mismatch')
    for col in ['dataset','dataset_donor_uid','atlas_level2','disease']:
        require(a.obs[col].astype(str).tolist()==e.obs[col].astype(str).tolist(),f'embedding metadata mismatch {col}')
    obs=a.obs.copy().reset_index(drop=True)
    for c in ['dataset','dataset_donor_uid','disease','atlas_level2','intestinal_region','timepoint']:
        obs[c]=obs[c].astype(str)
    require(obs.dataset.value_counts().to_dict()==EXPECTED and obs.dataset_donor_uid.nunique()==151,'cohort census changed')
    obs['benchmark_broad']=obs.atlas_level2.map(MAP)
    require(obs.benchmark_broad.notna().all(),'Unmapped TNK label; inspect before evaluating')
    require(a.var_names.is_unique,'duplicate features')
    x=sparse.csr_matrix(a.X); require(np.isfinite(x.data).all() and (x.data>=0).all() and np.equal(x.data,np.rint(x.data)).all(),'invalid count matrix')
    E=np.asarray(e.X,dtype=np.float32); require(np.isfinite(E).all() and np.allclose(np.linalg.norm(E,axis=1),1,atol=1e-4),'invalid scGPT embedding')
    print('Input identity and count checks: PASS',flush=True)
    out.mkdir(parents=True); reports=out/'reports'; reports.mkdir()
    timings={}; start=time.perf_counter()
    # All 9,219 starting genes; no additional HVG filter. Centered PCA, no gene scaling.
    a.X=x.astype(np.float32); sc.pp.normalize_total(a,target_sum=1e4); sc.pp.log1p(a)
    sc.pp.pca(a,n_comps=50,zero_center=True,svd_solver='arpack',random_state=SEED)
    P=np.asarray(a.obsm['X_pca']); timings['PCA']=time.perf_counter()-start
    start=time.perf_counter()
    kw={'random_state':SEED,'max_iter_harmony':20}
    if 'ncores' in inspect.signature(hm.run_harmony).parameters: kw['ncores']=4
    h=hm.run_harmony(P,obs[['dataset']].copy(),vars_use=['dataset'],**kw)
    H=np.asarray(h.Z_corr)
    if H.shape==P.T.shape: H=H.T
    require(H.shape==P.shape and np.isfinite(H).all(),'Harmony output shape or values invalid')
    timings['Harmony_after_PCA']=time.perf_counter()-start
    groups=strata(obs)
    stats=[]; detail=[]; frames=[]
    for name,Z in [('PCA',P),('Harmony',H),('scGPT',E)]:
        print('Evaluating',name,Z.shape,flush=True)
        require(np.isfinite(Z).all() and (np.linalg.norm(Z,axis=1)>0).all(),'invalid representation')
        z=normalize(Z.astype(np.float32)); b=ad.AnnData(X=z,obs=a.obs.copy())
        sc.pp.neighbors(b,n_neighbors=K+1,use_rep='X',metric='cosine',transformer=CSRNeighborsTransformer(n_neighbors=K+1,mode='distance',algorithm='brute',metric='cosine',n_jobs=4),random_state=SEED)
        sc.tl.leiden(b,flavor='igraph',directed=False,n_iterations=2,resolution=0.6,random_state=SEED)
        sc.tl.umap(b,random_state=SEED)
        coords=np.asarray(b.obsm['X_umap']); require(np.isfinite(coords).all(),'invalid UMAP')
        cl=b.obs.leiden.astype(str).to_numpy()
        record,rows=metrics(z,obs,cl,groups); stats.append({'method':name,'embedding_dim':Z.shape[1],**record}); detail.extend({'method':name,**r} for r in rows)
        f=obs[['atlas_cell_uid','dataset','dataset_donor_uid','disease','atlas_level2','benchmark_broad','intestinal_region','timepoint']].copy()
        f['method']=name; f['UMAP1']=coords[:,0]; f['UMAP2']=coords[:,1]; f['cluster']=cl; frames.append(f)
        np.save(out/f'{name}_representation.npy',Z,allow_pickle=False)
    pd.DataFrame(stats).to_csv(reports/'IBD_Integration_Metrics_v1.csv',index=False)
    pd.DataFrame(detail).to_csv(reports/'IBD_Integration_Strata_v1.csv',index=False)
    allcoords=pd.concat(frames,ignore_index=True); allcoords.to_csv(reports/'IBD_Benchmark_UMAP_Cells_v1.csv.gz',index=False)
    obs.groupby(['dataset','disease','intestinal_region','atlas_level2'],observed=True).agg(n_cells=('atlas_cell_uid','size'),n_donors=('dataset_donor_uid','nunique')).reset_index().to_csv(reports/'IBD_Benchmark_Label_Support_v1.csv',index=False)
    for field in ['dataset','benchmark_broad','atlas_level2','disease']:
        fig,axs=plt.subplots(1,3,figsize=(15,5))
        labels=sorted(allcoords[field].unique()); cmap=plt.get_cmap('tab20'); handles=[]
        for ax,(name,f) in zip(axs,[(n,allcoords[allcoords.method.eq(n)]) for n in ['PCA','Harmony','scGPT']]):
            for j,label in enumerate(labels):
                q=f[f[field].eq(label)]; hnd=ax.scatter(q.UMAP1,q.UMAP2,s=3,alpha=.65,color=cmap(j%20),label=label,rasterized=True)
                if ax is axs[0]: handles.append(hnd)
            ax.set(title=name,xlabel='UMAP 1',ylabel='UMAP 2'); ax.set_xticks([]); ax.set_yticks([])
        fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.99),ncol=min(len(labels),5),fontsize=8)
        fig.tight_layout(rect=(0,0,1,.84))
        fig.savefig(reports/f'UMAP_by_{field}.png',dpi=180); plt.close(fig)
    params={'versions':{k:version(k) for k in ['scanpy','anndata','harmonypy','scikit-learn','numpy','scipy','igraph','umap-learn','matplotlib']},'input_sha256':sha(p),'embedding_sha256':sha(ep),'cell_order_sha256':digest(a.obs_names),'seed':SEED,'n_cells':len(obs),'n_genes':a.n_vars,'n_pcs':50,'pca_normalization':'library size 10000 over common panel, log1p, centered, no scaling or HVG filtering','harmony_batch':'dataset','harmony_kwargs':kw,'metric':'cosine all methods; exact descriptive 30-NN metrics; scanpy 31-neighbor graph includes self','leiden_resolution':0.6,'timings_seconds':timings,'note':'exploratory custom metrics, not official scIB LISI or composite score; reference labels provisional; within broad label and disease strata only, region/treatment confounding remains; timings exclude scGPT GPU inference and cannot compare compute performance directly'}
    (reports/'run_parameters.json').write_text(json.dumps(params,indent=2))
    (out/'COMPLETE.txt').write_text('PASS_EXPLORATORY_BENCHMARK\n')
    print(pd.DataFrame(stats).to_string(index=False),flush=True)
    print('Step19A: PASS_EXPLORATORY_BENCHMARK',flush=True)
    print('Reports:',reports,flush=True)

if __name__=='__main__':
    main(Path(sys.argv[1]))
