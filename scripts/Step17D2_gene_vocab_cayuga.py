"""Step17D2: exact feature index and checkpoint vocabulary audit (no RNA values read).
Usage: python Step17D2_gene_vocab_cayuga.py /path/to/IBD [new_output_dir]
"""
from pathlib import Path
import hashlib
import json
import sys
import pandas as pd
import numpy as np
import h5py
from anndata.io import read_elem

EXPECTED = {'GSE125527':17643,'GSE214695':12121,'GSE231993':12930,'GSE266546':4065,'GSE282122':88923}
NFILES={'GSE125527':1,'GSE134809':31,'GSE157477':11,'GSE190564':16,'GSE214695':18,'GSE231993':1,'GSE266546':1,'GSE282122':1,'GSE284775':1}

def require(ok,msg):
    if not ok: raise ValueError(msg)

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def ordered_digest(values):
    return hashlib.sha256(json.dumps(list(values),ensure_ascii=False,separators=(',',':')).encode()).hexdigest()

def align_index(index,cw):
    ix=pd.Index(index.astype(str))
    require(ix.is_unique and (ix!='').all(),'duplicate/empty source feature index')
    ref=cw.set_index('gene_id_original',verify_integrity=True)
    missing=ref.index.difference(ix)
    extra=ix.difference(ref.index)
    require(len(missing)==0 and len(extra)==0,
            f'feature index differs: missing={len(missing)} {list(missing[:5])}; extra={len(extra)} {list(extra[:5])}')
    return ref.loc[ix].rename_axis('gene_id_original').reset_index()

def norm_ens(s):
    return pd.Series(s,dtype=str).str.replace(r'^(ENSG[0-9]+)\.[0-9]+$',r'\1',regex=True)

def read_var(path):
    with h5py.File(path,'r') as h:
        var=h['var']
        # Selected HDF5 axis metadata only; X shape from metadata, not expression.
        name=var.attrs['_index']
        if isinstance(name,bytes): name=name.decode()
        index=pd.Index(read_elem(var[name])).astype(str)
        x=h['X']
        shape=tuple(x.shape) if isinstance(x,h5py.Dataset) else tuple(x.attrs['shape'])
        ids={}
        for k in ('gene_id','gene_ids','ensembl_id','gene_id_author','gene_symbol','gene_symbols'):
            if k in var and k!=name:
                ids[k]=pd.Series(read_elem(var[k])).astype(str)
        return index,shape,ids

def strict_table(t,vocab):
    z=t[t.strict_eligible.eq('True')].copy()
    require(z.gene_id_ensembl_strict.str.fullmatch(r'ENSG[0-9]+').all(),'invalid strict Ensembl id')
    require(z.gene_symbol_standardized.ne('').all(),'empty strict gene symbol')
    require(z.gene_id_ensembl_strict.is_unique and z.gene_symbol_standardized.is_unique,'duplicate eligible targets')
    z['in_checkpoint_vocab']=z.gene_symbol_standardized.isin(vocab)
    z['vocab_token_id']=z.gene_symbol_standardized.map(vocab).astype('Int64')
    return z

def common(tables,cohorts):
    pairs=[set(zip(tables[ds].gene_id_ensembl_strict,tables[ds].gene_symbol_standardized)) for ds in cohorts]
    return sorted(set.intersection(*pairs))

def test():
    c=pd.DataFrame({'gene_id_original':['a','b'],'gene_id_ensembl_strict':['ENSG1','ENSG2'],
                  'gene_symbol_standardized':['A','B'],'strict_eligible':['True','True']})
    assert align_index(pd.Index(['b','a']),c).gene_id_original.tolist()==['b','a']
    for ix in [['a','c'],['a','a']]:
        try: align_index(pd.Index(ix),c)
        except ValueError: pass
        else: raise AssertionError('incorrect index accepted')
    t=strict_table(c,{'A':0,'<pad>':1})
    assert t.in_checkpoint_vocab.tolist()==[True,False] and t.vocab_token_id.iloc[0]==0
    assert common({'x':t,'y':t.iloc[:1]},['x','y'])==[('ENSG1','A')]
    print('Synthetic exact feature/vocab matching: PASS',flush=True)

def main():
    test()
    base=Path(sys.argv[1]).resolve()
    out=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else base/'metadata/Step17D2_gene_vocab_v1'
    root=base/'metadata/Step17D1_harmonized_v1'
    cross=base/'metadata/harmonization/IBD_Gene_Crosswalk_HGNC_v2.csv.gz'
    model=base/'models/scGPT_human'
    require((root/'COMPLETE.txt').is_file(),'Step17D1 completion marker missing')
    for q in ('vocab.json','args.json','best_model.pt'):
        require((model/q).is_file() and (model/q).stat().st_size>0,f'model file missing: {q}')
    vocab=json.loads((model/'vocab.json').read_text())
    require(isinstance(vocab,dict) and all(isinstance(k,str) and type(v) is int and v>=0 for k,v in vocab.items()),'unexpected vocab format')
    require(len(set(vocab.values()))==len(vocab),'duplicate vocabulary token IDs')
    require(all(k in vocab for k in ('<pad>','<cls>','<eoc>')),'missing expected scGPT special tokens')
    cfg=json.loads((model/'args.json').read_text())
    a=pd.read_csv(root/'reports/IBD_Harmonization_Cohort_Audit_v1.csv')
    require(a.status.eq('PASS_COARSE_DRAFT').all() and a.dataset.is_unique and set(a.dataset)==set(NFILES),'incomplete D1')
    require(a['all'].sum()==1600649 and a.set_index('dataset').screened_pool.to_dict()=={k:EXPECTED.get(k,0) for k in NFILES},'D1 population changed')
    fa=pd.read_csv(base/'metadata/Step17C_identity_v2/reports/IBD_Cell_Identity_File_Audit_v1.csv')
    require(len(fa)==81 and fa.path.is_unique and fa.status.eq('PASS_IDENTITY').all() and fa.groupby('dataset').size().to_dict()==NFILES,'incomplete file census')
    require(fa.groupby('dataset').n_cells.sum().to_dict()==a.set_index('dataset')['all'].to_dict(),'file census mismatch')
    cw=pd.read_csv(cross,dtype=str,keep_default_na=False)
    require(len(cw)==261289 and set(cw.dataset)==set(NFILES) and cw.strict_eligible.isin(['True','False']).all(),'unexpected crosswalk')
    require(cw.strict_eligible.eq('True').sum()==199630,'strict crosswalk count changed')
    tables={}
    refs={}
    for ds,t in cw.groupby('dataset',sort=True):
        require(t.feature_set_id.nunique()==1 and t.gene_id_original.is_unique,ds+': invalid feature reference')
        refs[ds]=t
        tables[ds]=strict_table(t,vocab)
    require(pd.concat(tables.values()).groupby('gene_id_ensembl_strict').gene_symbol_standardized.nunique().max()==1,'cross-cohort symbol disagreement')
    out.mkdir(parents=True,exist_ok=False)
    rep=out/'reports';rep.mkdir()
    mdir=out/'feature_maps';mdir.mkdir()
    pdir=out/'panels';pdir.mkdir()
    config={'crosswalk_sha256':sha(cross),'vocab_sha256':sha(model/'vocab.json'),'args_sha256':sha(model/'args.json'),
        'checkpoint_bytes':(model/'best_model.pt').stat().st_size,'vocab_entries':len(vocab),
        'embedding_size':cfg.get('embsize'),'policy':'Strict HGNC Ensembl + exact approved symbol in checkpoint; no historical alias rescue, no RNA read'}
    (rep/'run_parameters.json').write_text(json.dumps(config,indent=2))
    records=[]
    for r in fa.itertuples(index=False):
        rec={'dataset':r.dataset,'path':r.path,'n_cells':r.n_cells,'n_genes':r.n_genes}
        try:
            ix,shape,fields=read_var(base/r.path)
            require(shape==(r.n_cells,r.n_genes) and len(ix)==r.n_genes,'matrix shape changed')
            aligned=align_index(ix,refs[r.dataset])
            # TAURUS index uses symbols, so explicit author Ensembl IDs must also agree.
            if r.dataset=='GSE282122':
                require('gene_id' in fields,'TAURUS explicit gene_id missing')
                require(norm_ens(fields['gene_id']).equals(norm_ens(aligned.gene_id_author)),'TAURUS author Ensembl ID differs')
            # Native Ensembl index: optional explicit Ensembl fields may corroborate but not contradict.
            native=norm_ens(pd.Series(ix))
            for k in ('gene_id','gene_ids','ensembl_id','gene_id_author'):
                if k not in fields: continue
                got=norm_ens(fields[k])
                mask=native.str.fullmatch(r'ENSG[0-9]+') & got.str.fullmatch(r'ENSG[0-9]+')
                require(got[mask].equals(native[mask]),f'{k}: explicit native Ensembl disagreement')
            rec.update(status='PASS_EXACT_FEATURE_KEYS',feature_order_sha256=ordered_digest(ix),
                       same_order_as_crosswalk=ix.equals(pd.Index(refs[r.dataset].gene_id_original)),error='')
        except Exception as e:
            rec.update(status='REVIEW',error=str(e))
        records.append(rec)
        print(r.dataset,Path(r.path).name,rec['status'],rec.get('error',''),flush=True)
    files=pd.DataFrame(records)
    files.to_csv(rep/'IBD_Gene_File_Audit_v1.csv',index=False)
    rows=[]
    for ds,t in tables.items():
        fs=files[files.dataset.eq(ds)]
        ok=fs.status.eq('PASS_EXACT_FEATURE_KEYS').all()
        rows.append({'dataset':ds,'n_files':len(fs),'n_features':len(refs[ds]),'strict_features':len(t),
                     'strict_vocab_features':int(t.in_checkpoint_vocab.sum()),
                     'strict_not_in_vocab':int((~t.in_checkpoint_vocab).sum()),
                     'candidate_cells':EXPECTED.get(ds,0),
                     'status':'PASS_FEATURE_VOCAB_DRAFT' if ok else 'REVIEW'})
        if ok:
            t[['gene_id_original','gene_id_ensembl_strict','gene_symbol_standardized','in_checkpoint_vocab','vocab_token_id']].to_csv(mdir/f'{ds}_strict_gene_map_v1.csv.gz',index=False)
    cohort=pd.DataFrame(rows)
    cohort.to_csv(rep/'IBD_Gene_Vocab_Cohort_Audit_v1.csv',index=False)
    panels=[]
    for label,cohorts in [('all_nine',sorted(NFILES)),('colorectal_five',sorted(EXPECTED)),
                           ('colorectal_four_without_GSE125527',sorted(set(EXPECTED)-{'GSE125527'}))]:
        pairs=common(tables,cohorts)
        panel=pd.DataFrame(pairs,columns=['gene_id_ensembl_strict','gene_symbol_standardized'])
        panel['in_checkpoint_vocab']=panel.gene_symbol_standardized.isin(vocab)
        panel['vocab_token_id']=panel.gene_symbol_standardized.map(vocab).astype('Int64')
        ok=cohort[cohort.dataset.isin(cohorts)].status.eq('PASS_FEATURE_VOCAB_DRAFT').all()
        panels.append({'panel':label,'datasets':'|'.join(cohorts),'strict_shared_genes':len(panel),
                       'strict_shared_vocab_genes':int(panel.in_checkpoint_vocab.sum()),
                       'candidate_cells':sum(EXPECTED.get(ds,0) for ds in cohorts),
                       'status':'PASS_FEATURE_VOCAB_DRAFT' if ok else 'REVIEW'})
        if ok: panel.to_csv(pdir/f'{label}_strict_panel_v1.csv.gz',index=False)
    panel_report=pd.DataFrame(panels)
    panel_report.to_csv(rep/'IBD_Shared_Model_Panel_Audit_v1.csv',index=False)
    print(cohort.to_string(index=False),flush=True)
    print(panel_report.to_string(index=False),flush=True)
    require(cohort.status.eq('PASS_FEATURE_VOCAB_DRAFT').all(),'REVIEW: inspect feature mismatch; no complete gene audit')
    (out/'COMPLETE.txt').write_text('PASS_FEATURE_VOCAB_DRAFT; no count-value audit, inference, final QC or biological label validation.\n')
    print('Step17D2: PASS_FEATURE_VOCAB_DRAFT. Reports:',rep,flush=True)
if __name__=='__main__': main()
