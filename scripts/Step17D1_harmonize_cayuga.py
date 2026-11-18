"""Step17D1: metadata-only coarse harmonization, QC screen, benchmark planning.
Usage: python Step17D1_harmonize_cayuga.py /path/to/IBD [NEW_OUTPUT_DIR]
Never reads RNA counts, never changes Step17C or source h5ad. Level 3 remains unharmonized.
"""
from pathlib import Path
from collections import Counter
import sys
import numpy as np
import pandas as pd

EXPECTED={'GSE125527':68627,'GSE134809':124632,'GSE157477':60110,'GSE190564':58525,
          'GSE214695':46698,'GSE231993':48884,'GSE266546':202013,'GSE282122':987743,'GSE284775':3417}
COLON={'Rectum','Descending colon','Ascending colon','Transverse colon','Sigmoid colon','Colon unspecified'}
FLAGSETS={'GSE157477':(60009,101),'GSE190564':(45333,13192),'GSE214695':(39399,7299),'GSE284775':(2752,665)}
UNK={'','unknown','unresolved','nan','none','<na>','na','n/a','not available'}
LIN_ALIAS={'Glial':'Neural','Mesenchymal':'Stromal','Vascular':'Endothelial'}
def require(ok,msg):
    if not ok: raise ValueError(msg)
def flags(s):
    z=s.str.strip().str.lower()
    require(z.isin(UNK|{'true','false','1','0','1.0','0.0'}).all(),'Unexpected QC flag value')
    return z.map({'true':'pass','1':'pass','1.0':'pass','false':'fail','0':'fail','0.0':'fail'}).fillna('not_recorded')
def harmonize(d,ds,cw):
    # Preserve source columns; add a separate versioned coarse vocabulary.
    old1=d.cell_type_level1.copy()
    oldlin=d.cell_lineage.replace(LIN_ALIAS)
    old2=d.cell_type_level2.copy()
    field='cell_type_broad_v1' if ds=='GSE231993' else 'cell_type_level2'
    mp=cw[cw.input_field.eq(field)].set_index('input_label',verify_integrity=True)
    key=d[field]
    require(key.isin(mp.index).all(),f'{ds}: unmapped label(s) {key[~key.isin(mp.index)].unique().tolist()}')
    mapped=mp.loc[key].reset_index(drop=True)
    mapped.index=d.index
    if ds=='GSE231993':
        require((old1.eq('Unresolved') & old2.eq('Unresolved')).all(),'GSE231993: unexpected existing harmonized label')
        for k in ('atlas_level1','atlas_lineage','atlas_level2'):d[k]=mapped[k]
        d['atlas_mapping_basis']='existing_broad_label_provisional'
    else:
        resolved=old2.ne('Unresolved')
        bad=resolved & old1.ne('Unresolved') & old1.ne(mapped.atlas_level1)
        require(not bad.any(),f'{ds}: level1/level2 conflict: '+str(d.loc[bad,['cell_type_level1','cell_type_level2']].drop_duplicates().to_dict('records')))
        bad=resolved & oldlin.ne('Unresolved') & oldlin.ne(mapped.atlas_lineage)
        require(not bad.any(),f'{ds}: lineage/level2 conflict: '+str(d.loc[bad,['cell_lineage','cell_type_level2']].drop_duplicates().to_dict('records')))
        d['atlas_level1']=mapped.atlas_level1.where(resolved,old1)
        d['atlas_lineage']=mapped.atlas_lineage.where(resolved,oldlin)
        d['atlas_level2']=mapped.atlas_level2
        d['atlas_mapping_basis']='existing_level2_exact_vocabulary'
        d.loc[~resolved,'atlas_mapping_basis']='existing_broad_identity_only_or_unresolved'
    d['atlas_subtype_source_label']=d.cell_type_level3
    d['atlas_subtype_validation']='not_harmonized'
    d['atlas_annotation_stage']='provisional_coarse_vocabulary'
    # Keep the original QC and annotation eligibility flags, not interchangeable.
    p=flags(d.qc_pass_provisional)
    q=flags(d.primary_candidate)
    if ds=='GSE190564':
        require(p.eq(q).all(),'GSE190564: RNA QC flag disagreement')
    d['atlas_source_qc_flag']=p
    d['atlas_source_qc_context']=np.select(
        [p.eq('pass'),p.eq('fail')],
        ['previous_provisional_pass','previous_provisional_fail'],
        default={'GSE134809':'previous_filtered_matrix','GSE282122':'author_filtered_matrix'}.get(ds,'no_explicit_cell_qc_flag'))
    counts,genes,mt=[pd.to_numeric(d[k],errors='coerce') for k in ('total_counts','n_genes_by_counts','pct_counts_mt')]
    valid=np.isfinite(counts)&np.isfinite(genes)&np.isfinite(mt)&counts.ge(0)&genes.ge(0)&genes.le(counts)&mt.between(0,100)
    d['atlas_stored_metric_screen25']=np.select([~valid,valid&counts.ge(500)&genes.ge(200)&mt.lt(25)],['not_assessable','pass'],default='fail')
    d['atlas_screen_note']='stored_metrics_only_not_uniform_count_recalculation_or_final_QC'
    d['atlas_region_group']=np.select(
        [d.tissue.eq('Gut mucosa')&d.intestinal_region.isin(COLON),
         d.tissue.eq('Gut mucosa')&d.intestinal_region.isin({'Ileum','Terminal ileum'}),
         d.tissue.eq('Peripheral blood'),d.tissue.eq('Mesenteric lymph node')],
        ['Colorectal','Ileum','PBMC','MLN'],default='Other_or_unknown')
    d['atlas_study_branch']=np.select(
        [d.dataset.eq('GSE190564'),d.dataset.eq('GSE282122'),d.tissue.eq('Mesenteric lymph node'),
         d.tissue.eq('Peripheral blood')],['CPI_study','TAURUS_anti_TNF_study','MLN_study','PBMC_study'],default='Conventional_IBD_study')
    # Exploratory pool only; no inference that unknown treatment/timepoint means untreated/baseline.
    eligible_time=(d.timepoint.ne('Follow-up') if ds=='GSE282122' else pd.Series(True,index=d.index))
    if ds=='GSE282122':
        eligible_time=d.timepoint.eq('Baseline') | (d.disease.eq('Healthy') & d.timepoint.eq('Not applicable'))
    pool=(d.atlas_region_group.eq('Colorectal') & d.atlas_lineage.eq('T/NK') &
          d.atlas_level2.ne('Unresolved') & d.disease.isin(['UC','CD','Healthy','non-IBD control']) &
          eligible_time & (ds!='GSE190564'))
    d['colorectal_TNK_metadata_pool']=pool
    d['colorectal_TNK_screened_pool']=pool & d.atlas_stored_metric_screen25.eq('pass') & p.ne('fail')
    d['benchmark_eligibility_stage']='planning_only_gene_matrix_and_donor_balance_pending'
    return d

def test(cw):
    # Every observed coarse term is exercised, including non-resolved broad identity.
    template={'cell_type_level1':'Unresolved','cell_lineage':'Unresolved','cell_type_level2':'Unresolved',
              'cell_type_broad_v1':'','cell_type_level3':'Unresolved','qc_pass_provisional':'','primary_candidate':'',
              'total_counts':'1000','n_genes_by_counts':'300','pct_counts_mt':'10','tissue':'Gut mucosa',
              'intestinal_region':'Rectum','timepoint':'unknown','disease':'UC','dataset':'GSE231993'}
    for field,ds in [('cell_type_level2','GSE266546'),('cell_type_broad_v1','GSE231993')]:
        df=pd.DataFrame([{**template,'dataset':ds,field:x} for x in cw[cw.input_field.eq(field)].input_label])
        out=harmonize(df,ds,cw)
        assert out.atlas_level1.tolist()==cw[cw.input_field.eq(field)].atlas_level1.tolist()
    t=pd.DataFrame([{**template,'cell_type_broad_v1':'T_cells','qc_pass_provisional':'False'},
                    {**template,'cell_type_broad_v1':'T_cells','pct_counts_mt':''}])
    a=harmonize(t,'GSE231993',cw)
    assert not a.colorectal_TNK_screened_pool.any()
    assert list(a.atlas_stored_metric_screen25)==['pass','not_assessable']
    print('Synthetic vocabulary and QC policy: PASS',flush=True)

def add_counts(counter,frame,cols):
    for key,n in frame.groupby(cols,dropna=False,sort=False).size().items():
        if not isinstance(key,tuple): key=(key,)
        counter[key]+=int(n)
def write_counts(counter,cols,path):
    pd.DataFrame([(*k,n) for k,n in counter.items()],columns=cols+['n_cells']).to_csv(path,index=False)
def main():
    base=Path(sys.argv[1]).resolve()
    root=base/'metadata/Step17C_identity_v2'
    out=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else base/'metadata/Step17D1_harmonized_v1'
    cross=base/'metadata/Step17D1/IBD_Coarse_Label_Crosswalk_v1.csv'
    cw=pd.read_csv(cross,dtype=str,keep_default_na=False)
    test(cw)
    co=pd.read_csv(root/'reports/IBD_Cell_Identity_Cohort_Audit_v1.csv')
    fa=pd.read_csv(root/'reports/IBD_Cell_Identity_File_Audit_v1.csv')
    require(co.dataset.is_unique and co.set_index('dataset').n_cells.to_dict()==EXPECTED and co.status.eq('PASS_IDENTITY_DRAFT').all(),'Step17C cohorts not complete')
    require(len(fa)==81 and fa.path.is_unique and fa.status.eq('PASS_IDENTITY').all() and fa.n_cells.sum()==sum(EXPECTED.values()),'Step17C files not complete')
    out.mkdir(parents=True,exist_ok=False)
    (out/'cell_index').mkdir(); (out/'reports').mkdir()
    reports=out/'reports'
    # The completion marker is written only after all nine cohorts succeed.
    sums=[]; lc=Counter(); qc=Counter(); pools=Counter(); subtype=Counter(); source=Counter()
    for r in co.itertuples(index=False):
        ds=r.dataset; counts=Counter(); next_row=Counter(); n=0
        expected_files=fa[fa.dataset.eq(ds)].set_index('path').n_cells.to_dict()
        filename=out/'cell_index'/f'{ds}_harmonized_v1.csv.gz'
        tmp=filename.with_suffix('.gz.part')
        for d in pd.read_csv(root/r.index_file,dtype=str,keep_default_na=False,chunksize=50000):
            require(d.dataset.eq(ds).all(),ds+': mixed cohort shard')
            for path,g in d.groupby('source_h5ad',sort=False):
                require(path in expected_files,ds+': unexpected source file')
                start=next_row[path]
                require(np.array_equal(pd.to_numeric(g.source_row).to_numpy(),np.arange(start,start+len(g))),ds+': nonsequential physical locator')
                require(g.atlas_cell_uid.is_unique and g.atlas_cell_uid.eq(ds+'|'+path+'|'+g.source_obs_index).all(),ds+': atlas UID mismatch')
                next_row[path]+=len(g)
            d=harmonize(d,ds,cw)
            counts.update({'all':len(d),'level1_resolved':int(d.atlas_level1.ne('Unresolved').sum()),
                           'level2_resolved':int(d.atlas_level2.ne('Unresolved').sum()),
                           'lineage_resolved':int(d.atlas_lineage.ne('Unresolved').sum()),
                           'metadata_pool':int(d.colorectal_TNK_metadata_pool.sum()),'screened_pool':int(d.colorectal_TNK_screened_pool.sum()),
                           'source_qc_pass':int(d.atlas_source_qc_flag.eq('pass').sum()),'source_qc_fail':int(d.atlas_source_qc_flag.eq('fail').sum()),
                           'stored_qc_pass':int(d.atlas_stored_metric_screen25.eq('pass').sum()),
                           'stored_qc_fail':int(d.atlas_stored_metric_screen25.eq('fail').sum()),
                           'stored_qc_not_assessable':int(d.atlas_stored_metric_screen25.eq('not_assessable').sum())})
            add_counts(lc,d,['dataset','atlas_level1','atlas_lineage','atlas_level2'])
            add_counts(qc,d,['dataset','atlas_source_qc_context','atlas_stored_metric_screen25'])
            add_counts(subtype,d,['dataset','atlas_level2','atlas_subtype_source_label'])
            add_counts(source,d,['dataset','atlas_mapping_basis','atlas_level1'])
            add_counts(pools,d[d.colorectal_TNK_metadata_pool],['dataset','dataset_donor_uid','disease','intestinal_region','sample_uid','timepoint','treatment','atlas_level2','colorectal_TNK_screened_pool'])
            d.to_csv(tmp,index=False,header=n==0,mode='a' if n else 'w',compression='gzip')
            n+=len(d)
        require(n==EXPECTED[ds] and dict(next_row)==expected_files,ds+': row census changed')
        if ds in FLAGSETS:
            require((counts['source_qc_pass'],counts['source_qc_fail'])==FLAGSETS[ds],ds+': source QC counts changed')
        if ds=='GSE231993':
            require(counts['level1_resolved']==44026 and counts['level2_resolved']==43559,'GSE231993: broad map counts changed')
        if ds=='GSE266546':
            require(counts['lineage_resolved']==EXPECTED[ds],'GSE266546 missing lineage')
        tmp.replace(filename)
        sums.append({'dataset':ds,**counts,'status':'PASS_COARSE_DRAFT'})
        print(ds,dict(counts),flush=True)
        pd.DataFrame(sums).to_csv(reports/'IBD_Harmonization_Cohort_Audit_v1.csv',index=False)
    write_counts(lc,['dataset','atlas_level1','atlas_lineage','atlas_level2'],reports/'IBD_Harmonized_Label_Inventory_v1.csv')
    write_counts(qc,['dataset','atlas_source_qc_context','atlas_stored_metric_screen25'],reports/'IBD_QC_Screen_Inventory_v1.csv')
    write_counts(subtype,['dataset','atlas_level2','atlas_subtype_source_label'],reports/'IBD_Subtype_Review_Inventory_v1.csv')
    write_counts(source,['dataset','atlas_mapping_basis','atlas_level1'],reports/'IBD_Mapping_Provenance_v1.csv')
    write_counts(pools,['dataset','dataset_donor_uid','disease','intestinal_region','sample_uid','timepoint','treatment','atlas_level2','colorectal_TNK_screened_pool'],reports/'IBD_Colorectal_TNK_Pool_v1.csv')
    s=pd.DataFrame(sums)
    require(s['all'].sum()==1600649 and s.level1_resolved.sum()==1566043,'Total expected label census mismatch')
    (out/'COMPLETE.txt').write_text('PASS_COARSE_DRAFT; not final QC, gene equivalence, or biological validation.\n')
    print('Step17D1: PASS_COARSE_DRAFT. Reports:',reports,flush=True)

if __name__=='__main__': main()
