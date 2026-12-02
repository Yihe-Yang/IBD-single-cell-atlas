# IBD single-cell atlas — code review snapshot

**Purpose:** Review the annotation workflow and unexpected PCA / Harmony / scGPT integration outputs with the research team. This is a code-only repository, not a release of an atlas or a validated analysis pipeline. Do not upload any source data, patient/sample records, cell-level labels, count matrices, crosswalk CSVs, outputs, plots, logs, credentials or model weights. All inputs and outputs stay in the approved project storage on Cornell HPC (and existing authorized local backups). Access to data is a separate decision. 

## 0. Current pipeline (December 2026)

The current analysis is one script, `scripts/IBD_integration_pipeline.py`, submitted on Cayuga with `scripts/run_IBD_integration_pipeline.sbatch <mode>`. It follows the standard scanpy workflow: QC → normalize_total(1e4) + log1p → HVG (seurat_v3, raw counts) → scale (max 10) → PCA (elbow) → optional Harmony (harmonypy, run to convergence) → neighbors → Louvain/Leiden → UMAP. The Step14–Step19 scripts below are the earlier snapshot (18 Nov 2026), kept for reference.

**Step 1 – reproduce one published study (GSE266546, Nat Commun 2024)**

| sbatch mode | What it does | Output (on Cayuga, not in Git) |
|---|---|---|
| `reproduce` | Paper's own parameters (same QC, 2,000 HVGs, 10 PCs, k = 20, Louvain 0.8, no Harmony) plus 30 PCs with / without Harmony on SampleID; scanpy standard figures; UMAPs by tissue, patient, histology and the paper's 17 Fig 1C cell types (paper colours); agreement with the authors' labels | `results/reproduce_GSE266546/` |
| `subcluster` | Two-step clustering: global clusters → compartments → re-cluster each compartment | `results/reproduce_GSE266546_subcluster/` |
| `replot` | Redraw the reproduce UMAPs from the saved coordinates (Fig 1C labels, Stem highlighted) | same folder |
| `markers` | Dot plots of canonical and data-driven markers for the 17 cell types | same folder |
| `umap_tune` | Try UMAP min_dist / neighbours for the same embedding | `results/umap_tune_GSE266546/` |

**Step 2 – integrate eight datasets (GSE125527 left out: ~10,000 genes, immune only)**

| sbatch mode | What it does | Output |
|---|---|---|
| `perdataset` | Each dataset alone: are its labels separable? | `results/perdataset_check/` |
| `atlas` | Grid: HVG {1500, 2000, 3000} × Harmony {none, dataset, donor} × k {15, 30, 50} | `results/atlas_v1/` |
| `atlas_sample_iter30` | Final integration: 2,000 HVGs, 25 PCs, Harmony on sample (converged), k = 30, Leiden 0.5; before/after UMAPs by dataset, location, lineage, sample, disease | `results/atlas_v2_sample_iter30/` |
| `replot_atlas` | Redraw before/after figures (one colour per sample; single panels) | same folder |
| `label_map` | Authors' original labels → atlas lineage, and agreement with the integrated clusters | `.../label_map/` |
| `annotate` | Lineage of each cluster from labels + marker scores; labelled cells keep their label, Unresolved cells take their cluster's lineage | `.../annotate/` |
| `glia_check`, `stromal_check`, `lowq_check` | Marker / QC checks: glia, fibroblast vs pericyte vs smooth muscle, low-quality cluster | `.../glia_check/`, `.../stromal_check/`, `.../lowq_check/` |
| `meta_umap` | UMAPs by disease group, sex, age, anti-TNF timepoint and response | `.../meta_umap/` |
| `global_labels` | Final global label (Epithelial, T/NK, B, Plasma, Myeloid, Fibroblast, Pericyte/SMC, Endothelial, Glia) and QC flags | `.../global_labels/` |

```bash
cd /athena/sulab/scratch/$USER/IBD && mkdir -p logs
sbatch scripts/run_IBD_integration_pipeline.sbatch reproduce     # any mode from the tables above
```

Environment (conda-forge): python 3.10, scanpy 1.11.5, scipy < 1.16, umap-learn < 0.6, pynndescent < 0.6, harmonypy, python-igraph, leidenalg, scikit-misc. `scripts/jupyter_cayuga.sbatch` starts JupyterLab on a compute node.

## 1. Scientific goal and current status

Harmonize nine public human IBD single-cell cohorts, retain tissue and study-specific donor identities, establish traceable coarse cell annotations and comparable gene identifiers, and evaluate pretrained single-cell representations. The first benchmark is a donor-capped colorectal mucosal T/NK subset; the full atlas has not been embedded or biologically validated. The observed Harmony/scGPT cohort structure is unexpected and needs code and biological review before selecting an integration method. Disease and anti-TNF response analyses are planned, not completed.

## 2. Pipeline in execution order

| Stage | Implementation / review notes |
|---|---|
| 1–10 | Initial cohort collection, clinical sample reconciliation, raw count standardization, label crosswalk, pilot scGPT. Earlier notebook history and cohort-specific input files are not included in this code snapshot; recover and review code-only cells separately. |
| 11 | `restore_GSE214695_author_v2.py`: recover source author labels and cells; validate barcode keys and conflicts. Historical Windows script. |
| 12 | GSE266546: reconcile clinical sample information and map existing annotations; the original notebook is not included. |
| 13 | GSE134809: restore author R-object annotations using tissue/sample/barcode keys; original export/matching code must be retrieved from the authorized project or recovered notebooks. |
| 14 | `Step14_Cell4_fixed.py` (notebook-dependent graph workflow); `Step14_finalize_GSE157477_v2.py`: RNA markers, separate IEL/LPL, donor dominance, uncertainty, exact alignment. |
| 15 | `GSE190564_HTODemux.R`, `standardize_GSE190564_consensus_v2.py`, `Step15_GSE190564_ADT_audit_cayuga.py`, `Step15B_GSE190564_RNA_first_cayuga.py`, `Step15C_finalize_GSE190564_cayuga.py`: HTO consensus, RNA-first annotation, library-stratified ADT support; independent epithelial, stromal/immune and PBMC graphs. HTO pilot and input mapping tables are not included. |
| 16 | `Step16A_GSE284775_RNA_ADT_cayuga.py`, `Step16B_finalize_GSE284775_cayuga.py`: MLN RNA/AbSeq; ambiguity retained; share-safe versions externalize per-sample expected counts to private local metadata. |
| TAURUS | `standardize_GSE282122.py`: author hierarchy and metadata sidecar; source data not included. |
| 17A/B | `Step17A_source_audit_cayuga.py`: matrix and sample counts. |
| 17C | `Step17C_cell_identity_cayuga_v2.py`: exact cell index, sidecar identity, provenance. |
| 17D1 | `Step17D1_harmonize_cayuga.py`: coarse labels and QC screen; unknown is not automatically pass. |
| 17D2 | `Step17D2_gene_vocab_cayuga.py`: strict HGNC/Ensembl feature mapping and checkpoint vocabulary. |
| 18A | `Step18A_scGPT_benchmark_cayuga.py`: fixed donor-capped sampling (seed 42), exact counts of shared genes, `prepare`, GPU `smoke`, `full`. |
| 19A | `Step19A_integration_benchmark_cayuga.py`: same cells/starting genes; PCA, Harmony, frozen scGPT, cosine-neighbor metrics and UMAP. **Priority review file.** |
| 19B | `Step19B_conditional_benchmark_cayuga.py`: region/disease/label-matched descriptive evaluation; no refit. |
| 19C | `Step19C_paired_panels_cayuga.py`: same four-cohort cells in both panels; separate fits; `prepare`, `smoke`, `full`, `evaluate`. |

## 3. How annotation was performed

1. Standardize identifiers and preserve source count matrices. Check cell barcode, sample, donor and tissue alignment before assigning labels.
2. Prefer recovered published author labels where available (GSE214695, GSE134809, TAURUS), preserving original hierarchy and study provenance. Map existing broad labels conservatively for other cohorts; GSE125527 has a literature-supported crosswalk rather than independent marker validation of every cell.
3. When labels were unavailable (GSE157477, GSE190564, GSE284775), screen QC, split by experimental compartment where appropriate, normalize/log-transform RNA, select HVGs, run PCA, neighbors/Leiden/UMAP. Rank cluster markers with Wilcoxon and inspect expression fractions, donor/library composition and candidate mixed identities.
4. Use RNA and, when available, ADT evidence to support a cluster label. For GSE190564 and GSE284775, proteins are descriptive auxiliary evidence, not a fixed universal positivity threshold or WNN graph. RNA graph only. Example marker families: CD3D/E/TRAC (T), CD8A/B (CD8), TRDC/TRGC (gamma-delta T), NKG7/GNLY/KLRD1 (NK), MS4A1/CD79A (B), MZB1/JCHAIN (plasma), FCN1/CD14/S100A8/A9 (monocyte), C1Q/CD163 (macrophage), CD1C/FCER1A (DC), LILRA4/TCF4 (pDC). These are illustrative marker programs, not automatic single-gene classifiers or independently validated labels for each study.
5. Map to level 1 / lineage / level 2 / level 3. Retain original and provisional labels, evidence, issues and unresolved cases. Store sidecars, not overwritten counts. Exact alignment before cross-cohort map. Label coverage measures presence, not accuracy.

## 4. Runtime and paths

The scripts take an existing project root (`$IBD`) on Cornell Cayuga, except clearly historical/local or notebook-dependent scripts. No data or environment is distributed here. Use an approved Slurm compute node for analysis; do not run large matrices on Windows or a login node. Existing Python 3.10 environment includes scanpy 1.11.5, anndata 0.11.4, numpy 1.26.4, scipy 1.15.3, scikit-learn 1.7.2, igraph 1.0.0, scGPT 0.2.5, torch 2.6.0+cu124; Harmony 0.0.10 is in an addon path. This is a record, not a recommendation to reinstall or upgrade. No lockfile claims full environment reproduction.

Private project layout (inputs not distributed): `data_raw/`, `processed/standardized/`, `metadata/`, `metadata/Step17C_identity_v2/`, `metadata/Step17D1_harmonized_v1/`, `metadata/Step17D2_gene_vocab_v1/`, `models/scGPT_human/`, `envs/`, `scripts/`, `logs/`, `final_results/`. Crosswalks, source manifest, master metadata, sidecars, and the actual model checkpoint are necessary to reproduce results; keep them outside Git. Do not point Git at the research root. The snapshot contains code sufficient for review of later stages but is not an end-to-end executable package without separately authorized inputs and missing earlier notebooks.

### Reproducing the benchmark on an authorized compute node (review first)

```bash
# Use the existing authorized project root and environment.
export IBD=/path/to/authorized/IBD
export PYTHONPATH="$IBD/envs/harmony_addon${PYTHONPATH:+:$PYTHONPATH}"
# Following prior successful runs, use Slurm CPU for prepare/evaluate,
# GPU for smoke/full. The scripts refuse to overwrite completed runs.
PY="$IBD/envs/scgpt_env/bin/python"
# Illustrative commands on the allocated node; use a separate verified run tree for a rerun.
"$PY" -u "$IBD/scripts/Step18A_scGPT_benchmark_cayuga.py" "$IBD" prepare
"$PY" -u "$IBD/scripts/Step18A_scGPT_benchmark_cayuga.py" "$IBD" smoke --batch-size 8
"$PY" -u "$IBD/scripts/Step18A_scGPT_benchmark_cayuga.py" "$IBD" full --batch-size 8
"$PY" -u "$IBD/scripts/Step19A_integration_benchmark_cayuga.py" "$IBD"
"$PY" -u "$IBD/scripts/Step19B_conditional_benchmark_cayuga.py" "$IBD"
# Step19C modes: prepare (CPU), smoke/full (GPU), evaluate (CPU).
```

## 5. Open questions for Shujun / team

- **Why do both methods show unexpected study structure?** Harmony improves mixing in the current descriptive metrics, but GSE266546 remains separated; scGPT retains strong study-specific islands. These are observations, not a diagnosis. No fine-tuning is one hypothesis, not a confirmed root cause. Do not proceed directly to full-atlas embedding or present model superiority as established.
- **PCA/Harmony preprocessing:** Step19A uses common model-compatible counts, normalize_total(10,000), log1p, centered 50-PC PCA without HVG selection or per-gene scaling. Harmony uses dataset as the only batch covariate; corrected matrix transpose is shape-checked. Review conventional HVG/scaling baseline, Harmony convergence and settings, row order, and alternative graph/neighborhood settings. Check whether cosine evaluation versus common Euclidean PCA/Harmony usage changes the result.
- **scGPT input:** review `embed_data` version, upstream intended expression preprocessing/binning, checkpoint/model config, vocabulary matching, nonzero gene token truncation, random seed and library-depth effects. Confirm zero-shot embedding is not being treated as explicit integration. Verify with repeated inference and a controlled baseline, not fine-tuning as the first fix.
- **Confounding:** study, anatomical region, disease, treatment, enrichment, sequencing protocol and label granularity covary. Especially examine ascending-colon CD T cells and GSE266546. Match donors/conditions where possible; compare coarse versus specific labels and marker expression against independently chosen references. Avoid interpreting UMAP islands as disease-associated cell states.
- **Evaluation:** custom 30-NN mixing and silhouette metrics are exploratory, not official scIB composite scores or statistical inference. Use donor-aware and same-tissue checks, class-specific evaluation and alternative metrics. Inspect unbalanced cell numbers and unclear T/NK/ILC labels.
- **Next:** obtain code review, establish reproducible sanity checks and agree on annotation and integration strategy before disease pseudobulk or treatment-response analysis. Use raw counts for donor-level inference, not corrected embeddings.

## 6. Repository hygiene and limitations

The `scripts/` files were collected from prior versions available in the project handoff; core benchmark scripts are unchanged. The two Step16 scripts are explicitly sanitized copies: per-sample expected-count dictionaries are replaced by loading the private sample metadata. Python files were syntax-parsed; no computation was rerun. Original notebook cells, absent helper scripts, crosswalks and data are deliberately not included. Review the staged file list and contents for credentials or embedded per-cell/sample data before pushing. Never add complete project directories or notebook outputs. Review any future change to the README or code for data embedded in literals before committing.
