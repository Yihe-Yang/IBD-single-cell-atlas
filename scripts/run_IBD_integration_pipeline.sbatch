#!/bin/bash
#SBATCH --job-name=ibd_integration
#SBATCH --partition=scu-cpu
#SBATCH --account=cayuga_0096
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Usage (submit from the IBD folder so logs/ lands there):
#   cd /athena/sulab/scratch/$USER/IBD && mkdir -p logs
#   sbatch scripts/run_IBD_integration_pipeline.sbatch reproduce
#   sbatch scripts/run_IBD_integration_pipeline.sbatch subcluster
#   sbatch scripts/run_IBD_integration_pipeline.sbatch replot
#   sbatch scripts/run_IBD_integration_pipeline.sbatch umap_tune
#   sbatch scripts/run_IBD_integration_pipeline.sbatch atlas_sample
#   sbatch scripts/run_IBD_integration_pipeline.sbatch markers
#   sbatch scripts/run_IBD_integration_pipeline.sbatch genes
#   sbatch scripts/run_IBD_integration_pipeline.sbatch perdataset
#   sbatch scripts/run_IBD_integration_pipeline.sbatch atlas
#   sbatch scripts/run_IBD_integration_pipeline.sbatch atlas_region

MODE=${1:-reproduce}
set -eo pipefail

export SCRATCH="/athena/sulab/scratch/$USER"
export IBD="$SCRATCH/IBD"
source "$SCRATCH/miniconda3/etc/profile.d/conda.sh"
conda activate "$IBD/envs/integration_env"   # separate env so scgpt_env is not touched
set -u

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export NUMBA_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd "$IBD"
mkdir -p results

echo "Mode: $MODE | node: $(hostname) | CPUs: $SLURM_CPUS_PER_TASK | start: $(date)"
python -c "import scanpy, harmonypy, igraph, leidenalg, skmisc; print('scanpy', scanpy.__version__)"

case "$MODE" in
  reproduce)
    python -u scripts/IBD_integration_pipeline.py reproduce --base "$IBD" --out results/reproduce_GSE266546 ;;
  subcluster)
    python -u scripts/IBD_integration_pipeline.py reproduce --base "$IBD" --out results/reproduce_GSE266546_subcluster \
      --variants paper --subcluster --cache-dir results/reproduce_GSE266546/cache ;;
  replot)
    # Re-colour the saved reproduce UMAPs with the paper's 17 Fig 1C labels (minutes, nothing recomputed)
    python -u scripts/IBD_integration_pipeline.py replot --dir results/reproduce_GSE266546 --highlight Stem ;;
  atlas_sample_iter30)
    # same as atlas_sample, but Harmony may run up to 30 iterations (default 10) so it can converge
    HARMONY_MAX_ITER=30 python -u scripts/IBD_integration_pipeline.py atlas --base "$IBD" --out results/atlas_v2_sample_iter30 \
      --hvg 2000 --batch none sample --neighbors 30 ;;
  atlas_sample)
    # Shujun 12/02: keep blood / lymph node for now; Harmony batch = sample; HVG 2000, k 30; before/after by sample
    python -u scripts/IBD_integration_pipeline.py atlas --base "$IBD" --out results/atlas_v2_sample \
      --hvg 2000 --batch none sample --neighbors 30 ;;
  replot_atlas)
    # redraw atlas before/after figures (location column, one colour per sample) from saved cell tables
    python -u scripts/IBD_integration_pipeline.py replot_atlas --dir results/atlas_v2_sample ;;
  glia_check)
    # glial vs fibroblast markers for the cells in the atlas glia cluster (a few minutes)
    python -u scripts/IBD_integration_pipeline.py glia_check --base "$IBD" --out results/atlas_v2_sample_iter30/glia_check \
      --cells results/atlas_v2_sample_iter30/cells_hvg2000_pc25_harmony-sample_k30.csv.gz ;;
  label_map)
    # authors' original labels -> atlas_lineage for every dataset, and agreement with the integrated clusters
    python -u scripts/IBD_integration_pipeline.py label_map --base "$IBD" --out results/atlas_v2_sample_iter30/label_map \
      --cells results/atlas_v2_sample_iter30/cells_hvg2000_pc25_harmony-sample_k30.csv.gz ;;
  annotate)
    # lineage annotation of the integrated clusters (markers + existing labels; fills in Unresolved)
    python -u scripts/IBD_integration_pipeline.py annotate --base "$IBD" --out results/atlas_v2_sample_iter30/annotate \
      --cells results/atlas_v2_sample_iter30/cells_hvg2000_pc25_harmony-sample_k30.csv.gz ;;
  stromal_check)
    # fibroblast / pericyte / smooth-muscle markers in the stromal blocks (about 10 min)
    python -u scripts/IBD_integration_pipeline.py stromal_check --base "$IBD" --out results/atlas_v2_sample_iter30/stromal_check \
      --cells results/atlas_v2_sample_iter30/annotate/cells_annotated.csv.gz ;;
  lowq_check)
    # is cluster 3 low quality / doublets? QC and multi-lineage markers vs every other cluster (about 15 min)
    python -u scripts/IBD_integration_pipeline.py lowq_check --base "$IBD" --out results/atlas_v2_sample_iter30/lowq_check \
      --cells results/atlas_v2_sample_iter30/annotate/cells_annotated.csv.gz --clusters 3 ;;
  meta_umap)
    # UMAPs coloured by disease group, sex, age and anti-TNF timepoint / response (a minute)
    python -u scripts/IBD_integration_pipeline.py meta_umap --out results/atlas_v2_sample_iter30/meta_umap \
      --cells results/atlas_v2_sample_iter30/annotate/cells_annotated.csv.gz \
      --metadata metadata/IBD_Sample_Metadata_Master_v11_draft.csv ;;
  global_labels)
    # global label: lineages with B / Plasma and Fibroblast / Pericyte-SMC split; flags low-quality cells (seconds)
    python -u scripts/IBD_integration_pipeline.py global_labels --out results/atlas_v2_sample_iter30/global_labels \
      --cells results/atlas_v2_sample_iter30/annotate/cells_annotated.csv.gz ;;
  markers)
    # GSE266546 dot plots: rows = Fig 1C cell types, columns = marker genes
    python -u scripts/IBD_integration_pipeline.py markers --base "$IBD" --out results/reproduce_GSE266546 \
      --cache-dir results/reproduce_GSE266546/cache ;;
  umap_tune)
    # Harmony variant: same embedding and clusters, UMAP min_dist x layout neighbours (about 40 min)
    python -u scripts/IBD_integration_pipeline.py umap_tune --base "$IBD" --out results/umap_tune_GSE266546 \
      --cache-dir results/reproduce_GSE266546/cache --variant harmony_sample ;;
  genes)
    python -u scripts/IBD_integration_pipeline.py genes --base "$IBD" --out results/gene_check ;;
  perdataset)
    python -u scripts/IBD_integration_pipeline.py perdataset --base "$IBD" --out results/perdataset_check ;;
  atlas)
    python -u scripts/IBD_integration_pipeline.py atlas --base "$IBD" --out results/atlas_v1 ;;
  atlas_region)
    # Recommended setting only (HVG 2000, k 30), no Harmony vs Harmony on dataset / donor,
    # every UMAP coloured by location; epithelial clusters tabulated by dataset and region.
    python -u scripts/IBD_integration_pipeline.py atlas --base "$IBD" --out results/atlas_v1_region \
      --hvg 2000 --batch none dataset donor --neighbors 30 ;;
  *)
    echo "Unknown mode: $MODE (use reproduce | subcluster | genes | perdataset | atlas | atlas_region | replot | umap_tune | atlas_sample | atlas_sample_iter30 | replot_atlas | glia_check | label_map | annotate | stromal_check | lowq_check | meta_umap | global_labels | markers)"; exit 1 ;;
esac
echo "Finished: $(date)"
