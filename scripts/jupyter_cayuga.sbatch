#!/bin/bash
#SBATCH --job-name=jupyter
#SBATCH --partition=scu-cpu
#SBATCH --account=cayuga_0096
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/jupyter_%j.log

# Start JupyterLab on a compute node (not the login node).
# Submit from the IBD folder:
#   cd /athena/sulab/scratch/$USER/IBD && mkdir -p logs
#   sbatch scripts/jupyter_cayuga.sbatch
# Then read logs/jupyter_<jobid>.log for the tunnel command and the URL.
# Stop it when done:  scancel <jobid>

export SCRATCH="/athena/sulab/scratch/$USER"
export IBD="$SCRATCH/IBD"
source "$SCRATCH/miniconda3/etc/profile.d/conda.sh"
conda activate "$IBD/envs/integration_env"

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export NUMBA_NUM_THREADS=$SLURM_CPUS_PER_TASK

NODE=$(hostname -s)
PORT=$(shuf -i 8800-8999 -n 1)

echo "=================================================================="
echo "Jupyter is starting on node ${NODE}, port ${PORT}"
echo
echo "1) On your own PC (PowerShell), open a NEW window and run:"
echo "   & \"C:\\Windows\\System32\\OpenSSH\\ssh.exe\" -N -L ${PORT}:${NODE}:${PORT} yiy4014@cayuga-login1.cac.cornell.edu"
echo "   (it will look stuck after login - that is normal, keep it open)"
echo
echo "2) In your browser, open the http://127.0.0.1:${PORT}/lab?token=... link"
echo "   printed further down in this log."
echo "=================================================================="

cd "$IBD"
jupyter lab --no-browser --ip="$NODE" --port="$PORT" --notebook-dir="$IBD"
