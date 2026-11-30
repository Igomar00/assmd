#!/bin/bash
#SBATCH --partition=standard
#SBATCH --account=pl0252-02
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --job-name=assmd_dryrun_ctl
# Tier-3 dry run: the sampler's control process as a SLURM job (like submit_asmd.sh), its simulation (fake pmemd) and
# processing jobs submitted through real sbatch/sacct to a CPU partition. No GPU.
#   sbatch --output=<out>.slurm_%j.out dryrun_slurm.sbatch <assmd tree> <out dir> [failures spec]
set -euo pipefail
CODE=$1
OUT=$2
FAILURES=${3:-}
HERE=/mnt/storage_6/project_data/pl0252-02/software/assmd_refactor_dev/tests/dryrun
source /mnt/storage_6/project_data/pl0252-02/software/miniforge3/bin/activate asmd
cd $(dirname $OUT)
python -I $HERE/run_dryrun.py --code $CODE --toy /mnt/storage_5/scratch/pl0252-02/asmd/assmd_tests/toy_dhaa_dbe \
    --out $OUT --executor slurm --partition fast --qos normal --kmeans-seed "" --failures "$FAILURES" --timeout 10500
