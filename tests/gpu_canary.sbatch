#!/bin/bash
#SBATCH --partition=proxima
#SBATCH --qos=tesla
#SBATCH --account=pl0252-02
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=80G
#SBATCH --constraint=local_ssd
#SBATCH --tmp=150G
#SBATCH --time=01:00:00
#SBATCH --job-name=assmd_canary
# GPU canary: one real bundle (tests/gpu_canary.py) with the code of this tree. Submit from the tree's root:
#   sbatch --output=<dir>/canary_%j.out tests/gpu_canary.sbatch [runs] [cap %] [tmp]
# Adjust --cpus-per-task / --mem / --tmp to the runs per GPU of the campaign.
TREE=$(cd "$(dirname "$0")/.." 2>/dev/null && pwd)
[ -f "$TREE/assmd/sim_api.py" ] || TREE=$SLURM_SUBMIT_DIR
source /mnt/storage_6/project_data/pl0252-02/software/amber22/amber.sh
source /mnt/storage_6/project_data/pl0252-02/software/miniforge3/bin/activate asmd
export PYTHONPATH=$TREE
OUT=/mnt/storage_5/scratch/pl0252-02/asmd/assmd_tests/gpu_canary_${SLURM_JOB_ID}
python -I -c "import sys; sys.path.insert(0, '$TREE'); sys.argv = ['gpu_canary.py', '$OUT', '${1:-10}', '${2:-25}', '${3:-150G}']; exec(open('$TREE/tests/gpu_canary.py').read())"
