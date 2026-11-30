#!/bin/bash
#SBATCH --partition=standard
#SBATCH --account=pl0252-02
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --job-name=assmd_replay
# Resume a sandbox (make_sandbox.py) with a given sampler code tree, all jobs inside this one (submitit debug
# executor), and stop after the processing of the checkpoint's epoch. Nothing is written outside the sandbox.
#   sbatch --output=<sandbox>/replay_%j.out replay.sbatch <code tree> <sandbox> [kmeans seed for the test hook]
# The kmeans hook (tests/dryrun/hooks) pins clustering for code that does not seed it itself (old code).
set -euo pipefail
CODE=$1
SANDBOX=$2
KSEED=${3:-}
HERE=/mnt/storage_6/project_data/pl0252-02/software/assmd_refactor_dev/tests
source /mnt/storage_6/project_data/pl0252-02/software/miniforge3/bin/activate asmd
export PYTHONPATH=$CODE:$HERE/dryrun/hooks
export ASSMD_TEST_EXECUTOR=debug
export ASSMD_TEST_KMEANS_SEED=$KSEED
CHK=$(ls $SANDBOX/workdir/*.chkpoint | head -1)
echo "code $CODE  sandbox $SANDBOX  checkpoint $CHK  kmeans hook '${KSEED}'  node $(hostname)  $(date)"
python -c "import assmd, os; print('assmd from', os.path.dirname(assmd.__file__))"
touch $SANDBOX/started.marker
python -m assmd -r $CHK -l $SANDBOX/replay.log < /dev/null
echo "exit $?  $(date)"
