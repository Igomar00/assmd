#!/bin/bash
# Run the assmd test suite of this tree (see tests/README.md).
#   bash tests/run_tests.sh            unit tests only (about 1 min, CPU, no SLURM)
#   bash tests/run_tests.sh --dryrun   + a 3-epoch dry campaign with failure injection and a restart (about 15 min)
# Temporary files go to $TMPDIR (set it to scratch on eagle: /tmp is node-local memory).
set -u
TESTS=$(cd "$(dirname "$0")" && pwd)
ROOT=$(dirname "$TESTS")
source /mnt/storage_6/project_data/pl0252-02/software/miniforge3/bin/activate asmd
export PYTHONPATH=$ROOT
status=0
for t in test_selection.py test_plumbing.py test_packing.py test_local_ssd.py; do
    echo "== $t"
    python -B "$TESTS/$t" 2>&1 | grep -E "^(PASS|FAIL|[0-9]+/[0-9]+ passed|  \(skipped)" || status=1
    [ "${PIPESTATUS[0]}" -eq 0 ] || status=1
done
if [ "${1:-}" == "--dryrun" ]; then
    OUT=${DRYRUN_DIR:-/mnt/storage_5/scratch/pl0252-02/asmd/assmd_tests}/suite_$(date +%Y%m%d_%H%M%S)
    TOY=${TOY_DIR:-/mnt/storage_5/scratch/pl0252-02/asmd/assmd_tests/toy_dhaa_dbe}
    [ -d "$TOY" ] || python -I "$TESTS/dryrun/make_toy_system.py" "$TOY"
    mkdir -p "$OUT"
    D="$TESTS/dryrun"
    echo "== dry run (clean) in $OUT"
    python -I "$D/run_dryrun.py" --code "$ROOT" --toy "$TOY" --out "$OUT/clean" --kmeans-seed "" || status=1
    echo "== dry run with failed / truncated runs: must end identical to the clean one"
    python -I "$D/run_dryrun.py" --code "$ROOT" --toy "$TOY" --out "$OUT/failures" --kmeans-seed "" \
        --failures "seed_4:heating:fail;e2s1_:prod:fail;e2s3_:prod:short" || status=1
    python "$D/compare_dryruns.py" "$OUT/clean" "$OUT/failures" | tail -5 || status=1
    grep -c "Resubmitting failed run" "$OUT/failures/assmd.log" | sed 's/^/retries (expected 3): /'
    echo "== restart from 2_presim: must reproduce epochs 2-3 (log lines differ: the restart log starts at epoch 2)"
    W="$OUT/clean/workdir"
    rm -rf "$W"/epoch_2_respawn "$W"/epoch_3_runs "$W"/epoch_3_respawn "$W"/2_postsim.chkpoint "$W"/2_processed.chkpoint \
        "$W"/3_*.chkpoint "$W"/epoch_2_*MSM.dump "$W"/epoch_3_*MSM.dump
    mv "$OUT/clean/assmd.log" "$OUT/clean/first_attempt.log.orig"
    python -I "$D/run_dryrun.py" --code "$ROOT" --out "$OUT/clean" --restart 2_presim.chkpoint --kmeans-seed "" || status=1
    python "$D/compare_dryruns.py" "$OUT/failures" "$OUT/clean" | grep -E "^(files|dumps|registry):" || status=1
fi
echo "== overall: $([ $status -eq 0 ] && echo OK || echo FAILED)"
exit $status
