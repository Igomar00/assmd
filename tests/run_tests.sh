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
    run() { python -I "$D/run_dryrun.py" --code "$ROOT" --kmeans-seed "" "$@" || status=1; }
    same() { python "$D/compare_dryruns.py" "$1" "$2" | grep -E "^(files|dumps|registry|log selections):"; \
             python "$D/compare_dryruns.py" "$1" "$2" | grep -q "^${3:-IDENTICAL}" || { echo "NOT AS EXPECTED"; status=1; }; }
    echo "== two clean dry runs in $OUT: must be identical (all randomness follows from the campaign entropy)"
    run --toy "$TOY" --out "$OUT/clean_A"
    run --toy "$TOY" --out "$OUT/clean_B"
    same "$OUT/clean_A" "$OUT/clean_B"
    echo "== failed and truncated runs: 3 retries, each with a new pmemd seed written into its inputs"
    run --toy "$TOY" --out "$OUT/failures" --failures "seed_4:heating:fail;e2s1_:prod:fail;e2s3_:prod:short"
    n=$(grep -c "Resubmitting failed run" "$OUT/failures/assmd.log"); a=$(grep -c "attempt 2: pmemd ig" "$OUT/failures/assmd.log")
    echo "retries $n, second-attempt seeds $a (expected 3 and 3)"; [ "$n" = 3 ] && [ "$a" = 3 ] || status=1
    grep -q "ASSMD COMPLETED" "$OUT/failures/assmd.log" || { echo "failure run did not complete"; status=1; }
    echo "== inputs carry the logged seed (epoch 1, seed 4, heating, attempt 2)"
    want=$(grep "seed 4 attempt 2: pmemd ig" "$OUT/failures/assmd.log" | head -1 | sed -E "s/.*'heating': ([0-9]+).*/\1/")
    grep -q "ig = $want," "$OUT/failures/workdir/epoch_1_runs/seed_4/heating.in" && echo "ok (ig = $want)" || { echo "seed not in input"; status=1; }
    echo "== stop after epoch 2, then resume from 2_processed: must reproduce clean_A"
    run --toy "$TOY" --out "$OUT/stopped" --assmd-args "--stop-after-epoch 2"
    grep -q "STOPPED AFTER EPOCH 2" "$OUT/stopped/assmd.log" && [ ! -e "$OUT/stopped/workdir/epoch_3_runs" ] \
        && echo "stopped cleanly after epoch 2" || { echo "did not stop cleanly"; status=1; }
    # expected to fail: call the harness directly (run() would record the failure as a test failure)
    if python -I "$D/run_dryrun.py" --code "$ROOT" --kmeans-seed "" --out "$OUT/stopped" --restart 2_processed.chkpoint \
            --assmd-args "--stop-after-epoch 2" >/dev/null 2>&1; then
        echo "a stop before the checkpoint's next epoch was accepted"; status=1
    else
        grep -q "continues with epoch 3" "$OUT/stopped/run_2_processed.chkpoint.out" && echo "stop before the next epoch refused" \
            || { echo "refused, but not with the expected message"; status=1; }
    fi
    [ ! -e "$OUT/stopped/workdir/epoch_3_runs" ] || { echo "the refused call changed the workdir"; status=1; }
    run --out "$OUT/stopped" --restart 2_processed.chkpoint
    grep -q "ASSMD COMPLETED" "$OUT/stopped/assmd_2_processed.chkpoint.log" || { echo "resume did not complete"; status=1; }
    python "$D/compare_dryruns.py" "$OUT/clean_A" "$OUT/stopped" | grep -E "^(files|dumps|registry):" | tee "$OUT/stop_cmp.txt"
    [ "$(grep -c identical "$OUT/stop_cmp.txt")" = 3 ] || { echo "stop + resume did not reproduce the run"; status=1; }
    echo "== restart clean_B from 2_presim: must reproduce clean_A (log lines differ: the restart log starts at epoch 2)"
    W="$OUT/clean_B/workdir"
    rm -rf "$W"/epoch_2_respawn "$W"/epoch_3_runs "$W"/epoch_3_respawn "$W"/2_postsim.chkpoint "$W"/2_processed.chkpoint \
        "$W"/3_*.chkpoint "$W"/epoch_2_*MSM.dump "$W"/epoch_3_*MSM.dump
    mv "$OUT/clean_B/assmd.log" "$OUT/clean_B/first_attempt.log.orig"
    run --out "$OUT/clean_B" --restart 2_presim.chkpoint
    python "$D/compare_dryruns.py" "$OUT/clean_A" "$OUT/clean_B" | grep -E "^(files|dumps|registry):" | tee "$OUT/restart_cmp.txt"
    [ "$(grep -c identical "$OUT/restart_cmp.txt")" = 3 ] || { echo "restart did not reproduce the run"; status=1; }
fi
echo "== overall: $([ $status -eq 0 ] && echo OK || echo FAILED)"
exit $status
