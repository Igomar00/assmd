"""Tests of the packed (several runs per GPU via MPS) epoch scheduling and of config backward compatibility.

These are unit tests of the scheduling logic against its specification (sim_runner.run_packed docstring); expected
values come from that specification, not from running the code. No GPU or SLURM is needed.
Run: PYTHONPATH=<this repo> python tests/test_packing.py   (or python -m pytest -q tests/test_packing.py)
"""
import logging
import os
import pickle
import sys

try:
    import pytest
except ImportError:  # the asmd env has no pytest; run this file directly instead
    pytest = None

from assmd import config as conf
from assmd import sim_runner as sr

LOG = logging.getLogger("test")


class FakeJob:
    def __init__(self, results=None, exc=None):
        self._results, self._exc = results, exc

    def done(self):
        return True

    def result(self):
        if self._exc:
            raise self._exc
        return self._results


def make_submitter(plan):
    """plan(indices, attempt) -> list of (status, desc) or an Exception; records every submitted bundle."""
    calls = []

    def submit(groups):
        out = []
        for g in groups:
            attempt = sum(1 for c in calls for x in c if x in g) + 1  # how often these runs were submitted before
            calls.append(list(g))
            r = plan(g, attempt)
            out.append((FakeJob(exc=r) if isinstance(r, Exception) else FakeJob(results=r), list(g)))
        return out

    return submit, calls


def test_make_bundles_covers_all_runs_in_order():
    b = sr.make_bundles(list(range(50)), 3)
    assert len(b) == 17
    assert [len(x) for x in b] == [3] * 16 + [2]
    assert [i for x in b for i in x] == list(range(50))
    assert sr.make_bundles([4, 9, 30], 3) == [[4, 9, 30]]
    assert sr.make_bundles(list(range(5)), 1) == [[0], [1], [2], [3], [4]]


def test_all_runs_succeed_first_time():
    submit, calls = make_submitter(lambda g, a: [(0, f"ok {i}") for i in g])
    res = sr.run_packed(7, 3, submit, lambda i: (True, "fine"), 0, 1, LOG, sleep=lambda s: None)
    assert res == [(0, f"ok {i}") for i in range(7)]
    assert calls == [[0, 1, 2], [3, 4, 5], [6]]


def test_failed_runs_retried_once_in_new_bundles():
    state = {"attempt": {}}

    def plan(g, attempt):
        for i in g:
            state["attempt"][i] = state["attempt"].get(i, 0) + 1
        return [(0, "cmd")] * len(g)

    # runs 1, 4, 5 have no valid output after their first attempt, valid after the retry
    def run_ok(i):
        return (state["attempt"][i] >= 2 or i not in (1, 4, 5)), "Missing or empty file: prod_coords.rst"

    submit, calls = make_submitter(plan)
    res = sr.run_packed(6, 3, submit, run_ok, 0, 1, LOG, sleep=lambda s: None)
    assert all(r[0] == 0 for r in res)
    assert calls[:2] == [[0, 1, 2], [3, 4, 5]]
    assert calls[2:] == [[1, 4, 5]]  # one retry bundle with exactly the failed runs


def test_run_failing_twice_is_reported_failed_and_not_retried_again():
    submit, calls = make_submitter(lambda g, a: [(0, "cmd")] * len(g))
    res = sr.run_packed(3, 3, submit, lambda i: (i != 2, "Missing or empty file: prod_traj.nc"), 0, 1, LOG,
                        sleep=lambda s: None)
    assert res[0][0] == 0 and res[1][0] == 0
    assert res[2] == (-1, "Missing or empty file: prod_traj.nc")
    assert calls == [[0, 1, 2], [2]]


def test_bundle_exception_retries_all_its_runs():
    def plan(g, attempt):
        if attempt == 1 and g == [3, 4]:
            return RuntimeError("MPS control daemon does not answer")
        return [(0, "cmd")] * len(g)

    submit, calls = make_submitter(plan)
    res = sr.run_packed(5, 3, submit, lambda i: (True, "fine"), 0, 1, LOG, sleep=lambda s: None)
    assert all(r[0] == 0 for r in res)
    assert calls == [[0, 1, 2], [3, 4], [3, 4]]


def test_nonzero_status_with_outputs_present_is_retried():
    def plan(g, attempt):
        return [(-1 if (i == 0 and attempt == 1) else 0, "cmd") for i in g]

    submit, calls = make_submitter(plan)
    res = sr.run_packed(2, 3, submit, lambda i: (True, "fine"), 0, 1, LOG, sleep=lambda s: None)
    assert [r[0] for r in res] == [0, 0]
    assert calls == [[0, 1], [0]]


def _node_cfg(**extra):
    d = dict(partition="p", time=10, output="o", name="n", qos="q", cluster="eagle", account="a")
    d.update(extra)
    return conf.SlurmConfig(**d)


def test_config_default_and_validation():
    assert _node_cfg().runs_per_gpu == 1
    assert _node_cfg(runs_per_gpu=3).runs_per_gpu == 3
    try:
        _node_cfg(runs_per_gpu=0)
    except Exception:
        pass
    else:
        raise AssertionError("runs_per_gpu=0 was accepted")


# dhaa_dbe checkpoint of 2025 (written before runs_per_gpu existed). linb-wt_dbe 3_presim and later 2_postsim were used
# before; they were rewritten (2026-11-23) or discarded (2026-11-26).
CHK = "/mnt/storage_5/scratch/pl0252-02/asmd/asmd_runs/dhaa_dbe/workdir/2_postsim.chkpoint"


def test_old_checkpoint_loads_and_defaults_to_one():
    if not os.path.exists(CHK):
        print("  (skipped: real pre-change checkpoint not available)")
        return
    # the checkpoint was written by the code before runs_per_gpu existed (read-only here)
    with open(CHK, "rb") as f:
        chk = pickle.load(f)
    cfg = chk.config
    assert sr.runs_per_gpu(cfg) == 1
    cfg.slurm_node.runs_per_gpu = 3  # what --runs-per-gpu does after loading
    assert sr.runs_per_gpu(cfg) == 3


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for n, f in tests:
        try:
            f()
            print(f"PASS {n}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {n}: {e!r}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
