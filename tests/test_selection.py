"""Tests of the sampler's selection step (adaptive_processing): microstate heuristics, PCCA+ core set, respawn
probabilities and draw, choice of frames within a microstate.

VERIFICATION tests: expected values are computed by hand from the definitions in the docstrings / the user's decisions
of 2026-11-26 (written down below each test), not by running the code. The one exception is marked REGRESSION.
Run: PYTHONPATH=<this repo> python tests/test_selection.py
"""
import logging
import sys
from types import SimpleNamespace

import numpy as np

from assmd import adaptive_processing as ap

logging.basicConfig(level=logging.WARNING)

# 5 active microstates x 3 macrostates. m1 has no membership >= 0.5 (not core); crisp labels = argmax = [0, 0, 1, 2, 2]
MEMBERSHIPS = np.array([
    [0.80, 0.10, 0.10],
    [0.45, 0.35, 0.20],
    [0.10, 0.80, 0.10],
    [0.10, 0.10, 0.80],
    [0.05, 0.15, 0.80],
])
ASSIGNMENTS = np.array([0, 0, 1, 2, 2])
FRAMES = np.array([10.0, 30.0, 20.0, 5.0, 15.0])  # macrostate frames: A 40, B 20, C 20


def coarse(memberships=MEMBERSHIPS, assignments=ASSIGNMENTS):
    return SimpleNamespace(memberships=memberships, assignments=assignments)


def test_num_microstates_heuristic():
    # K = max(round(0.6 * log10(N / 1000) * 1000 + 50), 100), at most N / 3
    assert ap.getNumMicrostates(100_000) == 1250    # 0.6 * 2 * 1000 + 50
    assert ap.getNumMicrostates(1_000_000) == 1850  # 0.6 * 3 * 1000 + 50
    assert ap.getNumMicrostates(1200) == 100        # 0.6 * 0.079 * 1000 + 50 = 97.5 -> 100
    assert ap.getNumMicrostates(150) == 50          # 100 > 150 / 3


def test_core_set_threshold_and_fallback():
    # >= 0.5 per macrostate: A {0}, B {2}, C {3, 4}; m1 (0.45 max) is in no core
    res = ap.extract_high_probability_indices(MEMBERSHIPS, ensure_assignment=True)
    assert {k: sorted(int(i) for i in v) for k, v in res.items()} == {0: [0], 1: [2], 2: [3, 4]}
    assert [int(i) for i in ap.get_assigned_microstates(MEMBERSHIPS)[0]] == [0, 2, 3, 4]
    # macrostate 1 without any member >= 0.5: the fallback takes its best unassigned microstate (m1, 0.35 > m4's 0.15)
    m = MEMBERSHIPS.copy()
    m[2] = [0.45, 0.30, 0.25]  # m2 no longer >= 0.5 for B; B's best unassigned: m1 (0.35) beats m2 (0.30)
    res = ap.extract_high_probability_indices(m, ensure_assignment=True)
    assert [int(i) for i in res[1]] == [1], res


def test_respawn_probabilities_per_macrostate():
    # User's rule: macrostate M with core microstates gets 1 / frames_M, split evenly over its core microstates.
    # A: 1/40 on m0; B: 1/20 on m2; C: 1/20 split over m3, m4 -> 1/40 each. Sum 1/8 -> [0.2, 0.4, 0.2, 0.2].
    # (Global renormalisation would give [1/9, 4/9, 2/9, 2/9]; the old bug passed [0.1, 0.4, 0.2, 0.2] unnormalised,
    # i.e. m4 drew 0.3.)
    idx, p = ap.respawn_probabilities(coarse(), FRAMES)
    assert [int(i) for i in idx] == [0, 2, 3, 4]
    assert np.allclose(p, [0.2, 0.4, 0.2, 0.2], rtol=0, atol=1e-12), p
    assert abs(p.sum() - 1) < 1e-12


def test_respawn_probabilities_scale_with_one_over_frames():
    # invariant: doubling every frame count changes nothing (only ratios matter); doubling A's frames halves A's weight
    _, p = ap.respawn_probabilities(coarse(), FRAMES)
    _, p2 = ap.respawn_probabilities(coarse(), 2 * FRAMES)
    assert np.allclose(p, p2, rtol=0, atol=1e-12)
    f = FRAMES.copy()
    f[:2] *= 2  # A: 80 frames -> weights 1/80, 1/20, 1/40, 1/40 -> sum 0.1125
    _, p3 = ap.respawn_probabilities(coarse(), f)
    assert np.allclose(p3, np.array([1 / 80, 1 / 20, 1 / 40, 1 / 40]) / 0.1125, rtol=0, atol=1e-12)


def test_draw_follows_probabilities_and_labels():
    # 100000 respawns: frequencies within 0.01 of [0.2, 0, 0.4, 0.2, 0.2] on the k-means labels; label 5 is not in
    # the active set (state_symbols maps active index -> label) and must get nothing
    labels = np.array([0, 1, 2, 3, 4])
    microstates = np.repeat(np.arange(6), [10, 30, 20, 5, 15, 7])
    msm = SimpleNamespace(count_model=SimpleNamespace(state_symbols=labels))
    cfg = SimpleNamespace(general=SimpleNamespace(num_seeds=100_000, os_enthropy_seed=1))
    counts, macro = ap.respawn_counts(cfg, msm, coarse(), 6, microstates, np.random.SeedSequence(1))
    assert counts.sum() == 100_000 and counts[5] == 0 and counts[1] == 0
    assert np.allclose(counts[[0, 2, 3, 4]] / 1e5, [0.2, 0.4, 0.2, 0.2], atol=0.01), counts
    assert list(macro) == [0, -1, 1, 2, 2, -1]


def test_uniq_sort_order_on_a_line():
    # points 0, 1, 10: mean distance to the others 5.5, 5, 9.5 -> most atypical first: [2, 0, 1]
    assert [int(i) for i in ap.uniq_sort(np.array([[0.0], [1.0], [10.0]]))] == [2, 0, 1]
    assert ap.uniq_sort(np.array([[3.0, 4.0]])) == [0]


def test_uniq_sort_blocks_change_nothing():
    # invariant: row blocks (memory bound) give the same order as all rows at once
    a = np.random.default_rng(3).uniform(-180, 180, size=(257, 40))
    saved = ap.UNIQ_SORT_BLOCK
    try:
        ap.UNIQ_SORT_BLOCK = 10**9
        whole = ap.uniq_sort(a)
        ap.UNIQ_SORT_BLOCK = 40 * 257 * 3  # 3 rows per block
        blocks = ap.uniq_sort(a)
    finally:
        ap.UNIQ_SORT_BLOCK = saved
    assert [int(i) for i in whole] == [int(i) for i in blocks]


def test_uniq_sort_wraps_dihedrals():
    # one dihedral: 179, -179, 0 degrees. Wrapped distances: 179 to -179 = 2, each to 0 = 179.
    # Mean distance to the others: 90.5, 90.5, 179 -> the 0-degree frame is the most atypical (first).
    # (Without wrapping 179 to -179 would be 358 apart and the 0-degree frame would come last.)
    order = [int(i) for i in ap.uniq_sort(np.array([[179.0], [-179.0], [0.0]]))]
    assert order[0] == 2, order
    # a difference of exactly 180 degrees stays 180 in magnitude: frames 0, 180, 90 -> means 135, 135, 90
    assert [int(i) for i in ap.uniq_sort(np.array([[0.0], [180.0], [90.0]]))][-1] == 2


def test_uniq_sort_invariant_under_angle_shifts():
    # adding 360 to any single angle, or rotating every angle of a column by the same amount, changes no distance
    rng = np.random.default_rng(5)
    a = rng.uniform(-180, 180, size=(60, 8))
    ref = [int(i) for i in ap.uniq_sort(a)]
    b = a.copy()
    b[rng.integers(0, 60, 30), rng.integers(0, 8, 30)] += 360
    c = (a + rng.uniform(0, 360, size=8) + 180) % 360 - 180
    assert [int(i) for i in ap.uniq_sort(b)] == ref
    assert [int(i) for i in ap.uniq_sort(c)] == ref


def test_epoch_streams_reproducible_and_distinct():
    # spec: stream of epoch E = SeedSequence(entropy, spawn_key=(E,)); same inputs -> same draws, other epoch -> other
    # draws; a config stored before 2026-11-26 holds SeedSequence(entropy) itself and must give the same stream
    def draws(entropy, epoch):
        cfg = SimpleNamespace(general=SimpleNamespace(os_enthropy_seed=entropy))
        return np.random.default_rng(ap.epoch_seed_sequence(cfg, epoch)).integers(0, 2**32, size=8)

    assert np.array_equal(draws(12345, 3), draws(12345, 3))
    assert not np.array_equal(draws(12345, 3), draws(12345, 4))
    assert not np.array_equal(draws(12345, 3), draws(12346, 3))
    assert np.array_equal(draws(np.random.SeedSequence(12345), 3), draws(12345, 3))


def test_clustering_reproducible_with_seed():
    # same seed sequence -> identical microstates (kmeans++ start + mini-batch shuffling are seeded), with 2 threads
    rng = np.random.default_rng(0)
    trajs = [rng.normal(c, 1.0, size=(400, 4)) for c in (0, 3, 6, 9)]
    cfg = SimpleNamespace(
        ligand_model=SimpleNamespace(do_tica=False, ticalag=1, num_micro=40, markov_lag=1, num_macro=2),
        slurm_master=SimpleNamespace(ncpus=2), general=SimpleNamespace(num_seeds=4), working_dir=None)
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        cfg.working_dir = d
        a = ap.build_msm(cfg, trajs, 1, np.random.SeedSequence(7))[3]
        b = ap.build_msm(cfg, trajs, 1, np.random.SeedSequence(7))[3]
        c = ap.build_msm(cfg, trajs, 1, np.random.SeedSequence(8))[3]
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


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
