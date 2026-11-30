"""Tests of the sampler's plumbing: respawn frame extraction, output validation, file registry, initialisation checks,
job functions.

VERIFICATION tests: expected values come from the specification (docstrings, AMBER/NetCDF conventions, a trajectory
whose frame f has atom 0 at x = f), not from running the code. A tiny 3-atom PDB system stands in for a real one
(pytraj and cpptraj read PDB as topology). The fake pmemd.cuda of tests/dryrun/bin is used where pmemd would run.
Run: PYTHONPATH=<this repo> python tests/test_plumbing.py
"""
import errno
import logging
import os
import pickle
import shutil
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import pytraj as pt

from assmd import adaptive_processing as ap
from assmd import config as conf
from assmd import file_structure as fs
from assmd import sim_api as sa
from assmd import sim_runner as sr
from assmd import workspace as ws

logging.basicConfig(level=logging.CRITICAL + 1)  # the tested code logs CRITICAL on purpose
HERE = os.path.dirname(os.path.abspath(__file__))
PDB = """ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00  0.00           C
END
"""


class TmpDir:
    def __enter__(self):
        self.cwd = os.getcwd()
        self.d = tempfile.mkdtemp(prefix="test_plumbing_")
        return self.d

    def __exit__(self, *a):
        os.chdir(self.cwd)
        shutil.rmtree(self.d, ignore_errors=True)


def tiny_system(d, n_frames):
    """topology.pdb and prod_traj.nc in d; frame f has atom 0 at x = f (so a frame read back tells its index)."""
    top = os.path.join(d, "topology.pdb")
    with open(top, "w") as f:
        f.write(PDB)
    ref = pt.load(top)
    xyz = np.repeat(ref.xyz, n_frames, axis=0)
    xyz[:, 0, 0] = np.arange(n_frames)
    traj = os.path.join(d, "prod_traj.nc")
    pt.write_traj(traj, pt.Trajectory(xyz=xyz, top=ref.top), overwrite=True)
    return top, traj


def test_extract_respawn_frame_is_frame_10k():
    # strided index k (projection loaded with stride 10) -> 0-based frame 10 k -> atom 0 at x = 10 k
    with TmpDir() as d:
        top, traj = tiny_system(d, 200)
        for k in (0, 3, 19):
            crd = os.path.join(d, f"respawn_{k}.rst")
            assert ap.extract_respawn_frame(top, traj, k, crd) == 10 * k + 1  # 1-based frame reported
            x = pt.load(crd, top=top).xyz[0, 0, 0]
            assert abs(x - 10 * k) < 1e-3, (k, x)
            # the check accepts the selected row and rejects the neighbouring strided frame
            proj = lambda t: t.xyz[:, 0, :]  # noqa: E731
            rows = proj(pt.load(traj, top=top, stride=10))
            assert ap.check_respawn_frame(crd, top, rows[k], proj) < 1e-3
            try:
                ap.check_respawn_frame(crd, top, rows[(k + 1) % 20], proj)
            except RuntimeError:
                pass
            else:
                raise AssertionError("a wrong frame passed the respawn check")


def test_verify_trajectory_exact_count():
    with TmpDir() as d:
        top, traj = tiny_system(d, 40)
        assert ap.verify_trajectory(traj, top, 40) == (True, "")
        ok, msg = ap.verify_trajectory(traj, top, 41)  # one frame short of the expectation
        assert not ok and "found 40" in msg, msg


def _one_run_workspace(d, files=("prod_traj.nc", "prod_log.out", "prod_coords.rst")):
    run = os.path.join(d, "epoch_1_runs", "seed_0")
    os.makedirs(run)
    w = fs.AdaptiveWorkplace(d)
    w.add_file(run, tags=["run_dir_epoch_1", "run_seed_0"])
    for name in files:
        open(os.path.join(run, name), "w").close()
    return w, run


def test_missing_files_fail_validation():
    with TmpDir() as d:
        w, run = _one_run_workspace(d, files=("prod_log.out",))  # no trajectory, no restart, no topology
        cfg = SimpleNamespace(general=SimpleNamespace(num_seeds=1))
        res = ap.validate_simulation_directories(w, cfg, 1, 20, [(0, "cmd")])
        assert res["overall_success"] is False
        assert "Missing required files" in res["details"]["simulations"][0]["errors"][0]


def test_projection_rejects_zero_filled_frames():
    # a physically truncated NetCDF file still reports all frames; pytraj reads the missing ones as zeros
    with TmpDir() as d:
        w, run = _one_run_workspace(d, files=())
        top, traj = tiny_system(run, 200)
        w.add_file(top, tags=["run_epoch_1", "seed_0", "topology"])
        w.add_file(traj, tags=["seed_0", "run_epoch_1", "prod_traj"])
        cfg = SimpleNamespace(general=SimpleNamespace(num_seeds=1, prod_num_frames=200))
        proj = lambda t: t.xyz[:, 0, :]  # noqa: E731
        ap.project_epoch(cfg, w, 1, proj, proj)  # complete file: fine, 20 rows saved
        assert np.load(os.path.join(run, "prod_projection.npy")).shape == (20, 3)
        size = os.path.getsize(traj)
        with open(traj, "r+b") as f:
            f.truncate(size * 6 // 10)
        assert sa.netcdf_frames(traj) == 200  # the header does not notice
        try:
            ap.project_epoch(cfg, w, 1, proj, proj)
        except RuntimeError as e:
            assert "all zero" in str(e), e
        else:
            raise AssertionError("truncated trajectory was projected")


def test_registry_detects_missing_and_changed_files():
    with TmpDir() as d:
        w = fs.AdaptiveWorkplace(d)
        a, b = os.path.join(d, "a.txt"), os.path.join(d, "b.txt")
        for p in (a, b):
            with open(p, "w") as f:
                f.write("x")
        w.add_file(a, tags="a")
        w.add_file(b, tags="b", protected=True)
        assert w.check_all_files() is False
        os.utime(b, (0, 0))  # a new modification time alone is not a change (copies and moves do that)
        assert w.check_all_files() is False
        with open(b, "a") as f:
            f.write("y")  # protected file changed size
        assert w.check_all_files() is True
        with open(b, "w") as f:
            f.write("x")
        os.remove(a)  # unprotected file gone
        assert w.check_all_files() is True


def test_restart_checkpoints_have_all_registered_files():
    # the halted campaigns' restart points (2026-11-26): every registered file must still exist
    found = 0
    for chk in ("/mnt/storage_5/scratch/pl0252-02/asmd/asmd_runs/linb-wt_be/workdir/1_postsim.chkpoint",
                "/mnt/storage_5/scratch/pl0252-02/asmd/asmd_runs/linb-wt_dbe/workdir/1_postsim.chkpoint",
                "/mnt/storage_6/project_data/pl0252-02/asmd/runs/dhaa_be/workdir/1_postsim.chkpoint"):
        if os.path.exists(chk):
            with open(chk, "rb") as f:
                w = pickle.load(f).workspace
            assert w.check_all_files() is False, chk
            found += 1
    if not found:
        print("  (skipped: no campaign checkpoint available)")


def test_recovery_orders_seeds_by_number():
    from assmd import checkpointer as chk
    names = ["seed_10", "seed_2", "seed_0", "seed_1"]
    assert sorted(names, key=chk.seed_order) == ["seed_0", "seed_1", "seed_2", "seed_10"]
    names = ["e3s10_seed3_f1m2", "e3s2_e2s1f4m5_f9m1", "e3s0_seed0_f1m1"]
    assert [n.split("_")[0] for n in sorted(names, key=chk.seed_order)] == ["e3s0", "e3s2", "e3s10"]


def test_safe_chdir_raises_when_stale():
    saved = os.chdir

    def stale(path):
        raise OSError(errno.ESTALE, "Stale file handle")

    os.chdir = stale
    try:
        sa.safe_chdir("/nowhere", max_retries=2, retry_delay=0)
    except OSError as e:
        assert e.errno == errno.ESTALE
    else:
        raise AssertionError("safe_chdir returned although it could not change directory")
    finally:
        os.chdir = saved


def test_run_list_turns_exceptions_into_failures():
    def launch(wd, top, crd):
        if wd == "bad":
            raise RuntimeError("boom")
        return 0, f"ran {wd}"

    res = sa.run_list(launch, [("good", "t", "c"), ("bad", "t", "c")])
    assert res[0] == (0, "ran good") and res[1][0] == -1 and "boom" in res[1][1]


def test_pmemd_failure_reports_exit_status_and_stderr():
    with TmpDir() as d:
        run = os.path.join(d, "e2s1_x")
        os.makedirs(run)
        with open(os.path.join(run, "heating.in"), "w") as f:
            f.write("&cntrl\n nstlim = 100, ntwx = 10,\n/\n")
        saved = os.environ.get("PATH"), os.environ.get("FAKE_PMEMD_FAILURES")
        os.environ["PATH"] = os.path.join(HERE, "dryrun", "bin") + ":" + saved[0]
        os.environ["FAKE_PMEMD_FAILURES"] = "e2s1_:heating:fail"
        try:
            status, desc = sa.launch_heating(run, "topology.pdb", "coords.rst")
        finally:
            os.environ["PATH"] = saved[0]
            os.environ.pop("FAKE_PMEMD_FAILURES") if saved[1] is None else os.environ.update(FAKE_PMEMD_FAILURES=saved[1])
        assert status == -1 and "exit status 1" in desc and "injected failure" in desc, desc


def test_bundle_fails_when_local_ssd_lacks_space():
    with TmpDir() as d:
        saved = sa.LOCAL_SSD_ROOT, os.environ.get("SLURM_JOB_ID"), sa.shutil.disk_usage
        sa.LOCAL_SSD_ROOT = d
        os.environ["SLURM_JOB_ID"] = "4242"
        os.makedirs(os.path.join(d, "job_4242_scratch"))
        sa.shutil.disk_usage = lambda p: SimpleNamespace(total=7 * 1024**4, used=0, free=37 * 1024**3)
        try:
            res = sa.launch_bundle([("r1", "t", "c"), ("r2", "t", "c")], "100G")  # 37 GiB free < 100 GiB
            assert [r[0] for r in res] == [-1, -1] and "37.0 GiB free" in res[0][1], res
        finally:
            sa.LOCAL_SSD_ROOT, job, sa.shutil.disk_usage = saved
            os.environ.pop("SLURM_JOB_ID") if job is None else os.environ.update(SLURM_JOB_ID=job)
    assert sa.ssd_bytes("100G") == 100 * 1024**3 and sa.ssd_bytes("512M") == 512 * 1024**2


def test_validate_outputs_checks_frame_count():
    with TmpDir() as d:
        top, traj = tiny_system(d, 37)
        for name in ("prod_coords.rst",):
            open(os.path.join(d, name), "w").write("x")
        with open(os.path.join(d, "prod_log.out"), "w") as f:
            f.write("|  Total wall time:  1 seconds\n")
        with open(os.path.join(d, "prod.in"), "w") as f:
            f.write("&cntrl\n nstlim = 400, ntwx = 10,\n/\n")  # 40 frames expected, 37 written
        ok, why = sr.validate_simulation_outputs(d, "prod")
        assert not ok and "37 frames, expected 40" in why, why


def _init_config(d, seeds, prod_frames=20, num_seeds=3, projection="def projectTrajectory(traj):\n    return traj.xyz[:, 0, :]\n"):
    with open(os.path.join(d, "prod.in"), "w") as f:
        f.write("&cntrl\n nstlim = 200, ntwx = 10,\n/\n")  # 20 frames
    with open(os.path.join(d, "ligand.py"), "w") as f:
        f.write(projection)
    with open(os.path.join(d, "protein.py"), "w") as f:
        f.write("def proteinProjection(traj):\n    return np.column_stack([pt.calc_angle(traj, '@1 @2 @3')])\n")
    node = dict(partition="p", time=10, output="o", name="n", qos="q", cluster="eagle", account="a")
    return conf.JobConfig(
        working_dir=os.path.join(d, "workdir"), slurm_log_dir=os.path.join(d, "slogs"),
        general=dict(prod_config_path=os.path.join(d, "prod.in"), pre_epoch_heating=False, pre_epoch_equil=False,
                     prod_num_frames=prod_frames, num_seeds=num_seeds, num_epoch=1, max_concurent=1),
        slurm_node=node, slurm_master=node,
        init=dict(seed_parm_paths=[s[0] for s in seeds], seed_paths=[s[1] for s in seeds]),
        ligand_model=dict(projection_function=os.path.join(d, "ligand.py"),
                          protein_projection_function=os.path.join(d, "protein.py")))


def _seed(d):
    top = os.path.join(d, "seed.pdb")
    with open(top, "w") as f:
        f.write(PDB)
    return top, top


def test_init_single_seed_is_copied_to_every_seed():
    with TmpDir() as d:
        w = ws.prepare_initial_workspace(_init_config(d, [_seed(d)], num_seeds=3))
        for i in range(3):
            assert os.path.exists(os.path.join(d, "workdir", "epoch_0", f"seed_{i}", "coords.pdb")), i
            w.get_files_by_tags([f"seed_{i}", "coords"])


def test_init_rejects_frame_mismatch_and_broken_projection():
    for kwargs, what in ((dict(prod_frames=21), "prod_num_frames 21 vs nstlim // ntwx 20"),
                         (dict(projection="def projectTrajectory(traj):\n    return undefined_name\n"),
                          "projection raising NameError")):
        with TmpDir() as d:
            try:
                ws.prepare_initial_workspace(_init_config(d, [_seed(d)], **kwargs))
            except SystemExit:
                continue
            raise AssertionError(f"initialisation accepted {what}")


def _pmemd_cpu_seeds(ig):
    """pmemd's own mapping of ig onto its CPU generator's seeds (random.F90, amrset_gen), transcribed."""
    is1 = min(max(ig // 30081 + 1, 1), 31328)
    is2 = min(max(1, ig % 30081 + 1), 30081)
    return is1, is2


def test_pmemd_seeds_distinct_and_in_range():
    # every (epoch, run, stage, attempt) of a large campaign gets its own seed, inside the range where pmemd's CPU
    # generator still tells seeds apart; the first value past the range collides there (why the range ends where it does)
    seeds = [sa.pmemd_seed(270981223632634180003617332833181638825, e, r, s, a)
             for e in range(1, 13) for r in range(50) for s in sa.PMEMD_STAGES for a in range(3)]
    assert len(set(seeds)) == len(seeds) and min(seeds) >= 1 and max(seeds) <= sa.PMEMD_SEED_RANGE
    assert len({_pmemd_cpu_seeds(x) for x in seeds}) == len(seeds)
    top = sa.PMEMD_SEED_RANGE
    assert _pmemd_cpu_seeds(top) != _pmemd_cpu_seeds(top - 1)
    assert _pmemd_cpu_seeds(top + 1) == _pmemd_cpu_seeds(top + 1 - 30081)  # beyond the range: clamped, collides
    assert sa.pmemd_seed(7, 2, 3, "prod", 1) == sa.pmemd_seed(7, 2, 3, "prod", 1)  # reproducible
    assert sa.pmemd_seed(7, 2, 3, "prod", 1) != sa.pmemd_seed(8, 2, 3, "prod", 1)  # campaign-specific
    for bad in ((10000, 0), (0, 10)):
        try:
            sa.pmemd_seed(7, 1, bad[0], "heating", bad[1])
        except ValueError:
            continue
        raise AssertionError(f"run/attempt {bad} accepted")


HEAT_IN = "/mnt/storage_5/scratch/pl0252-02/asmd/asmd_protocols/linb-wt_be/prod/heat.in"


def test_set_pmemd_seed_writes_one_ig_into_cntrl():
    with TmpDir() as d:
        mdin = os.path.join(d, "heating.in")
        if os.path.exists(HEAT_IN):
            shutil.copyfile(HEAT_IN, mdin)  # real protocol: &cntrl + &wt sections, '!' inside a quoted mask
        else:
            with open(mdin, "w") as f:
                f.write("heating\n&cntrl\n  imin = 0, ntt = 3,\n  restraintmask = \"(:1-295&!@H=)\",\n/\n")
        original = open(mdin).read().splitlines()
        assert not sa.sets_seed(mdin)
        sa.set_pmemd_seed(mdin, 123)
        sa.set_pmemd_seed(mdin, 456)  # a retry rewrites it
        lines = open(mdin).read().splitlines()
        added = [line for line in lines if "ig =" in line]
        assert len(added) == 1 and added[0].split(",")[0].strip() == "ig = 456", added
        k = lines.index(added[0])
        assert lines[k - 1].strip().lower().startswith("&cntrl")  # inside &cntrl, right after its first line
        assert lines[:k] + lines[k + 1:] == original  # nothing else changed
        assert sa.sets_seed(mdin)


def test_sets_seed_reads_only_cntrl_assignments():
    with TmpDir() as d:
        cases = {"title with ig = 5\n&cntrl\n  ntt = 3, ! ig = 7 in a comment\n/\n&wt type='END' /\n": False,
                 "t\n&cntrl\n  ntt = 3, ig = 71277,\n/\n": True,
                 "t\n&cntrl\n  ntt = 3,\n  IG=-1\n/\n": True}
        for text, want in cases.items():
            p = os.path.join(d, "x.in")
            with open(p, "w") as f:
                f.write(text)
            assert sa.sets_seed(p) is want, text


def test_fake_pmemd_copies_diverge_only_with_different_ig():
    # the dry-run engine behaves like pmemd here: one structure, two seeds -> two trajectories; same seed -> same one
    with TmpDir() as d:
        top, _ = tiny_system(d, 1)
        pt.write_traj(os.path.join(d, "start.rst"), pt.load(top), format="restart", overwrite=True)
        os.replace(os.path.join(d, "start.rst.1"), os.path.join(d, "start.rst"))
        trajs = []
        for name, ig in (("a", 11), ("b", 12), ("c", 11)):
            run = os.path.join(d, name)
            os.makedirs(run)
            for f in ("topology.pdb", "start.rst"):
                shutil.copyfile(os.path.join(d, f), os.path.join(run, f))
            with open(os.path.join(run, "heating.in"), "w") as f:
                f.write("&cntrl\n nstlim = 50, ntwx = 10,\n/\n")
            sa.set_pmemd_seed(os.path.join(run, "heating.in"), ig)
            saved = os.environ["PATH"]
            os.environ["PATH"] = os.path.join(HERE, "dryrun", "bin") + ":" + saved
            try:
                assert sa.launch_heating(run, "topology.pdb", "start.rst")[0] == 0
            finally:
                os.environ["PATH"] = saved
            trajs.append(pt.load(os.path.join(run, "heating_traj.nc"), top=top).xyz)
        assert not np.allclose(trajs[0], trajs[1]) and np.array_equal(trajs[0], trajs[2])


def test_init_rejects_protocol_with_fixed_seed():
    with TmpDir() as d:
        cfg = _init_config(d, [_seed(d)])
        with open(cfg.general.prod_config_path, "w") as f:  # 20 frames as configured; only ig is wrong
            f.write("&cntrl\n nstlim = 200, ntwx = 10, ig = 5,\n/\n")
        try:
            ws.prepare_initial_workspace(cfg)
        except SystemExit:
            return
        raise AssertionError("a protocol with a fixed ig was accepted")


def _record_cap(wd, top, crd):
    return 0, os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", "unset")


def test_bundle_passes_mps_thread_cap_to_runs():
    # spec: with mps_thread_percentage every run process sees CUDA_MPS_ACTIVE_THREAD_PERCENTAGE; afterwards the bundle's
    # own environment is restored; without it the variable stays unset
    saved = sa.launch_everything, os.environ.get("PATH"), os.environ.pop("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", None)
    sa.launch_everything = _record_cap  # run_bundle_runs calls it through _launch_everything_safe
    os.environ["PATH"] = os.path.join(HERE, "dryrun", "bin") + ":" + saved[1]  # fake MPS control daemon
    job = os.environ.pop("SLURM_JOB_ID", None)  # no local-SSD folder: runs in their folders
    try:
        with TmpDir() as d:
            runs = [(d, "t", "c")] * 3
            assert [r[1] for r in sa.launch_bundle(runs, None, 25)] == ["25"] * 3
            assert "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE" not in os.environ
            assert [r[1] for r in sa.launch_bundle(runs)] == ["unset"] * 3
    finally:
        sa.launch_everything = saved[0]
        os.environ["PATH"] = saved[1]
        if job is not None:
            os.environ["SLURM_JOB_ID"] = job


def test_mps_cap_config_and_old_checkpoint():
    node = dict(partition="p", time=10, output="o", name="n", qos="q", cluster="eagle", account="a")
    assert conf.SlurmConfig(**node).mps_thread_percentage is None
    assert conf.SlurmConfig(**node, mps_thread_percentage=25).mps_thread_percentage == 25
    for bad in (0, 101):
        try:
            conf.SlurmConfig(**node, mps_thread_percentage=bad)
        except Exception:
            continue
        raise AssertionError(f"mps_thread_percentage={bad} accepted")
    chk = "/mnt/storage_5/scratch/pl0252-02/asmd/asmd_runs/linb-wt_be/workdir/1_presim.chkpoint"
    if os.path.exists(chk):
        with open(chk, "rb") as f:
            cfg = pickle.load(f).config  # written before the option existed
        assert sr.mps_thread_percentage(cfg) is None
        cfg.slurm_node.mps_thread_percentage = 25  # what --mps-thread-percentage does after loading
        assert sr.mps_thread_percentage(cfg) == 25


def test_cli_rejects_bad_cap_and_time():
    import subprocess
    for args in (["--mps-thread-percentage", "101"], ["--node-time", "0"], ["--stop-after-epoch", "0"]):
        r = subprocess.run([sys.executable, "-m", "assmd", "-r", "x.chkpoint", "-l", os.devnull, *args],
                           capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=os.path.dirname(HERE)))
        assert r.returncode == 2 and "must be" in r.stderr, (args, r.stderr[-300:])


def test_exclude_reaches_sbatch_scripts():
    # spec: slurm_node / slurm_master.exclude become '#SBATCH --exclude=...' of the simulation and processing jobs
    import submitit
    node = dict(partition="p", time=10, output="o", name="n", qos="q", cluster="eagle", account="a")
    with TmpDir() as d:
        cfg = SimpleNamespace(slurm_log_dir=d, general=SimpleNamespace(max_concurent=50),
                              slurm_node=conf.SlurmConfig(**node, exclude="e2410,gpu13", runs_per_gpu=10),
                              slurm_master=conf.SlurmConfig(**node, exclude="e2410"))
        saved = submitit.AutoExecutor.__init__
        submitit.AutoExecutor.__init__ = lambda self, folder, cluster=None, **kw: saved(self, folder, cluster="slurm", **kw)
        try:
            texts = [ex._executor._make_submission_file_text("echo", "uid").splitlines()
                     for ex in (sr.node_executor(cfg, 10), sr.processing_executor(cfg))]
            cfg.slurm_node.exclude = cfg.slurm_master.exclude = None
            plain = sr.node_executor(cfg, 10)._executor._make_submission_file_text("echo", "uid")
        finally:
            submitit.AutoExecutor.__init__ = saved
    assert "#SBATCH --exclude=e2410,gpu13" in texts[0] and "#SBATCH --exclude=e2410" in texts[1], texts
    assert "--exclude" not in plain


def test_unreadable_registered_file_counts_as_changed():
    if os.geteuid() == 0:
        print("  (skipped: root ignores permissions)")
        return
    with TmpDir() as d:
        sub = os.path.join(d, "sub")
        os.makedirs(sub)
        f = os.path.join(sub, "x.nc")
        open(f, "w").close()
        w = fs.AdaptiveWorkplace(d)
        w.add_file(f, tags="x")
        os.chmod(sub, 0)  # like the archive mount on e2410 (2026-11-30): stat raises PermissionError
        try:
            assert w.check_all_files() is True
        finally:
            os.chmod(sub, 0o755)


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
