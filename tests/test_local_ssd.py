"""Tests of running packed simulations on eagle's node-local SSD (sim_api.launch_everything_local and friends) and of
the SLURM request for it (sim_runner.local_ssd_parameters, config field, old checkpoints).

Expected values come from the specification (docstrings, eagle's local-SSD documentation, AMBER input semantics:
frames = nstlim // ntwx; NetCDF classic header: magic 'CDF' + version byte, then numrecs as big-endian int32), not from
running the code. pmemd is replaced by a fake that writes files; no GPU or SLURM job is needed.
Run: PYTHONPATH=<this repo> python tests/test_local_ssd.py
"""
import os
import pickle
import shutil
import stat
import sys
import tempfile
import time

import submitit

from assmd import config as conf
from assmd import sim_api as sa
from assmd import sim_runner as sr

PROD_IN = "&cntrl\n  imin = 0,\n  nstlim = 50 dt = 0.002,\n  ntpr=5, ntwx=5,\n/\n"  # 50 // 5 = 10 frames


def cdf2(numrecs, payload=b"x" * 1000):
    """Bytes of a fake NetCDF 64-bit-offset file whose header says `numrecs` records."""
    return b"CDF\x02" + numrecs.to_bytes(4, "big") + payload


class Env:
    """A run folder on 'shared storage' and a 'local SSD' job folder, both in a temp dir; restores sa on exit."""

    def __init__(self, job="4242"):
        self.tmp = tempfile.mkdtemp(prefix="test_local_ssd_")
        self.run = os.path.join(self.tmp, "shared", "epoch_4_runs", "e4s7_seed3_f12m34")
        os.makedirs(self.run)
        for name, text in [("heating.in", "heat\n"), ("equil.in", "equil\n"), ("prod.in", PROD_IN),
                           ("topology.parm7", "TOP\n"), ("selected_respawn.rst", "CRD\n")]:
            with open(os.path.join(self.run, name), "w") as f:
                f.write(text)
        self.root = os.path.join(self.tmp, "mnt_local")
        self.job_dir = os.path.join(self.root, f"job_{job}_scratch")
        os.makedirs(self.job_dir)
        self.saved = (sa.LOCAL_SSD_ROOT, sa.MDINFO_MIRROR_S, sa.launch_everything, os.environ.get("SLURM_JOB_ID"))
        sa.LOCAL_SSD_ROOT, os.environ["SLURM_JOB_ID"] = self.root, job

    def __enter__(self):
        return self

    def __exit__(self, *a):
        sa.LOCAL_SSD_ROOT, sa.MDINFO_MIRROR_S, sa.launch_everything, job = self.saved
        if job is None:
            os.environ.pop("SLURM_JOB_ID", None)
        else:
            os.environ["SLURM_JOB_ID"] = job
        for d, _, _ in os.walk(self.tmp):
            os.chmod(d, 0o755)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_local(self):
        return sa._launch_everything_local_safe(self.run, "topology.parm7", "selected_respawn.rst", self.job_dir)


def write(path, data):
    with open(path, "wb" if isinstance(data, bytes) else "w") as f:
        f.write(data)


def read(path):
    with open(path, "rb") as f:
        return f.read()


def fake_pmemd(frames=10, status=0, raise_exc=None, extra=None):
    """A launch_everything replacement: checks it runs in a folder holding the inputs, writes the protocol's outputs."""
    seen = {}

    def fake(wd, topology, coords):
        seen.update(wd=wd, topology=topology, coords=coords, listing=sorted(os.listdir(wd)))
        write(os.path.join(wd, "heating_log.out"), "heating ... Total wall time\n")
        if raise_exc:
            raise raise_exc
        if status != 0:
            return status, "pmemd.cuda -O -i heating.in ..."
        for n in ("heating_coords.rst", "heating_traj.nc", "equil_log.out", "equil_coords.rst", "equil_traj.nc",
                  "prod_coords.rst"):
            write(os.path.join(wd, n), f"{n} data\n")
        write(os.path.join(wd, "prod_log.out"), "...\n|  Total wall time:  123 seconds\n")
        write(os.path.join(wd, "prod_traj.nc"), cdf2(frames))
        write(os.path.join(wd, "mdinfo"), "Completed: 50\n")
        if extra:
            extra(wd)
        return 0, "pmemd.cuda -O -i prod.in ..."

    return fake, seen


def test_local_ssd_dir_only_with_job_and_folder():
    with Env(job="777") as e:
        assert sa.local_ssd_dir() == e.job_dir
        os.environ["SLURM_JOB_ID"] = "778"  # another job: its folder does not exist
        assert sa.local_ssd_dir() is None
        os.environ.pop("SLURM_JOB_ID")
        assert sa.local_ssd_dir() is None


def test_netcdf_frames_from_header():
    with Env() as e:
        p = os.path.join(e.tmp, "t.nc")
        write(p, cdf2(20000))
        assert sa.netcdf_frames(p) == 20000
        write(p, b"CDF\x01" + (7).to_bytes(4, "big"))
        assert sa.netcdf_frames(p) == 7
        write(p, b"\x89HDF\r\n\x1a\n" + b"\0" * 8)  # NetCDF-4/HDF5: not handled -> None
        assert sa.netcdf_frames(p) is None


REAL_TRAJ = "/mnt/storage_6/project_data/pl0252-02/asmd/runs/dhaa_be/workdir/epoch_1_runs/seed_0/prod_traj.nc"


def test_netcdf_frames_real_amber_trajectory():
    # dhaa_be epoch 1 runs were verified to hold 20000 frames (= 1e8 steps // ntwx 5000) when the epoch finished
    if not os.path.exists(REAL_TRAJ):
        print("  (skipped: real trajectory not available)")
        return
    assert sa.netcdf_frames(REAL_TRAJ) == 20000


def test_expected_frames_from_amber_inputs():
    with Env() as e:
        p = os.path.join(e.tmp, "x.in")
        write(p, "&cntrl\n  nstlim = 100000000 dt = 0.002,\n  ntpr=5000, ntwx=5000,\n/\n")  # production
        assert sa.expected_frames(p) == 20000
        write(p, "&cntrl\n  nstlim = 500000, dt = 0.002\n  ntpr = 5000, ntwx = 5000,\n/\n")  # heating/equil
        assert sa.expected_frames(p) == 100
        write(p, "&cntrl\n  nstlim = 500000,\n/\n")  # no ntwx -> no expectation
        assert sa.expected_frames(p) is None


def test_outputs_copied_back_inputs_untouched():
    with Env() as e:
        before = {n: read(os.path.join(e.run, n)) for n in os.listdir(e.run)}
        fake, seen = fake_pmemd()
        sa.launch_everything = fake
        status, desc = e.run_local()
        assert status == 0, desc
        local = os.path.join(e.job_dir, "e4s7_seed3_f12m34")
        assert seen["wd"] == local and seen["topology"] == "topology.parm7" and seen["coords"] == "selected_respawn.rst"
        assert seen["listing"] == sorted(before), seen["listing"]  # exactly the inputs were staged
        for n in os.listdir(local):
            assert read(os.path.join(e.run, n)) == read(os.path.join(local, n)), n
        for n, data in before.items():
            assert read(os.path.join(e.run, n)) == data, n
        assert not [n for n in os.listdir(e.run) if n.endswith(".from_ssd")]
        ok, why = sr.validate_simulation_outputs(e.run, "prod")  # what the sampler checks afterwards
        assert ok, why


def test_short_trajectory_reported_failed_but_copied_back():
    with Env() as e:
        sa.launch_everything = fake_pmemd(frames=7)[0]
        status, desc = e.run_local()
        assert status == -1 and "7 frames, expected 10" in desc, desc
        assert sa.netcdf_frames(os.path.join(e.run, "prod_traj.nc")) == 7


def test_missing_trajectory_after_status_0_is_failed_and_logs_kept():
    with Env() as e:
        sa.launch_everything = fake_pmemd(extra=lambda wd: os.remove(os.path.join(wd, "prod_traj.nc")))[0]
        status, desc = e.run_local()
        assert status == -1 and "None frames, expected 10" in desc, desc
        assert os.path.exists(os.path.join(e.run, "prod_log.out"))


def test_failed_pmemd_keeps_logs():
    with Env() as e:
        sa.launch_everything = fake_pmemd(status=-1)[0]
        status, desc = e.run_local()
        assert status == -1, desc
        assert os.path.exists(os.path.join(e.run, "heating_log.out"))


def test_exception_in_run_keeps_logs():
    with Env() as e:
        sa.launch_everything = fake_pmemd(raise_exc=RuntimeError("boom"))[0]
        status, desc = e.run_local()
        assert status == -1 and "boom" in desc, desc
        assert os.path.exists(os.path.join(e.run, "heating_log.out"))


def test_copy_back_failure_is_a_failed_run():
    if os.geteuid() == 0:
        print("  (skipped: root ignores permissions)")
        return
    with Env() as e:
        lock = lambda wd: os.chmod(e.run, stat.S_IRUSR | stat.S_IXUSR)  # run folder not writable at copy-back
        sa.launch_everything = fake_pmemd(extra=lock)[0]
        status, desc = e.run_local()
        assert status == -1 and "local SSD" in desc, desc


def test_mdinfo_mirrored_while_running():
    with Env() as e:
        sa.MDINFO_MIRROR_S = 0.2
        mirrored = {}

        def slow(wd):
            write(os.path.join(wd, "mdinfo"), "Completed: 25\n")
            time.sleep(1.0)
            p = os.path.join(e.run, "mdinfo")
            mirrored["text"] = read(p) if os.path.exists(p) else None
            write(os.path.join(wd, "mdinfo"), "Completed: 50\n")

        sa.launch_everything = fake_pmemd(extra=slow)[0]
        status, desc = e.run_local()
        assert status == 0, desc
        assert mirrored["text"] == b"Completed: 25\n", mirrored
        assert read(os.path.join(e.run, "mdinfo")) == b"Completed: 50\n"  # final copy-back wins


def test_run_bundle_runs_both_paths_under_sigterm_bypass():
    """run_bundle_runs returns one result per run, in order, with and without a local-SSD folder, while the parent
    ignores SIGTERM like a submitit job does. (The shutdown race it guards against cannot be forced here; this checks
    the code path and that shutdown completes.)"""
    import signal

    with Env() as e:
        runs = []
        for k in range(3):
            d = f"{e.run}_{k}"
            shutil.copytree(e.run, d)
            runs.append((d, "topology.parm7", "selected_respawn.rst"))
        sa.launch_everything = fake_pmemd()[0]
        old = signal.signal(signal.SIGTERM, lambda s, f: None)
        signal.alarm(120)  # a hang fails the test instead of blocking forever
        try:
            res = sa.run_bundle_runs(runs)
            assert [r[0] for r in res] == [0, 0, 0] and all("local SSD" in r[1] for r in res), res
            assert [os.path.basename(r[1].split("local SSD ")[1].split(";")[0]) for r in res] == \
                [os.path.basename(r[0]) for r in runs]
            shutil.rmtree(e.job_dir)  # no local-SSD folder -> runs write to their run folders
            for d, _, _ in runs:
                for n in os.listdir(d):
                    if n.endswith((".out", ".nc", ".rst")) and n not in ("selected_respawn.rst",):
                        os.remove(os.path.join(d, n))
            res = sa.run_bundle_runs(runs)
            assert [r[0] for r in res] == [0, 0, 0] and not any("local SSD" in r[1] for r in res), res
            assert all(os.path.exists(os.path.join(d, "prod_traj.nc")) for d, _, _ in runs)
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGTERM, old)


def test_slurm_request_lines():
    assert sr.local_ssd_parameters(None) == {}
    with Env() as e:
        ex = submitit.AutoExecutor(folder=e.tmp, cluster="slurm")
        ex.update_parameters(slurm_partition="proxima", **sr.local_ssd_parameters("100G"))
        text = ex._executor._make_submission_file_text("echo", "uid")
        lines = text.splitlines()
        assert "#SBATCH --constraint=local_ssd" in lines and "#SBATCH --tmp=100G" in lines, text
        ex2 = submitit.AutoExecutor(folder=e.tmp, cluster="slurm")
        ex2.update_parameters(slurm_partition="proxima", **sr.local_ssd_parameters(None))
        t2 = ex2._executor._make_submission_file_text("echo", "uid")
        assert "--constraint" not in t2 and "--tmp" not in t2, t2


def _node_cfg(**extra):
    d = dict(partition="proxima", time=1440, output="o", name="adaptive", qos="tesla", cluster="eagle",
             account="pl0252-02", gres="gpu:1", memory_gb=8)
    d.update(extra)
    return conf.SlurmConfig(**d)


def test_config_field_default_and_validation():
    assert _node_cfg().local_ssd is None
    assert _node_cfg(local_ssd="100G").local_ssd == "100G"
    for bad in ("100", "0G", "1.5T", "100GB", "-1G"):
        try:
            _node_cfg(local_ssd=bad)
        except Exception:
            continue
        raise AssertionError(f"local_ssd={bad!r} was accepted")


OLD_CHK = "/mnt/storage_5/scratch/pl0252-02/asmd/asmd_runs/linb-wt_be/workdir/1_presim.chkpoint"


def test_old_checkpoint_defaults_to_off():
    if not os.path.exists(OLD_CHK):
        print("  (skipped: real pre-change checkpoint not available)")
        return
    with open(OLD_CHK, "rb") as f:  # written by the code before local_ssd existed (read-only here)
        cfg = pickle.load(f).config
    assert sr.local_ssd(cfg) is None
    cfg.slurm_node.local_ssd = "100G"  # what --local-ssd does after loading
    assert sr.local_ssd(cfg) == "100G"
    assert sr.local_ssd_parameters(sr.local_ssd(cfg)) == {
        "slurm_constraint": "local_ssd", "slurm_additional_parameters": {"tmp": "100G"}}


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
