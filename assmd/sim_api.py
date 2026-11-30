import errno
import re
import shutil
import subprocess
import os
import tempfile
import threading
import time
from typing import Tuple

# eagle's prolog creates <LOCAL_SSD_ROOT>/job_<SLURM_JOB_ID>_scratch for jobs submitted with --constraint=local_ssd
# --tmp=<size> (quota = size; deleted by the epilog after the job). Module constants so tests can redirect them.
LOCAL_SSD_ROOT = "/mnt/local"
MDINFO_MIRROR_S = 300  # a run on local SSD copies its mdinfo to the run folder this often (progress stays visible)
RUN_INPUTS = ("heating.in", "equil.in", "prod.in")  # read by launch_everything besides topology and coords


def safe_chdir(directory, max_retries=5, retry_delay=600):
    """chdir, retrying a stale NFS file handle (ESTALE) every retry_delay s; raises when it cannot change directory."""
    for attempt in range(max_retries):
        try:
            os.chdir(directory)
            return True
        except OSError as e:
            if e.errno == errno.ESTALE:  # Stale file handle
                print(
                    f"Stale file handle on attempt {attempt+1}, retrying in {retry_delay}s..."
                )
                time.sleep(retry_delay)
                continue
            else:
                raise  # Re-raise if it's a different error

    # all retries failed: never go on in the wrong folder (pmemd would write another run's files)
    raise OSError(errno.ESTALE, f"Failed to change to directory {directory} after {max_retries} attempts")


def _launch_everything_safe(working_directory, topology, coords) -> Tuple[int, str]:
    """launch_everything for one run inside a bundle; an exception becomes a failed result instead of killing the
    whole bundle."""
    try:
        return launch_everything(working_directory, topology, coords)
    except Exception as e:  # noqa: BLE001 - reported back to the sampler as a failed run
        return -1, f"Exception in {working_directory}: {e!r}"


def run_list(launch, runs) -> list:
    """launch(working_directory, topology, coords) for every run in turn: the job function of one-simulation-per-GPU
    jobs (runs_per_gpu = 1). Returns one (status, description) per run, like launch_bundle; an exception becomes a
    failed result."""
    results = []
    for working_directory, topology, coords in runs:
        try:
            results.append(launch(working_directory, topology, coords))
        except Exception as e:  # noqa: BLE001 - reported back to the sampler as a failed run
            results.append((-1, f"Exception in {working_directory}: {e!r}"))
    return results


def local_ssd_dir():
    """This job's node-local SSD folder, or None (job submitted without --constraint=local_ssd --tmp=..., or the
    prolog did not create the folder). With None the runs write to their run folders exactly as before."""
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        return None
    d = os.path.join(LOCAL_SSD_ROOT, f"job_{job}_scratch")
    return d if os.path.isdir(d) and os.access(d, os.W_OK | os.X_OK) else None


def netcdf_frames(path):
    """Number of frames (records) of a NetCDF classic or 64-bit-offset file (AMBER trajectories: CDF-2), read from
    the header (bytes 4-7, big-endian numrecs); None for any other format."""
    with open(path, "rb") as f:
        head = f.read(8)
    if len(head) < 8 or head[:3] != b"CDF" or head[3] not in (1, 2):
        return None
    return int.from_bytes(head[4:8], "big")


def expected_frames(mdin):
    """Frames pmemd writes to the trajectory, nstlim // ntwx from an AMBER input file; None if either is missing."""
    with open(mdin) as f:
        txt = f.read()
    nstlim, ntwx = re.search(r"\bnstlim\s*=\s*(\d+)", txt), re.search(r"\bntwx\s*=\s*(\d+)", txt)
    if not (nstlim and ntwx) or int(ntwx.group(1)) == 0:
        return None
    return int(nstlim.group(1)) // int(ntwx.group(1))


PMEMD_STAGES = ("heating", "equil", "prod")  # <stage>.in in every run folder
# pmemd maps ig one-to-one onto its CPU generator's two seeds only below 31328 * 30081 (random.F90, amrset_gen); the
# GPU generator takes ig as it is (curandSetPseudoRandomGeneratorSeed). Seeds stay in [1, PMEMD_SEED_RANGE].
PMEMD_SEED_RANGE = 31328 * 30081 - 1
SEED_MARK = "! run seed written by assmd"


def pmemd_seed(entropy, epoch_num, run, stage, attempt) -> int:
    """Random seed (ig) of one pmemd stage of one run attempt: 1 + (entropy + index) mod PMEMD_SEED_RANGE, where index
    numbers (epoch, run < 10000, stage, attempt < 10) without gaps. So all seeds of a campaign differ (copies of one
    respawn frame diverge; a retry does not repeat the failed trajectory) and follow from the logged entropy."""
    if not (0 <= run < 10000 and 0 <= attempt < 10):
        raise ValueError(f"run {run} / attempt {attempt} outside the seed numbering")
    index = ((epoch_num * 10000 + run) * len(PMEMD_STAGES) + PMEMD_STAGES.index(stage)) * 10 + attempt
    return 1 + (entropy + index) % PMEMD_SEED_RANGE


def set_pmemd_seed(mdin, seed):
    """Write 'ig = seed' into the &cntrl namelist of an AMBER input, right after '&cntrl', replacing a line written
    before by this function (marked SEED_MARK)."""
    with open(mdin) as f:
        lines = [line for line in f if SEED_MARK not in line]
    for i, line in enumerate(lines):
        if line.strip().lower().startswith("&cntrl"):
            lines.insert(i + 1, f"  ig = {seed},  {SEED_MARK}\n")
            break
    else:
        raise ValueError(f"{mdin}: no &cntrl namelist")
    with open(mdin, "w") as f:
        f.writelines(lines)


def sets_seed(mdin) -> bool:
    """True if the &cntrl namelist of an AMBER input assigns ig itself (comments after '!' ignored)."""
    inside = False
    with open(mdin) as f:
        for line in f:
            text = line.split("!")[0]
            if text.strip().lower().startswith("&cntrl"):
                inside = True
            elif inside and text.strip().startswith("/"):
                return False
            if inside and re.search(r"(?i)(^|[\s,])ig\s*=", text):
                return True
    return False


def _copy_verified(src, dst):
    """Copy src -> dst through a temporary name next to dst, fsync, compare sizes, then rename (atomic: dst is either
    the old file or the complete new one, never a partial copy)."""
    tmp = os.path.join(os.path.dirname(dst), f".{os.path.basename(dst)}.from_ssd")
    with open(src, "rb") as fi, open(tmp, "wb") as fo:
        shutil.copyfileobj(fi, fo, 16 * 1024 * 1024)
        fo.flush()
        os.fsync(fo.fileno())
    if os.path.getsize(tmp) != os.path.getsize(src):
        raise OSError(f"size mismatch after copying {src} -> {tmp}")
    os.replace(tmp, dst)


def _mirror_mdinfo(local_dir, run_dir, stop):
    """Copy local mdinfo to the run folder every MDINFO_MIRROR_S s. A stalled shared file system blocks only this
    thread, never pmemd. (If it is stuck when the run ends, its late rename may leave an older mdinfo: mdinfo is
    informational only, the sampler never reads it.)"""
    src = os.path.join(local_dir, "mdinfo")
    while not stop.wait(MDINFO_MIRROR_S):
        try:
            if os.path.exists(src):
                _copy_verified(src, os.path.join(run_dir, "mdinfo"))
        except OSError as e:
            print(f"mdinfo mirror {run_dir}: {e!r}", flush=True)


def launch_everything_local(working_directory, topology, coords, local_root) -> Tuple[int, str]:
    """launch_everything on the node-local SSD.

    Copies the run's inputs (RUN_INPUTS, topology, coords) to <local_root>/<run folder name>, runs heating ->
    equilibration -> production there (mdinfo mirrored to the run folder), then copies every output back into the
    run folder (_copy_verified), also after a failed run, so its logs are kept. The sampler checks the run folder
    afterwards exactly as before (validate_simulation_outputs).
    A production trajectory with a frame count other than nstlim // ntwx is reported as failed (status -1): a full
    local quota makes pmemd lose NetCDF writes without exiting non-zero (seen on scratch on 2026-11-23).
    """
    run_dir = os.path.abspath(working_directory)
    local_dir = os.path.join(local_root, os.path.basename(run_dir.rstrip("/")))
    os.makedirs(local_dir)
    local_name = {}
    for f in (topology, coords):
        local_name[f] = os.path.basename(f)
        shutil.copyfile(f if os.path.isabs(f) else os.path.join(run_dir, f), os.path.join(local_dir, local_name[f]))
    for f in RUN_INPUTS:
        shutil.copyfile(os.path.join(run_dir, f), os.path.join(local_dir, f))
    inputs = set(os.listdir(local_dir))

    stop = threading.Event()
    mirror = threading.Thread(target=_mirror_mdinfo, args=(local_dir, run_dir, stop), daemon=True)
    mirror.start()
    try:
        status, desc = launch_everything(local_dir, local_name[topology], local_name[coords])
    except Exception as e:  # noqa: BLE001 - still copy back whatever was written
        status, desc = -1, f"Exception in {local_dir}: {e!r}"
    finally:
        stop.set()
        mirror.join(timeout=120)

    if status == 0:
        want = expected_frames(os.path.join(local_dir, "prod.in"))
        try:
            got = netcdf_frames(os.path.join(local_dir, "prod_traj.nc"))
        except OSError:  # no trajectory: fail the run, but still copy back the logs below
            got = None
        if want is not None and got != want:
            status, desc = -1, f"prod_traj.nc on local SSD has {got} frames, expected {want} (nstlim/ntwx); {desc}"

    copied = []
    for name in sorted(os.listdir(local_dir)):
        src = os.path.join(local_dir, name)
        if name in inputs or not os.path.isfile(src):
            continue
        _copy_verified(src, os.path.join(run_dir, name))
        copied.append(name)
    return status, f"{desc} [ran on local SSD {local_dir}; copied back {len(copied)} files]"


def _launch_everything_local_safe(working_directory, topology, coords, local_root) -> Tuple[int, str]:
    """launch_everything_local for one run inside a bundle; an exception (e.g. a failed copy-back) becomes a failed
    result, so the sampler retries the run."""
    try:
        return launch_everything_local(working_directory, topology, coords, local_root)
    except Exception as e:  # noqa: BLE001
        return -1, f"Exception (local SSD) in {working_directory}: {e!r}"


def run_bundle_runs(runs) -> list:
    """The part of launch_bundle after MPS is up: one process per run (fork), on the node-local SSD if this job has
    a local-SSD folder (local_ssd_dir), else in the run folders. Returns one (status, description) per run."""
    import multiprocessing as mp

    local_root = local_ssd_dir()
    if local_root:
        print(f"launch_bundle: node-local SSD {local_root}: runs execute there, outputs copied back", flush=True)
        target, args = _launch_everything_local_safe, [(*r, local_root) for r in runs]
    else:
        print("launch_bundle: no node-local SSD folder for this job: runs write to their run folders", flush=True)
        target, args = _launch_everything_safe, runs
    # close() + join() before leaving the with block: Pool.__exit__ calls terminate(), which takes the task queue's
    # lock for good and SIGTERMs workers that are still alive. Workers forked from a submitit job inherit its
    # "Bypassing signal SIGTERM" handler, so such a worker survives, waits for that lock forever and the bundle hangs
    # until its time limit (seen 2026-11-25 in a test with two runs ending in the same second).
    with mp.get_context("fork").Pool(processes=len(runs)) as pool:
        results = pool.starmap(target, args)
        pool.close()
        pool.join()
    return results


def _mps_control(command: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["nvidia-cuda-mps-control"], input=command + "\n", text=True, capture_output=True
    )


def ssd_bytes(size: str) -> int:
    """Bytes of a SLURM size such as '100G' (M/G/T, powers of 1024 as in SLURM)."""
    return int(size[:-1]) * 1024 ** "MGT".index(size[-1]) * 1024 ** 2


def launch_bundle(runs, local_ssd_size=None, mps_thread_percentage=None) -> list:
    """Run several simulations concurrently on the ONE GPU of this job through NVIDIA MPS.

    runs: list of (working_directory, topology, coords); each run does exactly what launch_everything does
    (heating -> equilibration -> production), in its own process (launch_everything changes directory).
    Returns one (status, description) per run, in the order of `runs`.

    Without MPS, time-sliced sharing of a GPU is ~3x SLOWER in total than one run per GPU (benchmark 2026-11-23),
    so if the MPS daemon cannot be started this raises instead of running the bundle unshared.
    local_ssd_size: the --tmp the job requested (e.g. '100G'). If the job's local-SSD folder exists but its file system
    has less free space than that (SLURM does not guarantee it: other users' data, gpu13 2026-11-26), every run is
    reported failed without starting, so the sampler retries them.
    mps_thread_percentage: if set, every run may use at most this percentage of the GPU's SMs
    (CUDA_MPS_ACTIVE_THREAD_PERCENTAGE, inherited by the pmemd processes; their mdout reports the SMs they see).
    The MPS pipe directory holds a UNIX socket, which NFS/Lustre cannot hold: it lives in /tmp (tmpfs on eagle's GPU
    nodes, a few KB of the job's memory). One daemon per job; it only sees this job's GPU (CUDA_VISIBLE_DEVICES).
    """
    runs = [tuple(r) for r in runs]
    local_root = local_ssd_dir()
    if local_root and local_ssd_size:
        free = shutil.disk_usage(local_root).free
        if free < ssd_bytes(local_ssd_size):
            msg = (f"local SSD {local_root} has {free / 1024**3:.1f} GiB free, less than the requested --tmp "
                   f"{local_ssd_size}: bundle not started")
            print(f"launch_bundle: {msg}", flush=True)
            return [(-1, msg)] * len(runs)
    job_id = os.environ.get("SLURM_JOB_ID", "nojob")
    mps_root = tempfile.mkdtemp(prefix=f"assmd_mps_{job_id}_", dir="/tmp")
    saved = {k: os.environ.get(k) for k in ("CUDA_MPS_PIPE_DIRECTORY", "CUDA_MPS_LOG_DIRECTORY",
                                            "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE")}
    if mps_thread_percentage:
        os.environ["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(int(mps_thread_percentage))
    os.environ["CUDA_MPS_PIPE_DIRECTORY"] = os.path.join(mps_root, "pipe")
    os.environ["CUDA_MPS_LOG_DIRECTORY"] = os.path.join(mps_root, "log")
    os.makedirs(os.environ["CUDA_MPS_PIPE_DIRECTORY"])
    os.makedirs(os.environ["CUDA_MPS_LOG_DIRECTORY"])
    started = False
    try:
        r = subprocess.run(["nvidia-cuda-mps-control", "-d"], text=True, capture_output=True)
        if r.returncode != 0:
            raise RuntimeError(f"nvidia-cuda-mps-control -d failed ({r.returncode}): {r.stderr.strip()}")
        started = True
        for _ in range(15):  # wait until the control daemon answers
            if _mps_control("get_server_list").returncode == 0:
                break
            time.sleep(1)
        else:
            raise RuntimeError("MPS control daemon does not answer")
        print(
            f"launch_bundle: {len(runs)} runs on GPU {os.environ.get('CUDA_VISIBLE_DEVICES', '?')} via MPS "
            f"(pipe {os.environ['CUDA_MPS_PIPE_DIRECTORY']}, thread cap {mps_thread_percentage or 'none'} %)",
            flush=True,
        )
        for wd, _, _ in runs:
            print(f"launch_bundle:   {wd}", flush=True)
        results = run_bundle_runs(runs)
        print(f"launch_bundle: results {[res[0] for res in results]}", flush=True)
        return results
    finally:
        if started:
            servers = _mps_control("get_server_list").stdout.split()
            print(f"launch_bundle: MPS servers used {servers}", flush=True)
            _mps_control("quit")
            time.sleep(2)
        log = os.path.join(mps_root, "log", "control.log")
        if os.path.exists(log):
            with open(log) as f:
                tail = f.readlines()[-5:]
            print("launch_bundle: MPS control.log tail:\n" + "".join(tail), flush=True)
        shutil.rmtree(mps_root, ignore_errors=True)
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _pmemd(stage, topology, coords, ref=None) -> Tuple[int, str]:
    """pmemd.cuda for one stage in the current folder: <stage>.in -> <stage>_log.out, <stage>_coords.rst,
    <stage>_traj.nc (positional restraints on ref if given). Returns (0, command) or (-1, command + exit status + the
    end of pmemd's stderr)."""
    cmd = ["pmemd.cuda", "-O", "-i", f"{stage}.in", "-p", topology, "-c", coords, "-o", f"{stage}_log.out",
           "-r", f"{stage}_coords.rst", "-x", f"{stage}_traj.nc"]
    if ref is not None:
        cmd += ["-ref", ref]
    try:
        subprocess.run(cmd, check=True, text=True, capture_output=True)
    except subprocess.CalledProcessError as e:
        return -1, f"Command {cmd} returned non-zero exit status {e.returncode}; stderr: {(e.stderr or '').strip()[-1000:]}"
    return 0, " ".join(cmd)


def launch_prod(working_directory, topology, coords) -> Tuple[int, str]:
    safe_chdir(working_directory)
    return _pmemd("prod", topology, coords)


def launch_equil(working_directory, topology, coords) -> Tuple[int, str]:
    safe_chdir(working_directory)
    return _pmemd("equil", topology, coords, ref=coords)


def launch_heating(working_directory, topology, coords) -> Tuple[int, str]:
    safe_chdir(working_directory)
    return _pmemd("heating", topology, coords, ref=coords)


def launch_everything(working_directory, topology, coords) -> Tuple[int, str]:
    """heating (restrained to the start structure) -> equilibration (restrained to the heated structure) -> production,
    in working_directory; stops at the first failing stage and returns its result."""
    safe_chdir(working_directory)
    status, desc = _pmemd("heating", topology, coords, ref=coords)
    if status == 0:
        status, desc = _pmemd("equil", topology, "heating_coords.rst", ref="heating_coords.rst")
    if status == 0:
        status, desc = _pmemd("prod", topology, "equil_coords.rst")
    return status, desc
