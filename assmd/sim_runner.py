#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Mar 27 01:19:46 2025

@author: igor
"""
import logging
import time
import os
import submitit as submit
from typing import Tuple

from assmd import file_structure as fs
from assmd import config as conf
from assmd import sim_api as sa


def check_file_exists(directory: str, filename: str) -> bool:
    """
    Check if a file exists in the given directory and has non-zero size.

    Args:
        directory (str): Directory path to check
        filename (str): Name of the file to check

    Returns:
        bool: True if file exists and has size > 0, False otherwise
    """
    try:
        file_path = os.path.join(directory, filename)
        if not os.path.exists(file_path):
            return False
        return os.path.getsize(file_path) > 0
    except (OSError, IOError):
        return False


def check_log_for_string(
    directory: str, log_filename: str, search_string: str, max_lines: int = 100
) -> bool:
    """
    Check if a string exists in the last N lines of a log file.

    Args:
        directory (str): Directory containing the log file
        log_filename (str): Name of the log file
        search_string (str): String to search for
        max_lines (int): Maximum number of lines to check from end of file

    Returns:
        bool: True if string found in last max_lines, False otherwise
    """
    try:
        log_path = os.path.join(directory, log_filename)
        if not os.path.exists(log_path):
            return False

        with open(log_path, "r") as f:
            # Read all lines
            lines = f.readlines()

            # Check only the last max_lines
            lines_to_check = lines[-max_lines:] if len(lines) > max_lines else lines

            # Search for the string
            for line in lines_to_check:
                if search_string in line:
                    return True

        return False

    except (OSError, IOError, UnicodeDecodeError):
        return False


def validate_simulation_outputs(directory: str, job_type: str) -> tuple[bool, str]:
    """
    Validate simulation outputs for a specific job type.

    Args:
        directory (str): Directory containing simulation outputs
        job_type (str): Type of job ('heating', 'equilibration', 'production')

    Returns:
        tuple[bool, str]: (success, message)
    """
    # Define expected files for each job type
    expected_files = {
        "heating": ["heating_coords.rst", "heating_traj.nc"],
        "equil": ["equil_coords.rst", "equil_traj.nc"],
        "prod": ["prod_traj.nc", "prod_coords.rst"],
    }

    # Define common log files to check
    log_files = [f"{job_type}_log.out"]

    # Check expected files exist
    files_to_check = expected_files.get(job_type, [])
    for filename in files_to_check:
        if not check_file_exists(directory, filename):
            return False, f"Missing or empty file: {filename}"

    # Check for completion string in any of the log files
    completion_found = False
    for log_file in log_files:
        if check_log_for_string(directory, log_file, "Total wall time"):
            completion_found = True
            break

    if not completion_found:
        return False, "No completion marker ('Total wall time') found in log files"

    # production trajectory: exactly nstlim // ntwx frames (a full disk or quota makes pmemd lose frames silently)
    if job_type == "prod" and os.path.exists(os.path.join(directory, "prod.in")):
        want = sa.expected_frames(os.path.join(directory, "prod.in"))
        got = sa.netcdf_frames(os.path.join(directory, "prod_traj.nc"))
        if want is not None and got != want:
            return False, f"prod_traj.nc has {got} frames, expected {want} (nstlim // ntwx of prod.in)"

    return True, "All checks passed"


def runs_per_gpu(config: conf.JobConfig) -> int:
    """Simulations per GPU job. Checkpoints written before this option existed hold a config without the field: 1."""
    return int(getattr(config.slurm_node, "runs_per_gpu", 1) or 1)


def local_ssd(config: conf.JobConfig):
    """--tmp size of the node-local SSD requested for bundle jobs (e.g. "100G"), or None. Checkpoints written before
    this option existed hold a config without the field: None."""
    return getattr(config.slurm_node, "local_ssd", None) or None


def mps_thread_percentage(config: conf.JobConfig):
    """CUDA_MPS_ACTIVE_THREAD_PERCENTAGE of the runs in a bundle, or None (no cap). Checkpoints written before this
    option existed hold a config without the field: None."""
    return getattr(config.slurm_node, "mps_thread_percentage", None) or None


def exclude_parameters(slurm_config) -> dict:
    """submitit parameter for SLURM --exclude from slurm_node / slurm_master.exclude (absent in older checkpoints)."""
    nodes = getattr(slurm_config, "exclude", None)
    return {"slurm_exclude": nodes} if nodes else {}


def local_ssd_parameters(ssd) -> dict:
    """submitit parameters for eagle's managed node-local SSD: #SBATCH --constraint=local_ssd and --tmp=<ssd>.
    The prolog then creates /mnt/local/job_<SLURM_JOB_ID>_scratch, which sim_api.launch_bundle uses."""
    return {"slurm_constraint": "local_ssd", "slurm_additional_parameters": {"tmp": ssd}} if ssd else {}


def node_executor(config: conf.JobConfig, k: int = 1):
    """submitit executor for simulation jobs, each running k simulations on one GPU (k > 1: sim_api.launch_bundle via
    MPS; CPUs and memory scale with k, and the local SSD is requested if configured)."""
    node = config.slurm_node
    max_conc = config.general.max_concurent
    executor = submit.AutoExecutor(folder=config.slurm_log_dir)
    executor.update_parameters(
        timeout_min=node.time,
        slurm_partition=node.partition,
        slurm_job_name=node.name,
        cpus_per_task=node.ncpus * k,
        mem_gb=node.memory_gb * k if node.memory_gb else None,
        slurm_gres=node.gres,
        slurm_account=node.account,
        slurm_qos=node.qos,
        slurm_array_parallelism=-(-max_conc // k) if max_conc else None,
        slurm_setup=node.setup_commands,
        **local_ssd_parameters(local_ssd(config) if k > 1 else None),
        **exclude_parameters(node),
    )
    return executor


def processing_executor(config: conf.JobConfig):
    """submitit executor for the processing job of an epoch (adaptive_processing.processSimulations)."""
    master = config.slurm_master
    executor = submit.AutoExecutor(folder=config.slurm_log_dir)
    executor.update_parameters(
        timeout_min=master.time,
        tasks_per_node=1,
        nodes=1,
        slurm_partition=master.partition,
        slurm_job_name=master.name,
        cpus_per_task=master.ncpus,
        mem_gb=master.memory_gb,
        local_setup=master.setup_commands,
        slurm_account=master.account,
        slurm_setup=master.setup_commands,
        **exclude_parameters(master),
    )
    return executor


def make_bundles(indices: list, k: int) -> list:
    """Consecutive groups of at most k run indices, in order (50 runs, k=3 -> 16 x 3 + 1 x 2)."""
    return [list(indices[i : i + k]) for i in range(0, len(indices), k)]


def run_packed(n_runs, k, submit_bundles, run_ok, update_rate, epoch_num, logger, sleep=time.sleep):
    """Scheduling logic of a packed epoch, independent of SLURM (tested in tests/test_packing.py).

    submit_bundles(list of index lists) -> list of (job, indices); job has .done() and .result() -> list of
        (status, desc), one per index. Called again for retries.
    run_ok(index) -> (ok, desc): checks the run's production outputs (validate_simulation_outputs).
    Each run gets at most one retry, with the same job function (for the full protocol: heating + equilibration +
    production again; a respawn frame has no velocities, so production alone cannot be retried with irest=1), grouped
    again into bundles of up to k.
    Returns one (status, desc) per run in index order; status 0 only if the run's outputs pass run_ok.
    """
    results = [None] * n_runs
    retried = [False] * n_runs
    active = submit_bundles(make_bundles(list(range(n_runs)), k))
    while active:
        sleep(update_rate)
        still, retry = [], []
        for job, idx in active:
            if not job.done():
                still.append((job, idx))
                continue
            try:
                res = list(job.result())
                if len(res) != len(idx):
                    raise RuntimeError(f"bundle returned {len(res)} results for {len(idx)} runs")
            except Exception as e:  # noqa: BLE001 - whole bundle failed (node failure, MPS not starting, ...)
                logger.error(f"Bundle for seeds {idx} threw exception: {e}")
                res = [(-1, f"Exception: {e}")] * len(idx)
            for i, r in zip(idx, res):
                ok, desc = run_ok(i)
                if ok and r[0] == 0:
                    results[i] = r
                elif not retried[i]:
                    logger.info(f"Resubmitting failed run for seed {i} in epoch {epoch_num} (full protocol)")
                    reason = r[1] if ok else desc if r[0] == 0 else f"{desc}; job result: {r[1]}"
                    logger.info(f"due to {reason}")
                    retried[i] = True
                    retry.append(i)
                else:
                    logger.error(f"job for seed {i} was already resubmitted")
                    results[i] = r if r[0] != 0 else (-1, desc)
        active = still
        if retry:
            active += submit_bundles(make_bundles(retry, k))
    return results


def _run_stage(config: conf.JobConfig, work_files, epoch_num, k, job, stage, seeded) -> list[Tuple[int, str]]:
    """One stage of an epoch for all runs: SLURM jobs of k runs each (job(runs) -> submitit function and arguments),
    scheduled and retried by run_packed; a run counts as done when its <stage> outputs pass
    validate_simulation_outputs. Before every submission of a run, the inputs of the stages it will run (seeded) get
    that attempt's pmemd seed (sim_api.pmemd_seed)."""
    logger = logging.getLogger(__name__)
    executor = node_executor(config, k)
    entropy = conf.campaign_entropy(config)
    attempts = [0] * len(work_files)

    def submit_bundles(groups):
        submitted = []
        with executor.batch():
            for g in groups:
                for i in g:
                    seeds = {s: sa.pmemd_seed(entropy, epoch_num, i, s, attempts[i]) for s in seeded}
                    for s, ig in seeds.items():
                        sa.set_pmemd_seed(os.path.join(work_files[i][0].abs_path, f"{s}.in"), ig)
                    logger.info(f"seed {i} attempt {attempts[i] + 1}: pmemd ig {seeds}")
                    attempts[i] += 1
                runs = [(work_files[i][0].abs_path, work_files[i][1], work_files[i][2]) for i in g]
                submitted.append((executor.submit(*job(runs)), g))
        for submitted_job, g in submitted:
            logger.info(f"Bundle job {submitted_job.job_id}: seeds {g}" if k > 1 else
                        f"Job {submitted_job.job_id} ({stage}): seeds {g}")
        return submitted

    def run_ok(i):
        return validate_simulation_outputs(work_files[i][0].abs_path, stage)

    return run_packed(len(work_files), k, submit_bundles, run_ok, config.general.update_rate, epoch_num, logger)


def launch_epoch(
    config: conf.JobConfig, workspace: fs.AdaptiveWorkplace, epoch_num
) -> list[Tuple[int, str]]:
    """Run the simulations of an epoch; returns one (status, description) per run (per run and stage if heating or
    equilibration run as separate jobs).

    pre_epoch_heating and pre_epoch_equil (the production setting): every run does heating -> equilibration ->
    production in one job (sim_api.launch_everything), k = runs_per_gpu runs per GPU job (k > 1: through MPS,
    sim_api.launch_bundle). Otherwise each stage is a separate round of one-run jobs."""
    logger = logging.getLogger(__name__)
    logger.info(f"Starting simulations for epoch {epoch_num}")
    work_files = []
    for i in range(config.general.num_seeds):
        rdir = workspace.get_files(
            workspace.get_files_by_tags([f"run_dir_epoch_{epoch_num}", f"run_seed_{i}"])
        )
        topo = workspace.get_files(
            workspace.get_files_by_tags(
                [f"run_epoch_{epoch_num}", f"seed_{i}", "topology"]
            )
        ).filename
        coords = workspace.get_files(
            workspace.get_files_by_tags(
                [f"run_epoch_{epoch_num}", f"seed_{i}", "coords"]
            )
        ).filename
        work_files.append((rdir, topo, coords))

    k = runs_per_gpu(config)
    ssd = local_ssd(config)
    cap = mps_thread_percentage(config)
    if config.general.pre_epoch_heating and config.general.pre_epoch_equil:
        if k > 1:
            node = config.slurm_node
            logger.info(
                f"Packed epoch {epoch_num}: {len(work_files)} runs, {k} per GPU via MPS, "
                f"{len(make_bundles(list(range(len(work_files))), k))} bundle jobs "
                f"({node.ncpus * k} CPUs, {node.memory_gb * k if node.memory_gb else 'default'} GB each, "
                f"local SSD {'--tmp=' + ssd if ssd else 'off'}, MPS thread cap {cap or 'none'} %, "
                f"time limit {node.time} min)"
            )
            outputs = _run_stage(config, work_files, epoch_num, k, lambda runs: (sa.launch_bundle, runs, ssd, cap), "prod",
                                 sa.PMEMD_STAGES)
        else:
            outputs = _run_stage(config, work_files, epoch_num, 1,
                                 lambda runs: (sa.run_list, sa.launch_everything, runs), "prod", sa.PMEMD_STAGES)
    else:
        if k > 1:
            raise ValueError(
                "runs_per_gpu > 1 is implemented only with pre_epoch_heating and pre_epoch_equil both True"
            )
        stages = [(sa.launch_heating, "heating")] if config.general.pre_epoch_heating else []
        stages += [(sa.launch_equil, "equil")] if config.general.pre_epoch_equil else []
        stages += [(sa.launch_prod, "prod")]
        outputs = []
        for launch, stage in stages:
            outputs += _run_stage(config, work_files, epoch_num, 1,
                                  lambda runs, launch=launch: (sa.run_list, launch, runs), stage, (stage,))
            work_files = [(w[0], w[1], f"{stage}_coords.rst") for w in work_files]  # next stage starts from here
    if ssd and k == 1:
        logger.warning("local_ssd is set but used only for packed epochs (runs_per_gpu > 1): runs wrote to their run "
                       "folders")
    logger.info(f"Finished simulations for epoch {epoch_num}")
    return outputs
