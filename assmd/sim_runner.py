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

    return True, "All checks passed"


def runs_per_gpu(config: conf.JobConfig) -> int:
    """Simulations per GPU job. Checkpoints written before this option existed hold a config without the field: 1."""
    return int(getattr(config.slurm_node, "runs_per_gpu", 1) or 1)


def local_ssd(config: conf.JobConfig):
    """--tmp size of the node-local SSD requested for bundle jobs (e.g. "100G"), or None. Checkpoints written before
    this option existed hold a config without the field: None."""
    return getattr(config.slurm_node, "local_ssd", None) or None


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
    Each run gets at most one retry, with the FULL protocol (heating + equilibration + production), grouped again
    into bundles of up to k. (The one-run-per-GPU path retries with production only, from the run's start
    coordinates: a respawn frame has no velocities, so that retry cannot work with irest=1.)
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
                    logger.info(f"due to {desc if not ok else r[1]}")
                    retried[i] = True
                    retry.append(i)
                else:
                    logger.error(f"job for seed {i} was already resubmitted")
                    results[i] = r if r[0] != 0 else (-1, desc)
        active = still
        if retry:
            active += submit_bundles(make_bundles(retry, k))
    return results


def _launch_epoch_packed(config: conf.JobConfig, work_files, epoch_num, k) -> list[Tuple[int, str]]:
    """One GPU job per bundle of k simulations, run concurrently through MPS (sim_api.launch_bundle)."""
    logger = logging.getLogger(__name__)
    node = config.slurm_node
    ssd = local_ssd(config)
    executor = node_executor(config, k)
    logger.info(
        f"Packed epoch {epoch_num}: {len(work_files)} runs, {k} per GPU via MPS, "
        f"{len(make_bundles(list(range(len(work_files))), k))} bundle jobs "
        f"({node.ncpus * k} CPUs, {node.memory_gb * k if node.memory_gb else 'default'} GB each, "
        f"local SSD {'--tmp=' + ssd if ssd else 'off'})"
    )

    def submit_bundles(groups):
        submitted = []
        with executor.batch():
            for g in groups:
                runs = [(work_files[i][0].abs_path, work_files[i][1], work_files[i][2]) for i in g]
                submitted.append((executor.submit(sa.launch_bundle, runs), g))
        for job, g in submitted:
            logger.info(f"Bundle job {job.job_id}: seeds {g}")
        return submitted

    def run_ok(i):
        return validate_simulation_outputs(work_files[i][0].abs_path, "prod")

    results = run_packed(
        len(work_files), k, submit_bundles, run_ok, config.general.update_rate, epoch_num, logger
    )
    logger.info(f"Finished simulations for epoch {epoch_num}")
    return results


def launch_epoch(
    config: conf.JobConfig, workspace: fs.AdaptiveWorkplace, epoch_num
) -> list[Tuple[int, str]]:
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
    if k > 1:
        if not (config.general.pre_epoch_heating and config.general.pre_epoch_equil):
            raise ValueError(
                "runs_per_gpu > 1 is implemented only with pre_epoch_heating and pre_epoch_equil both True"
            )
        return _launch_epoch_packed(config, work_files, epoch_num, k)
    if local_ssd(config):
        logger.warning("local_ssd is set but used only for packed epochs (runs_per_gpu > 1): runs write to their run "
                       "folders")

    executor = node_executor(config)
    outputs = []
    if config.general.pre_epoch_heating and config.general.pre_epoch_equil:
        # everything run
        jobs = []
        with executor.batch():
            for wfiles in work_files:
                job = executor.submit(
                    sa.launch_everything, wfiles[0].abs_path, wfiles[1], wfiles[2]
                )
                jobs.append(job)

        # Track resubmitted jobs
        resubmitted = [False] * len(jobs)
        pending_jobs = list(range(len(jobs)))

        while pending_jobs:
            time.sleep(config.general.update_rate)
            for idx in pending_jobs.copy():
                if jobs[idx].done():
                    pending_jobs.remove(idx)
                    try:
                        result = jobs[idx].result()
                    except Exception as e:
                        logger.error(f"Job {idx} threw exception: {e}")
                        result = (-1, f"Exception: {str(e)}")  # Treat as failed job
                    status, desc = validate_simulation_outputs(
                        work_files[idx][0].abs_path, "prod"
                    )
                    if not status or result[0] != 0:
                        if not resubmitted[idx]:
                            # Resubmit failed job
                            logger.info(
                                f"Resubmitting failed prod job for seed {idx} in epoch {epoch_num}"
                            )
                            logger.info(f"due to {desc}")
                            new_job = executor.submit(
                                sa.launch_prod,
                                work_files[idx][0].abs_path,
                                work_files[idx][1],
                                work_files[idx][2],
                            )
                            jobs[idx] = new_job
                            resubmitted[idx] = True
                            pending_jobs.append(idx)
                        else:
                            logger.error(f"job for seed {idx} was already resubmitted")

        # Collect all results in original order
        outputs += [jobs[i].result() for i in range(len(jobs))]
    else:
        if config.general.pre_epoch_heating:
            n_work_files = []
            jobs = []
            with executor.batch():
                for wfiles in work_files:
                    job = executor.submit(
                        sa.launch_heating, wfiles[0].abs_path, wfiles[1], wfiles[2]
                    )
                    jobs.append(job)
                    n_work_files.append((wfiles[0], wfiles[1], "heating_coords.rst"))

            # Track resubmitted jobs
            resubmitted = [False] * len(jobs)
            pending_jobs = list(range(len(jobs)))

            while pending_jobs:
                time.sleep(config.general.update_rate)
                for idx in pending_jobs.copy():
                    if jobs[idx].done():
                        pending_jobs.remove(idx)
                        try:
                            result = jobs[idx].result()
                        except Exception as e:
                            logger.error(f"Job {idx} threw exception: {e}")
                            result = (-1, f"Exception: {str(e)}")  # Treat as failed job
                        status, desc = validate_simulation_outputs(
                            work_files[idx][0].abs_path, "heating"
                        )
                        if not status or result[0] != 0:
                            if not resubmitted[idx]:
                                # Resubmit failed job
                                logger.info(
                                    f"Resubmitting failed heating job for seed {idx} in epoch {epoch_num}"
                                )
                                logger.info(f"due to {desc}")
                                new_job = executor.submit(
                                    sa.launch_heating,
                                    work_files[idx][0].abs_path,
                                    work_files[idx][1],
                                    work_files[idx][2],
                                )
                                jobs[idx] = new_job
                                resubmitted[idx] = True
                                pending_jobs.append(idx)
                            else:
                                logger.error(
                                    f"job for seed {idx} was already resubmitted"
                                )

            # Collect all results in original order
            outputs = [jobs[i].result() for i in range(len(jobs))]
            work_files = n_work_files

        if config.general.pre_epoch_equil:
            n_work_files = []
            jobs = []
            with executor.batch():
                for wfiles in work_files:
                    job = executor.submit(
                        sa.launch_equil, wfiles[0].abs_path, wfiles[1], wfiles[2]
                    )
                    jobs.append(job)
                    n_work_files.append((wfiles[0], wfiles[1], "equil_coords.rst"))

            # Track resubmitted jobs
            resubmitted = [False] * len(jobs)
            pending_jobs = list(range(len(jobs)))

            while pending_jobs:
                time.sleep(config.general.update_rate)
                for idx in pending_jobs.copy():
                    if jobs[idx].done():
                        pending_jobs.remove(idx)
                        try:
                            result = jobs[idx].result()
                        except Exception as e:
                            logger.error(f"Job {idx} threw exception: {e}")
                            result = (-1, f"Exception: {str(e)}")  # Treat as failed job
                        status, desc = validate_simulation_outputs(
                            work_files[idx][0].abs_path, "equil"
                        )
                        if not status or result[0] != 0:
                            if not resubmitted[idx]:
                                # Resubmit failed job
                                logger.info(
                                    f"Resubmitting failed equil job for seed {idx} in epoch {epoch_num}"
                                )
                                logger.info(f"due to {desc}")
                                new_job = executor.submit(
                                    sa.launch_equil,
                                    work_files[idx][0].abs_path,
                                    work_files[idx][1],
                                    work_files[idx][2],
                                )
                                jobs[idx] = new_job
                                resubmitted[idx] = True
                                pending_jobs.append(idx)
                            else:
                                logger.error(
                                    f"job for seed {idx} was already resubmitted"
                                )

            # Collect all results in original order
            outputs += [jobs[i].result() for i in range(len(jobs))]
            work_files = n_work_files

        # Production run
        jobs = []
        with executor.batch():
            for wfiles in work_files:
                job = executor.submit(
                    sa.launch_prod, wfiles[0].abs_path, wfiles[1], wfiles[2]
                )
                jobs.append(job)

        # Track resubmitted jobs
        resubmitted = [False] * len(jobs)
        pending_jobs = list(range(len(jobs)))

        while pending_jobs:
            time.sleep(config.general.update_rate)
            for idx in pending_jobs.copy():
                if jobs[idx].done():
                    pending_jobs.remove(idx)
                    try:
                        result = jobs[idx].result()
                    except Exception as e:
                        logger.error(f"Job {idx} threw exception: {e}")
                        result = (-1, f"Exception: {str(e)}")  # Treat as failed job
                    status, desc = validate_simulation_outputs(
                        work_files[idx][0].abs_path, "prod"
                    )
                    if not status or result[0] != 0:
                        if not resubmitted[idx]:
                            # Resubmit failed job
                            logger.info(
                                f"Resubmitting failed prod job for seed {idx} in epoch {epoch_num}"
                            )
                            logger.info(f"due to {desc}")
                            new_job = executor.submit(
                                sa.launch_prod,
                                work_files[idx][0].abs_path,
                                work_files[idx][1],
                                work_files[idx][2],
                            )
                            jobs[idx] = new_job
                            resubmitted[idx] = True
                            pending_jobs.append(idx)
                        else:
                            logger.error(f"job for seed {idx} was already resubmitted")

        # Collect all results in original order
        outputs += [jobs[i].result() for i in range(len(jobs))]

    logger.info(f"Finished simulations for epoch {epoch_num}")
    return outputs
