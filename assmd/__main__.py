#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Mar 27 13:51:42 2025

@author: igor
"""

import os
import re
import sys
import logging
import argparse
import submitit as submit
from time import sleep

from assmd import config as conf
from assmd import sim_runner as sr
from assmd import workspace as ws
from assmd import checkpointer as chk


def apply_overrides(args, job_def, logger):
    """Command-line settings that override (and are then stored with) the configuration; applied before any job is
    submitted, also before the processing job of a resumed postsim checkpoint."""
    if args.runs_per_gpu is not None:
        job_def.slurm_node.runs_per_gpu = args.runs_per_gpu
    logger.info(f"Simulations per GPU job (runs_per_gpu): {sr.runs_per_gpu(job_def)}")
    if args.local_ssd is not None:
        job_def.slurm_node.local_ssd = None if args.local_ssd.lower() == "off" else args.local_ssd
    logger.info(f"Node-local SSD for bundle jobs (local_ssd): {sr.local_ssd(job_def) or 'off'}")
    if args.mps_thread_percentage is not None:
        job_def.slurm_node.mps_thread_percentage = args.mps_thread_percentage or None
    logger.info(f"MPS thread cap per run (mps_thread_percentage): {sr.mps_thread_percentage(job_def) or 'none'}")
    if args.node_time is not None:
        job_def.slurm_node.time = args.node_time
    logger.info(f"Simulation job time limit (slurm_node.time): {job_def.slurm_node.time} min")
    if args.exclude_nodes is not None:
        job_def.slurm_node.exclude = job_def.slurm_master.exclude = args.exclude_nodes or None
    logger.info(f"Excluded nodes (slurm_node / slurm_master.exclude): {getattr(job_def.slurm_node, 'exclude', None)} / "
                f"{getattr(job_def.slurm_master, 'exclude', None)}")


def main():
    parser = argparse.ArgumentParser(
        description="Run adaptive molecular dynamics simulation with configuration file.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    exclusive = parser.add_mutually_exclusive_group(required=True)
    exclusive.add_argument(
        "-c", "--config", type=str, help="Path to the YAML configuration file"
    )
    exclusive.add_argument(
        "-r",
        "--restart",
        type=str,
        help="Path to the .chkpoint file from started protocol",
    )
    exclusive.add_argument(
        "-R",
        "--recover",
        type=str,
        help="Path to existing working directory to recover and create checkpoints from",
    )
    parser.add_argument(
        "-l",
        "--log",
        type=str,
        required=True,
        help="Path where log files will be written",
    )
    parser.add_argument(
        "--config-for-recovery",
        type=str,
        help="Path to config file (required when using --recover mode)",
    )
    parser.add_argument(
        "--runs-per-gpu",
        type=int,
        default=None,
        help="Override slurm_node.runs_per_gpu (simulations sharing one GPU via MPS); needed when restarting from a "
        "checkpoint, which stores the config. Saved into all later checkpoints.",
    )
    parser.add_argument(
        "--local-ssd",
        type=str,
        default=None,
        help="Override slurm_node.local_ssd: --tmp size of the node-local SSD for bundle jobs (e.g. 100G; 'off' to "
        "disable). Packed epochs only. Like --runs-per-gpu it is saved into all later checkpoints.",
    )
    parser.add_argument(
        "--mps-thread-percentage",
        type=int,
        default=None,
        help="Override slurm_node.mps_thread_percentage: CUDA_MPS_ACTIVE_THREAD_PERCENTAGE of every run in a bundle "
        "(1-100; 0 = no cap). Results depend on it: keep it fixed for a campaign. Saved into all later checkpoints.",
    )
    parser.add_argument(
        "--node-time",
        type=int,
        default=None,
        help="Override slurm_node.time: time limit of the simulation jobs in minutes (a checkpoint stores the old one). "
        "Saved into all later checkpoints.",
    )
    parser.add_argument(
        "--exclude-nodes",
        type=str,
        default=None,
        help="Nodes no job of this campaign may use (SLURM --exclude, e.g. e2410,gpu13; '' to clear). Saved into all "
        "later checkpoints.",
    )
    parser.add_argument(
        "--stop-after-epoch",
        type=int,
        default=None,
        help="Stop after this epoch's simulations and processing, before the next epoch's run folders are made; "
        "resume later with -r <working_dir>/<N>_processed.chkpoint. Not stored in checkpoints.",
    )
    args = parser.parse_args()
    if args.stop_after_epoch is not None and args.stop_after_epoch < 1:
        parser.error("--stop-after-epoch must be >= 1")
    if args.mps_thread_percentage is not None and not 0 <= args.mps_thread_percentage <= 100:
        parser.error("--mps-thread-percentage must be 0-100")
    if args.node_time is not None and args.node_time < 1:
        parser.error("--node-time must be >= 1 (minutes)")
    if args.runs_per_gpu is not None and args.runs_per_gpu < 1:
        parser.error("--runs-per-gpu must be >= 1")
    if args.local_ssd is not None and args.local_ssd.lower() != "off" and not re.fullmatch(
        r"[1-9][0-9]*[MGT]", args.local_ssd
    ):
        parser.error("--local-ssd must look like 100G (number + M/G/T) or be 'off'")
    log_path = args.log

    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_path), logging.StreamHandler()],
    )
    logger = logging.getLogger(__name__)
    logger.info(f"command line: {' '.join(sys.argv)}")

    if args.config:
        conf_file = args.config
        job_def = conf.loadConfig(conf_file)
        logger.info(f"USING OS ENTROPY VALUE: {job_def.general.os_enthropy_seed}")
        apply_overrides(args, job_def, logger)

        # normal operation
        init_executor = submit.AutoExecutor(folder=job_def.slurm_log_dir)
        init_executor.update_parameters(
            timeout_min=20,
            tasks_per_node=1,
            # the pre-flight check loads every seed; pytraj keeps ~0.33 GB per full-solvent LinB seed (measured)
            mem_gb=8 + job_def.general.num_seeds // 2,
            nodes=1,
            slurm_partition=job_def.slurm_master.partition,
            slurm_job_name=job_def.slurm_master.name,
            cpus_per_task=2,
            slurm_account=job_def.slurm_master.account,
            **sr.exclude_parameters(job_def.slurm_master),
        )
        init_job = init_executor.submit(ws.prepare_first_epoch, job_def)
        sleep(30)
        workspace = init_job.result()

        start_epoch = 1

    elif args.recover:
        if not args.config_for_recovery:
            logger.critical(
                "--config-for-recovery is required when using --recover mode"
            )
            sys.exit(1)

        working_dir = args.recover
        conf_file = args.config_for_recovery

        logger.info(f"RECOVERY MODE: Reconstructing workspace from {working_dir}")
        job_def = conf.loadConfig(conf_file)

        # Attempt to recover workspace and determine the stage
        workspace, start_epoch, stage, submitit_results = chk.recover_workspace(
            working_dir, job_def, logger
        )

        if workspace is None:
            logger.critical("Failed to recover workspace from directory")
            sys.exit(1)

        logger.info(
            f"Successfully recovered workspace. Epoch {start_epoch}, Stage: {stage}"
        )
        sys.exit(0)  # recovery only writes checkpoints; resume from them with --restart

    elif args.restart:
        chk_file = args.restart
        chkpoint = chk.Checkpoint.load(chk_file)
        first_epoch = chkpoint.epoch_num + (chkpoint.stage != "presim")  # postsim/processed: that epoch is done
        if args.stop_after_epoch is not None and args.stop_after_epoch < first_epoch:
            parser.error(f"--stop-after-epoch {args.stop_after_epoch}: {chk_file} continues with epoch {first_epoch}")
        logger.info(f"USING OS ENTROPY VALUE: {conf.campaign_entropy(chkpoint.config)}")
        apply_overrides(args, chkpoint.config, logger)
        start_epoch, job_def, workspace = chk.resume_from_checkpoint(chkpoint, os.path.abspath(log_path))

    last_epoch = job_def.general.num_epoch
    if args.stop_after_epoch is not None:
        last_epoch = min(last_epoch, args.stop_after_epoch)
        logger.info(f"Stopping after epoch {last_epoch} (--stop-after-epoch; campaign has {job_def.general.num_epoch})")
    for epoch_num in range(start_epoch, last_epoch + 1):
        chkpoint = chk.Checkpoint(log_path, job_def, workspace, epoch_num, "presim")
        chkpoint.save()
        job_results = sr.launch_epoch(job_def, workspace, epoch_num)
        chkpoint = chk.Checkpoint(
            log_path, job_def, workspace, epoch_num, "postsim", job_results
        )
        chkpoint.save()
        workspace = chk.run_processing(job_def, log_path, workspace, job_results, epoch_num)
        chkpoint = chk.Checkpoint(log_path, job_def, workspace, epoch_num, "processed")
        chkpoint.save()
        if epoch_num != last_epoch:
            logger.info(f"preparing run files for epoch {epoch_num+1}")
            ws.prepare_epoch_run(job_def, workspace, epoch_num + 1)
    if last_epoch < job_def.general.num_epoch:
        logger.info(
            f"ASSMD STOPPED AFTER EPOCH {last_epoch} AS REQUESTED: resume with "
            f"-r {os.path.join(job_def.working_dir, f'{last_epoch}_processed.chkpoint')}"
        )
    else:
        logger.info("ASSMD COMPLETED WITH HIGH CHANCE OF SUCCESS")


if __name__ == "__main__":
    main()
