#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Mar 27 13:51:42 2025

@author: igor
"""

import re
import sys
import logging
import argparse
import submitit as submit
from time import sleep

from assmd import config as conf
from assmd import sim_runner as sr
from assmd import adaptive_processing as ap
from assmd import workspace as ws
from assmd import checkpointer as chk


def main():
    print(sys.argv)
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
    args = parser.parse_args()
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

    if args.config:
        conf_file = args.config
        job_def = conf.loadConfig(conf_file)
        logger.info(f"USING OS ENTROPY VALUE: {job_def.general.os_enthropy_seed}")

        # normal operation
        init_executor = submit.AutoExecutor(folder=job_def.slurm_log_dir)
        init_executor.update_parameters(
            timeout_min=10,
            tasks_per_node=1,
            mem_gb=8,
            nodes=1,
            slurm_partition=job_def.slurm_master.partition,
            slurm_job_name=job_def.slurm_master.name,
            cpus_per_task=2,
            slurm_account=job_def.slurm_master.account,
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
        sys.exit(0)
        # else: stage == "presim", start_epoch is already set correctly

    elif args.restart:
        chk_file = args.restart
        chkpoint = chk.Checkpoint.load(chk_file)
        start_epoch, job_def, workspace = chk.resume_from_checkpoint(chkpoint)

    if args.runs_per_gpu is not None:
        job_def.slurm_node.runs_per_gpu = args.runs_per_gpu
    logger.info(f"Simulations per GPU job (runs_per_gpu): {sr.runs_per_gpu(job_def)}")
    if args.local_ssd is not None:
        job_def.slurm_node.local_ssd = None if args.local_ssd.lower() == "off" else args.local_ssd
    logger.info(f"Node-local SSD for bundle jobs (local_ssd): {sr.local_ssd(job_def) or 'off'}")

    parsing_executor = submit.AutoExecutor(folder=job_def.slurm_log_dir)
    parsing_executor.update_parameters(
        timeout_min=job_def.slurm_master.time,
        tasks_per_node=1,
        nodes=1,
        slurm_partition=job_def.slurm_master.partition,
        slurm_job_name=job_def.slurm_master.name,
        cpus_per_task=job_def.slurm_master.ncpus,
        mem_gb=job_def.slurm_master.memory_gb,
        local_setup=job_def.slurm_master.setup_commands,
        slurm_account=job_def.slurm_master.account,
        slurm_setup=job_def.slurm_master.setup_commands,
    )

    for epoch_num in range(start_epoch, job_def.general.num_epoch + 1):
        chkpoint = chk.Checkpoint(log_path, job_def, workspace, epoch_num, "presim")
        chkpoint.save()
        job_results = sr.launch_epoch(job_def, workspace, epoch_num)
        chkpoint = chk.Checkpoint(
            log_path, job_def, workspace, epoch_num, "postsim", job_results
        )
        chkpoint.save()
        # print(len(workspace.files.keys()))
        job = parsing_executor.submit(
            ap.processSimulations, job_def, log_path, workspace, job_results, epoch_num
        )
        # print(len(workspace.files.keys()))
        sleep(30)
        workspace = job.result()
        chkpoint = chk.Checkpoint(log_path, job_def, workspace, epoch_num, "processed")
        chkpoint.save()
        # print(len(workspace.files.keys()))
        if epoch_num != job_def.general.num_epoch:
            logger.info(f"preparing run files for epoch {epoch_num+1}")
            ws.prepare_epoch_run(job_def, workspace, epoch_num + 1)
    logger.info("ASSMD COMPLETED WITH HIGH CHANCE OF SUCCESS")


if __name__ == "__main__":
    main()
