#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Mar 24 09:42:43 2025
config file parsing for assmd
@author: igor
"""
from pydantic import BaseModel, Field, ValidationError
from typing import List, Optional, Literal
import os
import yaml
import numpy as np


class SlurmConfig(BaseModel):
    partition: str
    time: int = Field(ge=1)
    setup_commands: List[str] = []
    memory_gb: Optional[int] = Field(None, ge=1)
    gres: Optional[str] = Field(default=None)
    output: str
    name: str
    ncpus: int = Field(ge=1, default=1)
    # slurm_node only: simulations run concurrently on ONE GPU through NVIDIA MPS (1 = one simulation per GPU job, the
    # original behaviour). A bundle job requests ncpus * runs_per_gpu CPUs and memory_gb * runs_per_gpu memory.
    runs_per_gpu: int = Field(ge=1, default=1)
    # slurm_node only, eagle only, packed epochs only (runs_per_gpu > 1): e.g. "100G" -> bundle jobs request
    # --constraint=local_ssd --tmp=100G; the runs then execute on the node's local NVMe (/mnt/local/job_<id>_scratch,
    # quota = tmp, wiped after the job) and their outputs are copied back to the run folders at the end.
    # None = runs write to their run folders directly (original behaviour).
    local_ssd: Optional[str] = Field(default=None, pattern=r"^[1-9][0-9]*[MGT]$")
    # slurm_node only, packed epochs only: CUDA_MPS_ACTIVE_THREAD_PERCENTAGE of every run (None = no cap). Keep it fixed
    # for a campaign: pmemd sizes its kernels by the SMs it sees, so results (not only speed) depend on it, while they
    # do not depend on how many runs share the GPU. 25 with 10 runs/GPU: ~1450 ns/day on an H100 (2026-11-30).
    mps_thread_percentage: Optional[int] = Field(default=None, ge=1, le=100)
    # nodes these jobs must not use, comma-separated (SLURM --exclude), e.g. a node with a broken file system mount
    exclude: Optional[str] = None
    qos: str
    cluster: Literal["eagle", "labbit"]
    account: str


class MDConfig(BaseModel):
    seed_parm_paths: List[str] = []
    seed_paths: List[str] = []


class MSMConfig(BaseModel):
    projection_function: str
    protein_projection_function: str
    do_tica: bool = Field(default=True)
    ticalag: Optional[int] = Field(ge=1, default=1)  # ticalag in frames!
    num_macro: Optional[int] = Field(ge=1, default=8)
    num_micro: Optional[int] = Field(ge=-1, default=-1)
    markov_lag: Optional[int] = Field(ge=1, default=1)


class General(BaseModel):
    os_enthropy_seed: Optional[int] = Field(default=None)
    prod_config_path: str
    pre_epoch_heating: bool
    heating_config_path: Optional[str] = None
    pre_epoch_equil: bool
    equil_config_path: Optional[str] = None
    prod_num_frames: int = Field(ge=1)
    num_seeds: int = Field(ge=1)
    num_epoch: int = Field(ge=1)
    max_concurent: Optional[int] = Field(ge=1)
    update_rate: Optional[int] = Field(ge=1, default=600)


class JobConfig(BaseModel):
    working_dir: str
    slurm_log_dir: str
    general: General
    slurm_node: SlurmConfig
    slurm_master: SlurmConfig
    init: MDConfig
    ligand_model: MSMConfig


def campaign_entropy(config: JobConfig) -> int:
    """The campaign's random entropy (general.os_enthropy_seed). Configs stored before 2026-11-26 hold a SeedSequence."""
    entropy = config.general.os_enthropy_seed
    return getattr(entropy, "entropy", entropy)


def loadConfig(config_path: str) -> JobConfig:  # Claude Sonnet 3.5
    """
    Load and validate configuration from a YAML file.


    Args:
        config_path: Path to the YAML configuration file

    Returns:
        JobConfig: Validated configuration object

    Raises:
        FileNotFoundError: If the configuration file doesn't exist
        yaml.YAMLError: If the YAML file is malformed
        ValidationError: If the configuration doesn't match the expected schema
        KeyError: If required sections are missing in the configuration
    """
    try:
        # Check if file exists
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        # Read and parse YAML
        with open(config_path, "r") as f:
            config_dict = yaml.safe_load(f)

        # Check for top-level job key
        if "job" not in config_dict:
            raise KeyError("Configuration must have a top-level 'job' key")

        # Create and validate JobConfig object
        job_config = JobConfig(**config_dict["job"])

        if job_config.general.os_enthropy_seed is None:  # draw the campaign's entropy once; stored and logged as an int
            job_config.general.os_enthropy_seed = np.random.SeedSequence().entropy

        return job_config

    except yaml.YAMLError as e:
        raise yaml.YAMLError(f"Error parsing YAML file: {e}")
    except ValidationError as e:
        raise e
    except Exception as e:
        raise RuntimeError(f"Unexpected error loading configuration: {e}")
