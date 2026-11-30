#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar 25 14:26:07 2025

@author: igor
"""
import os
import sys
import shutil
import logging
import numpy as np
import pytraj as pt

from assmd import file_structure as fs
from assmd import config as conf
from assmd import adaptive_processing as ap
from assmd import sim_api as sa


def test_coords_and_project(tops, crds, proj_function, protein_proj_function):
    """Pre-flight check at initialisation, before any GPU job: every seed loads with its topology, and both projection
    files load (as the processing job loads them) and give one finite row per seed, the same width for every seed."""
    logger = logging.getLogger(__name__)
    try:
        functions = {
            "projectTrajectory": ap.load_projection(proj_function, "projectTrajectory"),
            "proteinProjection": ap.load_projection(protein_proj_function, "proteinProjection"),
        }
    except Exception as e:
        logger.critical(f"Cannot load the projection functions: {type(e).__name__}: {e}")
        sys.exit(1)
    failed = False
    widths = {name: set() for name in functions}
    for i, (top, crd) in enumerate(zip(tops, crds)):
        try:
            traj = pt.load(crd, top=top)
            for name, function in functions.items():
                row = np.asarray(function(traj))
                if row.ndim != 2 or row.shape[0] != 1 or not np.all(np.isfinite(row)):
                    raise ValueError(f"{name} returned shape {row.shape}, expected one finite row")
                widths[name].add(row.shape[1])
        except Exception as e:
            logger.critical(f"seed {i} ({crd}): {type(e).__name__}: {e}")
            failed = True
    for name, w in widths.items():
        if len(w) > 1:
            logger.critical(f"{name} gives different numbers of features for different seeds: {sorted(w)}")
            failed = True
        logger.info(f"pre-flight check: {name} gives {sorted(w)} features per frame")
    if failed:
        logger.critical("Input files verification failed - quitting")
        sys.exit(1)


def prepare_initial_workspace(config: conf.JobConfig) -> fs.AdaptiveWorkplace:
    logger = logging.getLogger(__name__)
    if not os.path.exists(config.working_dir):
        try:
            os.mkdir(config.working_dir)
        except Exception:
            logger.critical(
                f"Cant access or create working directory {config.working_dir}"
            )
            sys.exit(1)
    else:
        if len(os.listdir(config.working_dir)) > 0:
            logger.critical("working directory needs to be empty for initialization")
            sys.exit(1)
    os.chdir(config.working_dir)
    workspace = fs.AdaptiveWorkplace(config.working_dir)
    if (
        len(config.init.seed_paths) != 1
        and len(config.init.seed_paths) != config.general.num_seeds
    ):
        logger.critical(
            "number of seed crd must either be equal to 1 or to adaptive.num_seeds"
        )
        sys.exit(1)
    if len(config.init.seed_parm_paths) != len(config.init.seed_paths):
        logger.critical(
            "Number of topologies and coordinates in not in agreement - cant continue"
        )
        sys.exit(1)
    frames = sa.expected_frames(config.general.prod_config_path)
    if frames is not None and frames != config.general.prod_num_frames:
        logger.critical(
            f"prod_num_frames is {config.general.prod_num_frames} but {config.general.prod_config_path} writes "
            f"{frames} frames (nstlim // ntwx)"
        )
        sys.exit(1)
    protocols = [config.general.prod_config_path]
    protocols += [config.general.equil_config_path] if config.general.pre_epoch_equil else []
    protocols += [config.general.heating_config_path] if config.general.pre_epoch_heating else []
    for path in protocols:
        if sa.sets_seed(path):
            logger.critical(
                f"{path} sets ig: remove it, assmd gives every run and stage its own pmemd seed (a fixed ig would make "
                "copies of the same respawn frame identical)"
            )
            sys.exit(1)
    seeds = list(zip(config.init.seed_parm_paths, config.init.seed_paths))
    if len(seeds) == 1:
        seeds *= config.general.num_seeds  # one seed system, copied to every seed
    os.mkdir("epoch_0")
    workspace.add_file("epoch_0", tags=["epoch_0", "init_dir"])
    seed_info = []
    for i, seed in enumerate(seeds):
        seed_dir = os.path.join("epoch_0", f"seed_{i}")
        os.mkdir(seed_dir)
        workspace.add_file(seed_dir, tags=["epoch_0_dir", f"seed_dir_{i}"])
        extension = os.path.splitext(seed[0])[-1]
        parm_file = os.path.join(seed_dir, f"topology{extension}")
        try:
            shutil.copyfile(seed[0], parm_file)
        except Exception:
            logger.critical(f"Cant access file {seed[0]} for copying")
            sys.exit(1)
        workspace.add_file(
            parm_file, tags=["topology", f"seed_{i}", "epoch_0"], protected=True
        )
        extension = os.path.splitext(seed[1])[-1]
        coords_file = os.path.join(seed_dir, f"coords{extension}")
        try:
            shutil.copyfile(seed[1], coords_file)
        except Exception:
            logger.critical(f"Cant access file {seed[1]} for copying")
            sys.exit(1)
        workspace.add_file(
            coords_file, tags=[f"seed_{i}", "coords", "epoch_0"], protected=True
        )
        seed_info.append(f"seed_{i}\n\t{seed[0]} -> {parm_file}\n\t{seed[1]} -> {coords_file}\n")
    with open(os.path.join("epoch_0", "seed_assignment.txt"), "w") as f:
        f.writelines(seed_info)
    workspace.add_file(os.path.join("epoch_0", "seed_assignment.txt"), tags=["info"])

    try:
        shutil.copyfile(
            config.ligand_model.projection_function,
            os.path.join(config.working_dir, "projection.py"),
        )
    except Exception as e:
        logger.critical(f"cant copy projection function to working dir, {str(e)}")
        sys.exit(1)
    workspace.add_file(
        os.path.join(config.working_dir, "projection.py"), tags=["projection"]
    )
    try:
        shutil.copyfile(
            config.ligand_model.protein_projection_function,
            os.path.join(config.working_dir, "projection_protein.py"),
        )
    except Exception as e:
        logger.critical(f"cant copy projection function to working dir, {str(e)}")
        sys.exit(1)
    workspace.add_file(
        os.path.join(config.working_dir, "projection_protein.py"),
        tags=["protein_projection"],
    )

    crds, tops = [], []
    for i in range(config.general.num_seeds):
        tops.append(workspace.get_files(workspace.get_files_by_tags([f"seed_{i}", "topology"])).abs_path)
        crds.append(workspace.get_files(workspace.get_files_by_tags([f"seed_{i}", "coords"])).abs_path)
    test_coords_and_project(
        tops,
        crds,
        workspace.get_files(workspace.get_files_by_tags("projection")).abs_path,
        workspace.get_files(workspace.get_files_by_tags("protein_projection")).abs_path,
    )

    try:
        shutil.copyfile(config.general.prod_config_path, "prod.in")
        workspace.add_file("prod.in", tags="prod_config")
        if config.general.pre_epoch_equil:
            shutil.copyfile(config.general.equil_config_path, "equil.in")
            workspace.add_file("equil.in", tags="equil_config")
        if config.general.pre_epoch_heating:
            shutil.copyfile(config.general.heating_config_path, "heating.in")
            workspace.add_file("heating.in", tags="heating_config")
    except Exception as e:
        logger.critical("unable to copy md config files")
        logger.critical(str(e))
        sys.exit(1)

    if workspace.check_all_files():
        logger.critical("Lack of integrity in files, quitting")
        sys.exit(1)
    return workspace


def prepare_epoch_run(
    config: conf.JobConfig, workspace: fs.AdaptiveWorkplace, epoch_num: int
):  # check protected
    os.chdir(config.working_dir)
    run_root = f"epoch_{epoch_num}_runs"
    os.mkdir(run_root)
    workspace.add_file(run_root, tags=[f"run_root_epoch_{epoch_num}"])
    for i in range(config.general.num_seeds):
        dname = os.path.join(
            run_root,
            workspace.get_files(
                workspace.get_files_by_tags(
                    [f"epoch_{epoch_num-1}_dir", f"seed_dir_{i}"]
                )
            ).filename,
        )
        os.mkdir(dname)
        logging.getLogger(__name__).debug(f"run folder {dname}")
        workspace.add_file(dname, tags=[f"run_dir_epoch_{epoch_num}", f"run_seed_{i}"])
        topo = workspace.get_files(
            workspace.get_files_by_tags(
                [f"epoch_{epoch_num-1}", f"seed_{i}", "topology"]
            )
        )
        fs.safe_copy(topo.abs_path, dname)
        workspace.add_file(
            os.path.join(dname, topo.filename),
            tags=[f"run_epoch_{epoch_num}", f"seed_{i}", "topology"],
        )
        coords = workspace.get_files(
            workspace.get_files_by_tags([f"epoch_{epoch_num-1}", f"seed_{i}", "coords"])
        )
        fs.safe_copy(coords.abs_path, dname)
        workspace.add_file(
            os.path.join(dname, coords.filename),
            tags=[f"run_epoch_{epoch_num}", f"seed_{i}", "coords"],
        )
        md_inputs = ["prod_config"]
        if config.general.pre_epoch_equil:
            md_inputs.insert(0, "equil_config")
        if config.general.pre_epoch_heating:
            md_inputs.insert(0, "heating_config")
        for tag in md_inputs:
            fs.safe_copy(workspace.get_files(workspace.get_files_by_tags(tag)).abs_path, dname)

    if workspace.check_all_files():
        logger = logging.getLogger(__name__)
        logger.critical("File inconsistencies at rundir prepation")
        sys.exit(1)


def prepare_first_epoch(config: conf.JobConfig):
    workspace = prepare_initial_workspace(config)
    prepare_epoch_run(config, workspace, 1)
    return workspace
