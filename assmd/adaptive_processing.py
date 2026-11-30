#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Mar 27 10:44:02 2025
Adaptive step of assmd, run as one processing job after every epoch: validate the epoch's simulations, project them,
build the ligand MSM, choose the respawn frames of the next epoch and write them out.
@author: igor
"""

import os
import gc
import logging
import glob
import pickle
import subprocess
import numpy as np
import deeptime as dt
import pytraj as pt
from typing import List, Dict, Tuple

from assmd import file_structure as fs
from assmd import config as conf
from assmd import sim_api as sa


def check_submitit_output(
    submitit_results: List[Tuple[int, str]],
) -> Tuple[bool, Dict[str, str]]:
    """
    Verify if submitit outputs indicate successful completion.

    Args:
        submitit_results: List of tuples (exit_code, command) from launch_md function

    Returns:
        Tuple of (success_status, error_details)
    """
    success = True
    error_details = {}

    for idx, (exit_code, command) in enumerate(submitit_results):
        if exit_code != 0:
            success = False
            error_details[f"simulation_{idx}"] = (
                f"Failed with exit code {exit_code}. Command: {command}"
            )

    return success, error_details


def find_simulation_files(
    workspace: fs.AdaptiveWorkplace, seed_num, epoch_num
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """
    Find the production files of one run (log, restart, trajectory, topology) in its run folder.

    Returns:
        Tuple of (found_files, missing_files) where each is a dictionary:
        - found_files: maps file types to their paths
        - missing_files: maps file types to their expected paths
    """

    sim_path = workspace.get_files(
        workspace.get_files_by_tags(
            [f"run_dir_epoch_{epoch_num}", f"run_seed_{seed_num}"]
        )
    ).abs_path
    # Expected files with 'prod' prefix
    expected_files = {
        "log": os.path.join(sim_path, "prod_log.out"),
        "coords": os.path.join(sim_path, "prod_coords.rst"),
        "traj": os.path.join(sim_path, "prod_traj.nc"),
    }

    # Find topology file (allowing for pattern matching)
    topology_files = glob.glob(os.path.join(sim_path, "topology*"))
    if topology_files:
        expected_files["topology"] = topology_files[0]

    # Separate into found and missing
    found_files = {}
    missing_files = {}

    for file_type, file_path in expected_files.items():
        if os.path.exists(file_path):
            found_files[file_type] = str(file_path)
        else:
            missing_files[file_type] = str(file_path)

    return found_files, missing_files


def verify_trajectory(
    traj_path: str, top_path: str, expected_frames: int
) -> Tuple[bool, str]:
    """
    The trajectory must hold exactly expected_frames frames (from the NetCDF header; through pytraj for other formats).

    The data are not read here: project_epoch reads them and rejects zero-filled frames. (A physically truncated NetCDF
    file still reports all its frames, in its header and to pytraj, which returns the missing ones as zeros.)

    Returns:
        Tuple of (success_status, error_message)
    """
    try:
        n_frames = sa.netcdf_frames(traj_path)
        if n_frames is None:
            n_frames = pt.iterload(traj_path, top=top_path).n_frames
    except Exception as e:
        return False, f"Failed to read trajectory: {str(e)}"
    if n_frames != expected_frames:
        return False, f"Expected {expected_frames} frames, found {n_frames}"
    return True, ""


def validate_simulation_directories(
    workspace: fs.AdaptiveWorkplace,
    config: conf.JobConfig,
    epoch_num: int,
    expected_frames: int,
    submitit_results: List[Tuple[int, str]],
) -> Dict:
    """
    Validate the run folders of one epoch and register their production files.

    Args:
        expected_frames: Expected number of frames in trajectories
        submitit_results: List of (exit_code, command) tuples from launch_md

    Returns:
        Dictionary containing validation results
    """
    results = {"overall_success": True, "details": {"submitit": {}, "simulations": {}}}

    # First check submitit outputs
    submitit_success, submitit_errors = check_submitit_output(submitit_results)
    results["details"]["submitit"] = {
        "success": submitit_success,
        "errors": submitit_errors,
    }

    # Only proceed with file checks if submitit was successful
    if not submitit_success:
        results["overall_success"] = False
        return results

    # Check each simulation directory
    for seed_num in range(config.general.num_seeds):
        dir_results = {"success": True, "errors": []}

        # Find simulation files
        files = find_simulation_files(workspace, seed_num, epoch_num)

        # Check if we found all required files
        required_files = {"log", "coords", "traj", "topology"}
        if not all(k in files[0] for k in required_files):
            missing = files[1]
            dir_results["success"] = False
            dir_results["errors"].append(
                f"Missing required files: {', '.join(missing)}"
            )
            results["details"]["simulations"][seed_num] = dir_results
            results["overall_success"] = False
            continue

        # register the production files (they are registered already if the epoch is processed again after a restart)
        for key, tag in (("log", "prod_log"), ("traj", "prod_traj"), ("coords", "prod_restart")):
            tags = [f"seed_{seed_num}", f"run_epoch_{epoch_num}", tag]
            try:
                workspace.get_files_by_tags(tags)
            except RuntimeError:
                workspace.add_file(files[0][key], tags=tags)

        # Check trajectory
        traj_success, traj_error = verify_trajectory(
            files[0]["traj"], files[0]["topology"], expected_frames
        )
        if not traj_success:
            dir_results["success"] = False
            dir_results["errors"].append(f"Trajectory error: {traj_error}")

        results["details"]["simulations"][seed_num] = dir_results
        if not dir_results["success"]:
            results["overall_success"] = False

    if workspace.check_all_files():
        results["overall_success"] = False

    return results


def extract_high_probability_indices(
    memberships, threshold=0.5, ensure_assignment=False
):
    """
    Extract indices of microstates that belong to macrostates with probability >= threshold

    Parameters:
    -----------
    memberships : numpy.ndarray
        A matrix M of shape (n,m) where n is the number of microstates and m is the
        number of macrostates. M[i,j] represents the probability of microstate i
        belonging to macrostate j.
    threshold : float, optional
        The probability threshold (default: 0.5)
    ensure_assignment : bool, optional
        If True, ensure each macrostate has at least one microstate assigned to it,
        even if no microstate exceeds the threshold (default: False)

    Returns:
    --------
    dict
        A dictionary where keys are macrostate indices and values are lists of
        microstate indices that belong to that macrostate with probability >= threshold
        or highest available probability if ensure_assignment=True
    """
    n_microstates, n_macrostates = memberships.shape
    result = {}
    assigned = set()  # Track all assigned microstates

    # First pass: assign microstates that exceed the threshold
    for macrostate in range(n_macrostates):
        # Get indices of microstates where probability >= threshold for this macrostate
        indices = np.where(memberships[:, macrostate] >= threshold)[0].tolist()
        result[macrostate] = indices
        assigned.update(indices)

    # Second pass (if needed): ensure each macrostate has at least one microstate.
    # Intentional (user, 2026-11-26): every macrostate keeps a respawn candidate even when PCCA+ gives none of its
    # microstates membership >= threshold. The candidate is then a boundary microstate (membership < threshold), the
    # best one not yet assigned. It takes part in the draw under its crisp PCCA+ label (respawn_probabilities), which
    # is this macrostate whenever it has the highest membership here (all 17 epochs checked on 2026-11-26).
    if ensure_assignment:
        for macrostate in range(n_macrostates):
            if len(result[macrostate]) == 0:
                # Create a copy of the column for this macrostate
                probs = memberships[:, macrostate].copy()

                # Set probabilities of already assigned microstates to -1 (to exclude them)
                for idx in assigned:
                    probs[idx] = -1

                # If all microstates are assigned, we might need to relax the constraint
                if np.all(probs < 0):
                    logging.getLogger(__name__).warning(
                        f"All microstates already assigned. Macrostate {macrostate} "
                        "will use a microstate already assigned to another macrostate."
                    )
                    # Reset probabilities to original values
                    probs = memberships[:, macrostate].copy()

                # Find microstate with highest probability for this macrostate
                best_microstate = np.argmax(probs)

                # Assign this microstate
                result[macrostate] = [best_microstate]
                assigned.add(best_microstate)

    return result


def get_assigned_microstates(memberships, threshold=0.5):
    """
    Get all microstate indices that belong to any macrostate with probability >= threshold.
    If a macrostate has no microstates above the threshold, assign the microstate with the
    highest probability that is not already assigned to another macrostate.

    Parameters:
    -----------
    memberships : numpy.ndarray
        The memberships matrix
    threshold : float, optional
        The probability threshold (default: 0.5)

    Returns:
    --------
    tuple: (list, dict)
        - list: Sorted list of all assigned microstate indices
        - dict: Dictionary mapping macrostate indices to their assigned microstate indices
    """
    # Use the enhanced extract_high_probability_indices function with ensure_assignment=True
    macrostate_assignments = extract_high_probability_indices(
        memberships, threshold=threshold, ensure_assignment=True
    )

    # Get all unique assigned microstates
    assigned = set()
    for indices in macrostate_assignments.values():
        assigned.update(indices)

    return sorted(list(assigned)), macrostate_assignments


# functions from HTMD -----


def getNumMicrostates(numFrames):  # adapted from HTMD
    """Heuristic that calculates number of clusters from number of frames"""
    K = int(max(np.round(0.6 * np.log10(numFrames / 1000) * 1000 + 50), 100))
    if K > numFrames / 3:  # Ugly patch for low-data regimes ...
        K = int(numFrames / 3)
    return K


def getNumMacrostates(config: conf.JobConfig, msm, num_micro):  # adapted from HTMD
    """Heuristic for the number of macrostates: num_macro (at most half the microstates when there are few), limited to
    the number of implied timescales (among the slowest num_macro) longer than the lag time, and to num_seeds."""
    macronum = config.ligand_model.num_macro
    if num_micro < macronum:
        macronum = int(np.ceil(num_micro / 2))
    # Calculating how many timescales are above the lag time to limit number of macrostates
    timesc = msm.timescales(k=macronum)
    macronum = min(
        np.sum(timesc > config.ligand_model.markov_lag), config.general.num_seeds
    )
    return macronum


def validateEpoch(workspace, config, epoch_num, prod_num_frames, submitit_results):
    logger = logging.getLogger(__name__)

    validation_results = validate_simulation_directories(
        workspace, config, epoch_num, prod_num_frames, submitit_results
    )
    if validation_results["overall_success"]:  # redo to act on paths instead of seednum
        logger.info(f"Result files for epoch {epoch_num} seem alright :D")
    else:
        if validation_results["details"]["submitit"]["success"]:
            logger.critical("Validation of simulation files failed")
            for sim_dir in validation_results["details"]["simulations"]:
                if not validation_results["details"]["simulations"][sim_dir]["success"]:
                    logger.critical(f"in simulation directory: {sim_dir}")
                    for error in validation_results["details"]["simulations"][sim_dir][
                        "errors"
                    ]:
                        logger.critical(error)
        else:
            logger.critical("Submitit failed for jobs:")
            for error in validation_results["details"]["submitit"]["errors"]:
                logger.critical(error)
        return False

    if workspace.check_all_files():
        logger.critical(f"File integrity fault detected after run of epoch {epoch_num}")
        return False

    return True


# uniq_sort computes pairwise differences for this many matrix elements at a time (float64: 1 GiB, ~2 GiB peak)
UNIQ_SORT_BLOCK = 2**27
# Period of the protein projection's columns: dihedrals in DEGREES (pytraj multidihedral)
DIHEDRAL_PERIOD = 360.0


def uniq_sort(array, period=DIHEDRAL_PERIOD):
    """Row indices of array (frames x dihedral angles) by decreasing average distance to the other rows.

    Distance = Euclidean norm of the angle differences, each wrapped to [-period/2, period/2) (decided 2026-11-26:
    -179 and 179 degrees are 2 degrees apart, not 358). Every column must be an angle in the units of period."""
    n = array.shape[0]
    if n == 1:
        return [0]  # a list, so that `* mult` below repeats it (np.array([0]) * mult stayed one element)
    if n == 0:
        return np.array([])
    # blocks of rows keep memory bounded for big microstates (all rows at once need 2 * n^2 * dims * 8 bytes)
    rows = max(1, UNIQ_SORT_BLOCK // (n * array.shape[1]))
    avg_distances = np.empty(n)
    for start in range(0, n, rows):
        diff = array[start : start + rows, None, :] - array[None, :, :]
        diff += period / 2  # in place: shortest signed difference (d + p/2) mod p - p/2
        np.mod(diff, period, out=diff)
        diff -= period / 2
        avg_distances[start : start + rows] = np.sum(np.linalg.norm(diff, axis=-1), axis=1) / (n - 1)
    sorted_idx = np.argsort(avg_distances)[::-1]
    return list(sorted_idx)


# Stride with which production trajectories are loaded for the projections (prod_projection.npy,
# dihedrals.npy). A selected frame index refers to this strided array: index k = 0-based frame
# PROJECTION_STRIDE * k of the production trajectory.
PROJECTION_STRIDE = 10
# Largest allowed |difference| (projection units, Angstrom for ligand-CA distances) between the
# projection of an extracted respawn structure and the projection row it was selected from.
# Measured: the selected frame ~1e-7; a neighbouring 10 ps frame >= 0.8 (DhaA-DBE, LinB-BRI, all k).
RESPAWN_CHECK_TOL = 1e-3


def extract_respawn_frame(topo_path, traj_path, strided_idx, crd_path, stride=PROJECTION_STRIDE):
    """Write 0-based frame stride * strided_idx of traj_path as an AMBER restart.

    Reads exactly one frame (cpptraj trajin <start> <stop> with start = stop, 1-based), so the
    result does not depend on how cpptraj interprets a stride argument. (The previous code used
    'trajin <traj> 10' + 'onlyframes k+1': in cpptraj the 10 is the START frame, so it wrote
    0-based frame k + 9; without the 10 it wrote frame k. Both differ from frame 10 k.)"""
    frame_1based = stride * int(strided_idx) + 1
    cpptraj_input = (
        f"parm {topo_path}\n"
        f"trajin {traj_path} {frame_1based} {frame_1based}\n"
        f"trajout {crd_path} restart\n"
        "run\nquit\n"
    )
    # script name must not contain "respawn": recovery mode registers such files in a respawn folder as coords
    script = os.path.join(os.path.dirname(os.path.abspath(crd_path)), "extract_frame.cpptraj")
    with open(script, "w") as f:
        f.write(cpptraj_input)
    try:
        subprocess.run(["cpptraj", "-i", script], check=True)
    finally:
        os.remove(script)
    if not os.path.isfile(crd_path):
        raise RuntimeError(f"cpptraj did not write {crd_path}")
    return frame_1based


def check_respawn_frame(crd_path, topo_path, expected_row, projection_fn, tol=RESPAWN_CHECK_TOL):
    """Projection of the written restart must equal the projection row the frame was selected from.

    Raises RuntimeError otherwise; returns the largest absolute difference."""
    got = np.asarray(projection_fn(pt.load(crd_path, top=topo_path)))[0]
    expected = np.asarray(expected_row)
    if got.shape != expected.shape:
        raise RuntimeError(f"{crd_path}: projection shape {got.shape} != {expected.shape}")
    max_diff = float(np.max(np.abs(got - expected)))
    if not max_diff <= tol:  # also catches NaN
        raise RuntimeError(
            f"{crd_path}: respawn structure is not the selected frame "
            f"(max |projection difference| {max_diff:.4g} > {tol})"
        )
    return max_diff


def epoch_seed_sequence(config, epoch_num):
    """Random stream of an epoch's processing: SeedSequence(campaign entropy, spawn_key=(epoch_num,)), reproducible from
    the logged entropy and independent between epochs (until 2026-11-26 every epoch reused the campaign's stream)."""
    entropy = config.general.os_enthropy_seed
    entropy = getattr(entropy, "entropy", entropy)  # configs stored before 2026-11-26 hold a SeedSequence object
    return np.random.SeedSequence(entropy, spawn_key=(epoch_num,))


def load_projection(path, name):
    """The function `name` defined in a user projection file. The file runs with this module's globals available, as
    it always did (the protein projection files use np and pt without importing them)."""
    namespace = dict(globals())
    with open(path, "r") as f:
        exec(f.read(), namespace)
    return namespace[name]


def project_epoch(config, workspace, epoch_num, project, project_protein):
    """Project every production trajectory of the epoch (loaded with PROJECTION_STRIDE) with the ligand and the protein
    projection functions; save prod_projection.npy and dihedrals.npy in its run folder and register them."""
    logger = logging.getLogger(__name__)
    for i in range(config.general.num_seeds):
        topo = workspace.get_files(
            workspace.get_files_by_tags([f"run_epoch_{epoch_num}", f"seed_{i}", "topology"])
        )
        crds = workspace.get_files(
            workspace.get_files_by_tags([f"seed_{i}", f"run_epoch_{epoch_num}", "prod_traj"])
        )
        logger.debug(f"projecting {crds.abs_path} with topology {topo.abs_path}")
        traj = pt.load(crds.abs_path, top=topo.abs_path, stride=PROJECTION_STRIDE)
        expected = len(range(0, config.general.prod_num_frames, PROJECTION_STRIDE))
        zero_frames = sum(1 for frame in traj.xyz if not frame.any())
        if traj.n_frames != expected or zero_frames:
            raise RuntimeError(
                f"{crds.abs_path}: read {traj.n_frames} frames with stride {PROJECTION_STRIDE} (expected {expected}), "
                f"{zero_frames} of them all zero (a truncated file reads as zeros)"
            )
        arrays = {"prod_projection.npy": project(traj), "dihedrals.npy": project_protein(traj)}
        del traj
        gc.collect()
        run_dir = workspace.get_files(
            workspace.get_files_by_tags([f"run_dir_epoch_{epoch_num}", f"run_seed_{i}"])
        )
        for fname, tag in (("prod_projection.npy", "prod_projection"), ("dihedrals.npy", "dihedral_projection")):
            arr_path = os.path.join(run_dir.abs_path, fname)
            np.save(arr_path, arrays[fname], allow_pickle=False)
            workspace.add_file(arr_path, tags=[f"seed_{i}", f"run_epoch_{epoch_num}", tag])
        del arrays
        gc.collect()
    logger.info(f"Success in projection of epoch {epoch_num} trajectories")


def load_features(config, workspace, epoch_num, tag):
    """(run folder, array) of every run of epochs 1..epoch_num, epoch by epoch, seed by seed.
    tag: 'prod_projection' (ligand features) or 'dihedral_projection' (protein dihedrals)."""
    features = []
    for e in range(1, epoch_num + 1):
        for i in range(config.general.num_seeds):
            arr_path = workspace.get_files(
                workspace.get_files_by_tags([f"seed_{i}", f"run_epoch_{e}", tag])
            )
            parent_dir = workspace.get_files(
                workspace.get_files_by_tags([f"run_dir_epoch_{e}", f"run_seed_{i}"])
            ).abs_path
            features.append((parent_dir, np.load(arr_path.abs_path)))
    return features


def build_msm(config, trajs, epoch_num, seed_sequence):
    """tICA (if do_tica) -> mini-batch k-means microstates -> MSM on the largest connected set -> PCCA+ macrostates.

    trajs: one feature array per run (frames x features). Saves epoch_<N>_MSM.dump and epoch_<N>_coarse_MSM.dump in the
    working directory. Returns (msm, coarse_msm, num_micro, microstates): num_micro is the number of k-means clusters,
    microstates the cluster of every frame of all runs concatenated in the order of trajs.
    seed_sequence seeds the clustering (kmeans++ start and the shuffling of mini-batches), so it can be replayed."""
    logger = logging.getLogger(__name__)
    lengths = [len(t) for t in trajs]
    if config.ligand_model.do_tica:
        tica = dt.decomposition.TICA(
            lagtime=config.ligand_model.ticalag, var_cutoff=0.95
        )
        trajs = tica.fit_transform(trajs)
        logger.info(
            f"tICA with lagtime {config.ligand_model.ticalag} and {np.shape(trajs[0])[1]} dims explained 95% variance"
        )

    # microstate clustering with kmeansminibatch
    concatenated_trajs = np.concatenate(trajs)
    del trajs
    gc.collect()
    if config.ligand_model.num_micro == -1:
        num_micro = getNumMicrostates(np.shape(concatenated_trajs)[0])
    else:
        num_micro = config.ligand_model.num_micro

    clusterer = dt.clustering.MiniBatchKMeans(
        num_micro, n_jobs=config.slurm_master.ncpus
    )
    seed = int(seed_sequence.generate_state(1)[0])
    clusterer.fixed_seed = seed  # kmeans++ initial centres
    np.random.seed(seed)  # deeptime's MiniBatchKMeans.fit shuffles the data with numpy's global generator
    logger.info(f"Discretized trajectories into {num_micro} microstates")
    microstates = clusterer.fit_transform(concatenated_trajs)
    del concatenated_trajs
    gc.collect()
    counts_model = dt.markov.TransitionCountEstimator(
        lagtime=config.ligand_model.markov_lag, count_mode="sliding"
    ).fit_fetch(np.split(microstates, np.cumsum(lengths)[:-1]))
    logger.info("Microstate populations of connected sets:")
    for x in [len(s) for s in counts_model.connected_sets()]:
        if x / num_micro * 100 > 5.0:
            logger.info(f"{x} : {x/num_micro * 100}%")
    msm = dt.markov.msm.MaximumLikelihoodMSM(
        allow_disconnected=False, use_lcc=False
    ).fit_fetch(counts_model.submodel_largest())
    # dump msm to pickle, no need to register
    with open(os.path.join(config.working_dir, f"epoch_{epoch_num}_MSM.dump"), "wb") as fh:
        pickle.dump(msm, fh)

    num_macro = getNumMacrostates(config, msm, num_micro)
    logger.info(f"Building MSM with {num_macro} metastable states")
    coarse_msm = msm.pcca(num_macro)
    # dump msm coarse to pickle, no need to register
    with open(os.path.join(config.working_dir, f"epoch_{epoch_num}_coarse_MSM.dump"), "wb") as fh:
        pickle.dump(coarse_msm, fh)

    logger.info(
        f"Largest connected submodel contains {len(msm.count_model.state_symbols)} microstates out of {num_micro} "
        "indentified"
    )
    logger.debug(f"len of assigment matrix {len(coarse_msm.assignments)}")
    logger.debug(
        f"stationary distribution of pcca model is: {[str(x) for x in coarse_msm.coarse_grained_stationary_probability]}"
    )
    return msm, coarse_msm, num_micro, microstates


def respawn_probabilities(coarse_msm, frames):
    """Respawn probability of every core microstate (get_assigned_microstates).

    frames: number of frames of every active-set microstate (the rows of the PCCA+ memberships).
    Returns (core_idx, core_prob): indices into the active set, ascending, and probabilities summing to 1.
    Every macrostate M (crisp PCCA+ assignment) that has core microstates gets probability proportional to
    1 / (frames in M), split evenly over its core microstates (user's decision, 2026-11-26). The core set only chooses
    which microstates represent a macrostate; it does not change the macrostate's share. (Until 2026-11-26 the core
    probabilities were not renormalised and numpy gave the last core microstate the whole remainder.)"""
    assignments = np.asarray(coarse_msm.assignments)
    num_macro = coarse_msm.memberships.shape[1]
    frames_per_macro = np.bincount(assignments, weights=frames, minlength=num_macro)
    core_idx = np.asarray(get_assigned_microstates(coarse_msm.memberships)[0])
    core_macro = assignments[core_idx]
    core_per_macro = np.bincount(core_macro, minlength=num_macro)
    core_prob = 1 / (frames_per_macro[core_macro] * core_per_macro[core_macro])
    return core_idx, core_prob / core_prob.sum()


def respawn_counts(config, msm, coarse_msm, num_micro, microstates, seed_sequence):
    """Number of respawns of every microstate (array over all num_micro k-means labels) and, for the log, the macrostate
    of every core microstate (-1 for the others). The num_seeds respawns are one multinomial draw over the core set with
    the probabilities of respawn_probabilities, from the random stream seed_sequence."""
    logger = logging.getLogger(__name__)
    active_set = msm.count_model.state_symbols
    assignments = coarse_msm.assignments
    frames = np.bincount(microstates, minlength=num_micro).astype(float)[active_set]
    logger.debug(f"memberships array: {np.shape(coarse_msm.memberships)}")
    logger.info(
        f"reducing active set with {len(active_set)} microstates to core set with threshold of 0.5"
    )
    core_idx, core_prob = respawn_probabilities(coarse_msm, frames)
    core_set = active_set[core_idx]
    num_macro = coarse_msm.memberships.shape[1]
    frames_per_macro = np.bincount(assignments, weights=frames, minlength=num_macro)
    for m in range(num_macro):
        in_m = assignments[core_idx] == m
        logger.info(
            f"macrostate {m}: {int(frames_per_macro[m])} frames, {int(np.sum(assignments == m))} microstates "
            f"({int(in_m.sum())} core), respawn probability {core_prob[in_m].sum():.4f}"
        )

    gen = np.random.default_rng(seed_sequence)
    spawncounts = gen.multinomial(config.general.num_seeds, core_prob)
    logger.info(f"resulting core set has {len(core_set)}")
    spawncounts_mapped = np.zeros(num_micro)
    spawncounts_mapped[core_set] = spawncounts
    assignments_mapped = np.ones(num_micro) * -1
    assignments_mapped[core_set] = assignments[core_idx]
    return spawncounts_mapped, assignments_mapped


def select_frames(spawncounts, microstates, run_dirs, lengths, dihedral_trajs, assignments_mapped):
    """The frames to respawn from, as (run folder, microstate, frame index in the strided trajectory).

    For every microstate with n > 0 respawns: its n frames whose protein dihedrals are farthest, on average, from those
    of the microstate's other frames (uniq_sort); if the microstate has fewer than n frames they repeat."""
    logger = logging.getLogger(__name__)
    labeled_statelist = []  # (source, microstate, frame IS 0-indexed) of every frame, in the order of microstates
    start = 0
    for run_dir, n in zip(run_dirs, lengths):
        labeled_statelist += [(run_dir, x, i) for i, x in enumerate(microstates[start : start + n])]
        start += n

    frame_selection = []
    logger.info("Selecting respawn frames:")
    for state in np.where(spawncounts > 0)[0]:
        to_sample = int(spawncounts[state])
        microstate_tuples = [labeled_statelist[x] for x in np.where(microstates == state)[0]]
        dihedral_data = np.vstack([dihedral_trajs[tup[0]][tup[2]] for tup in microstate_tuples])
        uniq_sorted_idx = uniq_sort(dihedral_data)
        if len(uniq_sorted_idx) >= to_sample:
            selected_idx = uniq_sorted_idx[:to_sample]
        else:
            logger.info(
                f"population of microstate {state} is too small to cover given respawn value, respawn conformation will repeat"
            )
            mult = int(np.ceil((to_sample / len(uniq_sorted_idx))))
            selected_idx = (uniq_sorted_idx * mult)[:to_sample]
        for idx in selected_idx:
            frame = microstate_tuples[idx]
            logger.info(f"Selected frame {frame[2]} from simulation {frame[0]}")
            logger.info(
                f"representing microstate {frame[1]} assigned to macrostate {assignments_mapped[frame[1]]}"
            )
            frame_selection.append(frame)
        del dihedral_data
        gc.collect()
    return frame_selection


def write_respawns(config, workspace, epoch_num, frame_selection, project):
    """epoch_<N>_respawn/<name>/{topology, selected_respawn.rst} for every selected frame, cut from the source's
    full-solvent trajectory and checked against the projection row it was selected from (check_respawn_frame).
    Names: e<N+1>s<k>_<source core name>_f<frame>m<microstate>; k counts in source order (epoch, seed), then in
    selection order."""
    logger = logging.getLogger(__name__)
    respawn_by_source_sim = {}
    for frame in frame_selection:
        respawn_by_source_sim.setdefault(frame[0], []).append(frame)

    respawn_root = os.path.join(config.working_dir, f"epoch_{epoch_num}_respawn")
    os.mkdir(respawn_root)
    workspace.add_file(respawn_root, tags=[f"epoch_{epoch_num}", "init_dir"])

    seed_num = 0
    for e in range(1, epoch_num + 1):
        for i in range(config.general.num_seeds):
            respawn_dir = workspace.get_files(
                workspace.get_files_by_tags([f"run_dir_epoch_{e}", f"run_seed_{i}"])
            )
            if respawn_dir.abs_path not in respawn_by_source_sim:
                continue
            topo = workspace.get_files(
                workspace.get_files_by_tags([f"run_epoch_{e}", f"seed_{i}", "topology"])
            )
            traj = workspace.get_files(
                workspace.get_files_by_tags([f"run_epoch_{e}", f"seed_{i}", "prod_traj"])
            )
            # projection rows the frames were selected from (same seed / epoch tags)
            source_projection = np.load(
                workspace.get_files(
                    workspace.get_files_by_tags([f"seed_{i}", f"run_epoch_{e}", "prod_projection"])
                ).abs_path
            )
            name_parts = respawn_dir.filename.split("_")
            core_name = name_parts[0] + name_parts[-1]
            for frame in respawn_by_source_sim[respawn_dir.abs_path]:
                logger.debug(f"respawn from {frame}")
                dir_name = "_".join([f"e{epoch_num+1}s{seed_num}", core_name, f"f{frame[2]}m{frame[1]}"])
                dir_path = os.path.join(respawn_root, dir_name)
                os.mkdir(dir_path)
                workspace.add_file(dir_path, tags=[f"epoch_{epoch_num}_dir", f"seed_dir_{seed_num}"])
                fs.safe_copy(topo.abs_path, dir_path)
                workspace.add_file(
                    os.path.join(dir_path, topo.filename),
                    tags=["topology", f"seed_{seed_num}", f"epoch_{epoch_num}"],
                )

                # Extract the selected frame (strided index frame[2]) and check it
                crd_path = os.path.join(dir_path, "selected_respawn.rst")
                frame_1based = extract_respawn_frame(topo.abs_path, traj.abs_path, frame[2], crd_path)
                max_diff = check_respawn_frame(crd_path, topo.abs_path, source_projection[frame[2]], project)
                logger.info(
                    f"Respawn {dir_name}: frame {frame_1based} (1-based) of "
                    f"{traj.abs_path}; projection check max |diff| {max_diff:.2e}"
                )
                workspace.add_file(crd_path, tags=[f"seed_{seed_num}", "coords", f"epoch_{epoch_num}"])
                seed_num += 1
            gc.collect()


def processSimulations(
    config: conf.JobConfig,
    log_path: str,
    workspace: fs.AdaptiveWorkplace,
    submitit_results,
    epoch_num: int,
):
    """The processing job of one epoch. Returns the updated workspace; raises if the epoch's outputs are not valid
    (then nothing has been selected or written and the epoch can be processed again from its postsim checkpoint)."""
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_path), logging.StreamHandler()],
    )
    logger = logging.getLogger(__name__)
    os.chdir(config.working_dir)

    if not validateEpoch(
        workspace, config, epoch_num, config.general.prod_num_frames, submitit_results
    ):
        raise RuntimeError(f"Simulation outputs of epoch {epoch_num} are not valid (see the CRITICAL lines of the log)")

    project = load_projection(
        workspace.get_files(workspace.get_files_by_tags("projection")).abs_path, "projectTrajectory"
    )
    project_protein = load_projection(
        workspace.get_files(workspace.get_files_by_tags("protein_projection")).abs_path, "proteinProjection"
    )
    project_epoch(config, workspace, epoch_num, project, project_protein)

    epoch_seed = epoch_seed_sequence(config, epoch_num)
    logger.info(f"random stream of epoch {epoch_num}: SeedSequence(entropy={epoch_seed.entropy}, spawn_key={epoch_seed.spawn_key})")
    clustering_seed, draw_seed = epoch_seed.spawn(2)

    features = load_features(config, workspace, epoch_num, "prod_projection")
    logger.info(f"Loaded {len(features)} timeseries for model construction")
    run_dirs = [x[0] for x in features]
    lengths = [len(x[1]) for x in features]
    msm, coarse_msm, num_micro, microstates = build_msm(config, [x[1] for x in features], epoch_num, clustering_seed)
    del features
    gc.collect()

    spawncounts, assignments_mapped = respawn_counts(config, msm, coarse_msm, num_micro, microstates, draw_seed)
    dihedral_trajs = dict(load_features(config, workspace, epoch_num, "dihedral_projection"))
    frame_selection = select_frames(spawncounts, microstates, run_dirs, lengths, dihedral_trajs, assignments_mapped)
    del dihedral_trajs
    gc.collect()

    write_respawns(config, workspace, epoch_num, frame_selection, project)

    if workspace.check_all_files():
        raise RuntimeError(f"File inconsistencies after the respawns of epoch {epoch_num} were written")
    logger.info(f"post-processing of epoch {epoch_num} was completed successfuly")
    return workspace
