"""Dry run of a whole sampler campaign: `python -m assmd` on the toy system with the fake pmemd.cuda / MPS daemon of
bin/ and the hooks of hooks/ (see their docstrings). No GPU; by default no SLURM either (submitit debug executor:
every job runs inside the control process).

  python run_dryrun.py --code <assmd tree> --toy <toy dir> --out <new dir on scratch> [options]
  python run_dryrun.py --code <assmd tree> --out <existing dir> --restart <N>_<stage>.chkpoint   (resume a dry run)

--code selects which sampler is imported (PYTHONPATH), so the old and the new code run the same campaign;
with the same --kmeans-seed (and os_enthropy_seed in the generated YAML) both are deterministic and can be compared
with compare_dryruns.py. Exit status = that of `python -m assmd`.
"""
import argparse
import os
import subprocess
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PROTOCOLS = "/mnt/storage_5/scratch/pl0252-02/asmd/asmd_protocols/dhaa_dbe/prod"


def write_config(a, path):
    seeds = range(a.seeds)
    node = dict(partition=a.partition, time=30, setup_commands=a.setup, memory_gb=2, output="slurm-%j.out",
                name="dry_md", ncpus=1, runs_per_gpu=a.runs_per_gpu, qos=a.qos, cluster="eagle", account=a.account)
    master = dict(node, name="dry_core", runs_per_gpu=1, memory_gb=8)
    cfg = {"job": {
        "working_dir": os.path.join(a.out, "workdir"),
        "slurm_log_dir": os.path.join(a.out, "slogs"),
        "general": dict(
            prod_config_path=os.path.join(HERE, "toy_protocol", "prod.in"), pre_epoch_heating=True,
            heating_config_path=os.path.join(HERE, "toy_protocol", "heat.in"), pre_epoch_equil=True,
            equil_config_path=os.path.join(HERE, "toy_protocol", "equil.in"), prod_num_frames=2000,
            num_seeds=a.seeds, num_epoch=a.epochs, max_concurent=a.seeds, update_rate=1,
            os_enthropy_seed=a.entropy),
        "slurm_node": node,
        "slurm_master": master,
        "init": dict(seed_parm_paths=[os.path.join(a.toy, f"seed_{i % 6}.parm7") for i in seeds],
                     seed_paths=[os.path.join(a.toy, f"seed_{i % 6}.rst") for i in seeds]),
        "ligand_model": dict(projection_function=os.path.join(PROTOCOLS, "ligand.py"),
                             protein_projection_function=os.path.join(PROTOCOLS, "protein.py"), do_tica=True,
                             ticalag=1, num_macro=a.num_macro, num_micro=-1, markov_lag=1),
    }}
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--code", required=True, help="assmd source tree to test (the folder holding assmd/)")
    p.add_argument("--out", required=True)
    p.add_argument("--toy", help="toy system folder (make_toy_system.py); needed for a new run")
    p.add_argument("--restart", help="checkpoint file name in <out>/workdir to resume from")
    p.add_argument("--seeds", type=int, default=6)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--runs-per-gpu", type=int, default=3)
    p.add_argument("--num-macro", type=int, default=3)
    p.add_argument("--entropy", type=int, default=12345, help="os_enthropy_seed of the YAML")
    p.add_argument("--kmeans-seed", default="7", help="ASSMD_TEST_KMEANS_SEED ('' = leave clustering unseeded)")
    p.add_argument("--failures", default="", help="FAKE_PMEMD_FAILURES, e.g. 'e2s1_:prod:fail;seed_3:equil:short'")
    p.add_argument("--executor", default="debug", help="'debug' (in-process) or 'slurm' (real sbatch jobs)")
    p.add_argument("--partition", default="fast")
    p.add_argument("--qos", default="normal")
    p.add_argument("--account", default="pl0252-02")
    p.add_argument("--timeout", type=int, default=3600)
    p.add_argument("--assmd-args", default="", help="extra arguments of python -m assmd, e.g. '--mps-thread-percentage 25'")
    a = p.parse_args()
    a.code, a.out = os.path.abspath(a.code), os.path.abspath(a.out)
    a.toy = a.toy and os.path.abspath(a.toy)  # the sampler changes directory before it reads the seeds

    env = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_CPU_BIND")}  # see submit_asmd.sh
    env["PYTHONPATH"] = f"{a.code}:{os.path.join(HERE, 'hooks')}"
    env["PATH"] = f"{os.path.join(HERE, 'bin')}:{env['PATH']}"
    env["FAKE_PMEMD_FAILURES"] = a.failures
    env["ASSMD_TEST_KMEANS_SEED"] = a.kmeans_seed
    if a.executor == "debug":
        env["ASSMD_TEST_EXECUTOR"] = "debug"
    # SLURM jobs start a fresh shell: they get the same code, hooks and fake binaries through setup_commands
    a.setup = [] if a.executor == "debug" else [
        "source /mnt/storage_6/project_data/pl0252-02/software/miniforge3/bin/activate asmd",
        f"export PYTHONPATH={env['PYTHONPATH']}", f"export PATH={os.path.join(HERE, 'bin')}:$PATH",
        f"export FAKE_PMEMD_FAILURES='{a.failures}'", f"export ASSMD_TEST_KMEANS_SEED='{a.kmeans_seed}'"]

    if a.restart:
        args = ["-r", os.path.join(a.out, "workdir", a.restart), "-l", os.path.join(a.out, f"assmd_{a.restart}.log")]
        out_name = f"run_{a.restart}.out"
    else:
        os.makedirs(a.out)
        os.makedirs(os.path.join(a.out, "slogs"))
        write_config(a, os.path.join(a.out, "dryrun.yml"))
        args = ["-c", os.path.join(a.out, "dryrun.yml"), "-l", os.path.join(a.out, "assmd.log")]
        out_name = "run.out"
    with open(os.path.join(a.out, out_name), "w") as out:
        args += a.assmd_args.split()
        r = subprocess.run([sys.executable, "-m", "assmd", *args], env=env, cwd=a.out, stdin=subprocess.DEVNULL,
                           stdout=out, stderr=subprocess.STDOUT, timeout=a.timeout)
    print(f"python -m assmd {' '.join(args)} -> exit {r.returncode} (output: {os.path.join(a.out, out_name)})")
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
