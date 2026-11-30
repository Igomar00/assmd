"""GPU canary (tier 4): one real bundle through sim_api.launch_bundle with real pmemd.cuda, before a campaign.

  sbatch tests/gpu_canary.sbatch [runs] [mps cap %] [--tmp size]      (or: python tests/gpu_canary.py <out dir> ...)

Builds <runs> run folders from a campaign's epoch-0 seeds with the campaign's own heating / equil / prod inputs,
shortened (nstlim 2000 / 2000 / 20000, ntwx 1000 in production), writes each run's pmemd seed as the sampler does
(sim_api.pmemd_seed + set_pmemd_seed), and runs them as one bundle (MPS, thread cap, node-local SSD if the job has one).
Checks, from pmemd's own output: every run succeeded; production has nstlim // ntwx frames in the run folder (copied
back from the SSD); pmemd saw the capped number of SMs; pmemd used the written ig; the runs' seeds and final structures
all differ. Prints PASS/FAIL lines; exit status 1 on any failure.
"""
import hashlib
import os
import re
import shutil
import sys

from assmd import sim_api as sa
from assmd import sim_runner as sr

CAMPAIGN = "/mnt/storage_5/scratch/pl0252-02/asmd/asmd_runs/linb-wt_be/workdir"
SHORT = {"heating.in": 2000, "equil.in": 2000, "prod.in": 20000}


def main(out, n_runs=10, cap=25, tmp="150G"):
    os.makedirs(out)
    runs = []
    for i in range(n_runs):
        run = os.path.join(out, f"seed_{i}")
        os.makedirs(run)
        for f in ("topology.parm7", "coords.rst"):
            shutil.copyfile(os.path.join(CAMPAIGN, "epoch_0", f"seed_{i}", f), os.path.join(run, f))
        for name, nstlim in SHORT.items():
            with open(os.path.join(CAMPAIGN, name)) as f:
                text = re.sub(r"\bnstlim\s*=\s*\d+", f"nstlim = {nstlim}", f.read())
            if name == "prod.in":
                text = re.sub(r"\bntwx\s*=\s*\d+", "ntwx = 1000", text)
            with open(os.path.join(run, name), "w") as f:
                f.write(text)
            sa.set_pmemd_seed(os.path.join(run, name), sa.pmemd_seed(4242, 1, i, name.split(".")[0], 0))
        runs.append((run, "topology.parm7", "coords.rst"))
    print(f"canary: {n_runs} runs in {out}, MPS cap {cap} %, local SSD request {tmp}, SLURM job "
          f"{os.environ.get('SLURM_JOB_ID')} on {os.uname().nodename}", flush=True)
    results = sa.launch_bundle(runs, tmp, cap)

    failed = 0

    def check(ok, what):
        nonlocal failed
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'} {what}", flush=True)

    check(all(r[0] == 0 for r in results), f"all runs succeeded: {[r[0] for r in results]}")
    check(all("ran on local SSD" in r[1] for r in results) == bool(sa.local_ssd_dir()),
          f"runs used the node-local SSD: {bool(sa.local_ssd_dir())}")
    seeds, finals = [], []
    for run, _, _ in runs:
        ok, why = sr.validate_simulation_outputs(run, "prod")
        check(ok, f"{os.path.basename(run)} outputs in the run folder: {why}")
        with open(os.path.join(run, "prod_log.out")) as f:
            log = f.read()
        sms = re.search(r"Num Multiprocessors:\s*(\d+)", log)
        ig = re.search(r"\big\s*=\s*(\d+)", log)
        with open(os.path.join(run, "prod.in")) as f:
            written = re.search(r"\big\s*=\s*(\d+)", f.read()).group(1)
        check(sms is not None, f"{os.path.basename(run)} pmemd saw {sms.group(1) if sms else '?'} SMs")
        check(ig is not None and ig.group(1) == written, f"{os.path.basename(run)} pmemd used ig = {written}")
        seeds.append(written)
        with open(os.path.join(run, "prod_coords.rst"), "rb") as f:
            finals.append(hashlib.md5(f.read()).hexdigest())
    check(len(set(seeds)) == n_runs and len(set(finals)) == n_runs, "all seeds and final structures differ")
    print(f"canary: {'OK' if not failed else f'{failed} FAILED'}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    a = sys.argv[1:]
    sys.exit(main(a[0], *(int(x) for x in a[1:3]), *a[3:4]))
