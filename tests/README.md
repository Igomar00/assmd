# assmd tests

Run before every deployment and before launching a campaign. Nothing here needs a GPU.

| tier | what | how | time |
|---|---|---|---|
| 1 | unit tests: selection maths, respawn extraction, validation, registry, init checks, scheduling, local SSD | `bash tests/run_tests.sh` | ~1 min |
| 2 | dry campaign: `python -m assmd` end to end on a toy system (fake `pmemd.cuda` / MPS, submitit debug executor, real cpptraj and projection files): two clean runs (identical), failed and truncated runs (3 retries, each with a new pmemd seed), restart from a checkpoint (reproduces the clean run) | `bash tests/run_tests.sh --dryrun` | ~15 min |
| 3 | the same through real SLURM (sbatch/sacct, result pickles, setup commands) on a CPU partition | `sbatch --output=<out>.ctl_%j.out tests/dryrun/dryrun_slurm.sbatch <tree> <out> [failures]` | ~30 min + queue |
| 4 | replay a real campaign checkpoint in a sandbox (real trajectories, real projections, real cpptraj; nothing written outside the sandbox): what the sampler would select next | `tests/replay/make_sandbox.py <chkpoint> <dir>`, then `sbatch --output=<dir>/replay_%j.out tests/replay/replay.sbatch <tree> <dir>` | ~1 h per epoch-1 replay |

Labels (see each file's docstring):
- **verification**: expected values come from outside the code (hand calculation from the definitions, AMBER / NetCDF
  conventions, a trajectory whose frame f has atom 0 at x = f, invariants such as shifting an angle by 360 degrees);
- **regression**: expected values produced by the code itself (marked where used); `tests/dryrun/compare_dryruns.py`
  compares two runs file by file (old vs new code, failure-injected vs clean, restarted vs uninterrupted).

Pieces of the dry run (`tests/dryrun/`):
- `make_toy_system.py`: protein backbone + U01 ligand of six dhaa_dbe seeds (1182 atoms; the real projection files run
  on it);
- `bin/pmemd.cuda`: writes nstlim // ntwx frames (ligand hopping between wells, noisy protein), deterministic in its
  inputs including ig (copies of one structure diverge only with different ig, as with pmemd); failure injection with
  `FAKE_PMEMD_FAILURES` (exit 1, or 3 frames missing); `bin/nvidia-cuda-mps-control`;
- `hooks/sitecustomize.py`: on PYTHONPATH, `ASSMD_TEST_EXECUTOR=debug` runs every submitit job in-process and
  `ASSMD_TEST_KMEANS_SEED` pins deeptime's clustering (for code that does not seed it, e.g. the pre-2026-11-26 code);
- `run_dryrun.py --code <tree>` runs any assmd tree (old or new) on the same campaign.

Not covered: real pmemd.cuda, MPS and the node-local SSD on a GPU node (run a short GPU canary before a campaign),
and the scientific adequacy of the MSM (clustering quality, lag times, number of macrostates).
