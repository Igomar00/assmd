"""Make a sandbox copy of a campaign checkpoint, so the sampler can be resumed from it without touching the campaign.

  python make_sandbox.py <checkpoint> <sandbox dir> [--num-epoch N] [--ncpus N]

The sandbox (<sandbox dir>/workdir) mirrors the checkpoint's file registry: registered folders are created as real
folders, registered files become symlinks to the campaign's files (read-only use), and so do the unregistered files of
the run folders (production outputs of a postsim checkpoint), EXCEPT what the sampler writes: prod_projection.npy and
dihedrals.npy are left out (np.save on a symlink would write through it into the campaign) and the MD inputs (*.in,
which get each run's pmemd seed) are copied. The checkpoint is rewritten with the
sandbox paths (working_dir, slurm_log_dir, log, every registry entry) and saved as <sandbox dir>/workdir/<name>.
--num-epoch (default: the checkpoint's epoch) stops the resumed sampler after that epoch's processing.
--ncpus overrides slurm_master.ncpus (threads of the clustering).
Refuses an existing sandbox dir; afterwards checks that none of the files processing writes is a symlink.
"""
import argparse
import os
import pickle
import shutil
import sys

KEEP_OUT = ("prod_projection.npy", "dihedrals.npy")  # written by processing: must not be symlinks


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("checkpoint")
    p.add_argument("sandbox")
    p.add_argument("--num-epoch", type=int)
    p.add_argument("--ncpus", type=int)
    a = p.parse_args()
    sandbox = os.path.abspath(a.sandbox)
    os.makedirs(sandbox)  # refuses an existing folder
    with open(a.checkpoint, "rb") as f:
        chk = pickle.load(f)
    cfg = chk.config
    old_root = os.path.abspath(cfg.working_dir)
    new_root = os.path.join(sandbox, "workdir")
    os.makedirs(new_root)
    os.makedirs(os.path.join(sandbox, "slogs"))

    def moved(path):
        rel = os.path.relpath(path, old_root)
        if rel.startswith(".."):
            raise SystemExit(f"registered path outside the working directory: {path}")
        return os.path.join(new_root, rel)

    entries = sorted(chk.workspace.files.values(), key=lambda fb: (not fb.is_dir, fb.abs_path))
    n_dirs = n_links = 0
    for fb in entries:
        new = moved(fb.abs_path)
        if fb.is_dir:
            os.makedirs(new, exist_ok=True)
            n_dirs += 1
            if f"{os.sep}epoch_" in fb.abs_path and "_runs" in os.path.basename(os.path.dirname(fb.abs_path)):
                for name in os.listdir(fb.abs_path):  # run folder: production outputs are not registered yet
                    src = os.path.join(fb.abs_path, name)
                    if os.path.isfile(src) and name not in KEEP_OUT and not os.path.lexists(os.path.join(new, name)):
                        if name.endswith(".in"):  # MD inputs get the run seed written into them: real copies
                            shutil.copyfile(src, os.path.join(new, name))
                        else:
                            os.symlink(src, os.path.join(new, name))
                            n_links += 1
        else:
            os.makedirs(os.path.dirname(new), exist_ok=True)
            if not os.path.lexists(new):
                os.symlink(fb.abs_path, new)
                n_links += 1
        fb.abs_path = new
    cfg.working_dir = new_root
    cfg.slurm_log_dir = os.path.join(sandbox, "slogs")
    if a.num_epoch:
        cfg.general.num_epoch = a.num_epoch
    elif chk.stage != "processed":
        cfg.general.num_epoch = chk.epoch_num
    if a.ncpus:
        cfg.slurm_master.ncpus = a.ncpus
    chk.log = os.path.join(sandbox, "processing.log")
    chk.workspace.root.abs_path = new_root
    out = os.path.join(new_root, os.path.basename(a.checkpoint))
    with open(out, "wb") as f:
        pickle.dump(chk, f, pickle.HIGHEST_PROTOCOL)

    # nothing in the sandbox may be a real file outside it, and the outputs of processing must not be links
    bad = [os.path.join(d, n) for d, _, names in os.walk(new_root) for n in names
           if n in KEEP_OUT and os.path.islink(os.path.join(d, n))]
    if bad:
        raise SystemExit(f"links that processing would write through: {bad[:5]}")
    print(f"sandbox {sandbox}: {n_dirs} folders, {n_links} links; checkpoint {out} (epoch {chk.epoch_num} "
          f"{chk.stage}, num_epoch {cfg.general.num_epoch}, ncpus {cfg.slurm_master.ncpus}, entropy "
          f"{getattr(cfg.general.os_enthropy_seed, 'entropy', cfg.general.os_enthropy_seed)})")


if __name__ == "__main__":
    sys.exit(main())
