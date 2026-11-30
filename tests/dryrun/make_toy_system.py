"""Build the toy system for dry runs: protein backbone (N, CA, C, O: enough for phi/psi) + the U01 ligand of a few real
DhaA-DBE seeds, as AMBER topology + restart pairs. The real projection files (ligand-CA distances, phi/psi) run on it
unchanged; frames are ~1/40 the size of the solvated system.

Usage: python make_toy_system.py <out_dir> [--src <epoch_0 folder of a dhaa_dbe workdir>] [--seeds 0,8,16,24,32,40]
"""
import argparse
import os

import pytraj as pt

SRC = "/mnt/storage_5/scratch/pl0252-02/asmd/asmd_runs/dhaa_dbe/workdir/epoch_0"
MASK = "(!:WAT,Na+,Cl-) & (@N,CA,C,O | :U01)"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("out")
    p.add_argument("--src", default=SRC)
    p.add_argument("--seeds", default="0,8,16,24,32,40")
    a = p.parse_args()
    os.makedirs(a.out)
    for k, s in enumerate(int(x) for x in a.seeds.split(",")):
        d = os.path.join(a.src, f"seed_{s}")
        t = pt.load(os.path.join(d, "coords.rst"), top=os.path.join(d, "topology.parm7"))[MASK]
        rst = os.path.join(a.out, f"seed_{k}.rst")
        pt.write_traj(rst, t, format="restart", overwrite=True)
        os.replace(rst + ".1", rst)  # pytraj (unlike cpptraj's own trajout) appends the frame number
        t.top.save(os.path.join(a.out, f"seed_{k}.parm7"))
        with open(os.path.join(a.out, "SOURCES.txt"), "a") as f:
            f.write(f"seed_{k} <- {d} ({t.n_atoms} atoms, mask {MASK})\n")
    print(open(os.path.join(a.out, "SOURCES.txt")).read(), end="")


if __name__ == "__main__":
    main()
