"""Compare two dry runs (run_dryrun.py output folders) of the same campaign, e.g. old vs new sampler code.

Compared, with each run's own root path replaced by <ROOT>:
  - the respawn folders of every epoch (names encode the selection: e<E+1>s<k>_<parent>_f<frame>m<microstate>),
  - every file the epochs produced, by content: respawn restarts, projections (.npy), run folders' MD outputs,
  - the MSM / PCCA+ dumps (transition matrix, active set, memberships),
  - the file registry of every checkpoint (path -> tags),
  - the 'Respawn ...' check lines and the 'Selected frame' lines of the logs.
Prints one line per difference; exit status 0 = identical, 1 = differences.
Usage: python compare_dryruns.py <run A> <run B> [--max 20]
"""
import argparse
import glob
import hashlib
import os
import pickle
import re
import sys

import numpy as np


def rel(root, text):
    return text.replace(root, "<ROOT>")


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def files(root):
    """relative path -> md5 of every regular file under <root>/workdir, except logs, checkpoints and dumps."""
    out = {}
    w = os.path.join(root, "workdir")
    for d, _, names in os.walk(w):
        for n in names:
            p = os.path.join(d, n)
            if (n.endswith((".chkpoint", ".dump", ".log")) or n in ("seed_assignment.txt", ".fake_pmemd_attempts")
                    or os.path.islink(p)):
                continue
            out[os.path.relpath(p, w)] = md5(p)
    return out


def dumps(root):
    out = {}
    for p in sorted(glob.glob(os.path.join(root, "workdir", "epoch_*MSM.dump"))):
        with open(p, "rb") as f:
            m = pickle.load(f)
        if hasattr(m, "transition_matrix"):
            out[os.path.basename(p)] = {"P": np.asarray(m.transition_matrix),
                                        "active": np.asarray(m.count_model.state_symbols)}
        else:
            out[os.path.basename(p)] = {"memberships": np.asarray(m.memberships),
                                        "assignments": np.asarray(m.assignments)}
    return out


def registries(root):
    out = {}
    for p in sorted(glob.glob(os.path.join(root, "workdir", "*.chkpoint"))):
        with open(p, "rb") as f:
            ws = pickle.load(f).workspace
        out[os.path.basename(p)] = sorted((rel(root, fb.abs_path), tuple(sorted(fb.tags))) for fb in ws.files.values())
    return out


def log_lines(root):
    lines = []
    for p in sorted(glob.glob(os.path.join(root, "assmd*.log"))):
        with open(p) as f:
            for line in f:
                m = re.search(r" - (Respawn .*|Selected frame .*|representing microstate .*)$", line)
                if m:
                    lines.append(rel(root, m.group(1)))
    return lines


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--max", type=int, default=20, help="differences printed per category")
    args = p.parse_args()
    A, B = os.path.abspath(args.a), os.path.abspath(args.b)
    ndiff = 0

    def report(cat, items):
        nonlocal ndiff
        items = list(items)
        ndiff += len(items)
        for x in items[: args.max]:
            print(f"DIFF {cat}: {x}")
        if len(items) > args.max:
            print(f"DIFF {cat}: ... {len(items) - args.max} more")
        print(f"{cat}: {'identical' if not items else f'{len(items)} differences'}")

    fa, fb = files(A), files(B)
    report("files", [f"{k}: {'missing in B' if k not in fb else 'missing in A' if k not in fa else 'content'}"
                     for k in sorted(set(fa) | set(fb)) if fa.get(k) != fb.get(k)])
    da, db = dumps(A), dumps(B)
    diffs = []
    for k in sorted(set(da) | set(db)):
        if k not in da or k not in db:
            diffs.append(f"{k} missing in {'A' if k not in da else 'B'}")
            continue
        for field in da[k]:
            x, y = da[k][field], db[k].get(field)
            if y is None or x.shape != y.shape or not np.array_equal(x, y):
                diffs.append(f"{k} {field}" + ("" if y is None or x.shape != y.shape else
                                                f" max |diff| {np.max(np.abs(x - y)):.3g}"))
    report("dumps", diffs)
    ra, rb = registries(A), registries(B)
    diffs = []
    for k in sorted(set(ra) | set(rb)):
        if k not in ra or k not in rb:
            diffs.append(f"{k} missing in {'A' if k not in ra else 'B'}")
        elif ra[k] != rb[k]:
            sa, sb = set(ra[k]), set(rb[k])
            diffs += [f"{k}: only in A {x}" for x in sorted(sa - sb)] + [f"{k}: only in B {x}" for x in sorted(sb - sa)]
            if sa == sb:
                diffs.append(f"{k}: same entries, different multiplicity")
    report("registry", diffs)
    la, lb = log_lines(A), log_lines(B)
    report("log selections", [f"line {i}: A {x!r} | B {y!r}" for i, (x, y) in
                              enumerate(zip(la + [None] * (len(lb) - len(la)), lb + [None] * (len(la) - len(lb))))
                              if x != y])
    print("IDENTICAL" if ndiff == 0 else f"{ndiff} DIFFERENCES")
    sys.exit(1 if ndiff else 0)


if __name__ == "__main__":
    main()
