"""Replay a frozen run without fitting. Refuse modified inputs or existing output."""
import argparse
from pathlib import Path
from .data import audit, dump, read
from .experiment import evaluate, files, sha
from .figures import plot


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    folder = args.run
    freeze = read(folder/"freeze.json")
    manifest = read(folder/"audit.json")
    if (sha(folder/"config.json") != freeze["config"] or files(folder/"models") != freeze["models"]
            or files(folder/"data") != manifest["data_sha256"] or audit(folder/"data") != manifest["counts"]):
        raise ValueError("Frozen input mismatch")
    args.out.mkdir(parents=True, exist_ok=False)
    cfg = read(folder/"config.json")
    dump(args.out/"config.json",cfg)
    evaluate(folder,cfg,args.out)
    plot(args.out)
