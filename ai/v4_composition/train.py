"""Retrain from the isolated train and validation folders into a fresh directory."""
import argparse
from pathlib import Path
from .data import read
from .learning import train


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    train(args.run/"data", args.out, read(args.run/"config.json"))
