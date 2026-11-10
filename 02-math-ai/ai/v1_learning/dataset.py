"""Reproducible integer equations ax+b=c, with inputs [a,b,c], target x.

ID: |a| in [1,10], b and x in [-20,20], hence c in [-220,220].
OOD: |a| in [21,30], |b| and |x| in [50,100], hence |c| in
[950,3100]. All bounds are inclusive; c is derived, not sampled.
Sample a,b,x uniformly from their respective integer sets, rejecting repeated
(a,b,c) records across all splits. ID splits share the same sampling domain.
OOD tests extrapolation in coefficient and solution magnitudes simultaneously.
Run this script to create data/linear_equations_v1; existing folders are refused.
"""

import csv
import json
from pathlib import Path
import random


SPLITS = {
    "train": (4000, 101),
    "validation": (1000, 102),
    "test_id": (1000, 103),
    "test_ood": (1000, 104),
}
DEFAULT_DIRECTORY = Path(__file__).resolve().parents[3] / "data" / "linear_equations_v1"


def generate_datasets():
    """Return split names mapped to lists of integer (a,b,c,x) tuples."""
    datasets = {}
    seen = set()
    for name, (size, seed) in SPLITS.items():
        rng = random.Random(seed)  # Local RNG: never alters global random state.
        if name == "test_ood":
            a_values = tuple(range(-30, -20)) + tuple(range(21, 31))
            bx_values = tuple(range(-100, -49)) + tuple(range(50, 101))
        else:
            a_values = tuple(range(-10, 0)) + tuple(range(1, 11))
            bx_values = tuple(range(-20, 21))
        records = []
        while len(records) < size:
            a = rng.choice(a_values)
            b = rng.choice(bx_values)
            x = rng.choice(bx_values)
            c = a * x + b  # Guarantees an integer solution and a != 0.
            equation = (a, b, c)
            if equation not in seen:
                seen.add(equation)
                records.append((a, b, c, x))
        datasets[name] = records
    return datasets


def save_datasets(directory=DEFAULT_DIRECTORY):
    """Create a new dataset directory; never overwrite an existing directory."""
    datasets = generate_datasets()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    for name, records in datasets.items():
        with (directory / f"{name}.csv").open("x", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["a", "b", "c", "x"])
            writer.writerows(records)
    metadata = {
        "equation": "a*x + b = c; x = (c-b)/a",
        "inputs": ["a", "b", "c"],
        "target": "x",
        "splits": {name: {"size": size, "seed": seed}
                   for name, (size, seed) in SPLITS.items()},
        "ranges_inclusive": {
            "id": {"abs_a": [1, 10], "b": [-20, 20], "x": [-20, 20], "c": [-220, 220]},
            "ood": {"abs_a": [21, 30], "abs_b": [50, 100],
                    "abs_x": [50, 100], "abs_c": [950, 3100]},
        },
        "sampling": "Uniform independent integer a,b,x; derive c=a*x+b; reject duplicate (a,b,c) globally.",
        "ood_purpose": "Extrapolation to larger coefficient and solution magnitudes.",
    }
    with (directory / "metadata.json").open("x") as handle:
        json.dump(metadata, handle, indent=2)
        handle.write("\n")
    return directory


if __name__ == "__main__":
    print(save_datasets())
