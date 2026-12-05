"""Supplementary feature-disjoint atomic test using the frozen final selectors."""
import argparse
import random
from fractions import Fraction
from pathlib import Path

import numpy as np

from .algebra import Eq, RULES, certify, monomial, rewrites
from .data import decode, dump, encode, fingerprint, read
from .experiment import files, sha, write_csv
from .learning import Guide, arrays, features


def new_operand(rule, rng):
    def integer():
        return rng.choice((-1, 1)) * rng.randint(1, 24)
    a, b = integer(), integer()
    q = Fraction(integer(), rng.randint(1, 24))
    if rule == "shift":
        return Eq((a, 0, 0, 0, 0, 1), q)
    if rule == "scale":
        return Eq((0, 0, 0, 0, 0, a if a != 1 else 2), q)
    if rule == "power":
        return Eq((a, 1), q, tower=5)
    if rule == "sqrt":
        return Eq(monomial(rng.choice((6, 10))), q)
    if rule == "factor":
        return Eq((0, 0, a, 0, 0, 0, 0, b))
    if rule == "substitute":
        return Eq((a, 0, 0, 0, 0, b, 0, 0, 0, 0, 1))
    if rule == "restore":
        return Eq((a, 1), q, binding=5)
    if rule in ("distribute", "zero_product"):
        return Eq((a, 0, 1), q if rule == "distribute" else 0, (b, 0, 0, 0, 0, 1))
    return Eq((a, b, 0, 0, 0, 0, 1), q)


def feature_holdout(folder, out, count=64, seed=18503):
    cfg = read(folder/"config.json")
    freeze = read(folder/"freeze.json")
    base = folder/"data"
    if files(folder/"models") != freeze["models"] or files(base) != read(folder/"audit.json")["data_sha256"]:
        raise ValueError("Frozen source mismatch")
    out.mkdir(parents=True, exist_ok=False)
    data = out/"data"
    data.mkdir()
    forbidden_features, forbidden_equations = set(), set()
    overlap = {}
    train_keys = set(map(tuple, arrays(base/"train")[0]))
    for split in ("train", "validation", "skill_test"):
        x, _ = arrays(base/split)
        overlap[split] = sum(tuple(v) in train_keys for v in x)
        forbidden_features.update(map(tuple,x))
        for rule in RULES:
            forbidden_equations.update(fingerprint(decode(e)) for e in read(base/split/f"{rule}.json"))
    for path in sorted(base.glob("level*.json")):
        eqs = [decode(r["equation"]) for r in read(path)]
        overlap[path.stem] = sum(tuple(features(e)) in train_keys for e in eqs)
        forbidden_features.update(tuple(features(e)) for e in eqs)
        forbidden_equations.update(map(fingerprint,eqs))
    rng = random.Random(seed)
    for rule in RULES:
        rows = []
        for _ in range(100000):
            e = new_operand(rule, rng)
            key = fingerprint(e)
            if key in forbidden_equations or tuple(features(e)) in forbidden_features:
                continue
            if not any(certify(e,r,children) for r,children in rewrites(e,only=rule)):
                raise ArithmeticError("Invalid supplementary label")
            forbidden_equations.add(key)
            rows.append(encode(e))
            if len(rows) == count:
                break
        if len(rows) != count:
            raise ValueError("Insufficient distinct operands")
        dump(data/f"{rule}.json", rows)
    x,y = arrays(data)
    keys = set(map(tuple,x))
    if keys & forbidden_features:
        raise ValueError("Previously seen model input")
    dump(out/"protocol.json",dict(seed=seed,per_skill=count,source_sha256=sha(Path(__file__)),
         base_config_sha256=freeze["config"],model_hashes=freeze["models"],data_hashes=files(data),
         training_feature_matches=overlap,new_distinct_features=len(keys)))
    rows = []
    for s in cfg["model_seeds"]:
        g = Guide.load(folder/"models"/f"seed{s}.npz")
        pred = g.model.forward((x-g.mean)/g.scale).argmax(axis=1)
        for i,rule in enumerate(RULES):
            hits = (pred==i) & (y==i)
            rows.append(dict(seed=s,rule=rule,n=int(np.sum(y==i)),correct=int(sum(hits))))
    write_csv(out/"skills.csv", rows)
    dump(out/"results.json", rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    feature_holdout(args.run,args.out)
