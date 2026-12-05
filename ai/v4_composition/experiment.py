"""Reproducible V4 experiment. Generate fitting data, freeze weights, then test."""
import argparse
import csv
import gzip
import hashlib
import json
import os
import platform
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .algebra import RULES, display, display_value
from .data import audit, decode, dump, fingerprint, read, skill_splits, targets
from .learning import Guide, arrays, train
from .oracle import real_count, verify
from .search import run

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def files(folder):
    return {str(p.relative_to(folder)): sha(p) for p in sorted(folder.rglob("*")) if p.is_file()}


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def trace_entry(result):
    ans = result["answer"]
    return dict(status=result["status"], answer=("all" if ans=="all" else
                sorted(map(display_value, ans)) if ans is not None else None),
                path=[dict(rule=r, branches=list(map(display,state))) for r,state in result["path"]],
                last=list(map(display,result["last"])))


def evaluate(folder, cfg, output=None):
    output = folder if output is None else output
    data = folder / "data"
    x,y = arrays(data / "skill_test")
    guides = {}
    skill = []
    for seed in cfg["model_seeds"]:
        g = Guide.load(folder / "models" / f"seed{seed}.npz")
        guides[seed] = g
        preds = g.model.forward((x-g.mean)/g.scale).argmax(axis=1)
        for i,rule in enumerate(RULES):
            mask = y==i
            skill.append(dict(seed=seed,rule=rule,n=int(mask.sum()),
                              correct=int((preds[mask]==i).sum())))
    write_csv(output / "skills.csv", skill)
    totals = defaultdict(Counter)
    traces = {}
    order = random.Random(11891)
    with gzip.open(output / "trials.csv.gz","wt", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("level","index","regime","system","seed","budget","status",
                         "states","transformations","last_depth","nanoseconds"))
        for level in range(1,6):
            for i,row in enumerate(read(data / f"level{level}.json")):
                eq = decode(row["equation"])
                residual = fingerprint(eq)
                count = real_count(residual)
                systems = [("B",0),("D",0)]+[(s,k) for k in guides for s in ("A","C")]
                order.shuffle(systems)
                for system,seed in systems:
                    res = run(eq,system,guides.get(seed),cfg["budgets"],cfg["max_depth"])
                    for budget, r in res.items():
                        status = r["status"]
                        if status == "solved" and not verify(residual,count,r["answer"]):
                            raise ArithmeticError(f"Oracle rejected {level}/{i}/{system}")
                        writer.writerow((level,i,row["regime"],system,seed,budget,status,
                                         r["states"],r["transformations"],r["depth"],r["ns"]))
                        key = (level,row["regime"],system,seed,budget)
                        t = totals[key]
                        t.update(n=1,correct=int(status=="solved"),states=r["states"],
                                 transformations=r["transformations"],ns=r["ns"])
                        t["status_"+status] += 1
                        example = f"L{level}/{system}/{status}"
                        if example not in traces and (seed in (0,cfg["model_seeds"][0])):
                            rr = run(eq,system,guides.get(seed),[budget],cfg["max_depth"],True)[budget]
                            if (rr["status"],rr["answer"]) != (status,r["answer"]):
                                raise ArithmeticError("Trace replay differs")
                            traces[example] = dict(level=level,index=i,equation=display(eq),
                                system=system,seed=seed,budget=budget,**trace_entry(rr))
            print(f"Evaluated level {level}", flush=True)
    rows = []
    for (level,regime,system,seed,budget), t in sorted(totals.items()):
        n=t["n"]
        rows.append(dict(level=level,regime=regime,system=system,seed=seed,budget=budget,
                    n=n,correct=t["correct"],accuracy=t["correct"]/n,mean_states=t["states"]/n,
                    mean_transformations=t["transformations"]/n,mean_ms=t["ns"]/n/1e6,
                    failures={k[7:]:v for k,v in t.items() if k.startswith("status_") and k!="status_solved"}))
    dump(output/"results.json",dict(groups=rows,skills=skill))
    write_csv(output/"summary.csv", [dict(r,failures=json.dumps(r["failures"])) for r in rows])
    dump(output/"traces.json",traces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--exclude-targets",type=Path,help="Pilot run whose target residuals are excluded")
    args = parser.parse_args()
    cfg = read(args.config)
    folder = args.out
    folder.mkdir(parents=True,exist_ok=False)
    data,models = folder/"data",folder/"models"
    data.mkdir()
    models.mkdir()
    dump(folder/"config.json",cfg)
    forbidden = skill_splits(data,cfg)
    train(data,models,cfg)
    if args.exclude_targets:
        for p in sorted((args.exclude_targets/"data").glob("level*.json")):
            forbidden.update(fingerprint(decode(r["equation"])) for r in read(p))
        if len(list((args.exclude_targets/"data").glob("level*.json"))) != 5:
            raise ValueError("Expected five pilot target files")
    # This on-disk freeze precedes generation and evaluation of composite tests.
    dump(folder/"freeze.json",dict(config=sha(folder/"config.json"),models=files(models),
         source={str(p.relative_to(ROOT)):sha(p) for p in
             [*sorted(HERE.glob("*.py")),ROOT/"ai/v1_learning/network.py",ROOT/"ai/v1_learning/train.py"]},
         python=platform.python_version(),numpy=np.__version__,platform=platform.platform(),
         threads={k:os.getenv(k) for k in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OMP_NUM_THREADS")},
         pilot_target_hashes=({p.name:sha(p) for p in (args.exclude_targets/"data").glob("level*.json")}
                              if args.exclude_targets else {})))
    targets(data,cfg,forbidden)
    dump(folder/"audit.json",dict(counts=audit(data),data_sha256=files(data)))
    evaluate(folder,cfg)
    from .figures import plot
    plot(folder)


if __name__ == "__main__":
    main()
