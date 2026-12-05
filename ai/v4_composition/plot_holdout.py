"""Compare the original atomic test, the supplementary test and composition."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .algebra import RULES
from .data import read


def plot(base, supplement, path):
    original = read(base/"results.json")
    novel = read(supplement/"results.json")
    def rate(rows, rule):
        return 100*np.mean([r["correct"]/r["n"] for r in rows if r["rule"]==rule])
    labels = ["Add / subtract", "Multiply / divide", "Simplify powers", "Square roots",
              "Factor", "Substitute", "Reverse substitution", "Distribute", "Zero product", "Collect terms"]
    fig, (left,right) = plt.subplots(1,2,figsize=(11.7,5.3),layout="constrained")
    y=np.arange(len(RULES))
    left.barh(y-.18,[rate(original["skills"],r) for r in RULES],height=.35,
              color="#ccd9de",label="Original templates")
    left.barh(y+.18,[rate(novel,r) for r in RULES],height=.35,
              color="#166f70",label="Unseen operand features")
    left.set(yticks=y,yticklabels=labels,xlim=(0,105),xlabel="Correct rule (%)",
             title="Isolated operations")
    left.invert_yaxis()
    left.legend(loc="lower center",bbox_to_anchor=(.5,-.29),frameon=False,ncols=2)
    rows=original["groups"]
    for i,system in enumerate("ABCD"):
        vals=[100*np.mean([r["accuracy"] for r in rows if r["budget"]==b and r["system"]==system])
              for b in (5,16,48)]
        right.plot(range(3),vals,label={"A":"Neural rollout","B":"Fixed order",
                   "C":"Neural search","D":"Heuristic"}[system],marker="o",
                   linestyle=["--",":","-","-."][i],color=["#755297","#4a6075","#007d73","#bf5b25"][i])
    right.set(xticks=range(3),xticklabels=[5,16,48],ylim=(-3,105),ylabel="Verified solutions (%)",
              xlabel="Maximum explored states",title="Five held-out equation families")
    right.grid(axis="y",alpha=.2)
    right.legend(loc="lower center",bbox_to_anchor=(.5,-.33),ncols=2,frameon=False)
    fig.savefig(path,dpi=155)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("supplement",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    plot(args.base,args.supplement,args.output)
