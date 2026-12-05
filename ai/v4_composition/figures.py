"""Descriptive family and training-seed comparisons from saved counts."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .data import read

NAMES = {"A":"A  Neural rollout","B":"B  Fixed order","C":"C  Neural search","D":"D  Heuristic"}
COLORS = {"A":"#755297","B":"#4a6075","C":"#007d73","D":"#bf5b25"}


def plot(folder):
    data = read(folder/"results.json")
    rows = data["groups"]
    cfg = read(folder/"config.json")
    budgets = cfg["budgets"]
    top = max(budgets)
    def mean(field, **conditions):
        return np.mean([r[field] for r in rows if all(r[k]==v for k,v in conditions.items())])
    fig, axes = plt.subplots(2,2,figsize=(12,8.3),layout="constrained")
    for s,color in COLORS.items():
        kw = dict(color=color,marker="o",lw=2,ms=5,label=NAMES[s])
        axes[0,0].plot(range(1,6),[100*mean("accuracy",system=s,budget=top,level=l)
                                   for l in range(1,6)],**kw)
        axes[0,1].plot(budgets,[100*mean("accuracy",system=s,budget=b) for b in budgets],**kw)
        axes[1,0].plot(range(1,6),[mean("mean_states",system=s,budget=top,level=l)
                                   for l in range(1,6)],**kw)
        axes[1,1].plot(range(1,6),[mean("mean_ms",system=s,budget=top,level=l)
                                   for l in range(1,6)],**kw)
    for ax,title,y in zip(axes.flat,("Complete real solutions","Effect of the state limit",
                    "Search work per equation","Elapsed inference time per equation"),
                    ("Verified accuracy (%)","Verified accuracy (%)","States explored","Milliseconds")):
        ax.set(title=title,ylabel=y)
        ax.grid(axis="y",alpha=.25)
    for ax in (axes[0,0],axes[1,0],axes[1,1]):
        ax.set(xticks=range(1,6),xlabel="Held-out family (level)")
    axes[0,1].set(xticks=budgets,xlabel="Maximum explored states")
    for ax in axes[0]:
        ax.set_ylim(-4,104)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside lower center",ncols=4)
    fig.suptitle(f"V4 held-out equations  |  Family panels use a {top}-state limit")
    fig.savefig(folder/"search.png",dpi=155)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,5.1),layout="constrained")
    skills=data["skills"]
    rules=list(dict.fromkeys(r["rule"] for r in skills))
    axes[0].barh(rules,[100*np.mean([r["correct"]/r["n"] for r in skills if r["rule"]==k])
                        for k in rules],color="#53788b")
    axes[0].invert_yaxis()
    axes[0].set(xlabel="Top-1 rule accuracy (%)",title="Isolated skill tests",xlim=(0,104))
    for j,s in enumerate(("A","C")):
        rates=[100*mean("accuracy",budget=top,system=s,seed=k) for k in cfg["model_seeds"]]
        axes[1].barh(j,np.mean(rates),color=COLORS[s])
        axes[1].scatter(rates,[j]*len(rates),color="black",s=16,zorder=3)
    axes[1].set(yticks=[0,1],yticklabels=["A  Rollout","C  Search"],xlim=(0,104),
                xlabel="Complete verified solutions (%)",title=f"Unseen compositions at {top} states")
    fig.suptitle("Rule recognition and proof completion  |  Dots mark training seeds")
    fig.savefig(folder/"transfer.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    plot(p.parse_args().folder)
