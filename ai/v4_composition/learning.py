"""From-scratch NumPy selector. Fitting opens only train and validation."""
from pathlib import Path
import sys
import numpy as np

from ai.v1_learning.network import Network
from .algebra import RULES, Radical
from .data import decode, dump, read

# V1's training module uses script-relative imports.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v1_learning"))
from ai.v1_learning.train import fit


def features(e):
    p, q, other, k, tower = e
    support = [i for i, a in enumerate(p) if a]
    qsign = q.sign if isinstance(q, Radical) else (q > 0) - (q < 0)
    # Local syntax only. No family, label, root, candidate legality, path or budget.
    return [len(p)-1, len(support), min(support, default=0), p[0] != 0,
            p[-1] == 1, len(other), k != 1, tower != 1, qsign, qsign == 0,
            np.log1p(abs(float(p[-1]))), np.log1p(abs(float(p[0])))]


def arrays(folder):
    x, y = [], []
    for i, rule in enumerate(RULES):
        items = read(folder / f"{rule}.json")
        x.extend(features(decode(row)) for row in items)
        y.extend([i]*len(items))
    return np.asarray(x, dtype=float), np.array(y)


class Guide:
    def __init__(self, model, mean, scale):
        self.model, self.mean, self.scale = model, mean, scale

    def __call__(self, e):
        return self.model.forward((np.asarray(features(e))-self.mean)/self.scale)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            if tuple(z["rules"]) != RULES:
                raise ValueError("Checkpoint vocabulary mismatch")
            model = Network(z["layers"], seed=0)
            for i, (w,b) in enumerate(zip(model.weights, model.biases)):
                w[:] = z[f"w{i}"]
                b[:] = z[f"b{i}"]
            return cls(model, z["mean"], z["scale"])


def train(data, out, cfg):
    xt, yt = arrays(data / "train")
    xv, yv = arrays(data / "validation")
    mean, scale = xt.mean(0), xt.std(0)
    scale[scale < 1e-10] = 1
    labels = np.eye(len(RULES))
    for seed in cfg["model_seeds"]:
        layers = (xt.shape[1], cfg["hidden"], len(RULES))
        model = Network(layers, seed=seed)
        history, epoch = fit(model, (xt-mean)/scale, labels[yt], (xv-mean)/scale,
                             labels[yv], dict(cfg["fit"], shuffle_seed=seed+1))
        params = dict(layers=layers, mean=mean, scale=scale, rules=RULES)
        for i, (w,b) in enumerate(zip(model.weights, model.biases)):
            params[f"w{i}"], params[f"b{i}"] = w,b
        np.savez(out / f"seed{seed}.npz", **params)
        dump(out / f"seed{seed}.json", dict(epoch=epoch, history=history))
