"""Manual mini-batch SGD. Only train.csv and validation.csv are read.

MSE = mean((prediction-target)**2); dMSE/dprediction = 2*(prediction-target)/N.
For Z=A@W+b: dW=A.T@dZ, db=sum(dZ), dA=dZ@W.T.
ReLU's derivative is 1 for Z>0 and 0 otherwise (including zero).
Inputs AND targets are standardized using training statistics only.
Saved raw MSE is in squared solution units; normalized MSE is the objective.
Run with single-thread BLAS for a small CPU budget, e.g.:
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -B .../train.py
"""

import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np

from dataset import DEFAULT_DIRECTORY
from network import Network


ROOT = Path(__file__).resolve().parents[2]
CONFIG = dict(architecture=[3, 32, 32, 1], model_seed=42, shuffle_seed=43,
              learning_rate=0.01, batch_size=128, max_epochs=1000,
              patience=100, min_delta=1e-7)


def mse(predictions, targets):
    """Mean squared error; disallow accidental NumPy broadcasting."""
    if predictions.shape != targets.shape or predictions.size == 0:
        raise ValueError("Predictions and targets need identical nonempty shapes.")
    return float(np.mean((predictions - targets) ** 2))


def loss_and_gradients(model, inputs, targets):
    """Return loss and analytical weight/bias gradients without mutation."""
    activations = [inputs]
    preactivations = []
    for i, (w, b) in enumerate(zip(model.weights, model.biases)):
        z = activations[-1] @ w + b
        preactivations.append(z)
        activations.append(np.maximum(0, z) if i < len(model.weights) - 1 else z)
    loss = mse(activations[-1], targets)
    delta = 2 * (activations[-1] - targets) / targets.size
    dw = [np.zeros_like(w) for w in model.weights]
    db = [np.zeros_like(b) for b in model.biases]
    for i in reversed(range(len(model.weights))):
        dw[i] = activations[i].T @ delta
        db[i] = delta.sum(axis=0)
        if i:
            delta = (delta @ model.weights[i].T) * (preactivations[i - 1] > 0)
    return loss, dw, db


def normalization(inputs, targets):
    """Fit preprocessing on training arrays; constant columns get scale 1."""
    stats = {}
    for name, values in (("input", inputs), ("target", targets)):
        stats[name + "_mean"] = values.mean(axis=0)
        scale = values.std(axis=0)
        stats[name + "_scale"] = np.where(scale > 0, scale, 1.0)
    return stats


def standardize(values, stats, name):
    return (values - stats[name + "_mean"]) / stats[name + "_scale"]


def fit(model, x_train, y_train, x_validation, y_validation, config):
    """Train only on training batches; select and restore lowest validation MSE.

    min_delta controls patience resets, while every strict validation improvement
    is checkpointed. Epoch zero is eligible, so training cannot discard a better
    initialization. Return restored model metrics in normalized units.
    """
    rng = np.random.default_rng(config["shuffle_seed"])
    if config["max_epochs"] < 0:
        raise ValueError("max_epochs must be nonnegative.")
    best_epoch = 0
    best_weights = [w.copy() for w in model.weights]
    best_biases = [b.copy() for b in model.biases]
    history = []
    best_loss = float("inf")
    significant_best = float("inf")
    stale = 0
    for epoch in range(config["max_epochs"] + 1):
        if epoch:
            order = rng.permutation(len(x_train))
            for start in range(0, len(order), config["batch_size"]):
                indices = order[start:start + config["batch_size"]]
                _, dw, db = loss_and_gradients(model, x_train[indices], y_train[indices])
                for w, b, gw, gb in zip(model.weights, model.biases, dw, db):
                    w -= config["learning_rate"] * gw
                    b -= config["learning_rate"] * gb
        train_loss = mse(model.forward(x_train), y_train)
        validation_loss = mse(model.forward(x_validation), y_validation)
        if not np.isfinite([train_loss, validation_loss]).all():
            raise FloatingPointError("Nonfinite loss; no successful run recorded.")
        history.append(dict(epoch=epoch, train_mse=train_loss, validation_mse=validation_loss))
        if validation_loss < best_loss:
            best_loss, best_epoch = validation_loss, epoch
            best_weights = [w.copy() for w in model.weights]
            best_biases = [b.copy() for b in model.biases]
        if validation_loss < significant_best - config["min_delta"]:
            significant_best, stale = validation_loss, 0
        else:
            stale += 1
        if stale >= config["patience"]:
            break
    for w, b, saved_w, saved_b in zip(model.weights, model.biases, best_weights, best_biases):
        w[:] = saved_w
        b[:] = saved_b
    return history, best_epoch


def run():
    # Explicit allowlist: no test file is opened or passed to fitting code.
    paths = {name: DEFAULT_DIRECTORY / f"{name}.csv" for name in ("train", "validation")}
    arrays = {name: np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
              for name, path in paths.items()}
    train, validation = arrays["train"], arrays["validation"]
    stats = normalization(train[:, :3], train[:, 3:])
    xt, yt = standardize(train[:, :3], stats, "input"), standardize(train[:, 3:], stats, "target")
    xv, yv = standardize(validation[:, :3], stats, "input"), standardize(validation[:, 3:], stats, "target")
    model = Network(CONFIG["architecture"], seed=CONFIG["model_seed"])
    start = time.perf_counter()
    history, best_epoch = fit(model, xt, yt, xv, yv, CONFIG)
    elapsed = time.perf_counter() - start
    selected = dict(history[best_epoch])
    for name in ("train", "validation"):
        selected[name + "_raw_mse"] = selected[name + "_mse"] * float(stats["target_scale"][0] ** 2)
    # Unique run directory names preserve all previous artifacts.
    run_id = "v1_linear_" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"_{time.time_ns() % 1000000000:09d}"
    model_dir, experiment_dir = ROOT / "models" / run_id, ROOT / "experiments" / run_id
    model_dir.mkdir(parents=True, exist_ok=False)
    experiment_dir.mkdir(parents=True, exist_ok=False)
    checkpoint = dict(stats)
    checkpoint["layer_sizes"] = np.array(model.layer_sizes)
    for i, (w, b) in enumerate(zip(model.weights, model.biases)):
        checkpoint[f"weight_{i}"] = w
        checkpoint[f"bias_{i}"] = b
    np.savez(model_dir / "best_model.npz", **checkpoint)
    report = dict(config=CONFIG, selected=selected, epochs_completed=history[-1]["epoch"],
                  stop_reason="early_stopping" if history[-1]["epoch"] < CONFIG["max_epochs"] else "epoch_budget",
                  elapsed_seconds=elapsed, numpy_version=np.__version__, python_version=platform.python_version(),
                  data_sha256={name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()},
                  dataset_seeds={"train": 101, "validation": 102},
                  normalization="train-only population mean/std for inputs and target; zero std replaced by 1",
                  objective="normalized MSE", test_data_used=False,
                  thread_environment={key: os.environ.get(key) for key in
                                      ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS")},
                  checkpoint=str((model_dir / "best_model.npz").relative_to(ROOT)))
    (experiment_dir / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    (experiment_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    # Check serialized parameters reproduce the selected validation loss.
    with np.load(model_dir / "best_model.npz", allow_pickle=False) as saved:
        restored = Network(saved["layer_sizes"], seed=0)
        for i in range(len(restored.weights)):
            restored.weights[i][:] = saved[f"weight_{i}"]
            restored.biases[i][:] = saved[f"bias_{i}"]
        np.testing.assert_allclose(mse(restored.forward(xv), yv), selected["validation_mse"], rtol=1e-12)
    print(json.dumps(dict(run_id=run_id, **selected, elapsed_seconds=elapsed), indent=2))


if __name__ == "__main__":
    run()
