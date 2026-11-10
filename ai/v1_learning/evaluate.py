"""Frozen-checkpoint evaluation; no training, fitting, or test-based tuning.

Accuracy is fraction with absolute solution error <= tolerance (inclusive).
Tolerances are fixed here before evaluation, in original solution units.
Failure examples are the ten largest errors exceeding 0.5 per split.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
from typing import TypedDict

import numpy as np

from dataset import DEFAULT_DIRECTORY
from network import Network


ROOT = Path(__file__).resolve().parents[2]
TOLERANCES = (0.01, 0.1, 0.5, 1.0)


class Metrics(TypedDict):
    count: int
    mae: float
    rmse: float
    accuracy: dict[str, float]


class EvaluationMetrics(Metrics, total=False):
    algebraic_baseline: Metrics
    data_sha256: str
    failure_examples: list[dict[str, int | float]]


def metrics(predicted, actual) -> Metrics:
    predicted, actual = np.asarray(predicted), np.asarray(actual)
    if predicted.shape != actual.shape or not actual.size:
        raise ValueError("Prediction/target shapes must match and be nonempty.")
    if not np.isfinite(predicted).all() or not np.isfinite(actual).all():
        raise ValueError("Metrics require finite values.")
    errors = np.abs(predicted - actual)
    return Metrics(count=int(actual.size), mae=float(errors.mean()),
                rmse=float(np.sqrt(np.mean(errors ** 2))),
                accuracy={str(t): float(np.mean(errors <= t)) for t in TOLERANCES})


def load_checkpoint(path):
    with np.load(path, allow_pickle=False) as saved:
        model = Network(saved["layer_sizes"], seed=0)
        for i in range(len(model.weights)):
            model.weights[i][:] = saved[f"weight_{i}"]
            model.biases[i][:] = saved[f"bias_{i}"]
        stats = {key: saved[key].copy() for key in
                 ("input_mean", "input_scale", "target_mean", "target_scale")}
    return model, stats


def predict(model, stats, inputs):
    normalized = (inputs - stats["input_mean"]) / stats["input_scale"]
    return (model.forward(normalized) * stats["target_scale"] + stats["target_mean"]).ravel()


def evaluate(checkpoint):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    checkpoint = Path(checkpoint).resolve()
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    checkpoint_hash = digest(checkpoint)
    model, stats = load_checkpoint(checkpoint)
    output = ROOT / "experiments" / f"v1_evaluation_{time.time_ns()}"
    output.mkdir(parents=True, exist_ok=False)
    split_results: dict[str, EvaluationMetrics] = {}
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    for ax, name in zip(axes, ("test_id", "test_ood")):
        path = DEFAULT_DIRECTORY / f"{name}.csv"
        records = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
        a, b, c, target = records.T
        if np.any(a == 0):
            raise ValueError("Zero coefficient in test data.")
        exact = (c - b) / a
        np.testing.assert_array_equal(exact, target)
        predicted = predict(model, stats, records[:, :3])
        errors = np.abs(predicted - exact)
        result: EvaluationMetrics = {**metrics(predicted, exact)}
        result["algebraic_baseline"] = metrics(exact, target)
        result["data_sha256"] = digest(path)
        rows = [[int(a[i]), int(b[i]), int(c[i]), float(exact[i]),
                 float(predicted[i]), float(errors[i])] for i in range(len(exact))]
        with (output / f"{name}_predictions.csv").open("x", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["a", "b", "c", "exact_x", "predicted_x", "absolute_error"])
            writer.writerows(rows)
        worst = np.argsort(-errors, kind="stable")
        result["failure_examples"] = [{key: value for key, value in zip(
            ("a", "b", "c", "exact_x", "predicted_x", "absolute_error"), rows[i])}
            for i in worst if errors[i] > 0.5][:10]
        split_results[name] = result
        ax.scatter(exact, predicted, s=10, alpha=0.35, edgecolors="none")
        low = float(min(exact.min(), predicted.min()))
        high = float(max(exact.max(), predicted.max()))
        ax.plot([low, high], [low, high], "k--", linewidth=1, label="Exact prediction")
        ax.set(xlabel="Exact algebraic solution x", ylabel="Predicted x",
               title=f"{name}: MAE={result['mae']:.3f}, RMSE={result['rmse']:.3f}",
               xlim=(low, high), ylim=(low, high))
        ax.set_aspect("equal", adjustable="box")
        ax.legend(loc="upper left")
    limitations = [
        "One seed, one checkpoint, 1000 examples per split; not evidence of general mathematical reasoning.",
        "OOD shifts coefficient and solution magnitudes together, so their individual effects are not isolated.",
        "Accuracy uses absolute tolerances, not symbolic correctness; no rounding is applied.",
        "Test results are final evaluation only; subsequent model selection needs fresh holdout data.",
    ]
    report = dict(checkpoint=str(checkpoint.relative_to(ROOT)), checkpoint_sha256=checkpoint_hash,
                  accuracy_definition="fraction with abs(prediction-exact_x) <= tolerance; original solution units",
                  failure_definition="top 10 errors > 0.5 per split, descending absolute error",
                  test_tuning=False, preprocessing="unchanged train-only statistics from checkpoint",
                  numpy_version=np.__version__, splits=split_results, limitations=limitations)
    fig.savefig(output / "predicted_vs_actual.png", dpi=160)
    plt.close(fig)
    if digest(checkpoint) != checkpoint_hash:
        raise RuntimeError("Checkpoint changed during evaluation.")
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(output=str(output), splits={
        name: {key: result[key] for key in ("count", "mae", "rmse", "accuracy")}
        for name, result in split_results.items()}), indent=2))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    evaluate(parser.parse_args().checkpoint)
