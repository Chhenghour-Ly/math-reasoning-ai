"""Learn rule selection on one-step structures; evaluate held-out compositions.

Uses V1's MSE-on-one-hot trainer and argmax scores (not probabilities).
Training/validation/ID: balanced x+b=c, ax=c, and x=c (STOP).
Combined test: a not in {0,1}, b!=0; never used for fitting or selection.
Canonical labels come from the exact solver (subtract before divide).
Only [a,b,c] features are supplied, without symbolic structure indicators.
"""

from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from typing import TypedDict

import numpy as np

# Reuse sibling V1 code without reorganizing either learning directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v1_learning"))
from network import Network
from train import fit
from solver import Equation, Operation, Step, solve


ROOT = Path(__file__).resolve().parents[3]
RULES = ("SUBTRACT_CONSTANT", "DIVIDE_COEFFICIENT", "STOP")
SPLITS = {"train": (1200, 201), "validation": (300, 202),
          "test_id": (300, 203), "test_combined": (600, 204)}
CONFIG = dict(architecture=[3, 16, 16, 3], model_seed=205, shuffle_seed=206,
              learning_rate=0.03, batch_size=64, max_epochs=1000,
              patience=100, min_delta=1e-7)


def label(equation):
    """Canonical next rule from the exact symbolic engine, not numeric targets."""
    solution = solve(equation)
    return RULES.index(solution.steps[0].operation.value) if solution.steps else 2


def generate_splits():
    """Globally disjoint exact records, fixed seeds; all ranges inclusive.

    Nonunit a: integers [-10,-1] union [2,10]; nonzero b: [-10,-1]
    union [1,10]. Solution x=p/q, p in [-100,100], q in [1,10].
    Derive c=a*x+b. STOP has a=1,b=0; subtract-only a=1,b!=0;
    divide-only a!=0,1,b=0. Combined holds both operations present.
    """
    seen, splits = set(), {}
    coefficients = tuple(range(-10, 0)) + tuple(range(2, 11))
    constants = tuple(range(-10, 0)) + tuple(range(1, 11))
    for name, (count, seed) in SPLITS.items():
        rng = random.Random(seed)
        records = []
        while len(records) < count:
            kind = 3 if name == "test_combined" else len(records) % 3
            a = rng.choice(coefficients) if kind in (1, 3) else 1
            b = rng.choice(constants) if kind in (0, 3) else 0
            x = Fraction(rng.randint(-100, 100), rng.randint(1, 10))
            equation = Equation(a, b, a * x + b)
            key = (equation.a, equation.b, equation.c)
            if key in seen:
                continue
            seen.add(key)
            records.append(equation)
        splits[name] = records
    return splits


def features(equations):
    return np.array([[float(e.a), float(e.b), float(e.c)] for e in equations])


class RolloutResult(TypedDict):
    success: bool
    reason: str
    trace: list[str]


def rollout(initial, selector, max_decisions=4) -> RolloutResult:
    """Execute predicted rules, no fallback; verify every step and final value.

    Invalid rules, premature STOP, no-ops, cycles, or budget exhaustion fail.
    Noncanonical but valid divide-first solutions can count as complete.
    """
    current, seen, trace = initial, {initial}, []
    for _ in range(max_decisions):
        rule = selector(current)
        if rule == "STOP":
            success = (current.a == 1 and current.b == 0
                       and initial.a * current.c + initial.b == initial.c)
            return RolloutResult(success=success, reason="solved" if success else "premature_stop", trace=trace)
        if rule not in RULES:
            return RolloutResult(success=False, reason="unknown_rule", trace=trace)
        operand = current.b if rule == "SUBTRACT_CONSTANT" else current.a
        if (rule == "SUBTRACT_CONSTANT" and operand == 0) or (
                rule == "DIVIDE_COEFFICIENT" and operand in (0, 1)):
            return RolloutResult(success=False, reason="invalid_or_noop", trace=trace)
        from solver import transform
        after = transform(current, rule, operand)
        step = Step(current, Operation(rule), operand, after)
        if not step.verify():
            raise RuntimeError("Symbolic verification failed.")
        trace.append(str(step))
        if after in seen:
            return RolloutResult(success=False, reason="cycle", trace=trace)
        seen.add(after)
        current = after
    return RolloutResult(success=False, reason="decision_budget", trace=trace)


def measure(equations, selector):
    correct, completed, failures = 0, 0, []
    confusion = np.zeros((3, 3), dtype=int)
    for equation in equations:
        expected, predicted = label(equation), RULES.index(selector(equation))
        confusion[expected, predicted] += 1
        correct += expected == predicted
        result = rollout(equation, selector)
        completed += result["success"]
        if not result["success"] and len(failures) < 10:
            failures.append(dict(equation=str(equation), expected=RULES[expected],
                                 predicted=RULES[predicted], **result))
    return dict(count=len(equations), rule_accuracy=correct / len(equations),
                complete_solution_rate=completed / len(equations),
                confusion_true_rows_predicted_columns=confusion.tolist(), failures=failures)


def run():
    splits = generate_splits()
    x_train, x_val = features(splits["train"]), features(splits["validation"])
    mean, scale = x_train.mean(0), x_train.std(0)
    scale = np.where(scale > 0, scale, 1.)
    targets = lambda name: np.eye(3)[[label(e) for e in splits[name]]]
    model = Network(CONFIG["architecture"], seed=CONFIG["model_seed"])
    start = time.perf_counter()
    history, best_epoch = fit(model, (x_train - mean) / scale, targets("train"),
                              (x_val - mean) / scale, targets("validation"), CONFIG)
    elapsed = time.perf_counter() - start
    run_id = f"v2_rules_{time.time_ns()}"
    data_dir, model_dir, exp_dir = (ROOT / folder / run_id for folder in ("data", "models", "experiments"))
    for directory in (data_dir, model_dir, exp_dir):
        directory.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for name, equations in splits.items():
        records = [dict(a=str(e.a), b=str(e.b), c=str(e.c), rule=RULES[label(e)]) for e in equations]
        path = data_dir / f"{name}.json"
        path.write_text(json.dumps(records, indent=2) + "\n")
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    parameters = dict(layer_sizes=np.array(model.layer_sizes), input_mean=mean, input_scale=scale,
                      rules=np.array(RULES))
    for i, (w, b) in enumerate(zip(model.weights, model.biases)):
        parameters[f"weight_{i}"], parameters[f"bias_{i}"] = w, b
    checkpoint = model_dir / "best_model.npz"
    np.savez(checkpoint, allow_pickle=False, **parameters)
    # Evaluate the serialized checkpoint, selected solely by one-step validation.
    with np.load(checkpoint, allow_pickle=False) as saved:
        for i in range(len(model.weights)):
            np.testing.assert_array_equal(saved[f"weight_{i}"], model.weights[i])
            model.weights[i][:], model.biases[i][:] = saved[f"weight_{i}"], saved[f"bias_{i}"]
        mean, scale = saved["input_mean"].copy(), saved["input_scale"].copy()
    selector = lambda e: RULES[int(np.argmax(model.forward((features([e])[0] - mean) / scale)))]
    deterministic = lambda e: RULES[label(e)]
    metrics = {name: dict(neural=measure(equations, selector),
                         deterministic=measure(equations, deterministic))
               for name, equations in splits.items()}
    report = dict(config=CONFIG, dataset_splits={name: dict(size=n, seed=s) for name, (n, s) in SPLITS.items()},
                  generation_documentation=generate_splits.__doc__, rules=RULES,
                  dataset_sha256=hashes, dataset_directory=str(data_dir.relative_to(ROOT)),
                  checkpoint=str(checkpoint.relative_to(ROOT)),
                  checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  numpy_version=np.__version__, best_epoch=best_epoch,
                  epochs_completed=history[-1]["epoch"], training_seconds=elapsed,
                  selected_losses=history[best_epoch], objective="MSE on one-hot labels; unbounded scores, argmax selection",
                  normalization="input mean/std fitted on training only; targets are unnormalized one-hot labels",
                  evaluation="Initial-state canonical rule accuracy; full verified rollout with STOP, max 4 decisions; no fallback",
                  heldout_used_for_training_or_selection=False, metrics=metrics,
                  limitations=["One seed and restricted equation family; excludes zero coefficients.",
                               "Combined numeric c range can exceed one-step range; this is not a pure structural-only shift.",
                               "Canonical next-rule accuracy penalizes valid divide-first alternatives; rollout accepts them.",
                               "Held-out initial equations are disjoint; rollout subproblems can overlap training states.",
                               "No tuning after viewing test metrics; MSE scores are not calibrated probabilities."])
    (exp_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    (exp_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    print(json.dumps(dict(run_id=run_id, best_epoch=best_epoch, seconds=elapsed,
                          results={name: {who: {k: result[k] for k in
                                  ("rule_accuracy", "complete_solution_rate")}
                                  for who, result in values.items()} for name, values in metrics.items()}), indent=2))


if __name__ == "__main__":
    run()
