"""Frozen V1/V2/V3 comparison. No training, preprocessing fit, or test tuning.

Run with OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
and MPLCONFIGDIR pointing to a writable temporary directory.
Numerical approximation, canonical rule accuracy, and exact verified proofs are
separate tasks. Three repeats measure wall time, not independent model seeds.
"""

import csv
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np

AI = Path(__file__).resolve().parent
ROOT = AI.parents[1]
for folder in ("v1_learning", "v2_reasoning", "v3_hybrid"):
    sys.path.insert(0, str(AI / folder))
from evaluate import Metrics, load_checkpoint, metrics, predict
from hybrid import DEFAULT_CHECKPOINT, NeuralGuide, search
from rule_classifier import RULES, label, rollout
from solver import Equation, Operation, Step, solve, transform


REPEATS = 3
BUDGETS = (2, 3, 4)
MAX_DEPTH = 2
V1_CHECKPOINT = ROOT / "models/v1_linear_20261103T225213Z_405274000/best_model.npz"
V2_DATA = ROOT / "data/v2_rules_1793746727636482000"
V1_DATA = ROOT / "data/linear_equations_v1"


class NumericalMetrics(Metrics, total=False):
    exact_equation_satisfaction_rate: float
    median_batch_seconds: float
    timing_repeats_seconds: list[float]
    symbolic_proof_rate: None


def verification_rates(completed, verified):
    """Unconditional verified rate counts failures; conditional excludes them."""
    if len(completed) != len(verified) or not completed:
        raise ValueError("Need equally sized, nonempty outcomes.")
    if any(v and not c for c, v in zip(completed, verified)):
        raise ValueError("An incomplete run cannot have a verified final solution.")
    count = sum(completed)
    return dict(complete_solution_rate=count / len(completed),
                verified_solution_rate=sum(verified) / len(verified),
                verification_rate_given_completion=sum(verified) / count if count else None)


def learned_rollout(equation, guide):
    """Reuse V2 rollout; independently verify each applied symbolic step."""
    decisions = []

    def selector(state):
        costs = guide(state)
        rule = min(RULES, key=lambda r: costs[r])
        decisions.append((state, rule))
        return rule

    start = time.perf_counter()
    result = rollout(equation, selector, max_decisions=4)
    seconds = time.perf_counter() - start
    steps = []
    for state, rule in decisions:
        if rule == "STOP":
            continue
        operand = state.b if rule == "SUBTRACT_CONSTANT" else state.a
        if (rule == "SUBTRACT_CONSTANT" and operand == 0) or (
                rule == "DIVIDE_COEFFICIENT" and operand in (0, 1)):
            continue
        after = transform(state, rule, operand)
        step = Step(state, Operation(rule), operand, after)
        if not step.verify():
            raise RuntimeError("V2 step verification failed.")
        steps.append(step)
    current = equation
    for step in steps:
        if step.before != current:
            raise RuntimeError("V2 trace discontinuity.")
        current = step.after
    verified = bool(result["success"] and current.a == 1 and current.b == 0
                    and equation.a * current.c + equation.b == equation.c)
    return dict(success=bool(result["success"]), verified=verified, seconds=seconds,
                rule_correct=decisions[0][1] == RULES[label(equation)],
                states=len(decisions), reason=result["reason"],
                trace=[str(step) for step in steps], applied_steps=len(steps))


def symbolic_case(equation, method, budget, guide):
    if method == "V2_learned":
        return learned_rollout(equation, guide)
    if method == "deterministic":
        start = time.perf_counter()
        solution = solve(equation)
        seconds = time.perf_counter() - start
        return dict(success=True, verified=solution.verify(), seconds=seconds,
                    rule_correct=True, states=len(solution.steps) + 1, reason=solution.status,
                    trace=[str(s) for s in solution.steps], applied_steps=len(solution.steps))
    start = time.perf_counter()
    result = search(equation, "guided" if method == "V3_guided" else "bfs",
                    budget, MAX_DEPTH, guide if method == "V3_guided" else None)
    seconds = time.perf_counter() - start
    return dict(success=result.success, verified=bool(result.solution and result.solution.verify()),
                seconds=seconds, rule_correct=None, states=result.explored, reason=result.reason,
                trace=[str(s) for s in result.solution.steps] if result.solution else [],
                applied_steps=len(result.solution.steps) if result.solution else None)


def save_csv(path, rows):
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run():
    output = ROOT / "experiments" / f"scientific_comparison_{time.time_ns()}"
    output.mkdir(parents=True, exist_ok=False)
    sources = [V1_CHECKPOINT, DEFAULT_CHECKPOINT, V1_DATA / "metadata.json",
               V2_DATA / "train.json", V2_DATA / "validation.json",
               V2_DATA / "test_id.json", V2_DATA / "test_combined.json",
               V1_DATA / "test_id.csv", V1_DATA / "test_ood.csv",
               ROOT / "experiments/v1_linear_20261103T225213Z_405274000/run.json",
               ROOT / "experiments/v2_rules_1793746727636482000/results.json"]
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    start = time.perf_counter()
    model, stats = load_checkpoint(V1_CHECKPOINT)
    guide = NeuralGuide()
    loading_seconds = time.perf_counter() - start
    numerical, prediction_rows, numerical_failures = {}, [], []
    ood_equations = []
    for split in ("test_id", "test_ood"):
        data = np.loadtxt(V1_DATA / f"{split}.csv", delimiter=",", skiprows=1)
        inputs, target = data[:, :3], data[:, 3]
        exact = (inputs[:, 2] - inputs[:, 1]) / inputs[:, 0]
        np.testing.assert_array_equal(target, exact)
        # Warm up each numerical method before timed repetitions.
        predicted = predict(model, stats, inputs)
        timings = {"V1": [], "algebraic": []}
        for repeat in range(REPEATS):
            for method in (("V1", "algebraic") if repeat % 2 == 0 else ("algebraic", "V1")):
                start = time.perf_counter()
                values = predict(model, stats, inputs) if method == "V1" else (inputs[:, 2] - inputs[:, 1]) / inputs[:, 0]
                timings[method].append(time.perf_counter() - start)
        numerical[split] = {}
        for name, values in (("V1", predicted), ("algebraic", exact)):
            numeric_result: NumericalMetrics = {**metrics(values, exact)}
            numeric_result["exact_equation_satisfaction_rate"] = sum(
                Fraction(int(a)) * Fraction(float(x)) + Fraction(int(b)) == Fraction(int(c))
                for (a, b, c), x in zip(inputs, values)) / len(values)
            numeric_result["median_batch_seconds"] = float(np.median(timings[name]))
            numeric_result["timing_repeats_seconds"] = timings[name]
            numeric_result["symbolic_proof_rate"] = None  # Numeric outputs have no proof traces.
            numerical[split][name] = numeric_result
        for index, ((a, b, c), actual, prediction) in enumerate(zip(inputs, exact, predicted)):
            row = dict(split=split, index=index, a=int(a), b=int(b), c=int(c),
                       actual=float(actual), prediction=float(prediction), absolute_error=float(abs(prediction-actual)))
            prediction_rows.append(row)
            if split == "test_ood":
                ood_equations.append(Equation(int(a), int(b), int(c)))
        numerical_failures.extend(sorted([r for r in prediction_rows if r["split"] == split and r["absolute_error"] > .5],
                                          key=lambda r: -r["absolute_error"])[:10])
    symbolic_sets = {name: [Equation(r["a"], r["b"], r["c"]) for r in
                    json.loads((V2_DATA / file).read_text())] for name, file in
                    (("one_step", "test_id.json"), ("combined", "test_combined.json"))}
    symbolic_sets["numeric_ood"] = ood_equations
    training_states = {Equation(r["a"], r["b"], r["c"]) for r in json.loads((V2_DATA / "train.json").read_text())}
    for name, equations in symbolic_sets.items():
        if not training_states.isdisjoint(equations):
            raise RuntimeError(f"Training record overlap in {name}")
    rows, details, symbolic = [], [], {}
    settings = [("deterministic", None), ("V2_learned", None)] + [
        (method, budget) for budget in BUDGETS for method in ("BFS", "V3_guided")]
    for split, equations in symbolic_sets.items():
        grouped = {(method, budget): [] for method, budget in settings}
        # Warm up paths; not a model update or parameter selection.
        for method, budget in settings:
            symbolic_case(equations[0], method, budget, guide)
        for repeat in range(REPEATS):
            for index, equation in enumerate(equations):
                order = settings if (index + repeat) % 2 == 0 else settings[::-1]
                for method, budget in order:
                    result = symbolic_case(equation, method, budget, guide)
                    grouped[method, budget].append(result)
                    rows.append(dict(split=split, index=index, repeat=repeat, equation=str(equation),
                                     method=method, state_budget=budget, depth_budget=MAX_DEPTH if budget else None,
                                     success=result["success"], verified=result["verified"],
                                     states=result["states"], seconds=result["seconds"], reason=result["reason"],
                                     rule_correct=result["rule_correct"]))
                    if repeat == 0:
                        details.append(dict(split=split, index=index, method=method, budget=budget,
                                            equation=str(equation), **result))
        symbolic[split] = {}
        for (method, budget), results in grouped.items():
            n = len(equations)
            first = results[:n]
            # Ensure repeated timings did not change deterministic outcomes.
            for offset in range(n, len(results), n):
                if [(r["success"], r["verified"], r["states"]) for r in first] != [
                        (r["success"], r["verified"], r["states"]) for r in results[offset:offset+n]]:
                    raise RuntimeError("Non-reproducible outcomes")
            totals = [sum(r["seconds"] for r in results[i:i+n]) for i in range(0, len(results), n)]
            summary = dict(**verification_rates([r["success"] for r in first], [r["verified"] for r in first]),
                           count=n, state_budget=budget,
                           mean_states=float(np.mean([r["states"] for r in first])),
                           median_total_seconds=float(np.median(totals)), timing_totals_seconds=totals,
                           rule_accuracy=float(np.mean([r["rule_correct"] for r in first])) if first[0]["rule_correct"] is not None else None,
                           failures={reason: sum(r["reason"] == reason for r in first) for reason in
                                     sorted({r["reason"] for r in first if not r["success"]})})
            symbolic[split][f"{method}_{budget}"] = summary
    report = dict(numerical=numerical, symbolic=symbolic, source_sha256=hashes,
                  config=dict(repeats=REPEATS, state_budgets=BUDGETS, max_depth=MAX_DEPTH,
                              numerical_tolerances=[.01,.1,.5,1.], V2_max_decisions=4,
                              timing="perf_counter; warmup; alternating order; batch numerical versus per-equation symbolic; exclude loading"),
                  seeds=dict(V1_model=42, V1_shuffle=43, V1_data=[101,102,103,104],
                             V2_model=205, V2_shuffle=206, V2_data=[201,202,203,204], evaluation_randomness=None),
                  environment=dict(python=platform.python_version(), numpy=np.__version__, platform=platform.platform(),
                                   threads={k:os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OMP_NUM_THREADS")}),
                  model_loading_seconds=loading_seconds, training_or_test_tuning=False,
                  definitions=dict(verified_solution_rate="Exact verified completed solutions / all equations",
                                   conditional_verification="Verified completed solutions / completed; null when none complete",
                                   states="Search: dequeued including terminal; V2: rule decisions; deterministic: proof states. Not interchangeable work units.",
                                   rule_accuracy="Initial-state canonical subtract-before-divide label; not a proof-completion metric"),
                  limitations=["One trained seed each; timing repeats are not independent learning runs.",
                               "Previously inspected test sets reused; no fresh confirmatory holdout or tuning.",
                               "Combined states also change c ranges; numerical OOD shifts multiple magnitudes together.",
                               "Exact symbolic outputs and approximate neural outputs have separate task metrics; no overall winner score.",
                               "Tiny two-rule search space; runtimes are noisy and do not establish scalable search advantage.",
                               "V2 inference may reach intermediate states seen in training; held-out initial records are disjoint."])
    for path, digest in hashes.items():
        if hashlib.sha256((ROOT/path).read_bytes()).hexdigest() != digest:
            raise RuntimeError("Existing input artifact changed")
    save_csv(output/"numerical_predictions.csv", prediction_rows)
    save_csv(output/"symbolic_trials.csv", rows)
    (output/"results.json").write_text(json.dumps(report, indent=2)+"\n")
    (output/"traces_and_failures.json").write_text(json.dumps(dict(numerical_failures=numerical_failures, symbolic=details), indent=2)+"\n")
    plots(output, report)
    print(output)
    print(json.dumps(dict(numerical=numerical, symbolic=symbolic), indent=2))
    return output


def plots(output, report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), layout="constrained")
    numeric = report["numerical"]
    for ax, metric in zip(axes[0,:2], ("mae", "rmse")):
        ax.bar(["ID", "OOD"], [numeric[s]["V1"][metric] for s in ("test_id","test_ood")])
        ax.set(title=f"V1 numerical {metric.upper()} (algebraic baseline: 0)", ylabel="Solution units", yscale="log")
    keys = ["deterministic_None", "V2_learned_None", "BFS_4", "V3_guided_4"]
    labels = ["Deterministic", "V2 learned", "BFS (4)", "V3 guided (4)"]
    x = np.arange(4)
    for offset, split in enumerate(("one_step", "combined", "numeric_ood")):
        axes[0,2].bar(x+(offset-1)*.25, [100*report["symbolic"][split][k]["complete_solution_rate"] for k in keys],
                      width=.25, label=split)
    axes[0,2].set(title="Exact complete solutions", ylabel="Percent", ylim=(0,110), xticks=x, xticklabels=labels)
    axes[0,2].tick_params(axis="x", labelrotation=20)
    axes[0,2].legend()
    for method in ("BFS", "V3_guided"):
        values = [report["symbolic"]["combined"][f"{method}_{b}"] for b in BUDGETS]
        for ax, key, multiplier, title, ylabel in (
                (axes[1,0], "complete_solution_rate",100,"Combined: identical search budgets","Complete solutions (%)"),
                (axes[1,1], "mean_states",1,"Combined: states explored","Mean dequeued states (failures included)"),
                (axes[1,2], "median_total_seconds",1000,"Combined: median of 3 timing repeats","Milliseconds / 600 equations")):
            ax.plot(BUDGETS, [v[key]*multiplier for v in values], marker="o", label=method)
            ax.set(title=title, xlabel="Maximum states; depth fixed at 2", ylabel=ylabel, xticks=BUDGETS)
            ax.legend()
    fig.suptitle("Frozen V1/V2/V3 evaluation — separate numerical and symbolic tasks")
    fig.savefig(output/"comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    run()
