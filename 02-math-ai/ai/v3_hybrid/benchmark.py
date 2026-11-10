"""Frozen V3 comparison on the same saved V2 test equations and budgets."""

from dataclasses import asdict
import hashlib
import json
import platform
import time

import numpy as np

from hybrid import DEFAULT_CHECKPOINT, ROOT, Equation, NeuralGuide, search


def run():
    start = time.perf_counter()
    guide = NeuralGuide()
    loading_seconds = time.perf_counter() - start
    records, summaries, hashes = [], {}, {}
    # Fixed before evaluation; no model updates or selection based on results.
    for split in ("test_id", "test_combined"):
        path = ROOT / "data/v2_rules_1793746727636482000" / f"{split}.json"
        hashes[split] = hashlib.sha256(path.read_bytes()).hexdigest()
        equations = [Equation(r["a"], r["b"], r["c"]) for r in json.loads(path.read_text())]
        for budget in (2, 3, 4):
            results = {"bfs": [], "guided": []}
            for index, equation in enumerate(equations):
                # Alternate execution order to reduce systematic ordering bias.
                methods = ("bfs", "guided") if index % 2 == 0 else ("guided", "bfs")
                for method in methods:
                    result = search(equation, method, budget, 2, guide if method == "guided" else None)
                    data = asdict(result)
                    data.pop("solution")
                    data.update(equation=str(equation), split=split, budget=budget, method=method,
                                trace=result.solution.trace() if result.solution else None)
                    records.append(data)
                    results[method].append(result)
            summaries[f"{split}_budget_{budget}"] = {
                method: dict(count=len(items), success_rate=sum(r.success for r in items)/len(items),
                             mean_states_explored=sum(r.explored for r in items)/len(items),
                             total_seconds=sum(r.seconds for r in items),
                             failures={reason: sum(r.reason == reason for r in items)
                                       for reason in sorted({r.reason for r in items if not r.success})})
                for method, items in results.items()}
    output = ROOT / "experiments" / f"v3_search_{time.time_ns()}"
    output.mkdir(parents=True, exist_ok=False)
    report = dict(checkpoint=str(DEFAULT_CHECKPOINT.relative_to(ROOT)),
                  checkpoint_sha256=hashlib.sha256(DEFAULT_CHECKPOINT.read_bytes()).hexdigest(),
                  dataset_sha256=hashes, max_states=[2, 3, 4], max_depth=2,
                  states_definition="Dequeued states including terminal; visited counts enqueued unique equations",
                  guide_loading_seconds=loading_seconds, numpy_version=np.__version__,
                  python_version=platform.python_version(), training_or_tuning=False,
                  summaries=summaries,
                  limitations=["Only two simplifying rules; this small search space does not establish scalable search ability.",
                               "Timings are single-pass wall-clock measurements, exclude model loading, and include neural inference.",
                               "Previously evaluated V2 test splits reused for comparison; not a new independent generalization claim.",
                               "Both methods use exact goal checks; guide only prioritizes mathematically legal actions."])
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    (output / "per_equation.json").write_text(json.dumps(records, indent=2) + "\n")
    print(output)
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    run()
