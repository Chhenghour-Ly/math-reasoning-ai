"""Bounded exact search with optional frozen V2 neural rule ordering.

CLI: python hybrid.py '3x+5=20' --method guided --max-states 4
States explored counts dequeued states, including a successful terminal state.
Visited states are marked on enqueue. No-op rules are excluded. The classifier
orders legal operations; STOP never overrides mathematical terminal checks.
Guided search uses cumulative negative log softmax rule scores (not calibrated
probabilities). It is best-first, not guaranteed to find a shortest proof.
"""

import argparse
from collections import deque
from dataclasses import dataclass
import heapq
import itertools
from pathlib import Path
import re
import sys
import time
from typing import Callable

import numpy as np

AI = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AI / "v2_reasoning"))
sys.path.insert(0, str(AI / "v1_learning"))
from network import Network
from solver import Equation, Operation, Solution, Step, transform


DEFAULT_CHECKPOINT = ROOT / "models/v2_rules_1793746727636482000/best_model.npz"


def parse_equation(text: str) -> Equation:
    """Parse integer/rational ax+b=c; no eval, arbitrary expressions, or floats."""
    number = r"\d+(?:/\d+)?"
    match = re.fullmatch(rf"(?P<a>[+-]?(?:{number})?)x(?P<b>[+-]{number})?=(?P<c>[+-]?{number})",
                         re.sub(r"\s+", "", text))
    if match is None:
        raise ValueError("Expected ax+b=c, e.g. 3x+5=20 or -1/2x-3/4=2/3.")
    a = match["a"]
    if a in ("", "+", "-"):
        a += "1"
    return Equation(a, match["b"] or "0", match["c"])


class NeuralGuide:
    """Load V2's classifier and unchanged training preprocessing, once."""

    def __init__(self, checkpoint=DEFAULT_CHECKPOINT):
        with np.load(checkpoint, allow_pickle=False) as saved:
            self.model = Network(saved["layer_sizes"], seed=0)
            self.rules = saved["rules"].tolist()
            if set(self.rules) != {"SUBTRACT_CONSTANT", "DIVIDE_COEFFICIENT", "STOP"}:
                raise ValueError("Unexpected checkpoint rule labels.")
            self.mean, self.scale = saved["input_mean"].copy(), saved["input_scale"].copy()
            if np.any(self.scale <= 0):
                raise ValueError("Invalid saved preprocessing scale.")
            for i in range(len(self.model.weights)):
                self.model.weights[i][:] = saved[f"weight_{i}"]
                self.model.biases[i][:] = saved[f"bias_{i}"]

    def __call__(self, equation: Equation) -> dict[str, float]:
        x = np.array([float(equation.a), float(equation.b), float(equation.c)])
        scores = self.model.forward((x - self.mean) / self.scale)
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite neural scores.")
        shifted = scores - np.max(scores)
        costs = np.log(np.exp(shifted).sum()) - shifted
        return dict(zip(self.rules, map(float, costs)))


@dataclass(frozen=True)
class SearchResult:
    success: bool
    reason: str
    explored: int
    visited: int
    seconds: float
    solution: Solution | None = None


def search(initial: Equation, method: str = "bfs", max_states: int = 4,
           max_depth: int = 2,
           guide: Callable[[Equation], dict[str, float]] | None = None) -> SearchResult:
    """Search with identical legal actions/budgets for BFS and guided methods.

    At most max_states nodes are popped, and no proof exceeds max_depth steps.
    Zero-coefficient terminal states yield verified no/infinite-solution results.
    Failure reasons distinguish state/depth limits, exhaustion, and invalid guide.
    """
    if method not in ("bfs", "guided"):
        raise ValueError("Method must be bfs or guided.")
    if max_states < 0 or max_depth < 0:
        raise ValueError("Search budgets must be nonnegative.")
    if method == "guided" and guide is None:
        raise ValueError("Guided search needs a loaded guide.")
    started = time.perf_counter()
    queue: deque[tuple[Equation, tuple[Step, ...], float]] = deque([(initial, (), 0.0)])
    counter = itertools.count()
    heap: list[tuple[float, int, Equation, tuple[Step, ...]]] = [(0.0, next(counter), initial, ())]
    visited = {initial}
    explored, depth_limited = 0, False

    def finish(success, reason, solution=None):
        return SearchResult(success, reason, explored, len(visited),
                            time.perf_counter() - started, solution)

    while queue if method == "bfs" else heap:
        if explored >= max_states:
            return finish(False, "state_budget")
        if method == "bfs":
            current, steps, cost = queue.popleft()
        else:
            cost, _, current, steps = heapq.heappop(heap)
        explored += 1
        if current.a == 0 or (current.a == 1 and current.b == 0):
            status = ("unique" if current.a else
                      "infinitely_many" if current.b == current.c else "no_solution")
            result = Solution(initial, steps, status, current.c if current.a else None)
            if not result.verify():
                raise RuntimeError("Final mathematical verification failed.")
            return finish(True, status, result)
        if len(steps) >= max_depth:
            depth_limited = True
            continue
        costs = {}
        if method == "guided":
            try:
                if guide is None:
                    raise ValueError("Missing guide")
                costs = guide(current)
                if any(not np.isfinite(costs[op.value]) or costs[op.value] < 0 for op in Operation):
                    raise ValueError("Invalid rule costs")
            except (ValueError, KeyError, OverflowError):
                return finish(False, "invalid_guide")
        for operation in Operation:  # Fixed BFS order: subtract, then divide.
            operand = current.b if operation == Operation.SUBTRACT_CONSTANT else current.a
            if (operation == Operation.SUBTRACT_CONSTANT and operand == 0) or (
                    operation == Operation.DIVIDE_COEFFICIENT and operand in (0, 1)):
                continue
            after = transform(current, operation, operand)
            step = Step(current, operation, operand, after)
            if not step.verify():
                raise RuntimeError("Transformation verification failed.")
            if after in visited:
                continue
            visited.add(after)
            path = steps + (step,)
            if method == "bfs":
                queue.append((after, path, 0.0))
            else:
                heapq.heappush(heap, (cost + costs[operation.value], next(counter), after, path))
    return finish(False, "depth_budget" if depth_limited else "exhausted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("equation")
    parser.add_argument("--method", choices=("bfs", "guided"), default="bfs")
    parser.add_argument("--max-states", type=int, default=4)
    parser.add_argument("--max-depth", type=int, default=2)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()
    try:
        equation = parse_equation(args.equation)
        guide = NeuralGuide(args.checkpoint) if args.method == "guided" else None
        result = search(equation, args.method, args.max_states, args.max_depth, guide)
    except (ValueError, ZeroDivisionError, OSError) as error:
        parser.error(str(error))
    if result.solution is not None:
        print(result.solution.trace())
        print("All steps and final result verified:", result.solution.verify())
    else:
        print("Search failed:", result.reason)
    print(f"States explored: {result.explored}; visited: {result.visited}; seconds: {result.seconds:.6f}")
    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
