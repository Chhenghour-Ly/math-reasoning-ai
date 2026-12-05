"""Post-run check for the five generated families. Run as python -m research.check_v4_roots.

This evaluator uses the quadratic discriminant on the original coefficients.
It is separate from the rule engine and from its Sturm-based benchmark oracle.
No expected root is available to search.
"""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from math import isqrt
from pathlib import Path
from unittest.mock import patch

from ai.v4_composition.algebra import Radical, certify
from ai.v4_composition.data import decode, read
from ai.v4_composition.learning import Guide
from ai.v4_composition.search import run

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"


def signed_fourth(x):
    """x ↦ sign(x) |x|⁴ is injective on R and rational on these benchmark roots."""
    if isinstance(x, Radical):
        if x.order not in (2, 4):
            raise ValueError(f"Unexpected radical order {x.order}")
        return x.sign * x.magnitude ** (4 // x.order)
    return (-1 if x < 0 else 1) * x ** 4


def expected(level, eq):
    p = list(eq.p)
    p[0] -= eq.rhs
    if level == 1:
        return {signed_fourth(Fraction(-p[0], p[1]))}
    known = set()
    if level == 3:
        if p[0] != 0:
            raise ValueError("Expected the generator's common x factor")
        known.add(0)
        p = p[1:]
    step = {2: 1, 3: 1, 4: 2, 5: 4}[level]
    if any(coef for i, coef in enumerate(p) if i % step):
        raise ValueError("Unexpected exponent support")
    c, b, a = p[::step]
    disc = b*b - 4*a*c
    d = Fraction(isqrt(disc.numerator), isqrt(disc.denominator))
    if d*d != disc:
        raise ValueError("Generated factors should give a square discriminant")
    for t in {Fraction(-b+d, 2*a), Fraction(-b-d, 2*a)}:
        if step == 1:
            known.add(signed_fourth(t))
        elif t >= 0:
            magnitude = t ** (4 // step)
            known.update((-magnitude, magnitude))
    return known


def product(left, right):
    result = Counter()
    for i, a in left.items():
        for j, b in right.items():
            result[i + j] += a * b
    return result


def expanded(e):
    """Expand the left side directly in the original x, including all bindings."""
    k = e.binding * e.tower
    left = Counter({i*k: c for i,c in enumerate(e.p) if c})
    if e.other:
        return product(left, {i*k: c for i,c in enumerate(e.other) if c})
    return left


@lru_cache(maxsize=8192)
def equivalent(e, rule, children):
    left = expanded(e)
    if rule == "zero_product":
        return (e.rhs == 0 and len(children) == 2 and all(c.rhs == 0 for c in children)
                and left == product(*(expanded(c) for c in children)))
    if rule == "sqrt":
        # The original left side is a monic even power over R. Each surviving
        # branch must square back to it and the RHS must cover every real sign.
        if len(left) != 1:
            return False
        degree, lead = next(iter(left.items()))
        if degree <= 0 or degree % 2 or lead != 1:
            return False
        q = signed_fourth(e.rhs)
        signs = set()
        for child in children:
            branch = expanded(child)
            v = signed_fourth(child.rhs)
            if branch != Counter({degree // 2: 1}) or v*v != q:
                return False
            signs.add((v > 0) - (v < 0))
        required = {-1, 1} if q > 0 else {0} if q == 0 else set()
        return signs == required
    if len(children) != 1:
        return False
    child, = children
    right = expanded(child)
    if isinstance(e.rhs, Radical) or isinstance(child.rhs, Radical):
        return left == right and child.rhs == e.rhs
    left[0] -= e.rhs
    right[0] -= child.rhs
    scale = e.p[-1] if rule == "scale" else 1
    return scale != 0 and left == Counter({i: scale*c for i,c in right.items()})


def check_answers(folder):
    config = read(folder / "config.json")
    guides = [(system, None) for system in ("B", "D")]
    for seed in config["model_seeds"]:
        guide = Guide.load(folder / "models" / f"seed{seed}.npz")
        guides.extend((system, guide) for system in ("A", "C"))
    counts = Counter()
    for level in range(1, 6):
        for row in read(folder / "data" / f"level{level}.json"):
            eq = decode(row["equation"])
            correct = expected(level, eq)
            for system, guide in guides:
                snapshots = run(eq, system, guide, config["budgets"], config["max_depth"])
                for result in snapshots.values():
                    roots = result["answer"]
                    if result["status"] == "solved":
                        if roots == "all" or {signed_fourth(r) for r in roots} != correct:
                            raise ArithmeticError(f"Wrong complete set from {system} on {eq}")
                        counts["verified"] += 1
                    elif roots is None:
                        counts["abstained"] += 1
                    else:
                        raise ArithmeticError("Failed search returned an answer")
    return counts


def check(folder):
    counts = Counter()

    def audit_edge(e, rule, children):
        if not equivalent(e, rule, children):
            raise ArithmeticError(f"Inequivalent {rule} edge on {e}")
        counts[rule] += 1
        return certify(e, rule, children)

    # Observe the ordinary search as it checks its edges. This observer never
    # supplies priorities, expected answers or candidates to the controllers.
    with patch("ai.v4_composition.search.certify", audit_edge):
        answers = check_answers(folder)
    return dict(answers=dict(answers), edges=dict(counts))


if __name__ == "__main__":
    for name in ("v4_pilot", "v4_final"):
        print(name, dict(check(EXPERIMENTS / name)))
