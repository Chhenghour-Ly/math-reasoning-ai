"""Solve an entered polynomial equation over the reals with the frozen V4 guide."""
import argparse
from pathlib import Path
import re
import sys

from .algebra import Eq, Radical, display, display_value, trim
from .learning import Guide
from .oracle import real_count, verify
from .search import run

CHECKPOINT = Path(__file__).resolve().parents[2] / "experiments/v4_final/models/seed7011.npz"
LABELS = {
    "shift": "Subtract the constant from both sides",
    "scale": "Divide both sides by the leading coefficient",
    "power": "Simplify powers",
    "sqrt": "Take all real square roots",
    "factor": "Factor",
    "substitute": "Substitute a power of x",
    "restore": "Reverse substitution",
    "distribute": "Expand the product",
    "zero_product": "Apply the zero-product property",
    "collect": "Collect terms on the left",
}
TERM = re.compile(r"(?:(?:(\d+)\s*\*?\s*)?x(?:\s*(?:\^|\*\*)\s*(\d+))?|(\d+))")
SUPERSCRIPTS = "⁰¹²³⁴⁵⁶⁷⁸⁹"


def parse_equation(line):
    """Read a sum of signed monomials equal to an integer, preserving exact arithmetic."""
    if len(line) > 512:
        raise ValueError("Please use at most 512 characters.")
    line = line.replace("−", "-").replace("×", "*")
    line = re.sub(f"[{SUPERSCRIPTS}]+", lambda m: "^" + m[0].translate(
        str.maketrans(SUPERSCRIPTS, "0123456789")), line)
    lhs, sep, rhs = line.partition("=")
    if not sep or not re.fullmatch(r"\s*[+-]?\s*\d+\s*", rhs):
        raise ValueError("Use a polynomial in x on the left and an integer on the right.")
    rhs = int("".join(rhs.split()))
    p = [0] * 17
    rest = lhs.strip()
    while True:
        negative = rest.startswith("-")
        if rest.startswith(("+", "-")):
            rest = rest[1:].lstrip()
        match = TERM.match(rest)
        if match is None:
            raise ValueError("Expected a term such as x^4, 5*x^2, or 4.")
        coefficient, exponent, constant = match.groups()
        degree = 0 if constant is not None else int(exponent or 1)
        if degree >= len(p):
            raise ValueError("Use exponents from 0 through 16.")
        value = int(constant or coefficient or 1)
        p[degree] += -value if negative else value
        rest = rest[match.end():].lstrip()
        if not rest:
            break
        if not rest.startswith(("+", "-")):
            raise ValueError("Separate polynomial terms with + or -.")
    if max(abs(rhs), *map(abs, p)) > 1_000_000:
        raise ValueError("Use coefficients and a right side of magnitude at most 1,000,000.")
    return Eq(trim(p), rhs)


def format_answer(roots):
    if roots == "all":
        return "all real numbers"
    if not roots:
        return "no real solutions"
    # A signed common power is monotonic and orders mixed exact roots.
    degree = max(r.order if isinstance(r, Radical) else 1 for r in roots)
    def order(r):
        if isinstance(r, Radical):
            return r.sign * r.magnitude ** (degree // r.order)
        return (-1 if r < 0 else 1) * abs(r)**degree
    return "x = " + ", ".join(display_value(r) for r in sorted(roots, key=order))


def solve(line, guide, budget):
    equation = parse_equation(line)
    print(f"Searching for a solution to {display(equation)} ...")
    result = run(equation, "C", guide, [budget], 24, trace=True)[budget]
    if result["status"] != "solved":
        print("Last explored path:")
    for i, (rule, state) in enumerate(result["path"], start=1):
        branches = "  or  ".join(map(display, state)) or "no real branches remain"
        print(f"Step {i}: {LABELS[rule]} → {branches}")
    if result["status"] != "solved":
        print(f"No complete proof found ({result['status']}, {result['states']} states explored).")
        return 1
    residual = list(equation.p)
    residual[0] -= equation.rhs
    if not verify(residual, real_count(residual), result["answer"]):
        print("Verification: FAILED")
        return 1
    print(f"Solution: {format_answer(result['answer'])}")
    print(f"Verification: PASSED ({result['states']} states explored)")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("equation", nargs="?", help="e.g. 'x^4 - 5*x^2 + 4 = 0'")
    parser.add_argument("--max-states", type=int, default=48)
    args = parser.parse_args(argv)
    if args.max_states < 1:
        parser.error("--max-states must be positive")
    guide = Guide.load(CHECKPOINT)
    if args.equation is not None:
        try:
            return solve(args.equation, guide, args.max_states)
        except ValueError as exc:
            parser.error(str(exc))
    print("Math Reasoning AI V4 initialized. Type an equation, or quit to exit.")
    while True:
        try:
            line = input("Enter equation: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if line.lower() in {"quit", "exit"}:
            return 0
        if line:
            try:
                solve(line, guide, args.max_states)
            except ValueError as exc:
                print(f"Input error: {exc}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
