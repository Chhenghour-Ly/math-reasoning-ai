"""Exact symbolic steps for ax+b=c, using standard-library Fraction.

SUBTRACT_CONSTANT subtracts the current b from BOTH sides.
DIVIDE_COEFFICIENT divides EVERY term by the current nonzero a.
States are immutable; verification checks the specified operation, not merely
whether two equations happen to share a solution. Floats are rejected to avoid
silently introducing binary approximations: use integers, Fraction, or strings.
"""

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction


def rational(value: int | Fraction | str) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, Fraction, str)):
        raise TypeError("Use an integer, Fraction, or rational string, not a float.")
    return Fraction(value)


@dataclass(frozen=True, init=False)
class Equation:
    """Immutable equation a*x + b = c with exact rational coefficients."""

    a: Fraction
    b: Fraction
    c: Fraction

    def __init__(self, a: int | Fraction | str, b: int | Fraction | str,
                 c: int | Fraction | str):
        for name, value in (("a", a), ("b", b), ("c", c)):
            object.__setattr__(self, name, rational(value))

    def __str__(self):
        if self.a == 0:
            left = str(self.b)
        else:
            coefficient = "" if self.a == 1 else "-" if self.a == -1 else str(self.a)
            left = coefficient + "x"
            if self.b:
                left += ("+" if self.b > 0 else "-") + str(abs(self.b))
        return f"{left}={self.c}"


class Operation(str, Enum):
    SUBTRACT_CONSTANT = "SUBTRACT_CONSTANT"
    DIVIDE_COEFFICIENT = "DIVIDE_COEFFICIENT"


def transform(equation, operation, operand):
    """Apply one named operation; reject wrong operands and division by zero."""
    operation = Operation(operation)  # Unknown operation raises ValueError.
    operand = rational(operand)
    if operation == Operation.SUBTRACT_CONSTANT:
        if operand != equation.b:
            raise ValueError("SUBTRACT_CONSTANT must subtract the current constant b.")
        return Equation(equation.a, equation.b - operand, equation.c - operand)
    if operand == 0:
        raise ZeroDivisionError("Cannot divide an equation by zero.")
    if operand != equation.a:
        raise ValueError("DIVIDE_COEFFICIENT must divide by the current coefficient a.")
    return Equation(equation.a / operand, equation.b / operand, equation.c / operand)


@dataclass(frozen=True)
class Step:
    before: Equation
    operation: Operation
    operand: Fraction
    after: Equation

    def __post_init__(self):
        object.__setattr__(self, "operation", Operation(self.operation))
        object.__setattr__(self, "operand", rational(self.operand))

    def verify(self):
        try:
            return transform(self.before, self.operation, self.operand) == self.after
        except (TypeError, ValueError, ZeroDivisionError):
            return False

    def __str__(self):
        verb = "Subtract" if self.operation == Operation.SUBTRACT_CONSTANT else "Divide by"
        return f"{self.before} → {self.after} ({verb} {self.operand} on both sides)"


@dataclass(frozen=True)
class Solution:
    initial: Equation
    steps: tuple
    status: str  # unique, no_solution, or infinitely_many
    value: Fraction | None

    @property
    def states(self):
        return (self.initial,) + tuple(step.after for step in self.steps)

    def verify(self):
        current = self.initial
        for step in self.steps:
            if step.before != current or not step.verify():
                return False
            current = step.after
        if current.a == 0:
            expected = "infinitely_many" if current.b == current.c else "no_solution"
            return self.status == expected and self.value is None
        return (self.status == "unique" and self.value is not None
                and current.a == 1 and current.b == 0
                and self.value == current.c
                and self.initial.a * self.value + self.initial.b == self.initial.c)

    def trace(self):
        lines = [str(self.initial)]
        lines.extend(str(step) for step in self.steps)
        conclusion = {"unique": f"x={self.value}", "no_solution": "No solution",
                      "infinitely_many": "Infinitely many solutions (all rational x)"}
        lines.append(conclusion[self.status])
        return "\n".join(lines)


def solve(equation):
    """Deterministically remove b, then divide by a if nonzero and not one."""
    current = equation
    steps = []

    def apply(operation, operand):
        nonlocal current
        after = transform(current, operation, operand)
        step = Step(current, operation, operand, after)
        if not step.verify():
            raise RuntimeError("Internal transformation verification failed.")
        steps.append(step)
        current = after

    if current.b:
        apply(Operation.SUBTRACT_CONSTANT, current.b)
    if current.a == 0:
        status = "infinitely_many" if current.c == 0 else "no_solution"
        result = Solution(equation, tuple(steps), status, None)
    else:
        if current.a != 1:
            apply(Operation.DIVIDE_COEFFICIENT, current.a)
        result = Solution(equation, tuple(steps), "unique", current.c)
    if not result.verify():
        raise RuntimeError("Internal solution verification failed.")
    return result


if __name__ == "__main__":
    solution = solve(Equation(3, 5, 20))
    print(solution.trace())
    print("Each transformation verified:", all(step.verify() for step in solution.steps))
