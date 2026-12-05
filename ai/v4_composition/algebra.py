"""Exact local rewrites on unions of real equations. Coefficients are ascending."""
from fractions import Fraction
from math import gcd, isqrt
from typing import NamedTuple

RULES = ("shift", "scale", "power", "sqrt", "factor", "substitute",
         "restore", "distribute", "zero_product", "collect")


def trim(p):
    p = list(p)
    while len(p) > 1 and not p[-1]:
        p.pop()
    return tuple(p)


def mul(a, b):
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i+j] += x*y
    return trim(out)


class Radical(NamedTuple):
    # sign outside the positive real radical; order is a power of two
    sign: int
    magnitude: Fraction
    order: int


def signed_root(value):
    """Both inverse images of a real square, including zero or the empty set."""
    if isinstance(value, Radical):
        if value.sign < 0:
            return ()
        q, order = value.magnitude, 2 * value.order
    else:
        if value < 0:
            return ()
        if value == 0:
            return (0,)
        q, order = Fraction(value), 2
    n, d = isqrt(q.numerator), isqrt(q.denominator)
    if order == 2 and n*n == q.numerator and d*d == q.denominator:
        return (-Fraction(n, d), Fraction(n, d))
    return tuple(Radical(s, q, order) for s in (-1, 1))


class Eq(NamedTuple):
    p: tuple
    rhs: object = 0
    other: tuple = ()  # optional second factor, evaluated in the same variable
    binding: int = 1   # current variable t = x^binding
    tower: int = 1     # polynomial argument t^tower before flattening


def monomial(n):
    return (0,) * n + (1,)


def lift(p, k):
    out = [0] * ((len(p)-1)*k + 1)
    out[::k] = p
    return tuple(out)


def divisors(n):
    for i in range(1, isqrt(n)+1):
        if n % i == 0:
            yield i
            if i*i != n:
                yield n//i


def factors(p):
    # Extract one common power or match a monic integer trinomial identity.
    # Neither operation mentions equality, original variable, or roots of a goal.
    low = next((i for i, v in enumerate(p) if v), 0)
    if 0 < low < len(p)-1:
        yield monomial(low), p[low:]
    if len(p) == 3 and p[-1] == 1 and p[0] and all(int(v) == v for v in p):
        for d in divisors(abs(int(p[0]))):
            for a in (d, -d):
                b = int(p[0]) // a
                if a+b == p[1]:
                    yield (a, 1), (b, 1)
                    return


def rewrites(e, only=None):
    """Generate certified local replacements. Each tuple denotes a union.
    
    Bindings are interpreted in x throughout, so infeasible temporary roots
    disappear only after taking the exact real inverse image.
    """
    p, q, other, k, tower = e
    def want(rule):
        return only is None or only == rule
    if tower != 1:
        if want("power"):
            yield "power", (e._replace(p=lift(p, tower), tower=1),)
        return
    if other:
        if want("distribute"):
            yield "distribute", (e._replace(p=mul(p, other), other=()),)
        if q == 0 and want("zero_product"):
            yield "zero_product", (Eq(p, binding=k), Eq(other, binding=k))
        return
    n = len(p)-1
    if not n:
        return
    rational = not isinstance(q, Radical)
    if rational and want("shift") and p[0]:
        yield "shift", (e._replace(p=(0, *p[1:]), rhs=q-p[0]),)
    if rational and want("scale") and p[-1] != 1:
        lead = p[-1]  # trimmed degree guarantees nonzero
        yield "scale", (e._replace(p=tuple(Fraction(v, lead) for v in p),
                                   rhs=Fraction(q, lead)),)
    if want("sqrt") and n % 2 == 0 and p == monomial(n):
        yield "sqrt", tuple(Eq(monomial(n//2), root, binding=k) for root in signed_root(q))
    if want("factor"):
        for left, right in factors(p):
            if mul(left, right) != p:
                raise ArithmeticError("Invalid product identity")
            yield "factor", (e._replace(p=left, other=right),)
    if want("substitute") and sum(bool(v) for v in p[1:]) >= 2:
        common = gcd(*(i for i in range(1, n+1) if p[i]))
        for d in sorted(divisors(common)):
            if d > 1:
                compressed = p[::d]
                if lift(compressed, d) != p:
                    raise ArithmeticError("Invalid substitution identity")
                yield "substitute", (Eq(compressed, q, binding=k*d),)
    if want("restore") and k > 1:
        yield "restore", (Eq(p, q, tower=k),)
    if rational and want("collect") and q:
        yield "collect", (e._replace(p=(p[0]-q, *p[1:]), rhs=0),)


def terminal(e):
    if e.other or e.tower != 1:
        return False
    return len(e.p) == 1 or (e.binding == 1 and e.p == (0, 1))


def answers(state):
    if any(not terminal(e) for e in state):
        raise ValueError("Incomplete proof")
    if any(len(e.p) == 1 and e.p[0] == e.rhs for e in state):
        return "all"
    return frozenset(e.rhs for e in state if e.p == (0, 1))


def display_value(q):
    if isinstance(q, Radical):
        return f"{'-' if q.sign < 0 else ''}root[{q.order}]({q.magnitude})"
    return str(q)


def display(e):
    var = "t" if e.binding > 1 else "x"
    if e.tower > 1:
        var = f"({var}^{e.tower})"
    def poly(p):
        parts = []
        for d in reversed(range(len(p))):
            c = p[d]
            if c:
                term = (("" if abs(c)==1 and d else str(abs(c))) +
                        (var if d else "") + (f"^{d}" if d>1 else ""))
                parts.append(("-" if c<0 else "+") + term)
        return "".join(parts).lstrip("+") or "0"
    lhs = poly(e.p)
    if e.other:
        lhs = f"({lhs})({poly(e.other)})"
    suffix = f" [t=x^{e.binding}]" if e.binding > 1 else ""
    return f"{lhs}={display_value(e.rhs)}{suffix}"


def certify(e, rule, children):
    """Check the algebraic witness and branch coverage before enqueueing."""
    p, q, other, k, tower = e
    if rule == "zero_product":
        return bool(other) and q == 0 and children == (Eq(p, binding=k), Eq(other, binding=k))
    if rule == "sqrt":
        n = len(p)-1
        if n <= 0 or n%2 or p != monomial(n):
            return False
        roots = signed_root(q)
        return children == tuple(Eq(monomial(n//2), r, binding=k) for r in roots)
    if len(children) != 1:
        return False
    child, = children
    if rule == "shift":
        return child == e._replace(p=(0, *p[1:]), rhs=q-p[0])
    if rule == "collect":
        return child == e._replace(p=(p[0]-q, *p[1:]), rhs=0)
    if rule == "scale":
        return (p[-1] != 0 and e == child._replace(
            p=tuple(v*p[-1] for v in child.p), rhs=child.rhs*p[-1]))
    if rule == "power":
        return child == Eq(lift(p, tower), q, binding=k)
    if rule == "restore":
        return child == Eq(p, q, tower=k)
    if rule == "distribute":
        return child == Eq(mul(p, other), q, binding=k)
    if rule == "factor":
        return bool(child.other) and e == child._replace(p=mul(child.p, child.other), other=())
    if rule == "substitute":
        d, remainder = divmod(child.binding, k)
        return d > 1 and not remainder and e == child._replace(p=lift(child.p, d), binding=k)
    return False
