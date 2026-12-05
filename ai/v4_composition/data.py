"""Seeded isolated skill tasks and five held-out initial-equation samplers."""
import json
import random
from fractions import Fraction
from pathlib import Path

from .algebra import Eq, RULES, lift, monomial, mul, rewrites, trim


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def read(path):
    return json.loads(Path(path).read_text())


def encode(e):
    return [list(e.p), str(e.rhs), list(e.other), e.binding, e.tower]


def decode(row):
    p, q, other, k, tower = row
    return Eq(tuple(p), Fraction(q), tuple(other), k, tower)


def fingerprint(e):
    """Monic residual after expanding products, powers, bindings and RHS."""
    p = list(lift(mul(e.p, e.other) if e.other else e.p, e.binding*e.tower))
    p[0] -= e.rhs
    p = trim(p)
    return tuple(Fraction(c, p[-1]) for c in p) if p[-1] else (0,)


def atom(rule, rng):
    """Local operand exercises. No step sequence, equation ID or level label."""
    integer = lambda: rng.choice((-1, 1))*rng.randint(1, 24)
    a, b = integer(), integer()
    q = Fraction(integer(), rng.randint(1, 24))
    if rule == "shift":
        return Eq((a, 1), q)
    if rule == "scale":
        return Eq((0, a if a != 1 else 2), q)
    if rule == "power":
        return Eq((0, a), q, tower=5)
    if rule == "sqrt":
        return Eq(monomial(2), q)
    if rule == "factor":
        return Eq((0, 0, a, 0, 0, b))
    if rule == "substitute":
        return Eq((a, 0, 0, b, 0, 0, 1))
    if rule == "restore":
        return Eq((0, 1), q, binding=rng.choice((5, 7, 9)))
    if rule in ("distribute", "zero_product"):
        return Eq((a, 1), q if rule == "distribute" else 0, (b, 0, 0, 0, 0, 1))
    return Eq((a, b, 0, 0, 0, 1), q)


def audit_atom(rule, e):
    """Allowlist the form of each local exercise independently of its label file."""
    p, q, other, k, tower = e
    support = tuple(i for i, v in enumerate(p) if v)
    patterns = {
        "shift": support == (0, 1) and p[-1] == 1,
        "scale": support == (1,) and p[-1] != 1,
        "power": support == (1,) and tower == 5,
        "sqrt": p == monomial(2),
        "factor": support == (2, 5),
        "substitute": support == (0, 3, 6),
        "restore": p == (0, 1) and k in (5, 7, 9),
        "distribute": len(p) == 2 and len(other) == 6 and q != 0,
        "zero_product": len(p) == 2 and len(other) == 6 and q == 0,
        "collect": support == (0, 1, 5) and q != 0,
    }
    if (not patterns[rule] or (other and rule not in ("distribute", "zero_product"))
            or (k != 1 and rule != "restore") or (tower != 1 and rule != "power")
            or not list(rewrites(e, only=rule))):
        raise ValueError(f"Invalid isolated operand for {rule}: {e}")
    degree = len(fingerprint(e))-1
    if degree in (3, 4, 8) or (degree == 2 and rule != "sqrt"):
        raise ValueError("Composite target in atomic data")


def skill_splits(out, cfg):
    seen = set()
    local_ids, local_keys = set(), set()
    for split, count in cfg["atoms"].items():
        rng = random.Random(cfg["split_seeds"][split])
        folder = out / split
        folder.mkdir()
        for rule in RULES:
            rows = []
            # Different operand prompts can share a residual (e.g. shift and
            # scale); partition by residual across splits, even across labels.
            while len(rows) < count:
                e = atom(rule, rng)
                key = fingerprint(e)
                ident = (rule, e)
                if key in seen or ident in local_ids:
                    continue
                audit_atom(rule, e)
                rows.append(encode(e))
                local_ids.add(ident)
                local_keys.add(key)
            dump(folder / f"{rule}.json", rows)
        seen.update(local_keys)
        local_keys.clear()
    return seen


def sample_target(level, regime, rng):
    low, high = (1, 24) if regime == "structural" else (60, 95)
    draw = lambda: rng.choice((-1, 1))*rng.randint(low, high)
    a, b = draw(), draw()
    if level == 1:
        return Eq((b, a if abs(a)>1 else 2), draw())
    if level == 3:
        # A visible common power and a remaining quadratic; a minority are odd.
        if rng.randrange(4) == 0:
            b = -a
        p = mul((0, 1), mul((-a, 1), (-b, 1)))
    else:
        power = {2: 1, 4: 2, 5: 4}[level]
        p = lift(mul((-a, 1), (-b, 1)), power)
    scale = rng.choice((1, 1, 2, -3))
    return Eq(tuple(c*scale for c in p))


def targets(out, cfg, forbidden):
    seen = set(forbidden)
    for level in range(1, 6):
        rows = []
        for i, regime in enumerate(("structural", "numerical")):
            rng = random.Random(cfg["target_seed"] + 2*level+i)
            for _ in range(cfg["per_regime"]):
                for attempt in range(100000):
                    e = sample_target(level, regime, rng)
                    key = fingerprint(e)
                    # A trinomial must actually contain the intermediate power.
                    if key not in seen and (level in (1, 3) or sum(map(bool, key)) == 3):
                        break
                else:
                    raise ValueError("Requested more distinct equations than available")
                rows.append(dict(regime=regime, equation=encode(e)))
                seen.add(key)
        dump(out / f"level{level}.json", rows)


def audit(folder):
    seen = set()
    counts = {}
    for split in ("train", "validation", "skill_test"):
        keys = set()
        for rule in RULES:
            rows = read(folder / split / f"{rule}.json")
            counts[f"{split}/{rule}"] = len(rows)
            eqs = [decode(row) for row in rows]
            if len(set(eqs)) != len(eqs):
                raise ValueError("Repeated operand")
            for e in eqs:
                audit_atom(rule, e)
                keys.add(fingerprint(e))
        if keys & seen:
            raise ValueError("Equivalent residual crosses atomic partitions")
        seen |= keys
    for path in sorted(folder.glob("level*.json")):
        rows = read(path)
        keys = {fingerprint(decode(row["equation"])) for row in rows}
        if keys & seen or len(keys) != len(rows):
            raise ValueError("Target leakage or duplicate")
        counts[path.stem] = len(rows)
        seen |= keys
    return counts
