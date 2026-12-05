"""Evaluation only. Count distinct real roots by Sturm variations at infinity.
Check exact residuals independently of every inference rewrite."""
from fractions import Fraction

from .algebra import Radical


def strip(p):
    while p and p[-1] == 0:
        p.pop()
    return p


def remainder(a, b):
    r = a.copy()
    while len(r) >= len(b):
        start = len(r)-len(b)
        scale = r[-1]/b[-1]
        for j,v in enumerate(b):
            r[start+j] -= scale*v
        strip(r)
    return r


def real_count(poly):
    p = strip(list(map(Fraction, poly)))
    if not p:
        return "all"
    chain = [p]
    derivative = [i*c for i,c in enumerate(p) if i]
    if derivative:
        chain.append(derivative)
        while True:
            rem = remainder(*chain[-2:])
            if not rem:
                break
            chain.append([-x for x in rem])
    def variations(left):
        signs = [((p[-1] > 0) != (left and len(p)%2 == 0)) for p in chain]
        return sum(a != b for a,b in zip(signs, signs[1:]))
    return variations(True)-variations(False)


def vanishes(p, root):
    if not isinstance(root, Radical):
        result = 0
        for c in reversed(p):
            result = result*root+c
        return result == 0
    # Reduce exactly modulo z^order - magnitude, x = sign*z.
    residual = [0]*root.order
    for i,c in enumerate(p):
        residual[i % root.order] += c*root.sign**i*root.magnitude**(i//root.order)
    return not any(residual)


def verify(p, count, roots):
    if roots == "all" or count == "all":
        return roots == count
    return len(roots) == count and all(vanishes(p, r) for r in roots)
