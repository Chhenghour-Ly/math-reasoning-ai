"""Four controllers share goal semantics, a branch scheduler and local rules."""
from time import perf_counter_ns

from .algebra import RULES, answers, certify, rewrites, terminal


def complexity(state):
    # Count unresolved syntax. Uses no degree-specific priority or recipe.
    return sum(1 + sum(bool(v) for v in e.p) + len(e.p)-1 +
               len(e.other) + int(e.binding>1) + int(e.tower>1)
               for e in state if not terminal(e))


def run(initial, system, guide, budgets, max_depth, trace=False):
    """One deterministic prefix per cap. A commits to its raw top prediction.
    
    B/C/D use the same depth-first stack and differ only in sibling order.
    Shorter revisits reopen a node to preserve bounded-depth reachability.
    """
    if system not in "ABCD" or len(system)!=1 or not budgets or min(budgets)<1 or max_depth<0:
        raise ValueError("Invalid search settings")
    start = perf_counter_ns()
    stack = [((initial,), 0, ())]
    best = {(initial,): 0}
    popped = edges = 0
    clipped = False
    snapshots = {}
    state, path, depth = (initial,), (), 0

    def record(reason, result=None):
        return dict(status=reason, states=popped, transformations=edges, depth=depth,
                    ns=perf_counter_ns()-start, answer=result, path=path, last=state)

    while stack:
        if popped in budgets:
            snapshots[popped] = record("state_budget")
        if popped == max(budgets):
            break
        state, depth, path = stack.pop()
        if best[state] < depth:
            continue
        popped += 1
        index = next((i for i,e in enumerate(state) if not terminal(e)), None)
        if index is None:
            end = record("solved", answers(state))
            break
        if depth >= max_depth:
            clipped = True
            continue
        e = state[index]
        scores = guide(e) if system in ("A","C") else None
        top = RULES[int(scores.argmax())] if system == "A" else None
        children = []
        for rule, replacement in rewrites(e, only=top):
            if not certify(e, rule, replacement):
                raise ArithmeticError(f"Invalid {rule} witness")
            edges += 1
            child = state[:index]+replacement+state[index+1:]
            if best.get(child, max_depth+1) <= depth+1:
                continue
            best[child] = depth+1
            rank = RULES.index(rule)
            if system == "C":
                priority = -scores[rank]
            elif system == "D":
                priority = complexity(child)
            else:
                priority = rank
            step = ((rule, child),) if trace else ()
            children.append((priority, (child, depth+1, path+step)))
            if system == "A":
                break
        if system == "A" and not children:
            end = record("invalid_or_repeated_action")
            break
        children.sort(key=lambda entry: entry[0])
        stack.extend(node for _,node in reversed(children))
    else:
        end = record("depth_budget" if clipped else "exhausted")
    for b in budgets:
        if b not in snapshots:
            snapshots[b] = end
    return snapshots
