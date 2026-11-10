"""Local educational Streamlit interface; frozen inference only.

Launch from the project root with the localhost-only command in README.md.
"""

from pathlib import Path
import sys

import numpy as np
import streamlit as st

AI = Path(__file__).resolve().parent
ROOT = AI.parents[1]
for folder in ("v1_learning", "v2_reasoning", "v3_hybrid"):
    sys.path.insert(0, str(AI / folder))
from evaluate import load_checkpoint, predict
from hybrid import NeuralGuide, parse_equation, search
from neuron import Neuron
from rule_classifier import RULES, rollout
from solver import Equation, solve


@st.cache_resource
def numerical_model():
    return load_checkpoint(ROOT / "models/v1_linear_20261103T225213Z_405274000/best_model.npz")


@st.cache_resource
def rule_model():
    return NeuralGuide()


def safe_equation(text: str) -> Equation:
    """Use the existing non-eval parser, bounding interactive arithmetic costs."""
    if len(text) > 160:
        raise ValueError("Please keep equations within 160 characters.")
    equation = parse_equation(text)
    if any(abs(v) > 1_000_000 or v.denominator > 1_000_000
           for v in (equation.a, equation.b, equation.c)):
        raise ValueError("Use coefficient magnitudes and denominators at most 1,000,000.")
    return equation


def show_neuron():
    st.header("Neuron Explorer")
    st.write("An input is multiplied by its weight. The bias shifts the sum, and the activation transforms it.")
    count = st.slider("Number of inputs", 1, 4, 1)
    inputs, weights = [], []
    for index in range(count):
        left, right = st.columns(2)
        inputs.append(left.number_input(f"Input x{index + 1}", -1e6, 1e6, 3.0, key=f"x{index}"))
        weights.append(right.number_input(f"Weight w{index + 1}", -1e6, 1e6, 2.0, key=f"w{index}"))
    bias = st.number_input("Bias", -1e6, 1e6, 1.0)
    activation = st.selectbox("Activation", ["identity", "relu", "sigmoid"])
    z = Neuron(weights, bias, "identity").forward(inputs)
    output = Neuron(weights, bias, activation).forward(inputs)
    st.latex(r"z = \sum_i w_i x_i + b,\qquad y = f(z)")
    expression = " + ".join(f"({w:g} × {x:g})" for x, w in zip(inputs, weights))
    st.code(f"z = {expression} + ({bias:g}) = {z:g}\n{activation}(z) = {output:.10g}")
    a, b = st.columns(2)
    a.metric("Weighted sum z", f"{z:.10g}")
    b.metric("Neuron output", f"{output:.10g}")


def show_numerical(equation: Equation):
    if equation.a == 0:
        st.info(solve(equation).trace() + "\nV1 requires a nonzero coefficient and a unique solution.")
        return
    model, stats = numerical_model()
    values = np.array([[float(equation.a), float(equation.b), float(equation.c)]])
    predicted = float(predict(model, stats, values)[0])
    if not np.isfinite(predicted):
        raise ValueError("The model returned a nonfinite prediction; no numerical answer is displayed.")
    exact = (equation.c - equation.b) / equation.a
    columns = st.columns(3)
    columns[0].metric("Predicted x", f"{predicted:.10g}")
    columns[1].metric("Exact x", str(exact))
    columns[2].metric("Absolute error", f"{abs(predicted - float(exact)):.10g}")
    st.caption("Exact x is the algebraic comparison, not the network's prediction. No rounding or correction is applied.")
    if not (1 <= abs(equation.a) <= 10 and abs(equation.b) <= 20 and abs(exact) <= 20
            and all(v.denominator == 1 for v in (equation.a, equation.b, equation.c, exact))):
        st.warning("This equation is outside V1's training ranges or integer-solution domain. Large errors are possible.")


def show_reasoning(equation: Equation):
    if equation.a == 0:
        st.info(solve(equation).trace())
        st.caption("Exact engine classification only: zero coefficients were not in the classifier's training data.")
        return
    guide = rule_model()
    decisions = []
    states = []

    def selector(state):
        costs = guide(state)
        rule = min(RULES, key=lambda name: costs[name])
        decisions.append({"Equation state": str(state), "Predicted next rule": rule})
        states.append(state)
        return rule

    result = rollout(equation, selector, max_decisions=4)
    st.dataframe(decisions, hide_index=True)
    if result["trace"]:
        st.code("\n".join(result["trace"]))
        st.caption("Every displayed transformation passed the exact symbolic step verifier.")
    if result["success"]:
        final = states[-1]
        verified = (final.a == 1 and final.b == 0
                    and equation.a * final.c + equation.b == equation.c)
        if not verified:
            raise RuntimeError("Final substitution verification failed.")
        st.success(f"x = {final.c} — exact substitution verified")
    else:
        st.error(f"Reasoning failed: {result['reason']}. No fallback solution is substituted.")


def show_hybrid(equation: Equation, budget: int):
    guide = rule_model()
    results = [(name, search(equation, method, budget, 2, guide if method == "guided" else None))
               for name, method in (("Neural-guided", "guided"), ("Unguided BFS", "bfs"))]
    st.dataframe([{"Method": name, "Success": result.success, "Result": result.reason,
                   "States explored": result.explored, "Unique states visited": result.visited,
                   "Runtime (ms)": result.seconds * 1000} for name, result in results], hide_index=True)
    for column, (name, result) in zip(st.columns(2), results):
        with column:
            st.subheader(name)
            if result.solution is not None:
                st.code(result.solution.trace())
                if not result.solution.verify():
                    raise RuntimeError("Search proof verification failed.")
                st.success("All steps and final result verified")
            else:
                st.error(f"Search failed: {result.reason}")
    st.caption("Same equation and budget; depth ≤ 2. Explored states include the terminal state. Timings exclude loading and are noisy; fewer states need not mean faster execution.")


def main():
    st.set_page_config(page_title="Math AI Lab", page_icon="🧮", layout="wide")
    st.title("Math AI Lab")
    st.caption("Explore a neuron, numerical prediction, exact reasoning, and guided search — using your saved research models.")
    section = st.sidebar.radio("Explore", ["Neuron Explorer", "V1 Neural AI", "V2 Reasoning AI", "V3 Hybrid AI"])
    st.sidebar.caption("Local inference only · No training · No external AI services")
    if section == "Neuron Explorer":
        show_neuron()
        return
    st.header(section)
    explanations = {
        "V1 Neural AI": "A trained network maps [a, b, c] to an approximate x. It can make mistakes, especially outside familiar numerical ranges.",
        "V2 Reasoning AI": "A trained classifier chooses the next rule or STOP. Exact arithmetic applies and verifies the rules; a correct step does not guarantee the model will finish.",
        "V3 Hybrid AI": "Neural scores prioritize a bounded symbolic search. Compare it with breadth-first search using the same mathematical rules and budget.",
    }
    st.write(explanations[section])
    st.caption("Use ax+b=c with integers or fractions, e.g. 3x+5=20 or -1/2x-3/4=2/3. Use lowercase x; decimals and expressions on both sides are unsupported.")
    with st.form("equation_form"):
        text = st.text_input("Equation", "3x+5=20", max_chars=160)
        budget = st.slider("Maximum states explored", 1, 8, 4) if section == "V3 Hybrid AI" else 4
        submitted = st.form_submit_button("Run")
    if not submitted:
        return
    try:
        equation = safe_equation(text)
        if section == "V1 Neural AI":
            show_numerical(equation)
        elif section == "V2 Reasoning AI":
            show_reasoning(equation)
        else:
            show_hybrid(equation, budget)
    except (ValueError, ArithmeticError, OSError, KeyError, RuntimeError) as error:
        st.error(f"Unable to complete this calculation: {error}")


if __name__ == "__main__":
    main()
