# Math Reasoning AI

**Can a network trained on individual algebra operations choose useful steps when those operations appear together in an unfamiliar equation?**

V4 studies this question with a small NumPy network, ten exact algebra rules and a bounded search. On 5,000 held-out equations, learned rule ordering improved verified completion at 16 explored states. At 48 states, all three search methods solved every benchmark equation, and fixed-order search was fastest. A quartic outside the generator exhausted the same search despite having four real roots.

This is independent research. The project has no affiliation with or endorsement from Stanford University. All data are synthetic, all model weights were trained locally from random initialization, and inference runs locally.

[Research report](research/v4_composition.md) · [Publication audit](research/publication_readiness.md) · [Results by family, seed and budget](experiments/v4_final/summary.csv)

## Run the frozen model

Use **Python 3.12** from the repository root. The audited environment used Python 3.12.16 on macOS ARM64. The core dependencies are NumPy and Matplotlib. Streamlit is optional and powers the V1–V3 explorer.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ai.v4_composition.solve
```

At the prompt, enter `x^4 - 5*x^2 + 4 = 0`. V4 prints a step-by-step proof, including the branches introduced by factoring and square roots. The final two lines are:

```text
Solution: x = -2, -1, 1, 2
Verification: PASSED (16 states explored)
```

Type `quit` to exit, or pass a quoted equation directly. The second command reproduces a documented failure.

```bash
python -m ai.v4_composition.solve 'x^4 - 5*x^2 + 4 = 0'
python -m ai.v4_composition.solve --max-states 1024 '2*x^4 - 13*x^2 + 15 = 0'
```

The CLI accepts an expanded polynomial in `x` on the left and an integer on the right. Enter powers as `x^2`, `x**2` or `x²`. Inputs allow degrees 0–16, integer coefficients and right sides of magnitude up to 1,000,000, and 512 characters. Use `--` before an argument beginning with a minus sign. The default controller uses frozen seed 7011, depth 24 and a 48-state cap. In one-shot mode, exit codes 0, 1 and 2 mean verified completion, incomplete search or verification failure, and invalid input, respectively. [Terminal implementation](ai/v4_composition/solve.py)

## V4 compositional generalization

**Experiment.** Three independently initialized selectors learned from the same 1,920 isolated training exercises and 480 validation exercises. The 640 original isolated test exercises and 5,000 composite tests were excluded from fitting. Each of five equation families contributes 500 smaller-parameter and 500 larger-parameter cases. The populations are linear equations, factorable quadratics, cubics with a common variable factor, quadratics in x², and quadratics in x⁴. [Generator](ai/v4_composition/data.py) · [Split counts and hashes](experiments/v4_final/audit.json)

**Architecture.** A 12 → 32 → 10 network scores rule types from local algebraic features. A–D share an exact rule engine. B–D also share depth-first search, branch scheduling, a depth limit, state caps and verification. Only sibling ordering changes among B–D. Each proposed rewrite preserves a branch or splits it into equivalent real alternatives. After search, an independent evaluator counts distinct real roots with a Sturm sequence and checks proposed roots by exact substitution. No oracle answer guides the search. [Selector](ai/v4_composition/learning.py) · [Rules](ai/v4_composition/algebra.py) · [Controllers](ai/v4_composition/search.py) · [Oracle](ai/v4_composition/oracle.py)

| Controller | 5 states | 16 states | 48 states | Mean states at 48 | Mean ms per equation at 48 |
|---|---:|---:|---:|---:|---:|
| A · Neural rollout, one path | 11.12% | 11.12% | 11.12% | 2.31 | 0.017 |
| B · Fixed-order search | 20.62% | 60.00% | 100% | 12.17 | 0.089 |
| C · Neural-guided search | 20.83% | **68.21%** | 100% | 12.78 | 0.133 |
| D · Search ordered by expression complexity | 20.62% | 62.70% | 100% | 12.42 | 0.092 |

Percentages measure the **complete verified real solution set**. Failed attempts are in the denominator and in mean runtime. A and C are averaged across three training seeds on the same equations. Timings are single-pass measurements from the saved experiment. At 16 states C solved 41.07% of the biquadratics, compared with 0% for B and D. In the degree-eight family D solved 13.50%, compared with 0% for B and C. A solved only linear equations. [Grouped JSON](experiments/v4_final/results.json) · [Per-equation trials](experiments/v4_final/trials.csv.gz) · [Successful and failed paths](experiments/v4_final/traces.json)

![Verified completion by family and state limit, with states explored and time per equation. The three search methods coincide at 100% in the 48-state family panel.](experiments/v4_final/search.png)

### What the isolated-skill score measures

All seeds scored 100% on the original isolated test. Although normalized equations were disjoint across splits, **638/640 test and 479/480 validation examples** reduced to feature vectors already present in training. A supplementary test used the frozen models with 640 new exercises whose features were disjoint from the original partitions. Accuracy averaged **67.40%**, ranging from 61.88% to 76.09%. The supplement was designed after the original experiment. All 5,000 composite starting inputs were feature-disjoint from training, but those equations represent only 3,173 distinct initial feature vectors. [Supplementary protocol](experiments/v4_atomic_holdout/protocol.json) · [Per-skill counts](experiments/v4_atomic_holdout/skills.csv)

![Isolated rule recognition on familiar and unseen operand features, alongside complete verified solution rates at three search budgets.](experiments/v4_atomic_holdout/transfer.png)

### Known failure on a non-monic quartic

**2x⁴ − 13x² + 15 = 0** has four real roots. Setting t = x² gives (2t − 3)(t − 5) = 0, hence x ∈ {−√5, −√(3/2), √(3/2), √5}. This is the reference derivation. The frozen CLI returned **“No complete proof found (exhausted, 18 states explored).”** Increasing the cap from 48 to 1,024 produced the same failure.

V4 can divide by the leading coefficient. Here that produces t² − (13/2)t + 15/2, and its quadratic factor rule requires monic **integer** coefficients. The final biquadratic benchmark contains 501 non-monic inputs, all scalar multiples of monic quadratics in x² with integer factors. For example, 2x⁴ − 10x² + 8 = 0 verifies successfully. The observed 100% at 48 states applies to the generated population. [Failure analysis and controls](research/publication_readiness.md#non-monic-quartics)

### Scope of the evidence

The network learns priorities among programmed operations. Factoring, exponent compression, binding restoration and root verification are supplied algorithms. The three seeds share one dataset, problem difficulty changes with structure and coefficients, and the timings depend on the machine and search convention. General polynomial solving, complex roots, discovery of new algebraic rules and progress on open mathematical problems are outside the study.

## Development history

| Version | What changed | Measured outcome |
|---|---|---|
| V1 · Numerical prediction | A 3 → 32 → 32 → 1 NumPy regressor predicts the solution of ax + b = c. | RMSE 0.7183 on the in-distribution test and 298.9582 on the larger-magnitude test. |
| V2 · Rule selection | A 3 → 16 → 16 → 3 network chooses subtract, divide or stop. An exact engine applies the action. | 77% completion on 600 combined linear equations. |
| V3 · Verified search | Frozen V2 scores order exact symbolic search. | At four states, guided search and breadth-first search reach 100%. At three states, they reach 63.67% and 0%, respectively. |
| V4 · Held-out compositions | A new 746-parameter selector ranks ten operations. Search can split real branches and restore substitutions. | At 16 states, neural guidance reaches 68.21% versus 60.00% for fixed order and 62.70% for the heuristic. |

V1 measures numerical error. V2–V4 measure proof completion on their respective populations. The historical report gives the datasets, training configurations and comparisons for V1–V3. [Historical report](research/report.md) · [Historical comparison](experiments/scientific_comparison_1794272933267176000/results.json)

## Reproduce the evidence

With the environment activated, replay the saved weights into fresh temporary directories. The evaluator validates input hashes. The supplemental root check independently reconstructs the expected complete sets from the generated families and checks the algebra of explored edges.

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR="$(mktemp -d)"
audit_dir="$(mktemp -d)"
python -m ai.v4_composition.evaluate experiments/v4_pilot --out "$audit_dir/pilot"
python -m ai.v4_composition.evaluate experiments/v4_final --out "$audit_dir/final"
python -m ai.v4_composition.feature_holdout experiments/v4_final --out "$audit_dir/holdout"
python -m ai.v4_composition.plot_holdout experiments/v4_final "$audit_dir/holdout" "$audit_dir/holdout/transfer.png"
python -m research.check_v4_roots
```

To run the complete test suite, include the optional UI dependencies. The script directories require explicit discovery.

```bash
python -m pip install -r requirements-ui.txt
for directory in ai ai/v1_learning ai/v2_reasoning ai/v3_hybrid; do
  python -m unittest discover -s "$directory" -p 'test_*.py' || exit 1
done
python -m unittest ai.v4_composition.test_v4 ai.v4_composition.test_solve
```

<details>
<summary>Independent training reproductions and historical entry points</summary>

To run the original pilot and full training protocol with new output directories:

```bash
work_dir="$(mktemp -d)"
python -m ai.v4_composition.experiment --config ai/v4_composition/config/pilot.json --out "$work_dir/pilot"
python -m ai.v4_composition.experiment --config ai/v4_composition/config/final.json --exclude-targets "$work_dir/pilot" --out "$work_dir/final"
```

To explore the earlier systems, run these commands from the repository root. The optional Streamlit explorer uses the UI requirements. Historical evaluation commands write new experiment directories.

```bash
python ai/v3_hybrid/hybrid.py '3x+5=20' --method guided --max-states 4 --max-depth 2
python ai/v1_learning/evaluate.py models/v1_linear_20261103T225213Z_405274000/best_model.npz
python ai/v3_hybrid/benchmark.py
python ai/benchmark_versions.py
python -m streamlit run ai/math_ai_lab.py --server.address 127.0.0.1
```

</details>

The V4 checkpoints, split files and manifests are bundled alongside each run. Historical V1–V3 datasets, checkpoints and results retain their original locations. [Pilot](experiments/v4_pilot) · [Final run](experiments/v4_final) · [Final checkpoints](experiments/v4_final/models) · [Frozen inputs and source hashes](experiments/v4_final/freeze.json)

## Academic references

- Trinh, T. H., Wu, Y., Le, Q. V., He, H. & Luong, T. (2024). *Solving olympiad geometry without human demonstrations*. Nature **625**, 476–482. AlphaGeometry provides context for combining learned proposals with symbolic deduction. V4 uses a different model, domain and evaluation. [Published paper](https://doi.org/10.1038/s41586-023-06747-5)
- Sun, Y., Hu, S., Zhou, G., Zheng, K., Hajishirzi, H., Dziri, N. & Song, D. (2025). *OMEGA: Can LLMs Reason Outside the Box in Math? Evaluating Exploratory, Compositional, and Transformative Generalization*. Advances in Neural Information Processing Systems **38**, Datasets and Benchmarks Track. OMEGA motivates the distinction between applying a skill and combining skills on a held-out structure. V4 uses its own synthetic data. [Proceedings paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/348f2e8789085e413869722276456f34-Abstract-Datasets_and_Benchmarks_Track.html)

## License

The project is released under the MIT License. Copyright © 2026 Chhenghour Ly. [License text](LICENSE)
