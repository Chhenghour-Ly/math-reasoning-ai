# Exact verification and learned guidance for elementary linear equations

This is independent educational research, with no Stanford University affiliation or endorsement. All equation datasets are synthetic and locally generated; no external corpus or pretrained model is used.

## Research question and hypothesis

Can small networks trained from scratch generalize from sampled numerical equations or one-step equation structures, and does exact symbolic search compensate for imperfect learned rule selection?

The working hypothesis is that V1 can approximate familiar numerical inputs but will extrapolate poorly; V2 will learn individual transformations with incomplete composition; V3 will recover valid compositions through verified search. Guidance may reduce exploration under a fixed budget, but its inference overhead need not reduce runtime. This is a retrospective report of a sequential exploratory prototype, not a preregistered experiment.

## Architecture and variables

V1 predicts a floating-point solution from `[a,b,c]` using a randomly initialized NumPy `3→32→32→1` network. It has **1,217 trainable weights and biases**. Hidden activations are ReLU; the output is linear. Training uses manual MSE derivatives and mini-batch SGD.

V2 represents `ax+b=c` using exact rational arithmetic. SUBTRACT_CONSTANT subtracts the current `b` from both sides; DIVIDE_COEFFICIENT divides every term by the current nonzero `a`. A `3→16→16→3` network with **387 trainable weights and biases** predicts rule/STOP scores. Targets are one-hot canonical labels from the deterministic subtract-before-divide solver. Training minimizes MSE, not cross-entropy. Rollout verifies transformations and final substitution and does not fall back to the oracle on failure.

V3 adds **zero new trainable parameters** and reuses the frozen V2 classifier to order legal symbolic actions using cumulative negative log softmax scores. BFS uses fixed subtract-then-divide expansion order. Both mark exact states visited on enqueue, prohibit no-ops, verify every generated transformation, and check terminal results mathematically. Neural STOP cannot override the symbolic goal condition.

| Variable role | Variables |
|---|---|
| Independent | Numerical regime (ID/OOD); equation structure (one-step/combined); method; guided/BFS ordering; state budget 2/3/4 |
| Dependent | MAE, RMSE, tolerance accuracy; initial canonical rule accuracy; complete-solution rate; unconditional and conditional verification rates; dequeued states; wall time; failure category |
| Controls | Fixed data/checkpoints/seeds, train-only preprocessing, fixed rule library, depth 2 for both searches, matched equations/budgets, single-thread BLAS, three timing repeats with warmup and alternating execution order |

V1 prediction accuracy and symbolic proof completion are different outcomes. No aggregate score or direct cross-task ranking is justified. Search states, V2 rule decisions, and deterministic proof states are also distinct work measures; only BFS/guided dequeued-state counts are directly comparable.

## Experimental design

### Numerical split

[Dataset metadata](../data/linear_equations_v1/metadata.json): 4000 training, 1000 validation, 1000 ID test, 1000 OOD test equations. Inputs are integer `[a,b,c]`, target integer `x`, with `c=a*x+b`. ID has `|a|∈[1,10]`, `b,x∈[-20,20]`, hence `c∈[-220,220]`. OOD has `|a|∈[21,30]`, `|b|,|x|∈[50,100]`, hence `|c|∈[950,3100]`. All ranges are inclusive, and `a≠0`. Records are globally unique across the four splits.

### Structural split

[V2 data](../data/v2_rules_1793746727636482000/): 1200 train, 300 validation, 300 one-step test, 600 combined test records. Train/validation/one-step test are balanced across `x+b=c`, `ax=c`, and solved `x=c` STOP states. Combined test requires `a∉{0,1}` and `b≠0`; no combined initial structure enters fitting or validation. Nonunit coefficients are integers in `[-10,-1]∪[2,10]`; nonzero constants in `[-10,-1]∪[1,10]`; solutions are `p/q` with `p∈[-100,100]`, `q∈[1,10]`. Exact `c` is derived. Records are unique and split-disjoint.

The frozen comparison also applies symbolic methods to the 1000 numerical OOD equations. It explicitly checks that these initial records and both V2 test splits do not overlap V2 training records. This OOD set tests symbolic magnitude extrapolation as well as combined structure; it is not a pure structural intervention.

### Learning, controls, and reproducibility

| Configuration | V1 | V2 |
|---|---|---|
| Data split seeds | 101,102,103,104 | 201,202,203,204 |
| Initialization / shuffle seeds | 42 / 43 | 205 / 206 |
| Learning rate / batch size | .01 / 128 | .03 / 64 |
| Max epochs / patience / min delta | 1000 / 100 / 1e-7 | 1000 / 100 / 1e-7 |
| Selected epoch | 992 | 999 |
| Selected train / validation objective MSE | .003562146 / .003868800 | .000623111 / .000793313 |

V1's target is standardized: its selected original-unit train/validation MSE is **.496449364 / .539187039**. V2 uses unnormalized one-hot targets. Only training statistics normalize inputs, and only validation objective selects checkpoints. V1 reached the epoch budget, not an early-stopping trigger. The existing checkpoints are preserved; finalization did not retrain.

The saved environment is Python 3.12.16, NumPy 2.5.4 on macOS ARM64; Matplotlib 3.11.2 renders figures. Single-thread settings are `OPENBLAS_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, and `OMP_NUM_THREADS=1`. Timings use `perf_counter`; model loading is excluded. Three warm timing repeats alternate method order. These are repeated measurements of the same trained model, not three independent learning runs. Exact wall times and floating-point results need not be identical on another machine.

From the project root, follow [README setup and commands](../README.md). Frozen reproduction uses `ai/benchmark_versions.py`, which creates a new experiment directory and records hashes of its saved inputs. Dataset generators refuse to overwrite existing data. The full test commands run each non-package learning directory explicitly; root unittest discovery alone is insufficient.

## Actual results

All tables below use the [frozen scientific comparison](../experiments/scientific_comparison_1793747694443687000/results.json), unless stated otherwise. It includes full configuration, seeds, environment, source hashes, failure counts, and all timing repeats. It reuses previously inspected test sets; no tuning occurred during that comparison.

### Numerical generalization

| Method / split | N | MAE | RMSE | Accuracy ≤.01 | ≤.1 | ≤.5 | ≤1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| V1 ID | 1000 | .537807 | .718330 | 1.6% | 12.6% | 55.4% | 87.9% |
| V1 OOD | 1000 | 256.336172 | 298.958158 | 0% | 0% | 0% | 0% |
| Algebraic baseline, either split | 1000 | 0 | 0 | 100% | 100% | 100% | 100% |

Tolerances are inclusive absolute solution errors in original units, with no rounding. V1's exact rational substitution satisfaction rate is 0% on both sets, distinct from approximate tolerance accuracy. It returns no symbolic proof. The numerical algebraic baseline is directly computed on these integer-solution datasets; exact rational reasoning is evaluated separately below.

![V1 predictions against exact solutions](../experiments/v1_evaluation_1793746526067143000/predicted_vs_actual.png)

The original [V1 evaluation](../experiments/v1_evaluation_1793746526067143000/results.json) records an OOD failure `-30x-90=-2970`: actual `x=96`, predicted approximately `-518.507649`, absolute error `614.507649`.

### Symbolic rule selection and completion

| Method | One-step completion (300) | Combined completion (600) | Numerical OOD completion (1000) |
|---|---:|---:|---:|
| Deterministic exact solver | 100% | 100% | 100% |
| V2 learned rollout | 100% | 77% | 88.9% |
| BFS, state budget 4 | 100% | 100% | 100% |
| V3 guided, state budget 4 | 100% | 100% | 100% |

V2's initial canonical rule accuracy is **100% / 66.1667% / 77%** respectively. A divide-first action can be mathematically valid even when it differs from the canonical subtract-first label, so rule accuracy is not completion rate.

Every completed symbolic result verifies exactly. Thus conditional verification given completion is 100%; unconditional verified-solution rates equal the completion percentages in the table. A method completing no equations has null conditional verification, not 100%. Failed runs are included in unconditional denominators.

V2 has **138 premature STOP failures** on combined equations; numerical OOD has **81 premature STOP** and **30 invalid/no-op failures**. One saved combined failure is `-6x+3=-84/5`: division gives `x-1/2=14/5`, followed by premature STOP. The transformation is correct; control fails before completing the solution. See [all recorded traces and failures](../experiments/scientific_comparison_1793747694443687000/traces_and_failures.json).

### Matched-budget search ablation

Both search methods receive identical equations, legal rules, depth 2, and the same dequeued-state budget. Terminal nodes count as explored; visited states are marked at generation. Runtime is the median of three total timing sums, including neural inference and native search verification, excluding loading and the benchmark's independent post-check.

| Split / budget | BFS success | Guided success | BFS mean states | Guided mean states | BFS ms | Guided ms |
|---|---:|---:|---:|---:|---:|---:|
| Combined / 2 | 0% | 0% | 2 | 2 | 13.026 | 22.286 |
| Combined / 3 | 0% | 63.6667% | 3 | 3 | 16.880 | 28.016 |
| Combined / 4 | 100% | 100% | 4 | 3.3633 | 21.326 | 29.960 |
| Numerical OOD / 3 | 0% | 93.5% | 3 | 3 | 28.706 | 44.600 |
| Numerical OOD / 4 | 100% | 100% | 4 | 3.065 | 35.416 | 45.965 |

Combined runtimes cover 600 equations; numerical OOD runtimes cover 1000, so these totals are not cross-split latency comparisons. All one-step equations succeed with budget 2. At combined budget 3 the guided method still fails **218/600** cases; on OOD it fails **65/1000**. BFS fails every combined/OOD case at budget 3 because breadth-first ordering dequeues both intermediate children before their shared goal. This depends on the stated goal-check/counting convention. Guided search is not intrinsically faster: inference outweighs saved exploration here. The deterministic solver's median combined runtime is **11.149 ms**, versus V2's **20.820 ms**.

![Separate numerical metrics and symbolic/search comparisons](../experiments/scientific_comparison_1793747694443687000/comparison.png)

## Artifact inventory and verification

- [V1 training configuration/history provenance](../experiments/v1_linear_20261103T225213Z_405274000/run.json), with [history](../experiments/v1_linear_20261103T225213Z_405274000/history.json).
- [V1 original frozen evaluation](../experiments/v1_evaluation_1793746526067143000/results.json), two prediction CSVs, and the first figure above.
- [V2 training and evaluation](../experiments/v2_rules_1793746727636482000/results.json), with [history](../experiments/v2_rules_1793746727636482000/history.json).
- [V3 original matched-budget comparison](../experiments/v3_search_1793747504278008000/results.json) and [per-equation outcomes](../experiments/v3_search_1793747504278008000/per_equation.json). Its single-pass timings differ from the later three-repeat benchmark; the outcome rates agree.
- [Unified comparison](../experiments/scientific_comparison_1793747694443687000/results.json), [numerical predictions](../experiments/scientific_comparison_1793747694443687000/numerical_predictions.csv), [symbolic timing trials](../experiments/scientific_comparison_1793747694443687000/symbolic_trials.csv), and [trace/failure records](../experiments/scientific_comparison_1793747694443687000/traces_and_failures.json).
- Checkpoints: [V1](../models/v1_linear_20261103T225213Z_405274000/best_model.npz) and [V2 reused by V3](../models/v2_rules_1793746727636482000/best_model.npz).

Finalization on November 3, 2026 passed **56 AI unit tests**: 2 comparison, 33 V1, 14 V2, and 7 V3. **Pyright 1.1.414, standard mode, analyzed all 19 AI Python files with zero errors and zero warnings**, using Pylance's installed standard-library type stubs. The root `pyrightconfig.json` records the analysis scope and import paths.

Frozen-checkpoint audits reproduced V1's ID/OOD MAE, RMSE, and tolerance accuracies; V2's rule/completion rates on the 900 structural tests; and BFS/V3 exact verified completion and average explored states on those structural tests. The 1000 numerical-OOD symbolic cases also reproduced saved V2/deterministic/BFS/V3 completion, verification, and state metrics at every saved search budget. Saved source hashes, CSV row widths, all nine historical JSON artifacts, and all three figures validated. All **26 saved dataset/model/experiment files** remained byte-for-byte unchanged by SHA-256 comparison. Runtime was not required to reproduce bit-for-bit.

Type fixes specify heterogeneous metric/rollout schemas, initialize gradient arrays as arrays and initial checkpoints explicitly, and prevent negative epoch budgets; a regression test covers zero/negative epoch budgets. No tests were weakened or diagnostics suppressed. There was no retraining, publishing, deployment, or push. There are no outstanding diagnosed AI type errors or failing tests; research and engineering limitations below remain unresolved.

### Publication audit — November 9, 2026

Both saved networks were trained previously; this audit did not retrain. All **61 current AI unit tests passed** (7 top-level including the UI, 33 V1, 14 V2, 7 V3). Streamlit emitted expected bare-mode context warnings. Pyright could not run in the current environment because the module is absent; the November 3 type-check result above is historical, not a newly verified result.

The [new frozen comparison](../experiments/scientific_comparison_1794272933267176000/results.json) reproduced every saved non-timing numerical/symbolic metric, including all completion, verification, failure, rule-accuracy, and state-budget outcomes. Timings were measured again and are not expected to match historical values. Original tracked datasets, checkpoints, and experiment artifacts were preserved byte-for-byte. This remains a descriptive re-evaluation of reused test sets, not independent replication or new evidence of generalization.

The subsequent repository cleanup moved implementation and tests to `ai/` and updated root-relative artifact paths without changing the model algorithms. All 61 tests, integer/rational CLI examples, the three documented frozen evaluation commands, and dependency consistency checks passed. The full comparison reproduced every non-timing metric; original datasets, checkpoints, and experiment records remained byte-for-byte unchanged. Duplicate cleanup validation outputs were archived locally rather than added to the benchmark record. Pyright remains unavailable in the current environment.

## Interpretation, limitations, and outstanding issues

The observed V1 numerical extrapolation failure supports the first part of the hypothesis. High ID tolerance accuracy is not evidence of learning exact division. V2 learns the one-step labeling task but does not always chain transformations or recognize the right stopping point. Exact search recovers all tested solutions with four states regardless of guidance; guidance improves tight-budget completion, without a runtime advantage.

These results demonstrate behavior only for a deliberately small linear-equation family. They do not establish general mathematical reasoning, superiority to deterministic algebra, or scalability to difficult proof search. In particular:

1. There is only one trained seed per model. Timing repetitions provide no uncertainty estimate for learning/generalization. Test sets have already been inspected through multiple development steps; future model choices require new holdouts.
2. OOD shifts `a,b,c,x` magnitudes together; combined structures also change `c` distributions. Structural and numerical effects are not independently identified. V2 rollout subproblems can overlap training states despite disjoint initial tests.
3. Canonical rule labels prefer subtraction first even when division first is legal. MSE scores are not calibrated probabilities; softmax is an ordering heuristic. Exact proof verification is guaranteed by the restricted engine, not discovered by the network.
4. Two simplification rules produce a tiny graph with at most two nontrivial paths. The BFS budget convention and symbolic terminal detection strongly affect success. No optimality or scalable search claim is supported.
5. Guided floating-point feature conversion is not designed for arbitrarily large rationals. Input parsing is restricted; no nonlinear equations, variables on both sides, or general expression AST exists. Zero coefficients are unit-tested symbolically but absent from learned datasets.
6. Existing sibling imports rely on script-directory paths; the project remains script-oriented rather than an installable package. Root unittest discovery requires explicit directory runs. Runtime/configuration validation is limited to prototype needs.
7. Historical experiment records are immutable and correspond to their original code executions. Final type fixes do not rewrite that history; re-evaluation creates new run folders. This is not a packaged, externally replicated benchmark.

## Conclusions and future research

Exact symbolic rules are sufficient for this problem family and outperform learned control in reliability. V1 supplies a useful numerical approximation baseline, while V2 exposes compositional control failures. V3 demonstrates that verified bounded search can compensate for imperfect rule selection; guidance helps state-limited completion but costs wall time here.

Next studies should independently vary structure and magnitude, reserve new untouched holdouts, train multiple seeds, report confidence intervals and paired timing variability, and compare against rule-order heuristics and uniform-cost search. A larger expression grammar and rule library could test whether guidance becomes valuable as branching and depth grow. Calibrated action models, proof-aware stopping, provenance/version manifests, robust input handling, and an installable package are engineering directions. These are proposals, not implemented or experimentally validated claims.
