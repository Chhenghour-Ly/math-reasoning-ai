# Mathematical AI research prototype

Small models built from scratch to study numerical and compositional generalization on `ax+b=c`. This is a restricted research prototype, not a general mathematical reasoning system. No pretrained models or external AI APIs are used. This independent educational project has no affiliation with or endorsement from Stanford University.

## Architecture

| Location | Purpose |
|---|---|
| `02-math-ai/ai/v1_learning/` | Scalar neuron, NumPy dense network, data generator, manual MSE backpropagation/SGD, evaluation |
| `02-math-ai/ai/v2_reasoning/` | Exact `Fraction` equation engine, verified rules, deterministic solver, learned next-rule classifier |
| `02-math-ai/ai/v3_hybrid/` | Bounded BFS and frozen-neural-guided symbolic search, CLI, search benchmark |
| `02-math-ai/ai/benchmark_versions.py` | Frozen comparison with separate numerical/symbolic metrics |
| `data/`, `models/`, `experiments/` | Saved splits, checkpoints/preprocessing, experiment records and figures |
| `research/report.md` | Design, actual results, interpretation, limitations, open issues |
| `01-karpathy-lessons/` | Preserved educational lessons (not part of the research benchmark) |

V1 is a `3→32→32→1` ReLU network with linear output and **1,217 trainable parameters** (weights and biases). V2 uses a `3→16→16→3` network with **387 trainable parameters**, trained by MSE on one-hot rule labels, with argmax selection (scores are not calibrated probabilities). Its symbolic engine performs SUBTRACT_CONSTANT and DIVIDE_COEFFICIENT exactly. V3 uses V2's saved scores to prioritize legal symbolic steps; exact goal checks determine success. STOP cannot terminate an unsolved search state. V3 adds **no trainable parameters**; it reuses V2. Training already occurred for both saved models, as recorded in the training histories. The publication audit only evaluates frozen checkpoints.

All research equations are synthetic, generated locally by the seeded V1 and V2 generators; no downloaded mathematical corpus or personal training data is used. V1 targets are constructed integer solutions; V2 rule labels come from the deterministic exact solver. The preserved `01-karpathy-lessons/` material is educational practice, separate from the research datasets.

## Setup

Run commands from the project root. Validated environment: Python 3.12.16, NumPy 2.5.4, Matplotlib 3.11.2; temporary standalone type checker Pyright 1.1.414. Python 3.10+ is required by the annotations; exact reproduction should use the validated versions.

On a fresh machine only, create a virtual environment and install the small runtime/tool dependencies:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install numpy==2.5.4 matplotlib==3.11.2 pyright==1.1.414
```

NumPy is used for learning; Matplotlib is used for plots; the symbolic engine uses only standard Python. Pyright is a development check. Do not recreate an existing environment unnecessarily.

For modest CPU use and comparable timings:

```bash
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export OMP_NUM_THREADS=1
export MPLCONFIGDIR="$(mktemp -d)"
```

## Validate without training

Unittest does not recursively discover these non-package learning folders from the root; run each location explicitly:

```bash
for directory in 02-math-ai/ai 02-math-ai/ai/v1_learning 02-math-ai/ai/v2_reasoning 02-math-ai/ai/v3_hybrid; do
  .venv/bin/python -B -m unittest discover -s "$directory" -p 'test_*.py' -v || exit 1
done
.venv/bin/python -m pyright --project pyrightconfig.json
```

The root Pyright configuration includes all AI source/tests in standard mode and resolves the existing sibling imports. It excludes the virtual environment and unrelated lessons from the analysis scope, without disabling diagnostics. If using VS Code's installed checker rather than the optional standalone package, Pylance reads the same project configuration. A local standalone installation whose bundled typeshed is unavailable can use `--typeshedpath /path/to/Pylance/dist/typeshed-fallback`.

## Solve from the CLI

### Local educational interface: Math AI Lab

From the project root, install the single UI dependency if needed and launch on loopback only:

```bash
.venv/bin/python -m pip install -r requirements-ui.txt
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m streamlit run 02-math-ai/ai/math_ai_lab.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
```

Open **http://127.0.0.1:8501**. The four sidebar sections offer live single/multi-input neuron exploration, V1 prediction versus exact algebra, V2 learned rule/STOP decisions and failures, and matched-budget V3/BFS verified searches. Models load lazily from the existing checkpoints; no training or artifact writes occur. Runtime numbers are illustrative single-query measurements. The app accepts the same restricted rational equation grammar as the CLI and bounds coefficient magnitude/denominators at 1,000,000. Zero coefficients use clearly labeled exact-engine classification rather than a fabricated neural result.

Run the lightweight UI tests with:

```bash
.venv/bin/python -B -m unittest discover -s 02-math-ai/ai -p test_math_ai_lab.py -v
```

### Terminal solver

```bash
.venv/bin/python -B 02-math-ai/ai/v3_hybrid/hybrid.py '3x+5=20' --method bfs --max-states 4 --max-depth 2
.venv/bin/python -B 02-math-ai/ai/v3_hybrid/hybrid.py '3x+5=20' --method guided --max-states 4 --max-depth 2
.venv/bin/python -B 02-math-ai/ai/v3_hybrid/hybrid.py -- '-1/2x-3/4=2/3'
```

Expected core trace: `3x+5=20 → 3x=15 → x=5`, with mathematical verification. Use `--` before a positional equation beginning with `-`. Integers and rational strings are supported; arbitrary expressions, decimals, and variables on both sides are outside the CLI grammar. The engine classifies zero-coefficient equations as no solution or infinitely many solutions. Search prints explicit budget/guide failures and returns exit code 1; argument errors return 2. Guided mode accepts `--checkpoint PATH`; its default is the saved V2 checkpoint listed below. Model loading is not part of reported search time.

## Saved checkpoints and frozen evaluation

- V1: `models/v1_linear_20261103T225213Z_405274000/best_model.npz`, including weights, biases, architecture, and training-only input/target normalization.
- V2/V3: `models/v2_rules_1793746727636482000/best_model.npz`, including weights, biases, architecture, training-only input normalization, and rule order.

```bash
.venv/bin/python -B 02-math-ai/ai/v1_learning/evaluate.py models/v1_linear_20261103T225213Z_405274000/best_model.npz
.venv/bin/python -B 02-math-ai/ai/v3_hybrid/benchmark.py
.venv/bin/python -B 02-math-ai/ai/benchmark_versions.py
```

These commands load frozen models and create new uniquely named experiment folders. They do not train or tune. The combined benchmark reads the existing test splits, records source hashes/configurations, and saves CSV, JSON, traces/failures, and a labeled plot. They reuse previously inspected test sets, so their results are descriptive, not a fresh confirmatory evaluation. Numeric approximate answers and exact symbolic proofs are reported separately.

## Training and data generation (optional future reproduction)

Training below was not rerun during the publication audit. The saved histories record prior training:

```bash
# Refuses to overwrite the existing dataset directory:
.venv/bin/python -B 02-math-ai/ai/v1_learning/dataset.py
# Uses only train.csv / validation.csv; saves a new model and experiment:
.venv/bin/python -B 02-math-ai/ai/v1_learning/train.py
# Generates a new seeded V2 dataset run and trains a new classifier:
.venv/bin/python -B 02-math-ai/ai/v2_reasoning/rule_classifier.py
```

For dataset-only reproduction without replacing the supplied data:

```bash
PYTHONPATH=02-math-ai/ai/v1_learning .venv/bin/python -B -c 'from dataset import save_datasets; save_datasets("data/linear_equations_v1_reproduction")'
```

V1: split seeds 101/102/103/104; initialization 42; shuffle 43; learning rate .01, batch 128, at most 1000 epochs, patience 100, minimum improvement `1e-7`. Best validation epoch 992; stopping reason was epoch budget. V2: split seeds 201/202/203/204; initialization 205; shuffle 206; learning rate .03, batch 64, same epoch/patience/minimum-improvement limits; best epoch 999. Both restore the minimum-validation-MSE checkpoint. No test split influences normalization, gradients, or checkpoint selection. Timing repeats do not constitute additional trained seeds.

## Results and remaining scope

V1 ID/OOD RMSE: **0.7183 / 298.9582**. V2 combined completion: **77%**. V3 and BFS both complete **100%** of combined equations at four dequeued states; guided search averages **3.3633** states versus **4**, but is slower. At three states guided completion is **63.6667%**, BFS **0%**. The exact deterministic solver completes all evaluated symbolic equations.

See [the research report](research/report.md) and [frozen comparison records](experiments/scientific_comparison_1793747694443687000/results.json). Important limitations: one learned seed per model, reused test sets, coupled numerical/structural shifts, only two simplification rules, floating-point neural scores, and noisy small-runtime measurements. Larger proofs, independent holdouts, multi-seed uncertainty, general parsing, and robust very-large-number guidance remain future work. No claim of general mathematical intelligence is supported.

## Publication audit and reuse

On November 9, 2026, all **61 AI unit tests passed** (7 top-level, 33 V1, 14 V2, 7 V3). The full frozen comparison reproduced all non-timing numerical and symbolic metrics; see [the audit run](experiments/scientific_comparison_1794272933267176000/results.json). No retraining or test-set edits occurred. The optional Pyright command could not run because Pyright is not installed in the current environment; the report's earlier type-check result is historical.

No project license is currently present. Public visibility alone does not grant a general reuse license. MIT offers permissive reuse with attribution, Apache-2.0 also includes explicit patent terms, and GPL-3.0 requires qualifying distributed derivatives to retain its license. The owner must choose; no license has been added. Preserved lesson material may have separate provenance or rights and should be reviewed before any blanket license is applied.
