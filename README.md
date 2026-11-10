# Math Reasoning AI

A NumPy research prototype for `ax+b=c`, with networks trained from scratch, exact rational transformations, and bounded symbolic search. It studies numerical extrapolation and learned rule composition. It uses no pretrained models or external AI APIs and has no affiliation with Stanford University.

## Implementation

| Component | Implementation | Trainable parameters |
|---|---|---:|
| V1 numerical model | `3→32→32→1` dense network, ReLU hidden layers, linear output, manual MSE backpropagation and mini-batch SGD | 1,217 |
| V2 rule model | `3→16→16→3` network, MSE on one-hot subtract/divide/STOP labels, argmax decisions | 387 |
| V3 guided search | Frozen V2 scores order legal actions; exact checks verify transformations and goals | No additional parameters |
| Baselines | Direct algebra, deterministic exact solver, breadth-first search (BFS) | 0 |

Both saved networks were trained previously. Normalization uses training data only; validation MSE selects checkpoints. V2 scores are not calibrated probabilities. V3's proof correctness comes from the exact engine and its two rules, not from the neural network.

- `ai/v1_learning/`: scalar neuron used by the app, dense network, synthetic data generator, training and evaluation.
- `ai/v2_reasoning/`: exact `Fraction` engine, deterministic solver, rule classifier.
- `ai/v3_hybrid/`: BFS, guided search, terminal interface, search benchmark.
- `ai/math_ai_lab.py`: local interactive model and search explorer.
- `ai/benchmark_versions.py`: frozen comparison with separate numerical and symbolic metrics.
- `data/`, `models/`, `experiments/`: seeded splits, checkpoints, preprocessing, training histories, predictions, traces, and figures.
- [research/report.md](research/report.md): experimental design, configurations, detailed results and limitations.

## Setup

Run from the repository root. Python 3.10+ is required; the verified environment uses Python 3.12.16. Create a virtual environment only if one does not already exist:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
# Optional interface and its interaction tests:
.venv/bin/python -m pip install -r requirements-ui.txt
```

Core dependencies are NumPy 2.5.4 and Matplotlib 3.11.2. The interface uses Streamlit 1.66.1. The exact solver itself uses standard Python. For comparable CPU timings:

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR="$(mktemp -d)"
```

## Run

```bash
.venv/bin/python -B ai/v3_hybrid/hybrid.py '3x+5=20' --method guided --max-states 4 --max-depth 2
.venv/bin/python -B ai/v3_hybrid/hybrid.py '3x+5=20' --method bfs --max-states 4 --max-depth 2
.venv/bin/python -B ai/v3_hybrid/hybrid.py -- '-1/2x-3/4=2/3'
```

The first equation produces the verified trace `3x+5=20 → 3x=15 → x=5`. Use `--` before equations beginning with `-`. The grammar accepts integers and rational coefficients; decimals, arbitrary expressions and variables on both sides are unsupported. Zero coefficients are classified exactly as no solution or infinitely many solutions. Search returns exit code 1 for budget/guide failure and 2 for argument errors. Guided mode accepts `--checkpoint PATH`.

Launch the optional interface at **http://127.0.0.1:8501**:

```bash
.venv/bin/python -m streamlit run ai/math_ai_lab.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
```

The interface loads frozen checkpoints without training or writing artifacts. Its neuron, numerical prediction, rule rollout, and matched-budget search views expose both successes and failures. Input coefficient magnitudes and denominators are bounded at 1,000,000; displayed query timings are illustrative.

## Reproduce evaluation

```bash
.venv/bin/python -B ai/v1_learning/evaluate.py models/v1_linear_20261103T225213Z_405274000/best_model.npz
.venv/bin/python -B ai/v3_hybrid/benchmark.py
.venv/bin/python -B ai/benchmark_versions.py
```

Each command writes a new experiment folder without overwriting saved artifacts or retraining. The combined benchmark records input hashes, configuration, three timing trials, numerical predictions, symbolic traces/failures, and a plot. It reuses inspected test sets; this is descriptive reproduction, not an independent holdout evaluation. Numerical approximation and exact proof completion are separate outcomes.

## Data and training

All equations are generated locally; no external corpus or personal training data is used. V1 constructs integer solutions with `c=a*x+b`: 4,000 training, 1,000 validation, 1,000 ID test and 1,000 larger-magnitude OOD test equations. V2 has 1,200 training and 300 validation one-step/STOP states, 300 one-step tests and 600 combined tests. Its labels come from the deterministic subtract-before-divide solver. Initial records are split-disjoint; rollout intermediate states can overlap training.

The supplied datasets and checkpoints are enough for evaluation. To regenerate V1 data in a new folder, or train new checkpoints:

```bash
PYTHONPATH=ai/v1_learning .venv/bin/python -B -c 'from dataset import save_datasets; save_datasets("data/linear_equations_v1_reproduction")'
# V1 training reads the supplied data/linear_equations_v1 train/validation files:
.venv/bin/python -B ai/v1_learning/train.py
# V2 generates a new seeded dataset and trains a classifier:
.venv/bin/python -B ai/v2_reasoning/rule_classifier.py
```

Generators refuse existing output directories; training creates unique model/experiment folders. V1 split seeds are 101–104, initialization/shuffle seeds 42/43; V2 uses 201–204 and 205/206. V1/V2 learning rates are .01/.03, batches 128/64, with at most 1,000 epochs and validation patience 100. Selected epochs were 992/999. Full configuration and training histories are preserved in `experiments/`.

## Checks and verified results

After installing the UI requirements, run all 61 tests explicitly (root discovery does not recurse into these script folders):

```bash
for directory in ai ai/v1_learning ai/v2_reasoning ai/v3_hybrid; do
  .venv/bin/python -B -m unittest discover -s "$directory" -p 'test_*.py' -v || exit 1
done
```

For a core-only installation, run the three version directories and `-s ai -p test_benchmark_versions.py`; the five app tests require Streamlit. Optional static checking uses `python -m pip install pyright==1.1.414` followed by `python -m pyright --project pyrightconfig.json`. Pyright is absent from the current environment, so its earlier reported result is historical.

The cleanup validation on November 9, 2026 passed **61 tests**, CLI smoke checks, and frozen comparison checks against saved non-timing metrics. Original datasets, checkpoints and experiment records remain unchanged. No retraining occurred.

| Outcome | Verified result |
|---|---:|
| V1 ID / OOD RMSE | 0.7183 / 298.9582 |
| V2 combined completion | 77% |
| BFS / V3 combined completion, four dequeued states | 100% / 100% |
| BFS / V3 mean states at that budget | 4 / 3.3633 |
| BFS / V3 combined completion, three states | 0% / 63.6667% |

All completed symbolic solutions verify exactly. Guidance reduces explored states here but is slower than BFS. The deterministic solver solves every evaluated symbolic equation. See the [original comparison](experiments/scientific_comparison_1793747694443687000/results.json), [publication audit](experiments/scientific_comparison_1794272933267176000/results.json), and [report](research/report.md).

The study has one trained seed per network, reused test sets, coupled magnitude/structure shifts, and only two simplification rules. Tight-budget outcomes depend on the stated dequeue/goal-check convention. Neural floating-point guidance is unsuitable for arbitrarily large rationals; small runtime measurements are noisy. These results do not establish general mathematical reasoning or scalable proof search.

No project license has been selected. Public visibility does not grant a general reuse license; the owner can choose permissive MIT, Apache-2.0 with explicit patent terms, or copyleft GPL-3.0.
