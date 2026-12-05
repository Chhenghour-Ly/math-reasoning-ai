# Can isolated algebra skills guide search on unfamiliar equations?

On 5,000 held-out equations, a learned rule selector improved complete-solution accuracy under one intermediate search budget. At 16 explored states it reached **68.21%**, compared with **60.00%** for fixed-order search and **62.70%** for a hand-designed heuristic. The gain came from biquadratics. The heuristic solved more degree-eight equations at that budget. At 48 states every search system solved every equation, and fixed-order search used the fewest states and the least measured time. The same network acting without backtracking averaged **11.12%** and solved only linear equations. [Final measurements](../experiments/v4_final/results.json)

The scope is composition of ten supplied algebraic transformations on synthetic univariate equations over the reals. The network learned priorities for those transformations. The benchmark measures neither discovery of new rules nor progress on open mathematics. OMEGA supplies the motivating distinction between applying an isolated skill and combining skills in unfamiliar problems. V4 uses its own generators and a much narrower algebraic language. [OMEGA, NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/348f2e8789085e413869722276456f34-Abstract-Datasets_and_Benchmarks_Track.html)

## From V1–V3 to V4

V1 learned a numerical approximation for a linear equation and extrapolated poorly to larger inputs. V2 learned subtract, divide and stop from isolated linear states and completed 77% of combined cases. V3 reused that selector to guide exact search. On 600 combined linear equations V3 and BFS both reached 100% at four dequeued states, with lower exploration and higher runtime for V3. V4 reuses the NumPy dense network and optimizer code. It initializes new weights and adds real-root branching, explicit substitution bindings, a stronger symbolic control, multiple training seeds and an independent completeness check. V4 uses depth-first search, so its numerical results and state budgets should be interpreted within V4. [Historical report](report.md)

The implementation sequence was to review those artifacts, build and test the local algebra and controllers, run the small pilot, then expand the data and freeze the final models. The pilot used 240 training, 80 validation, 80 isolated test and 60 composite test exercises, with one training seed. At 48 states the direct rollout solved 0/60, and B, C and D each solved 60/60. Inspection showed a rollout getting stuck after a valid substitution. The final study kept the rules, features, controllers, depth and three state caps. It increased the sample size, training epoch allowance and number of seeds. [Pilot results](../experiments/v4_pilot/results.json) · [Pilot traces](../experiments/v4_pilot/traces.json)

## Training tasks and held-out populations

Each fitting record contains a single local algebra state and one indicated useful operation. There are no next-step labels, solution paths, target-family IDs or planted roots in the inputs. Some prompts admit multiple legal operations. Isolated accuracy counts agreement with the exercise label. Each of the ten skills has its own file in each split.

| Operation | Programmed transformation | Isolated training prompt |
|---|---|---|
| Add or subtract | Remove the signed left constant on both sides | Unit-slope linear expression with an offset |
| Multiply or divide | Normalize both sides by the nonzero leading coefficient | Single scaled linear term |
| Exponent simplification | Flatten a nested power by multiplying exponents | Scaled term in a fifth power |
| Square roots | Take all real inverse images of a square | A square equal to a signed rational |
| Factoring | Extract a common power or match a monic integer quadratic product | Two terms of degrees 5 and 2 with a common power |
| Substitution | Compress exponents by a shared divisor and store the binding | Terms of degrees 6, 3 and 0 |
| Reverse substitution | Restore the original variable and expose its power | Solved temporary variable with a fifth-, seventh- or ninth-power binding |
| Distributive property | Expand a product by polynomial multiplication | Linear times degree-five expression with nonzero right side |
| Zero-product property | Split the zero product into a union of factor equations | Same product form with zero right side |
| Algebraic manipulation | Collect the right-hand constant on the left | Terms of degrees 5, 1 and 0 with nonzero right side |

The final development set has **1,920 training**, **480 validation** and **640 original isolated test** exercises, respectively 192, 48 and 64 per skill. Three networks share these splits and use independent initialization and shuffle seeds. The architecture is 12 inputs → 32 ReLU units → 10 scores, with 746 trainable parameters. Inputs describe local degree, term count, lowest power, constant presence, monicity, second-factor size, binding and tower presence, right-hand sign and zero status, and two log coefficient magnitudes. Training-only means and scales standardize the features. SGD uses batch size 64, learning rate 0.05 and one-hot MSE. Validation selected epoch 220 for all three seeds. The split seeds are 700–702. Model seeds are 7011, 7031 and 7051, with shuffle seed one higher. [Configuration](../experiments/v4_final/config.json) · [Checkpoints and histories](../experiments/v4_final/models)

Each level is a separate test population. The same three frozen models serve all five because the training set excludes **all five complete target forms simultaneously**. This controls for differences in training across levels. The one-step square-root task is present in fitting. The held-out quadratic is a complete trinomial requiring composition.

| Level | Initial test structure | Distinct real roots observed across 1,000 tests |
|---|---|---|
| 1 | Nonunit slope and nonzero offset in a linear equation | 1 on all 1,000 |
| 2 | Scaled expansion of two integer linear factors, with all three terms present | 1 on 13, 2 on 987 |
| 3 | Scaled expansion of x times two integer linear factors, including odd cubics | 2 on 19, 3 on 981 |
| 4 | Expanded quadratic in x², with signed integer roots in the temporary variable | 0 on 245, 2 on 496, 4 on 259 |
| 5 | Expanded quadratic in x⁴ under the same construction | 0 on 276, 2 on 484, 4 on 240 |

Each level has 500 structural OOD cases with parameter magnitudes 1–24 and 500 cases combining structural and numerical OOD with magnitudes 60–95. These are sampling ranges for signed parameters. Derived coefficients and rational solutions have their own ranges. The input generator also uses small fixed scale factors. Levels 2, 4 and 5 exclude cancellation of the intermediate power. Degree, sparsity, factorability, branching and proof length vary together across levels. These populations cover specific reducible forms. [Generator](../ai/v4_composition/data.py) · [Test files](../experiments/v4_final/data)

### Leakage and rule audit

Generation rejects equivalent initial residual polynomials across fitting, validation, isolated testing and final target partitions. The fingerprint expands products and power bindings, moves the right side to the left and normalizes the leading coefficient. Each composite residual is unique, including across the pilot and final targets. Independent allowlists check the atomic templates and their legal labels. No full degree-three, degree-four or degree-eight residual occurs in training or validation. No target trajectory is used for training, early stopping or score design. The freeze manifest captures the weights, configuration and inference source before composite test generation. Intermediate subproblems may resemble learned exercises, as intended. [Audit counts and data hashes](../experiments/v4_final/audit.json) · [Freeze manifest](../experiments/v4_final/freeze.json)

There is a separate issue at the **model-input** level. Exact equations can differ while their 12 features agree. **638/640** original isolated test inputs match a training feature vector. **0/5,000** initial composite inputs do. The original isolated score therefore measures recognition of familiar templates. After discovering this overlap, we kept all original results and checkpoints and added a supplementary test with a separate seed, 64 new prompts per skill and no matching feature vector in any original partition. It contains 640 distinct normalized residuals and 292 distinct model inputs within the supplement. The supplement changes operand forms, including the exponents of square-root exercises. It tests a harder generalization condition. Its design is retrospective. [Supplementary protocol and overlaps](../experiments/v4_atomic_holdout/protocol.json)

The library contains substantial mathematical knowledge. Its monic quadratic identity enumerates integer factor pairs and checks their product. Substitution enumerates divisors of the common exponent. Those two rules expose especially productive moves for this generator. Each emits only a local rewrite. Separate moves must split a product, isolate a temporary variable, restore its binding and account for square-root branches. There is no degree-four or degree-eight dispatch, prescribed rule chain, call to a polynomial solver, or access to the generator's factors during inference. The rule library, leftmost unfinished-branch convention and parameter choices within each rule are programmed. Only the scores **between rule types** are learned. The 100% fixed-order control quantifies how much this structure already provides. [Algebra and rule witnesses](../ai/v4_composition/algebra.py) · [Search implementation](../ai/v4_composition/search.py)

## Comparison and verification

| System | Decision at an unfinished branch |
|---|---|
| A, neural rollout | Commit to the highest-scoring rule and its first available child. An invalid action or repeated state ends the rollout. |
| B, fixed-order search | Explore legal siblings depth-first in the fixed rule order shown in the operations table. |
| C, neural-guided search | Use the same depth-first stack, ordering legal siblings by the learned score. |
| D, heuristic search | Prefer the child with the smallest total unresolved syntax, counting terms, degree, product size, bindings and nested powers. |

B, C and D share rule implementations, within-rule candidates, duplicate handling, exact checks, equations, a 24-transformation path limit and caps of 5, 16 or 48 explored states. A has the same engine and limits with a single path. All methods process the first unfinished equation in a union. A successful terminal state counts as explored. Shorter revisits can reopen a state. The transformations metric counts generated and certified edges, including edges subsequently discarded as duplicates. The depth of the last explored state is recorded separately.

Each edge is checked before it can enter search. Scaling requires a nonzero coefficient. Products split only at zero. Compression retains the exact binding to the original real variable, so a negative temporary value cannot silently become a real even root. Square-root inversion emits both signs, emits zero once, or returns an empty branch. Terminal results union all solved branches, remove duplicates, and handle constant identities and contradictions.

A separate evaluator counts distinct real roots of the original residual with a rational Sturm sequence. It checks each proposed rational or signed radical root by exact substitution and checks the whole set's cardinality. Thus a plausible partial answer cannot score. No oracle count, label or evaluation residual goes to a controller. Unit tests also exercise the all-real case, extraneous and missing roots, repeated roots, illegal divisions, budgets, and the five illustrative problems. The generator contains finite and empty real solution sets. All-real equations are covered by unit tests. [Evaluation oracle](../ai/v4_composition/oracle.py) · [Tests](../ai/v4_composition/test_v4.py)

## Results

### Isolated recognition and transfer

Every seed scored 64/64 on every original isolated skill. On the feature-disjoint supplement, the same checkpoints scored **396/640 (61.88%)**, **411/640 (64.22%)** and **487/640 (76.09%)**, averaging **67.40%**. Factoring and substitution transferred on these prompts. Add/subtract and multiply/divide each fell to 0/64 for every seed when presented with fifth-degree terms. Even the supplementary score measures selection among supplied rules, rather than learning the arithmetic of those rules. [Per-skill counts](../experiments/v4_atomic_holdout/skills.csv)

![Original and feature-disjoint skill accuracy alongside complete-solution accuracy across search budgets](../experiments/v4_atomic_holdout/transfer.png)

| Seed | New isolated inputs | A at 48 states | C at 5 states | C at 16 states | C at 48 states |
|---|---:|---:|---:|---:|---:|
| 7011 | 61.88% | 7.86% | 21.26% | 64.68% | 100% |
| 7031 | 64.22% | 16.62% | 20.62% | 69.98% | 100% |
| 7051 | 76.09% | 8.88% | 20.62% | 69.98% | 100% |

The seed with the best new-operand recognition did not have the best direct rollout. All three seeds saw the same test equations. They measure training variation and cannot be treated as independent draws of 15,000 equations.

### Complete verified solution rates

| State limit | A · rollout | B · fixed order | C · neural search | D · heuristic |
|---:|---:|---:|---:|---:|
| 5 | 11.12% | 20.62% | 20.83% | 20.62% |
| 16 | 11.12% | 60.00% | **68.21%** | 62.70% |
| 48 | 11.12% | 100% | 100% | 100% |

| Family at 16 states | A | B | C | D |
|---|---:|---:|---:|---:|
| 1 · linear | 55.60% | 100% | 100% | 100% |
| 2 · quadratic | 0% | 100% | 100% | 100% |
| 3 · structured cubic | 0% | 100% | 100% | 100% |
| 4 · biquadratic | 0% | 0% | **41.07%** | 0% |
| 5 · quadratic in x⁴ | 0% | 0% | 0% | **13.50%** |

At 16 states on the same 5,000 equations, seed 7011 solved 234 cases the heuristic missed and missed 135 the heuristic solved. For each of the other two seeds those counts were 499 and 135. Averaging over seeds and equal-sized families gives a **5.51 percentage point** advantage over D at this budget. At 48 states the accuracy difference vanishes. These are descriptive paired outcomes for fixed generators and budgets.

On smaller versus larger parameters, A achieved 17.83% versus 4.41% at 48 states. At 16 states C achieved 69.57% versus 66.85%, B reached 60.00% in both regimes, and D reached 63.04% versus 62.36%. The regimes sample different equations, so these differences also reflect variation in the generated cases. [Family, regime and seed breakdown](../experiments/v4_final/summary.csv)

### Work, time and failures

| System | Mean states at 16 / 48 | Mean generated transformations at 16 / 48 | Mean measured ms per equation at 16 / 48 |
|---|---:|---:|---:|
| A | 2.31 / 2.31 | 1.35 / 1.35 | 0.017 / 0.017 |
| B | 10.57 / 12.17 | 19.38 / 21.30 | 0.083 / 0.089 |
| C | 10.54 / 12.78 | 19.00 / 22.07 | 0.118 / 0.133 |
| D | 10.73 / 12.42 | 19.34 / 21.41 | 0.085 / 0.092 |

C recovered more solutions than B at 16 states with similar mean exploration, but took longer. At 48 states C used more work and time than B for equal accuracy. A's small work and time totals include its early failures. The state and timing averages above include every equation. B and D were run once per equation. A and C were run once for each training seed, with system order shuffled per equation. Time uses a monotonic nanosecond clock inside search, including neural inference and edge checks. Data loading, independent oracle checking and trace replay are excluded. Each budget is a snapshot of the same deterministic traversal. Timings are single-pass prefix measurements, sensitive to hardware and system load. [Compressed per-equation CSV, 120,000 rows](../experiments/v4_final/trials.csv.gz)

At 16 states, all failures of B (2,000/5,000), C (4,768/15,000 seed-equation runs) and D (1,865/5,000) exhausted the state cap. At 48 states no search run failed. A failed on 13,332/15,000 runs at the largest budget, all from an inapplicable or repeated action. It completed 393, 831 and 444 linear cases across the three seeds. Every reported success passed the independent complete-set oracle. Failure records contain no proposed final answer.

![Accuracy by level and budget, exploration and elapsed time. The three search accuracy curves coincide at 100 percent in the 48-state family panel.](../experiments/v4_final/search.png)

### Two paths on the same biquadratic

On final level 4, equation 0, seed 7011, A transformed **2x⁴ − 2x² − 612 = 0** into **2x⁴ − 2x² = 612**, then factored the left side to obtain **x²(2x² − 2) = 612**. Its next prediction was square-root inversion. The left side was a product, so that move was inapplicable. The rollout stopped without an answer.

With the same checkpoint at 48 states, C found a different path. After shifting and scaling, it obtained **x⁴ − x² = 306**. Substitution gave **t² − t = 306** with **t = x²**. It collected terms, factored **(t + 17)(t − 18) = 0**, and split the branches. Restoring the first binding gave **x² = −17**, with no real roots. Restoring the second gave **x² = 18** and hence the complete set **{−√18, √18}**. The independently computed count was two. The saved trace records each restoration, exponent simplification and square-root step.

At level 5, equation 0, C reached **t² − 3t = 340** with **t = x⁴** on one explored path from **x⁸ − 3x⁴ − 340 = 0**, then hit the five-state limit. This is a valid partial derivation with no solution credit. The trace archive records the last explored path on budget failure and one representative per observed level, controller and status. It does not record every explored sibling. [Machine-readable successes and failures](../experiments/v4_final/traces.json)

### Out-of-generator failure on a non-monic quartic

During the publication audit, frozen system C (seed 7011) exhausted its frontier on **2x⁴ − 13x² + 15 = 0** after 18 states at both the 48-state and 1,024-state limits. Systems B and D also exhausted the frontier. With t = x² the reference factorization is (2t − 3)(t − 5), giving **±√(3/2)** and **±√5**. The quadratic identity available to search requires monic integer coefficients. Normalization produces t² − (13/2)t + 15/2, outside that rule. The frozen level-4 generator includes non-monic scalar multiples with integer factors after normalization. The CLI successfully verified the control 2x⁴ − 10x² + 8 = 0. These diagnostic examples were run separately from all frozen test metrics. [Publication audit](publication_readiness.md#non-monic-quartics)

## Interpretation and reproducibility

The observed contribution of learning is a change in which verified proofs fit a tight budget. Under the generous cap, hand-coded algebra and bounded search were sufficient for every generated case. The strong atomic-template scores, failed nonlinear rollouts, feature-disjoint skill results and success of the two symbolic controls limit the claim one can make about independent composition. General cubics, general quartics, irreducible polynomials, complex roots, natural-language parsing and discovery of new representations lie outside this experiment.

The data generators and root language favor powers of two and factorable forms. The models have just three initialization seeds and one training sample split. Local features discard most coefficients. The heuristic is one reasonable comparator, and every search controller shares the same rule parameterization and branch scheduler. The supplementary test was introduced after an audit of the frozen experiment. No result from it changed the final weights, rules, budgets or composite equations.

During the original V4 study, a clean train-and-evaluate reproduction regenerated byte-identical final data and model files. Both this reproduction and a frozen-checkpoint replay matched all **120,000 non-timing trial rows**, the isolated counts and representative traces. The project README lists commands to repeat both workflows and the feature-disjoint audit. [Reproduction commands](../README.md#v4-compositional-generalization)
