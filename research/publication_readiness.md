# V4 publication-readiness audit

**December 4, 2026 · Publication audit of a bounded algebra experiment.** The frozen results reproduce, the ordinary terminal calls the saved neural weights, and an independent mathematical check agreed with every reported complete solution. The public-facing documentation now includes the non-monic quartic failure, overlap in the original skill tests, timings and the scope of the generators. The owner approved publication under the MIT License after reviewing these findings.

This is independent research with no Stanford University affiliation or endorsement. The audit ran against the local working tree on `github-public`, based on `d8efe13`. All audit replays and the fresh environment used temporary directories. SHA-256 checks before and after the audit covered **143 existing files** in `data/`, `models/` and `experiments/`. No saved model was trained or changed during this audit. Training-unit tests exercised temporary synthetic networks.

## Verification record

| Check | Observed result |
|---|---|
| Full software suite | All 69 previously existing tests passed. A fresh Python 3.12 environment passed all **71** tests, including two new CLI regression tests. Counts by suite were 7 top-level, 33 V1, 14 V2, 7 V3 and 10 V4. |
| Installation | A new venv installed the core and optional UI requirements from cached release wheels. NumPy 2.5.4, Matplotlib 3.11.2 and Streamlit 1.66.1 imported, and `pip check` passed. The pinned NumPy requires Python ≥3.12. |
| Checkpoints | All four pilot/final NPZ archives opened with pickling disabled. The architectures were 12 → 32 → 10, numeric arrays were finite, and normalization scales were positive. Checkpoint files and saved histories matched each run's freeze manifest. |
| Seeded data | Regenerated all 35 data files in each of the pilot and final runs without fitting. Their bytes matched the saved files. The final generator used the recorded pilot exclusions. |
| Frozen pilot and final evaluations | All **720 pilot** and **120,000 final** CSV rows matched the saved decisions, statuses, explored states, generated edges and final depths. Skills and representative traces matched byte-for-byte. Grouped JSON and CSV matched after excluding elapsed time. |
| Aggregate integrity | Recomputed all 120 pilot and 240 final group summaries from the original row archives, including failure categories and stored timing means. Counts, rates, work and mean times agreed. New wall-clock times are machine dependent. |
| Supplementary isolated test | Reproduced all 14 saved files, including the ten datasets, test scores, protocol and figure. |
| Historical V1–V3 benchmark | Replayed the supplied checkpoints from a temporary copy. The 2,000 numerical prediction rows and 45,600 symbolic trial rows matched the November 9 comparison after excluding measured elapsed time from symbolic rows. |
| Historical source provenance | All 12 source entries in the final freeze match the working tree. Nine of ten pilot entries match. The pilot records an earlier `experiment.py` digest. Current evaluation replays the pilot exactly on non-timing rows. Preserve the original digest as a provenance limitation. |

The evaluator checks the saved data, configuration and model hashes before replay. This audit separately compared recorded source digests. New CLI, supplementary and audit files added after a freeze have no historical entry in that freeze. [Pilot manifest](../experiments/v4_pilot/freeze.json) · [Final manifest](../experiments/v4_final/freeze.json) · [Replay and test commands](../README.md#reproduce-the-evidence)

### Terminal checkpoint identity

The terminal resolves `experiments/v4_final/models/seed7011.npz` relative to the source tree. Its SHA-256 is `885e24a8ee6988b2504d844a2f8846220e22589bffa913800213f3727ecfcb0f`. A regression test observes scoring calls during the ordinary CLI invocation, then compares every active layer's weights and biases and both preprocessing arrays against the saved checkpoint. The actual command solved x⁴ − 5x² + 4 = 0 in 16 explored states and printed all four roots. [CLI and regression tests](../ai/v4_composition/test_solve.py)

## Mathematical validity and leakage

The production engine checks local rewrites and the evaluator checks distinct-root counts and exact residuals. The audit additionally checked each explored edge using an independent polynomial expansion in the original variable. For square-root inversions it checked the monomial identity, both real signs, the single zero branch and the empty negative case. For zero products it checked equality to the product of the two branches. For scaling it checked preservation up to the nonzero leading coefficient.

An audit-only calculation derives expected sets from the original linear coefficients or the rational discriminant in each generated family. For these particular roots, the signed fourth power has an exact rational value and distinguishes every real root. Comparing those sets avoids reliance on either the production Sturm counter or the rule engine's radical formatting. The audit checker is outside inference. [Independent check and its assumptions](check_v4_roots.py)

| Population | Generated edges checked | Complete answers matched | Failures returned no answer |
|---|---:|---:|---:|
| Pilot | 3,714 | 341 | 379 |
| Final | 564,825 | 51,558 | 68,442 |

The edge totals count actual traversals, including candidates later discarded as duplicates. Outcome counts include budgets and training seeds, so one equation contributes multiple observations. All ten rewrite types occurred. Unit tests separately cover division by zero, illegal product splitting, constant identities and contradictions, repeated and extraneous roots, and incomplete sets. Agreement holds for the exercised grammar and canonical root representation.

**Leakage finding.** Expanded, normalized initial residuals were disjoint across the atomic partitions and final targets. Final target residuals were also disjoint from pilot targets. All five complete target structures were excluded from fitting and model selection. However, 479/480 validation and 638/640 original isolated test records matched a training feature vector. The original 100% isolated accuracy chiefly measures recognition of familiar templates. The retrospective feature-disjoint test achieved 67.40% across three seeds on 640 equations with 292 distinct model inputs. [Overlap and digest record](../experiments/v4_atomic_holdout/protocol.json)

There were zero initial training-feature matches among the 5,000 final composite equations. Within the final test, unique feature-vector counts by level were 859, 756, 6, 776 and 776. Local features discard much of the coefficient information, especially for the cubics. The 5,000 distinct equations therefore provide 3,173 distinct initial inputs to the selector. Search still sees exact coefficients and can encounter familiar intermediate subproblems. The result supports a claim about guidance on these specific generators and search budgets.

## Non-monic quartics

These are post-study diagnostics. They have no effect on the 5,000-equation denominator, checkpoint selection or published benchmark rates. System C used final seed 7011 and the ordinary depth limit of 24.

| Equation | Frozen system C | Independent complete real set |
|---|---|---|
| 2x⁴ − 13x² + 15 = 0 | Exhausted after 18 states with caps of 48 and 1,024. Exit 1. | ±√(3/2), ±√5 |
| 2x⁴ − 9x² + 4 = 0 | Exhausted after 18 states at cap 1,024. | ±√(1/2), ±2 |
| 2x⁴ − 10x² + 8 = 0 | Verified after 19 states at the default cap. | −2, −1, 1, 2 |

For the requested failure, substituting t = x² produces 2t² − 13t + 15 = (2t − 3)(t − 5). Dividing by two produces a monic expression with fractional coefficients, which the integer quadratic factoring rule cannot factor. The exact Sturm count is four. Fixed-order and heuristic search also exhausted their frontiers at 18 states. Neural rollout stopped on an invalid or repeated action. The CLI's last explored path was 2x⁴ − 13x² = −15 followed by x²(2x² − 13) = −15. A nonzero right side prevents a zero-product split. That trace describes one explored branch.

The final biquadratic sample has 499 inputs with leading coefficient 1, 243 with coefficient 2 and 258 with coefficient −3. Every non-monic benchmark member reduces to a monic integer-factor case. This explains how all search controllers could reach 100% on that family at 48 states while failing the diagnostic. [Generator](../ai/v4_composition/data.py) · [Factoring rule](../ai/v4_composition/algebra.py)

## Repository and release review

- **Size and contents.** The intended working tree is about 25.9 MiB of files. Its largest file is an archived historical proof-trace JSON at 6,466,550 bytes (6.17 MiB). Git's local object store was 5.52 MiB. The approximately 662 MiB local virtual environment is ignored. Historical predictions, trace archives and comparison runs account for most of the payload and have research provenance.
- **Dependency review.** Direct dependencies are version-pinned. At audit time, PyPI's release-specific vulnerability records listed no advisories for the 40 installed runtime distributions in the clean core-plus-UI environment, excluding pip itself. Transitive versions are resolved at installation time. The audit covers the tested macOS ARM64 environment. [NumPy release](https://pypi.org/project/numpy/2.5.4/) · [Matplotlib release](https://pypi.org/project/matplotlib/3.11.2/) · [Streamlit release](https://pypi.org/project/streamlit/1.66.1/)
- **Sensitive material.** A local signature scan checked publication candidates and 73 blob versions reachable from the current branch, including decompressed CSV and NPZ contents where applicable. It looked for private-key headers, common provider tokens, credential assignments, credential-bearing URLs, absolute user home paths and email addresses. No credential or private-path match was found. Both reachable commits use GitHub noreply author and committer addresses. A pattern scan cannot establish the absence of arbitrary secrets.
- **Ignored and historical files.** Virtual environments, bytecode, OS metadata and common local credentials are excluded. Ignore rules now also cover Streamlit secrets and local agent settings. The reachable parent commit contains a subsequently deleted agent-instructions file and two micrograd practice files. They are absent from the proposed tree and remain accessible in existing Git history. No history rewrite or artifact removal was performed.
- **License and identity.** The owner selected the MIT License with copyright © 2026 Chhenghour Ly. The README identifies the work as independent and explicitly disclaims Stanford affiliation and endorsement. [License text](../LICENSE)
- **Git review.** The tracked patch updates the README and ignore rules. New Git attributes preserve frozen artifact bytes across line-ending configurations and keep Python source at LF. New files to include are V4 source and tests, the pilot/final/atomic-holdout artifacts, the V4 research report, this audit, and its independent checker. Relative Markdown links and anchors resolved. The tracked diff passed its whitespace check. An explicit check of new files flagged CRLF in five archived CSVs and whitespace on two docstring lines in frozen source. Those bytes are retained for provenance. The audit reviewed the unstaged publication candidate before the owner approved release.

## Release decision

The evidence supports publication as a reproducible study of search ordering for structured real equations. The non-monic failure, template reuse and timing trade-off belong alongside the positive result. The scientific limits do not prevent publication. The owner approved publication with the existing branch history. A future confirmatory study could freeze feature-disjoint train/validation/test templates and include primitive non-monic examples before fitting.
