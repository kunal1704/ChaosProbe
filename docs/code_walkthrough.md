# ChaosProbe Code Walkthrough

## 1. Repository purpose

ChaosProbe is a neurochaos-inspired representation analysis framework for
transformer embeddings. It treats token-level embedding coordinates as values in
the unit interval, derives trajectory-based descriptor tensors, and compares
those tensors against controlled baselines. ChaosProbe does not generate text,
does not modify LLM outputs, and does not make downstream task or safety claims.

## 2. Prompt dataset

Experiment 001 uses `experiments/prompts_001.json`, a static set of 80 neutral
prompts split evenly across factual, reasoning, mathematical, and conversational
categories. The prompts are deterministic fixtures, not generated at runtime,
and they are not adversarial or safety-oriented.

## 3. Embedding extraction

`chaosprobe/embeddings.py` loads supported HuggingFace models (`gpt2` and
`distilgpt2`) and extracts token-level input embeddings with
`model.get_input_embeddings()(input_ids)`. The model is set to evaluation mode,
the extraction runs under `torch.no_grad()`, and the returned embedding matrix
for each prompt has shape `T x D` with dtype `float64`.

## 4. Normalization

`normalize_to_unit_interval()` in `chaosprobe/trajectory.py` maps each embedding
matrix into `[0, 1]`. Global min-max normalization is applied to each
prompt-level token-by-dimension input embedding matrix before Q-B-E descriptor
extraction. Constant matrices map to zeros so downstream descriptor extraction
stays finite.

## 5. Chaotic trajectory generation

`generate_skew_tent_trajectory()` creates the deterministic skew-tent reference
trajectory. Starting from an initial condition and threshold, each next value is
computed by the two-branch skew-tent recurrence. This trajectory is the path
against which normalized embedding coordinates are matched.

## 6. Descriptor extraction

`chaosprobe/descriptors.py` computes the `T x D x 4` descriptor tensor. For each
normalized coordinate, the code finds the first trajectory index within
`epsilon`, takes the path prefix, and computes four channels: TTSS, energy,
time-to-match, and entropy. The descriptor tensor is preserved and is not
averaged back into `D` dimensions.

## 7. Baseline descriptor construction

`chaosprobe/baselines.py` builds comparison descriptor tensors with the same
shape as the ChaosProbe descriptors. The current baselines use a shuffled
trajectory, a seeded random trajectory, Gaussian value perturbations, and uniform
value perturbations. These are reference constructions for representation-level
comparison, not downstream model interventions.

## 8. Representation metrics

`chaosprobe/metrics.py` compares `T x D` matrices. Experiment 001 compares the
normalized original embedding matrix against each descriptor channel using
mean cosine similarity, linear CKA, pairwise distance correlation, neighborhood
preservation, and anisotropy. Metric outputs are plain Python floats for JSON
serialization.

## 9. Experiment 001 pipeline

`experiments/experiment_001_descriptor_baselines.py` runs the non-plotting
pipeline. It loads prompts, extracts embeddings, normalizes each embedding
matrix, generates a skew-tent trajectory, computes ChaosProbe and baseline
descriptors, computes channel-wise metrics, aggregates across prompts, and
writes JSON plus Markdown outputs.

## 10. Statistical analysis pipeline

`experiments/analyze_experiment_001.py` reads `per_prompt_metrics.json` outputs
and performs paired chaos-vs-baseline comparisons across prompts. It computes
mean differences, bootstrap confidence intervals, Wilcoxon signed-rank
p-values, paired Cohen's dz effect sizes, Benjamini-Hochberg FDR-corrected
q-values, and compact primary-result tables. This is representation-level
statistics only.

## 11. Experiment 003A dense Q-B-E geometry sensitivity

`experiments/experiment_003a_dense_qbe_geometry_sensitivity.py` audits whether
ChaosProbe geometry effects persist across a dense grid of Q initial condition,
B threshold, and E epsilon values. It reuses frozen input embeddings,
normalization, skew-tent trajectories, descriptor extraction, shuffled/random
trajectory controls, and representation metrics. The outputs summarize
chaos-minus-control deltas across configurations for representation-level
geometry only. The script supports `--primary-only` to compute only channels 0
and 3 with the primary metrics, `--max-configs` for short debugging runs, and
`--resume` checkpointing via `per_configuration_metrics.json`.

Recommended first meaningful run:
`conda run -n ChaosProbe python experiments/experiment_003a_dense_qbe_geometry_sensitivity.py --models gpt2 distilgpt2 --primary-only --resume --q-step 0.10 --b-step 0.10 --epsilon-step 0.10`

Recommended full sensitivity run:
`conda run -n ChaosProbe python experiments/experiment_003a_dense_qbe_geometry_sensitivity.py --models gpt2 distilgpt2 --primary-only --resume --q-step 0.05 --b-step 0.05 --epsilon-step 0.05`

## 12. Experiment 003B degeneracy audit and regime mapping

`experiments/analyze_experiment_003b_regime_mapping.py` reads Experiment 003A
per-configuration metrics and reconstructs chaos-minus-control deltas for the
primary channels, metrics, and controls. It flags collapsed, boundary, mirrored
extreme, zero-delta, and extreme-delta cases, then reports effects separately
for all configurations and nondegenerate configurations. It also measures
cross-model agreement between GPT-2 and DistilGPT2, summarizes parameter
marginals over Q/B/epsilon, identifies shared favorable nondegenerate regimes,
and writes heatmap-ready CSV files. This analysis is representation-level only.

## 13. Output files

Experiment 001 writes per-model outputs under `outputs/experiment_001/<model>/`:
`config.json`, `sample_tokens.json`, `per_prompt_metrics.json`,
`aggregate_metrics.json`, `descriptor_summaries.json`, and `summary.md`.
Statistical analysis writes per-model outputs under
`outputs/experiment_001_stats/<model>/` plus
`outputs/experiment_001_stats/combined_statistical_comparisons.json`.
Experiment 003A writes per-model outputs under
`outputs/experiment_003a_dense_qbe_geometry_sensitivity/<model>/` plus combined
sensitivity summaries and tables.
Experiment 003B writes degeneracy summaries, cross-model agreement, parameter
marginals, shared-regime summaries, configuration diagnostics, Markdown
summaries, and heatmap-ready CSV files under
`outputs/experiment_003b_regime_mapping/`.

## 14. Experiment 003C focused TTSS confirmation

`experiments/experiment_003c_focused_confirmation.py` is the final focused
parameter-confirmation experiment. It tests only channel 0 (TTSS), only mean
cosine similarity, and only the random-trajectory descriptor control. The fixed
confirmatory grid uses unseen interleaved Q and B values relative to the 003A
0.10-step grid, with 100 configurations per model. The script has
preregistered pass/fail criteria for each model and for cross-model agreement.
Passing leads directly to manuscript preparation; failing ends further
parameter-grid experimentation. It remains representation-level only.

## 15. Experiment 004A random-control seed robustness

`experiments/experiment_004a_random_seed_robustness.py` tests whether the
focused TTSS mean-cosine effect remains stable across ten independently seeded
random-trajectory controls. It reuses saved Experiment 003C ChaosProbe means and
standard deviations, then recomputes only random-control TTSS mean-cosine values
cached by seed, B, and epsilon. It has preregistered seed-level and aggregate
success criteria. If it passes, the final independent CKA/effective-rank
geometry audit is performed; if it fails, the central random-control claim is
narrowed and no further geometry experiments are run.

## 16. Experiment 005 response-surface fingerprinting

`experiments/experiment_005_response_fingerprinting.py` implements the pivot
after Experiment 004A: chaos-vs-random directional dominance is not treated as
the core claim. Instead, Experiment 005 asks whether deterministic Q-B-E
response surfaces behave as model-family fingerprints for frozen input
embeddings. It compares GPT-2/DistilGPT2 against BERT/RoBERTa families using
channels 0 and 3, representation metrics, model signature vectors, nearest
neighbors, and bootstrap family-stability checks. Current claims remain
representation-level only.

## 17. What is not implemented yet

ChaosProbe currently does not implement plotting, additional transformer
families, hidden-state extraction, downstream classifiers, LLM generation, prompt
manipulation, jailbreak tests, prompt-injection tests, robustness claims, or
safety claims. Current results are representation-level only and require further
statistical hygiene before paper writing.
