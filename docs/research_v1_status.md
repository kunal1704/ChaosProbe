# ChaosProbe Research V1 Status

## Current research question

Are ChaosProbe trajectory descriptor tensors distinguishable from baseline
descriptor constructions when applied to frozen transformer input embeddings?

## What has been implemented

- Core skew-tent trajectory generation and unit-interval normalization.
- Descriptor extraction into preserved `T x D x 4` tensors.
- HuggingFace input embedding extraction for GPT-2 and DistilGPT2.
- Four descriptor baselines: shuffled trajectory, random trajectory, Gaussian
  value perturbation, and uniform value perturbation.
- Representation metrics and an Experiment 001 non-plotting pipeline.
- Paired statistical analysis with bootstrap confidence intervals, Wilcoxon
  signed-rank p-values, and paired effect sizes.
- Benjamini-Hochberg FDR correction for Experiment 001 statistical comparisons.
- Compact primary-result and top-effect Markdown tables for local review.
- Experiment 003A as a dense Q-B-E geometry sensitivity audit that tests whether
  Experiment 001 geometry effects persist across a parameter grid while keeping
  trajectory length and normalization fixed.
- Experiment 003A runtime controls: primary-only metric mode, max-config
  debugging slices, and resume/checkpoint support.
- Experiment 003B as a degeneracy audit of Experiment 003A outputs that
  separates all-configuration effects from nondegenerate effects, measures
  cross-model agreement, and identifies shared favorable Q-B-E regions.
- Experiment 003C as the final focused parameter-confirmation experiment. It
  tests only TTSS mean cosine similarity against the random-trajectory control
  on unseen interleaved Q-B-E values with preregistered pass/fail criteria.
- Experiment 004A as the final random-baseline confirmation experiment. It tests
  the confirmed TTSS effect across ten random-control seeds while reusing saved
  ChaosProbe results and recomputing only random controls.
- Experiment 005 as the response-surface fingerprinting pivot. It tests whether
  deterministic Q-B-E response surfaces from frozen input embeddings act as
  model-family fingerprints.

## What has been tested

The repository includes pytest coverage for trajectory generation,
normalization, descriptor extraction, HuggingFace API validation, baselines,
metrics, Experiment 001 helpers, and statistical-analysis helpers. Tests use
deterministic NumPy fixtures where possible and avoid requiring model downloads
for unit coverage.

## What results exist so far

Experiment 001 has generated representation-level outputs for GPT-2 and
DistilGPT2 in the local ignored `outputs/` directory. Statistical summaries have
also been generated locally. FDR-corrected statistical comparisons and compact
paper-ready tables are generated locally when the analysis script is run. These
outputs are useful for review, but they are not committed because generated
experiment outputs remain gitignored.

## Current strongest finding

The current local summaries show large paired differences for several
chaos-vs-baseline comparisons, especially anisotropy-related descriptor-channel
metrics against shuffled and random trajectory baselines. This should be treated
as preliminary representation-level evidence, not as a finalized scientific
claim.

## Current caveats

- FDR correction is implemented, but the statistical plan still needs human
  review before paper writing.
- The current metrics are representation-level and do not evaluate downstream
  task performance.
- The current code does not test safety, robustness, jailbreak behavior, or
  prompt-injection behavior.
- The current code does not make generation, downstream, safety, jailbreak, or
  robustness claims.
- Experiment 003A focuses on representation-level metrics only and does not make
  downstream, generation, safety, jailbreak, prompt-injection, or
  robustness-to-attack claims.
- Recommended Experiment 003A runs are `--primary-only --resume` with 0.10 grid
  steps for an intermediate pass and 0.05 grid steps for a fuller sensitivity
  pass.
- Experiment 003B remains representation-level only and does not evaluate
  downstream tasks, generation quality, safety, jailbreak behavior,
  prompt-injection behavior, or robustness to attacks.
- If Experiment 003C passes, the next step is manuscript preparation. If it
  fails, further parameter-grid experimentation should stop.
- Experiment 004A has preregistered seed-level and aggregate success criteria.
  The completed analysis showed the original seed-robust random-control
  dominance hypothesis does not hold, so the project pivots away from claiming
  chaos-vs-random dominance.
- Current Experiment 005 claims remain representation-level only: the question is
  whether deterministic chaotic response signatures recover broad model-family
  structure.
- Only input embeddings are analyzed; hidden-state layers are not implemented.
- The prompt set is small and neutral, designed for a first controlled pass.

## Next required steps before paper writing

- Decide which metrics are primary before interpreting results.
- Review the declared primary metrics: anisotropy_channel and
  mean_cosine_similarity.
- Re-run experiments with fixed environment metadata and archived outputs.
- Review prompt coverage and model coverage before expanding claims.
- Write a results section only after statistical hygiene and reproducibility
  checks are complete.
