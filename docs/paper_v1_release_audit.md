# Paper v1 Release Audit

## Scientific scope

This paper branch supports the current paper story:

Deterministic ChaosProbe Q-B-E response surfaces act as representation-level model-family fingerprints for frozen transformer input embeddings.

The branch does not claim:

- downstream task improvement
- generation improvement
- safety improvement
- jailbreak detection
- prompt-injection detection
- robustness to attacks
- that ChaosProbe beats random controls

Experiment 005 should be framed as a deterministic response-surface fingerprinting result. Experiment 004A previously rejected the stronger random-control dominance framing, so that language should not appear in the paper claim.

## Required files for paper branch

### Core package

- `chaosprobe/trajectory.py`
- `chaosprobe/descriptors.py`
- `chaosprobe/metrics.py`
- `chaosprobe/embeddings.py`
- `chaosprobe/baselines.py` only if retained for historical Experiment 001/004A documentation

### Experiments

- `experiments/prompts_001.json`
- `experiments/experiment_005_response_fingerprinting.py`
- `experiments/analyze_experiment_005_response_fingerprinting.py`

### Tests

- `tests/test_trajectory.py`
- `tests/test_descriptors.py`
- `tests/test_metrics.py`
- `tests/test_embeddings.py`
- `tests/test_experiment_005_response_fingerprinting.py`
- `tests/test_analyze_experiment_005_response_fingerprinting.py`

### Docs

- `README.md`
- `docs/code_walkthrough.md`
- `docs/research_v1_status.md`
- `docs/paper_v1_release_audit.md`

### Paper reporting outputs

- `outputs/experiment_005_response_fingerprinting_analysis/experiment_005_key_results_table.md`
- `outputs/experiment_005_response_fingerprinting_analysis/experiment_005_hypothesis_criteria_table.md`
- `outputs/experiment_005_response_fingerprinting_analysis/experiment_005_nearest_neighbor_table.md`
- `outputs/experiment_005_response_fingerprinting_analysis/experiment_005_bootstrap_stability_table.md`
- `outputs/experiment_005_response_fingerprinting_analysis/experiment_005_results_text.md`
- `outputs/experiment_005_response_fingerprinting_analysis/experiment_005_limitations_text.md`
- `outputs/experiment_005_response_fingerprinting_analysis/experiment_005_figure_manifest.md`
- `outputs/experiment_005_response_fingerprinting_analysis/figures/combined_pearson_similarity_heatmap.pdf`
- `outputs/experiment_005_response_fingerprinting_analysis/figures/combined_pearson_similarity_heatmap.png`
- `outputs/experiment_005_response_fingerprinting_analysis/figures/bootstrap_stability_bar.pdf`
- `outputs/experiment_005_response_fingerprinting_analysis/figures/bootstrap_stability_bar.png`
- `outputs/experiment_005_response_fingerprinting_analysis/figures/nearest_neighbor_family_recovery_bar.pdf`
- `outputs/experiment_005_response_fingerprinting_analysis/figures/nearest_neighbor_family_recovery_bar.png`

## Candidate files to remove later

Do not delete these in this audit pass. They are candidates for later cleanup only after preserving history and confirming paper-scope requirements.

- `outputs/experiment_005_response_fingerprinting_smoke/`
- `outputs/experiment_005_response_fingerprinting_smoke_v2/`
- `outputs/experiment_001/`
- `outputs/experiment_001_stats/`
- `outputs/experiment_002_prompt_utility/`
- `outputs/experiment_003a_dense_qbe_geometry_sensitivity/`
- `outputs/experiment_003b_regime_mapping/`
- `outputs/experiment_003c_confirmatory_full_80prompts/`
- `outputs/experiment_004a_random_seed_robustness_full_80prompts/`
- `experiments/experiment_001_descriptor_baselines.py`
- `experiments/analyze_experiment_001.py`
- `experiments/experiment_003a_dense_qbe_geometry_sensitivity.py`
- `experiments/analyze_experiment_003b_regime_mapping.py`
- `experiments/experiment_003c_focused_confirmation.py`
- `experiments/experiment_004a_random_seed_robustness.py`
- `tests/test_experiment_001.py`
- `tests/test_analyze_experiment_001.py`
- `tests/test_experiment_003a_dense_qbe_geometry_sensitivity.py`
- `tests/test_analyze_experiment_003b_regime_mapping.py`
- `tests/test_experiment_003c_focused_confirmation.py`
- `tests/test_experiment_004a_random_seed_robustness.py`
- Generated cache directories such as `__pycache__/`, `.pytest_cache/`, `.codex_pytest_cache/`, and `.codex_pytest_tmp/`

## Branches to preserve before deletion

- `feature/experiment-005-response-fingerprinting`: passed fingerprinting history and current paper branch base
- `feature/experiment-004a-random-seed-robustness`: seed-robustness failure history that motivates the Experiment 005 framing
- `feature/experiment-002-prompt-utility`: prompt-utility history if needed for audit trail
- `main` and `origin/main`: repository integration baseline
- Preserve any unavailable or archived Experiment 001 descriptor-baseline history before deleting local/remote branches
- Preserve any unavailable or archived Experiment 003C focused-confirmation history before deleting local/remote branches

## Reproducibility commands

Full Experiment 005 run:

```powershell
conda run --no-capture-output -n ChaosProbe python experiments\experiment_005_response_fingerprinting.py --models gpt2 distilgpt2 bert-base-uncased roberta-base --max-prompts 0 --max-configs 0 --bootstrap-iterations 200 --resume --output-dir outputs\experiment_005_response_fingerprinting_full_v1 --strict-checkpoint-validation
```

Experiment 005 reporting analysis:

```powershell
conda run --no-capture-output -n ChaosProbe python experiments\analyze_experiment_005_response_fingerprinting.py --input-dir outputs\experiment_005_response_fingerprinting_full_v1 --output-dir outputs\experiment_005_response_fingerprinting_analysis
```

Full test suite:

```powershell
conda run -n ChaosProbe python -m pytest tests --basetemp .codex_pytest_tmp -o cache_dir=.codex_pytest_cache
```

## Preprint readiness checklist

- [x] full Experiment 005 run completed
- [x] checkpoint audit clean
- [x] analysis outputs generated
- [x] figures generated
- [x] tests pass
- [x] README updated
- [x] code walkthrough complete
- [x] limitations documented
- [x] claims aligned with evidence
- [ ] no old random-control dominance language remains

## Cleanup performed

Tags created locally:

- `exp005-response-fingerprinting-passed` at paper branch commit `696a6b4fa78d964683ae1992ebe561b0d334d197`
- `exp004a-seed-robustness-failed` at local branch `feature/experiment-004a-random-seed-robustness` commit `4c901955af95c007aa2c663c2277b5364c853031`

Files/directories removed:

- `chaosprobe/__pycache__/`
- `experiments/__pycache__/`
- `tests/__pycache__/`
- `.codex_pytest_cache/`
- `.codex_pytest_tmp/`
- `outputs/experiment_005_response_fingerprinting_smoke/`
- `outputs/experiment_005_response_fingerprinting_smoke_v2/`
- `outputs/experiment_001/`
- `outputs/experiment_001_stats/`
- `outputs/experiment_002_prompt_utility/`
- `outputs/experiment_003a_dense_qbe_geometry_sensitivity/`
- `outputs/experiment_003b_regime_mapping/`
- `outputs/experiment_003c_confirmatory_full_80prompts/`
- `outputs/experiment_004a_random_seed_robustness_full_80prompts/`

Files moved to archive:

- None. Historical experiment scripts were left in place because the current test suite imports them by path; moving them would require broader test rewrites and would be less safe for this cleanup pass.

Files/directories intentionally retained:

- `outputs/experiment_005_response_fingerprinting_full_v1/`
- `outputs/experiment_005_response_fingerprinting_analysis/`
- `experiments/experiment_005_response_fingerprinting.py`
- `experiments/analyze_experiment_005_response_fingerprinting.py`
- `experiments/prompts_001.json`
- core `chaosprobe/` modules
- current `tests/`
- `README.md`
- `docs/paper_v1_release_audit.md`
- `docs/code_walkthrough.md`
- `docs/research_v1_status.md`
- `scripts/reproduce_experiment_005.ps1`

Branches intentionally not deleted:

- `feature/experiment-005-response-fingerprinting`
- `feature/experiment-004a-random-seed-robustness`
- `feature/experiment-002-prompt-utility`
- `main`
- remote branches

## Remaining cleanup deferred

- `exp003c-focused-confirmation-passed` was not created because no exact local Experiment 003C branch/commit was available.
- `exp001-descriptor-baselines` was not created because no exact local Experiment 001 descriptor-baseline branch/commit was available.
- Historical experiment scripts remain in `experiments/` because tests currently depend on their paths.
- Some generated pytest directories may be recreated by validation commands and can be removed again after test runs if desired.
