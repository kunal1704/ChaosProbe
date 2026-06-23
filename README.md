# ChaosProbe

ChaosProbe is a deterministic neurochaos-inspired response-surface analysis framework for frozen transformer input embeddings.

## Current paper claim

ChaosProbe provides a deterministic neurochaos-inspired response-surface analysis framework for frozen transformer input embeddings. In the current study, Q-B-E response signatures recover broad model-family structure across GPT-style autoregressive models and BERT/RoBERTa-style masked encoders.

The current paper branch supports this representation-level claim:

- deterministic Q-B-E response surfaces act as model-family fingerprints;
- the analysis is performed on frozen token-level input embeddings;
- Pearson and Spearman response-signature comparisons recover the expected GPT-2/DistilGPT2 and BERT/RoBERTa family relations in Experiment 005.

## What is not claimed

ChaosProbe does not claim:

- downstream task improvement;
- generation improvement;
- reasoning improvement;
- safety improvement;
- jailbreak detection;
- prompt-injection detection;
- robustness to attacks;
- that ChaosProbe beats random controls.

Experiment 004A rejected the stronger random-control dominance framing, so Experiment 005 should be described as deterministic response-surface fingerprinting rather than chaos-vs-random superiority.

## Repository structure

- `chaosprobe/`: core trajectory, descriptor, embedding, baseline, and representation-metric utilities.
- `experiments/`: experiment entry points and prompt fixtures.
- `tests/`: pytest coverage for core utilities, experiments, and reporting analysis.
- `docs/`: methodology notes, code walkthrough, research status, and paper release audit.
- `outputs/experiment_005_response_fingerprinting_analysis/`: paper-ready Experiment 005 tables, text summaries, CSV matrices, and figures.
- `scripts/reproduce_experiment_005.ps1`: Windows/Conda reproduction script for Experiment 005 and its reporting analysis.

## Installation

Create the Conda environment:

```powershell
conda env create -f environment.yml
```

Activate it:

```powershell
conda activate ChaosProbe
```

## Reproducibility commands

Full Experiment 005 run:

```powershell
conda run --no-capture-output -n ChaosProbe python experiments\experiment_005_response_fingerprinting.py --models gpt2 distilgpt2 bert-base-uncased roberta-base --max-prompts 0 --max-configs 0 --bootstrap-iterations 200 --resume --output-dir outputs\experiment_005_response_fingerprinting_full_v1 --strict-checkpoint-validation
```

Generate paper reporting artifacts:

```powershell
conda run --no-capture-output -n ChaosProbe python experiments\analyze_experiment_005_response_fingerprinting.py --input-dir outputs\experiment_005_response_fingerprinting_full_v1 --output-dir outputs\experiment_005_response_fingerprinting_analysis
```

Run tests:

```powershell
conda run -n ChaosProbe python -m pytest tests --basetemp .codex_pytest_tmp -o cache_dir=.codex_pytest_cache
```

Or run the PowerShell helper:

```powershell
.\scripts\reproduce_experiment_005.ps1
```

## Experiment 005 result summary

Experiment 005 used:

- 4 models: `gpt2`, `distilgpt2`, `bert-base-uncased`, `roberta-base`;
- 80 neutral prompts;
- 100 Q-B-E configurations;
- descriptor channels 0 and 3;
- metrics: `mean_cosine_similarity`, `linear_cka`, `anisotropy_channel`, `effective_rank_channel`;
- 800 expected checkpoint keys, all completed in the full run.

Key full-run summary:

- overall preregistered fingerprinting hypothesis: passed;
- Pearson nearest-neighbor family accuracy: `1.0`;
- Spearman nearest-neighbor family accuracy: `1.0`;
- bootstrap Pearson within-family > between-family fraction: `1.0`;
- bootstrap Spearman within-family > between-family fraction: `1.0`;
- zero-variance fraction: `0.075`;
- maximum collapsed-case fraction: `0.0544375`;
- Euclidean nearest-neighbor behavior is weaker: family accuracy is `0.75`, and RoBERTa's Euclidean nearest neighbor is not BERT.

## Limitations

The current study is limited to frozen input embeddings, four small/base models, two broad model families, and 80 neutral prompts. It does not evaluate hidden states, generated outputs, downstream tasks, safety behavior, jailbreak behavior, prompt-injection behavior, or robustness to attacks.

