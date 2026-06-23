<# 
Reproduce Experiment 005 paper-branch artifacts.

This script is intentionally non-destructive. It does not delete existing
outputs. The full experiment command uses --resume and strict checkpoint
validation so completed compatible checkpoints can be reused safely.
#>

$ErrorActionPreference = "Stop"

# 1. Run the full Experiment 005 response-surface fingerprinting pipeline.
Write-Host "Running full Experiment 005 response fingerprinting..."
conda run --no-capture-output -n ChaosProbe `
    python experiments\experiment_005_response_fingerprinting.py `
    --models gpt2 distilgpt2 bert-base-uncased roberta-base `
    --max-prompts 0 `
    --max-configs 0 `
    --bootstrap-iterations 200 `
    --resume `
    --output-dir outputs\experiment_005_response_fingerprinting_full_v1 `
    --strict-checkpoint-validation

# 2. Generate paper-ready Experiment 005 tables, text, CSV matrices, and figures.
Write-Host "Generating Experiment 005 paper reporting analysis..."
conda run --no-capture-output -n ChaosProbe `
    python experiments\analyze_experiment_005_response_fingerprinting.py `
    --input-dir outputs\experiment_005_response_fingerprinting_full_v1 `
    --output-dir outputs\experiment_005_response_fingerprinting_analysis

# 3. Run the full repository test suite.
Write-Host "Running test suite..."
conda run --no-capture-output -n ChaosProbe `
    python -m pytest tests --basetemp .codex_pytest_tmp -o cache_dir=.codex_pytest_cache
