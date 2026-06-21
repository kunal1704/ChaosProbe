# Experiment 005 Results Text

Experiment 005 evaluated deterministic Q-B-E response signatures for representation-level model-family fingerprinting using frozen input embeddings. Across four models and 80 neutral prompts, the preregistered fingerprinting hypothesis passed: `True`.

Pearson and Spearman nearest-neighbor analyses both recovered the expected GPT-2/DistilGPT2 and BERT/RoBERTa family pairs, with nearest-neighbor family accuracies of 1 and 1, respectively. The bootstrap analysis indicated that within-family similarity exceeded between-family similarity in 1 of Pearson resamples and 1 of Spearman resamples, stable across 200 bootstrap resamples.

The Euclidean result was weaker: nearest-neighbor family accuracy was 0.75, and RoBERTa's Euclidean nearest neighbor was not BERT. Additionally, BERT/RoBERTa Pearson and Spearman similarity values may be negative, but they remain the nearest within-family relation relative to cross-family alternatives. Therefore, the appropriate claim is relative family recovery, not uniformly positive same-family similarity.

These are representation-level findings on frozen input embeddings only; they do not imply downstream task, generation, safety, jailbreak, prompt-injection, or robustness improvements. Experiment 005 should not be framed as evidence that ChaosProbe beats random controls, because random-control dominance was previously rejected by Experiment 004A.
