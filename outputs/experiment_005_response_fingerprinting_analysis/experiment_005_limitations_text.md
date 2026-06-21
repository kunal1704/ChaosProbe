# Experiment 005 Limitations Text

Experiment 005 analyzes input embeddings only. It does not evaluate hidden states, generated tokens, downstream tasks, or behavioral model performance.

The experiment includes four small/base models and two broad model families: GPT-style autoregressive models and BERT/RoBERTa-style masked encoders. The prompt set contains 80 neutral prompts and does not test broader domain, language, or task diversity.

No generation evaluation, downstream task evaluation, safety evaluation, robustness evaluation, jailbreak detection, or prompt-injection detection is performed. Random-control dominance was previously rejected by Experiment 004A, so Experiment 005 should not be framed as a chaos-vs-random dominance result.

Euclidean nearest-neighbor behavior is weaker than Pearson and Spearman: Euclidean family accuracy is lower, and RoBERTa's Euclidean nearest neighbor is not BERT in the current full run.
