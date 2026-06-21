# Experiment 005 Hypothesis Criteria

| Criterion | Required | Observed | Passed |
| --- | --- | --- | --- |
| combined Pearson nearest-neighbor family accuracy | 0.75 | 1 | True |
| combined Spearman nearest-neighbor family accuracy | 0.75 | 1 | True |
| combined Pearson at least one expected mutual pair | True | True | True |
| combined Spearman at least one expected mutual pair | True | True | True |
| bootstrap Pearson within-family > between-family | 0.8 | 1 | True |
| bootstrap Spearman within-family > between-family | 0.8 | 1 | True |
| combined zero-variance dimensions < 20% | 0.2 | 0.075 | True |
| bert-base-uncased collapsed prompt/config/channel cases < 20% | 0.2 | 0.05063 | True |
| distilgpt2 collapsed prompt/config/channel cases < 20% | 0.2 | 0.05281 | True |
| gpt2 collapsed prompt/config/channel cases < 20% | 0.2 | 0.05444 | True |
| roberta-base collapsed prompt/config/channel cases < 20% | 0.2 | 0.05 | True |
