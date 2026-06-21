# Experiment 005 Nearest-Neighbor Family Recovery

| Similarity/distance method | Model | Nearest neighbor | Same family | Value |
| --- | --- | --- | --- | --- |
| pearson | gpt2 | distilgpt2 | True | 0.568 |
| pearson | distilgpt2 | gpt2 | True | 0.568 |
| pearson | bert-base-uncased | roberta-base | True | -0.1621 |
| pearson | roberta-base | bert-base-uncased | True | -0.1621 |
| spearman | gpt2 | distilgpt2 | True | 0.5817 |
| spearman | distilgpt2 | gpt2 | True | 0.5817 |
| spearman | bert-base-uncased | roberta-base | True | -0.1634 |
| spearman | roberta-base | bert-base-uncased | True | -0.1634 |
| cosine | gpt2 | distilgpt2 | True | 0.5388 |
| cosine | distilgpt2 | gpt2 | True | 0.5388 |
| cosine | bert-base-uncased | roberta-base | True | -0.1619 |
| cosine | roberta-base | bert-base-uncased | True | -0.1619 |
| euclidean | gpt2 | distilgpt2 | True | 22.59 |
| euclidean | distilgpt2 | gpt2 | True | 22.59 |
| euclidean | bert-base-uncased | roberta-base | True | 47.05 |
| euclidean | roberta-base | distilgpt2 | False | 41.33 |
