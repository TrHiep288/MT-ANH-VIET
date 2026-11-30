# Evaluation results

BLEU is corpus SacreBLEU, case-sensitive, tokenize=13a.
Groups keep split, decoding, device, config, data, tokenizer and metric identical.
Standard deviation is the sample std; it is unavailable for one seed.

| Model | Split | Decode | Seeds | BLEU mean | BLEU std | Device | Config |
|---|---|---|---|---:|---:|---|---|
| transformer | test | beam4 | 42 | 28.03 | N/A | NVIDIA GeForce RTX 4050 Laptop GPU | d972eae6265f |
| transformer | test | greedy | 42 | 27.34 | N/A | NVIDIA GeForce RTX 4050 Laptop GPU | e713084cdf8d |

Per-run BLEU, parameter counts, training time and decoding speed: [runs.csv](runs.csv).
