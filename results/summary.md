# Evaluation results

BLEU is corpus SacreBLEU, case-sensitive, tokenize=13a.
Groups keep split, decoding, device, config, data, tokenizer and metric identical.
Standard deviation is the sample std; it is unavailable for one seed.

| Model | Split | Decode | Seeds | BLEU mean | BLEU std | Device | Config |
|---|---|---|---|---:|---:|---|---|
| seq2seq | test | greedy | 42 | 21.28 | N/A | CPU | 9ac8248f10a6 |
| transformer | test | beam4 | 42, 123, 999 | 27.96 | 0.06 | NVIDIA GeForce RTX 4050 Laptop GPU | d972eae6265f |
| transformer | test | greedy | 42 | 26.65 | N/A | NVIDIA GeForce RTX 4050 Laptop GPU | 29e96b54fa43 |
| transformer | test | greedy | 42 | 1.96 | N/A | NVIDIA GeForce RTX 4050 Laptop GPU | e657dcd2d78c |
| transformer | test | greedy | 42, 123, 999 | 26.93 | 0.05 | NVIDIA GeForce RTX 4050 Laptop GPU | e713084cdf8d |

Per-run BLEU, parameter counts, training time and decoding speed: [runs.csv](runs.csv).
