# Evaluation results

BLEU is corpus SacreBLEU, case-sensitive, tokenize=13a.
Groups keep split, decoding, device, config, data, tokenizer and metric identical.
Standard deviation is the sample std; it is unavailable for one seed.

| Model | Split | Decode | Seeds | BLEU mean | BLEU std | Device | Config |
|---|---|---|---|---:|---:|---|---|
| seq2seq | test | beam4 | 42 | 23.05 | N/A | NVIDIA GeForce RTX 4050 Laptop GPU | efa9e077d7e1 |
| seq2seq | test | greedy | 42 | 21.26 | N/A | NVIDIA GeForce RTX 4050 Laptop GPU | da0347ffa806 |
| transformer | test | beam4 | 42 | 28.49 | N/A | NVIDIA GeForce RTX 4050 Laptop GPU | d972eae6265f |
| transformer | test | greedy | 42 | 27.89 | N/A | NVIDIA GeForce RTX 4050 Laptop GPU | e713084cdf8d |

Per-run BLEU, parameter counts, training time and decoding speed: [runs.csv](runs.csv).
