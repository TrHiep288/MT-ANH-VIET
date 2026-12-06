# Evaluation results

BLEU is corpus SacreBLEU, case-sensitive, tokenize=13a.
Groups keep split, decoding, device, config, data, tokenizer and metric identical.
Standard deviation is the sample std; it is unavailable for one seed.

| Model | Split | Decode | Seeds | BLEU mean | BLEU std | Device | Config |
|---|---|---|---|---:|---:|---|---|
| seq2seq | dev | greedy | 42 | 19.36 | N/A | Tesla T4 | 9ac8248f10a6 |
| seq2seq | test | greedy | 42 | 21.28 | N/A | CPU | 9ac8248f10a6 |

Per-run BLEU, parameter counts, training time and decoding speed: [runs.csv](runs.csv).
