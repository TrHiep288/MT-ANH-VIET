# Evaluation results

BLEU is corpus SacreBLEU, case-sensitive, tokenize=13a.
Groups keep split, decoding, device, config, data, tokenizer and metric identical.
Standard deviation is the sample std; it is unavailable for one seed.

| Model | Split | Decode | Seeds | BLEU mean | BLEU std | Device | Config |
|---|---|---|---|---:|---:|---|---|
| seq2seq | test | beam4 | 42 | 23.00 | N/A | Tesla T4 | efa9e077d7e1 |
| seq2seq | test | greedy | 42 | 21.29 | N/A | Tesla T4 | da0347ffa806 |
| transformer | test | beam4 | 42 | 27.96 | N/A | Tesla T4 | d972eae6265f |
| transformer | test | greedy | 42 | 26.98 | N/A | Tesla T4 | 29e96b54fa43 |
| transformer | test | greedy | 42 | 1.95 | N/A | Tesla T4 | e657dcd2d78c |
| transformer | test | greedy | 42 | 27.30 | N/A | Tesla T4 | e713084cdf8d |

Per-run BLEU, parameter counts, training time and decoding speed: [runs.csv](runs.csv).
