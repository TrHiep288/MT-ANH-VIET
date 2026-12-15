"""Train shared BPE, SentencePiece (Unigram), and Word-level tokenizers on train split only."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import ROOT, read_json, write_json
from src.tokenizer import train_bpe, train_sentencepiece, train_word_tokenizer


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--merges", type=int, default=8000, help="Number of BPE merge operations")
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=None,
        help="Target vocab size for SentencePiece & Word-level (defaults to BPE vocab_size, 8360 on IWSLT'15)",
    )
    parser.add_argument("--spm-model-type", choices=("unigram", "bpe"), default="unigram")
    parser.add_argument("--word-min-freq", type=int, default=2)
    parser.add_argument(
        "--only",
        nargs="+",
        choices=("bpe", "spm", "word"),
        default=["bpe", "spm", "word"],
        help="Subset of tokenizers to train",
    )
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    targets = set(args.only)
    args.reports_dir.mkdir(parents=True, exist_ok=True)

    bpe_vocab_size = None
    if "bpe" in targets:
        bpe_meta = train_bpe(args.data_dir, merges=args.merges)
        write_json(args.reports_dir / "bpe_statistics.json", bpe_meta)
        bpe_vocab_size = bpe_meta["vocab_size"]
        print(f"BPE complete: {bpe_meta['learned_merges']} merges, {bpe_vocab_size} tokens")
    elif (args.data_dir / "bpe/metadata.json").is_file():
        bpe_vocab_size = read_json(args.data_dir / "bpe/metadata.json")["vocab_size"]

    vocab_size = args.vocab_size or bpe_vocab_size or 8360

    if "spm" in targets:
        spm_meta = train_sentencepiece(
            args.data_dir,
            vocab_size=vocab_size,
            model_type=args.spm_model_type,
        )
        write_json(args.reports_dir / "spm_statistics.json", spm_meta)
        print(f"SentencePiece ({args.spm_model_type}) complete: {spm_meta['vocab_size']} tokens")

    if "word" in targets:
        word_meta = train_word_tokenizer(
            args.data_dir,
            vocab_size=vocab_size,
            min_frequency=args.word_min_freq,
        )
        write_json(args.reports_dir / "word_statistics.json", word_meta)
        print(
            f"Word-level complete: {word_meta['vocab_size']} tokens "
            f"(from {word_meta['total_train_types']:,} unique train types)"
        )


if __name__ == "__main__":
    main()
