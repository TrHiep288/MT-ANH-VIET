"""One shared BPE and vocabulary, fitted on English + Vietnamese train only."""
import io
from collections import Counter
from pathlib import Path
from importlib.metadata import version

from subword_nmt.apply_bpe import BPE
from subword_nmt.learn_bpe import learn_bpe

from src.data import normalize, read_json, read_lines, sha256, verify_manifest, write_json, write_lines

SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]
PAD, UNK, BOS, EOS = range(4)


def unmerge(text):
    text = text.replace("@@ ", "")
    return text[:-2] if text.endswith("@@") else text


def train_bpe(data_dir, merges=8000):
    if merges < 1:
        raise ValueError("merges must be positive")
    data_dir = Path(data_dir)
    data_hash = verify_manifest(data_dir)
    out = data_dir / "bpe"
    out.mkdir(parents=True, exist_ok=True)
    train_lines = [line for lang in ("en", "vi")
                   for line in read_lines(data_dir / "processed" / f"train.{lang}")]
    if not train_lines:
        raise ValueError("Cannot learn BPE from empty training data")
    if any(token in SPECIAL_TOKENS for line in train_lines for token in line.split()):
        raise ValueError("Training text contains reserved special tokens")
    with (out / "codes.bpe").open("w", encoding="utf-8", newline="\n") as codes:
        learn_bpe(io.StringIO("\n".join(train_lines) + "\n"), codes, num_symbols=merges,
                  min_frequency=2, num_workers=1)
    with (out / "codes.bpe").open(encoding="utf-8") as codes:
        bpe = BPE(codes)
    counts = Counter(token for line in train_lines for token in bpe.process_line(line).split())
    vocab = SPECIAL_TOKENS + sorted(counts, key=lambda token: (-counts[token], token))
    write_json(out / "vocab.json", vocab)
    stats = {}
    for split in ("train", "dev", "test"):
        stats[split] = {}
        for lang in ("en", "vi"):
            encoded = [bpe.process_line(line) for line in read_lines(data_dir / "processed" / f"{split}.{lang}")]
            write_lines(out / f"{split}.{lang}", encoded)
            tokens = [t for line in encoded for t in line.split()]
            stats[split][lang] = {"tokens": len(tokens), "unknown_tokens": sum(t not in counts for t in tokens)}
    metadata = {"schema_version": 1, "algorithm": "subword-nmt BPE", "version": version("subword-nmt"),
                "requested_merges": merges, "learned_merges": len(read_lines(out / "codes.bpe")) - 1,
                "training_splits": ["train.en", "train.vi"], "data_manifest_sha256": data_hash,
                "vocab_size": len(vocab), "special_ids": dict(zip(SPECIAL_TOKENS, range(4))),
                "files": {p.name: sha256(p) for p in sorted(out.iterdir())
                          if p.name in {"codes.bpe", "vocab.json"} or p.suffix in {".en", ".vi"}},
                "token_statistics": stats}
    write_json(out / "metadata.json", metadata)
    return metadata


class SharedTokenizer:
    pad_id, unk_id, bos_id, eos_id = PAD, UNK, BOS, EOS

    def __init__(self, directory):
        directory = Path(directory)
        self.metadata = read_json(directory / "metadata.json")
        for name in ("codes.bpe", "vocab.json"):
            if sha256(directory / name) != self.metadata["files"][name]:
                raise ValueError(f"Tokenizer checksum mismatch: {name}")
        self.tokens = read_json(directory / "vocab.json")
        if self.tokens[:4] != SPECIAL_TOKENS or len(set(self.tokens)) != len(self.tokens):
            raise ValueError("Invalid vocabulary")
        self.token_to_id = {token: i for i, token in enumerate(self.tokens)}
        with (directory / "codes.bpe").open(encoding="utf-8") as codes:
            self.bpe = BPE(codes)

    def __len__(self):
        return len(self.tokens)

    def tokenize(self, text):
        return self.bpe.process_line(normalize(text)).split()

    def encode(self, text, add_bos=False, add_eos=True):
        tokens = self.tokenize(text)
        # A literal special token in text is unknown, never a control ID.
        ids = [self.token_to_id.get(t, UNK) if t not in SPECIAL_TOKENS else UNK for t in tokens]
        return ([BOS] if add_bos else []) + ids + ([EOS] if add_eos else [])

    def decode(self, ids):
        tokens = []
        for index in ids:
            index = int(index)
            if index == EOS:
                break
            if index in (PAD, BOS):
                continue
            if not 0 <= index < len(self.tokens):
                raise ValueError(f"Token ID outside vocabulary: {index}")
            tokens.append(self.tokens[index])
        return unmerge(" ".join(tokens))


def _load_sentencepiece():
    try:
        import sentencepiece as spm
    except ImportError as exc:
        raise ImportError(
            "sentencepiece is required for SentencePieceTokenizer; install with `pip install sentencepiece`"
        ) from exc
    return spm


def _train_lines(data_dir):
    lines = [line for lang in ("en", "vi")
             for line in read_lines(Path(data_dir) / "processed" / f"train.{lang}")]
    if not lines:
        raise ValueError("Cannot train tokenizer from empty training data")
    if any(token in SPECIAL_TOKENS for line in lines for token in line.split()):
        raise ValueError("Training text contains reserved special tokens")
    return lines


def train_sentencepiece(data_dir, vocab_size=8360, model_type="unigram", output_dir=None):
    """Learn a shared SentencePiece model on English + Vietnamese train only."""
    if vocab_size <= len(SPECIAL_TOKENS):
        raise ValueError("vocab_size must be greater than the number of special tokens")
    if model_type not in ("unigram", "bpe"):
        raise ValueError("model_type must be 'unigram' or 'bpe'")
    spm = _load_sentencepiece()
    data_dir = Path(data_dir)
    data_hash = verify_manifest(data_dir)
    out = Path(output_dir) if output_dir is not None else data_dir / "spm"
    out.mkdir(parents=True, exist_ok=True)
    train_lines = _train_lines(data_dir)

    model_buffer = io.BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(train_lines),
        model_writer=model_buffer,
        vocab_size=vocab_size,
        model_type=model_type,
        character_coverage=1.0,
        normalization_rule_name="identity",
        split_by_whitespace=True,
        pad_id=PAD,
        unk_id=UNK,
        bos_id=BOS,
        eos_id=EOS,
        pad_piece="<pad>",
        unk_piece="<unk>",
        bos_piece="<bos>",
        eos_piece="<eos>",
        unk_surface="<unk>",
        hard_vocab_limit=False,
        num_threads=1,
        input_sentence_size=0,
        shuffle_input_sentence=False,
    )
    model_bytes = model_buffer.getvalue()
    (out / "spm.model").write_bytes(model_bytes)

    sp = spm.SentencePieceProcessor()
    sp.load_from_serialized_proto(model_bytes)
    vocab = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
    if vocab[:4] != SPECIAL_TOKENS:
        raise ValueError(f"Unexpected SentencePiece special tokens: {vocab[:4]}")
    write_json(out / "vocab.json", vocab)

    stats = {}
    for split in ("train", "dev", "test"):
        stats[split] = {}
        for lang in ("en", "vi"):
            encoded_lines = []
            total_tokens = 0
            unknown_tokens = 0
            for line in read_lines(data_dir / "processed" / f"{split}.{lang}"):
                pieces = sp.encode_as_pieces(line)
                ids = sp.encode_as_ids(line)
                encoded_lines.append(" ".join(pieces))
                total_tokens += len(ids)
                unknown_tokens += sum(i == UNK for i in ids)
            write_lines(out / f"{split}.{lang}", encoded_lines)
            stats[split][lang] = {"tokens": total_tokens, "unknown_tokens": unknown_tokens}

    metadata = {
        "schema_version": 1,
        "tokenizer_type": "sentencepiece",
        "algorithm": f"sentencepiece {model_type}",
        "model_type": model_type,
        "version": version("sentencepiece"),
        "requested_vocab_size": vocab_size,
        "character_coverage": 1.0,
        "normalization_rule_name": "identity",
        "training_splits": ["train.en", "train.vi"],
        "data_manifest_sha256": data_hash,
        "vocab_size": len(vocab),
        "special_ids": dict(zip(SPECIAL_TOKENS, range(4))),
        "files": {
            p.name: sha256(p)
            for p in sorted(out.iterdir())
            if p.name in {"spm.model", "vocab.json"} or p.suffix in {".en", ".vi"}
        },
        "token_statistics": stats,
    }
    write_json(out / "metadata.json", metadata)
    return metadata


class SentencePieceTokenizer:
    pad_id, unk_id, bos_id, eos_id = PAD, UNK, BOS, EOS

    def __init__(self, directory):
        spm = _load_sentencepiece()
        directory = Path(directory)
        self.metadata = read_json(directory / "metadata.json")
        for name in ("spm.model", "vocab.json"):
            if sha256(directory / name) != self.metadata["files"][name]:
                raise ValueError(f"Tokenizer checksum mismatch: {name}")
        self.tokens = read_json(directory / "vocab.json")
        if self.tokens[:4] != SPECIAL_TOKENS or len(set(self.tokens)) != len(self.tokens):
            raise ValueError("Invalid vocabulary")
        self.token_to_id = {token: i for i, token in enumerate(self.tokens)}
        self.sp = spm.SentencePieceProcessor()
        self.sp.load_from_serialized_proto((directory / "spm.model").read_bytes())
        if self.sp.get_piece_size() != len(self.tokens):
            raise ValueError("SentencePiece model size mismatch with vocab.json")

    def __len__(self):
        return len(self.tokens)

    def tokenize(self, text):
        return list(self.sp.encode_as_pieces(normalize(text)))

    def encode(self, text, add_bos=False, add_eos=True):
        cleaned = normalize(text)
        if not cleaned:
            ids = []
        else:
            ids = [UNK if idx in (PAD, BOS, EOS) else int(idx)
                   for idx in self.sp.encode_as_ids(cleaned)]
        return ([BOS] if add_bos else []) + ids + ([EOS] if add_eos else [])

    def decode(self, ids):
        filtered = []
        for index in ids:
            index = int(index)
            if index == EOS:
                break
            if index in (PAD, BOS):
                continue
            if not 0 <= index < len(self.tokens):
                raise ValueError(f"Token ID outside vocabulary: {index}")
            filtered.append(index)
        if not filtered:
            return ""
        return normalize(self.sp.decode_ids(filtered))


def train_word_tokenizer(data_dir, vocab_size=8360, min_frequency=2, output_dir=None):
    """Build a shared whitespace word-level vocabulary on English + Vietnamese train only."""
    if vocab_size is not None and vocab_size <= len(SPECIAL_TOKENS):
        raise ValueError("vocab_size must be greater than the number of special tokens")
    if min_frequency < 1:
        raise ValueError("min_frequency must be at least 1")
    data_dir = Path(data_dir)
    data_hash = verify_manifest(data_dir)
    out = Path(output_dir) if output_dir is not None else data_dir / "word"
    out.mkdir(parents=True, exist_ok=True)
    train_lines = _train_lines(data_dir)

    counts = Counter(token for line in train_lines for token in line.split())
    eligible = [token for token, freq in counts.items() if freq >= min_frequency]
    ordered = sorted(eligible, key=lambda token: (-counts[token], token))
    if vocab_size is not None:
        ordered = ordered[: vocab_size - len(SPECIAL_TOKENS)]
    vocab = SPECIAL_TOKENS + ordered
    vocab_set = set(ordered)
    write_json(out / "vocab.json", vocab)

    stats = {}
    for split in ("train", "dev", "test"):
        stats[split] = {}
        for lang in ("en", "vi"):
            encoded_lines = []
            total_tokens = 0
            unknown_tokens = 0
            for line in read_lines(data_dir / "processed" / f"{split}.{lang}"):
                words = line.split()
                mapped = [w if w in vocab_set else "<unk>" for w in words]
                encoded_lines.append(" ".join(mapped))
                total_tokens += len(words)
                unknown_tokens += sum(w not in vocab_set for w in words)
            write_lines(out / f"{split}.{lang}", encoded_lines)
            stats[split][lang] = {"tokens": total_tokens, "unknown_tokens": unknown_tokens}

    metadata = {
        "schema_version": 1,
        "tokenizer_type": "word",
        "algorithm": "whitespace word-level",
        "version": "1",
        "requested_vocab_size": vocab_size,
        "min_frequency": min_frequency,
        "total_train_types": len(counts),
        "training_splits": ["train.en", "train.vi"],
        "data_manifest_sha256": data_hash,
        "vocab_size": len(vocab),
        "special_ids": dict(zip(SPECIAL_TOKENS, range(4))),
        "files": {
            p.name: sha256(p)
            for p in sorted(out.iterdir())
            if p.name == "vocab.json" or p.suffix in {".en", ".vi"}
        },
        "token_statistics": stats,
    }
    write_json(out / "metadata.json", metadata)
    return metadata


class WordTokenizer:
    pad_id, unk_id, bos_id, eos_id = PAD, UNK, BOS, EOS

    def __init__(self, directory):
        directory = Path(directory)
        self.metadata = read_json(directory / "metadata.json")
        if sha256(directory / "vocab.json") != self.metadata["files"]["vocab.json"]:
            raise ValueError("Tokenizer checksum mismatch: vocab.json")
        self.tokens = read_json(directory / "vocab.json")
        if self.tokens[:4] != SPECIAL_TOKENS or len(set(self.tokens)) != len(self.tokens):
            raise ValueError("Invalid vocabulary")
        self.token_to_id = {token: i for i, token in enumerate(self.tokens)}

    def __len__(self):
        return len(self.tokens)

    def tokenize(self, text):
        return normalize(text).split()

    def encode(self, text, add_bos=False, add_eos=True):
        tokens = self.tokenize(text)
        ids = [self.token_to_id.get(t, UNK) if t not in SPECIAL_TOKENS else UNK for t in tokens]
        return ([BOS] if add_bos else []) + ids + ([EOS] if add_eos else [])

    def decode(self, ids):
        tokens = []
        for index in ids:
            index = int(index)
            if index == EOS:
                break
            if index in (PAD, BOS):
                continue
            if not 0 <= index < len(self.tokens):
                raise ValueError(f"Token ID outside vocabulary: {index}")
            tokens.append(self.tokens[index])
        return " ".join(tokens)


TOKENIZER_SUBDIRS = {
    "bpe": "bpe",
    "sentencepiece": "spm",
    "spm": "spm",
    "word": "word",
}


def resolve_tokenizer_dir(data_dir, config=None, tokenizer_dir=None):
    """Resolve tokenizer directory from explicit CLI path or config['tokenizer'] (default: bpe)."""
    if tokenizer_dir is not None:
        return Path(tokenizer_dir)
    tok_type = "bpe"
    if isinstance(config, dict) and config.get("tokenizer") is not None:
        tok_type = str(config["tokenizer"]).strip().lower()
    if tok_type not in TOKENIZER_SUBDIRS:
        raise ValueError(f"Unsupported tokenizer in config: {tok_type}")
    return Path(data_dir) / TOKENIZER_SUBDIRS[tok_type]


def load_tokenizer(directory):
    """Load BPE, SentencePiece, or Word-level tokenizer based on metadata.json."""
    directory = Path(directory)
    metadata = read_json(directory / "metadata.json")
    tokenizer_type = metadata.get("tokenizer_type")
    if tokenizer_type is None:
        algorithm = str(metadata.get("algorithm", "")).lower()
        if "sentencepiece" in algorithm:
            tokenizer_type = "sentencepiece"
        elif "bpe" in algorithm or "subword" in algorithm:
            tokenizer_type = "bpe"
        elif "word-level" in algorithm or algorithm == "word":
            tokenizer_type = "word"
        else:
            tokenizer_type = "bpe"
    if tokenizer_type == "bpe":
        return SharedTokenizer(directory)
    if tokenizer_type == "sentencepiece":
        return SentencePieceTokenizer(directory)
    if tokenizer_type == "word":
        return WordTokenizer(directory)
    raise ValueError(f"Unsupported tokenizer_type: {tokenizer_type}")
