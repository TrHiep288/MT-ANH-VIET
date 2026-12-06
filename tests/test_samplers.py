import random

import pytest
from torch.utils.data import DataLoader, Dataset

from src.dataset import collate_batch
from src.samplers import BucketBatchSampler
from src.tokenizer import BOS, EOS, PAD


class ToyTranslationDataset(Dataset):
    """Pairs with specified source and decoder lengths, plus nonsequential IDs."""

    def __init__(self, lengths):
        self.examples = [
            {
                "id": 100 + index * 3,
                "src": [4 + index] * (source_length - 1) + [EOS],
                "tgt": [BOS] + [100 + index] * (target_length - 1) + [EOS],
            }
            for index, (source_length, target_length) in enumerate(lengths)
        ]

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


@pytest.mark.parametrize("size", [0, 1, 7, 8, 9, 23])
@pytest.mark.parametrize("drop_last", [False, True])
def test_coverage_partial_batches_and_length(size, drop_last):
    dataset = ToyTranslationDataset([(i + 1, i % 5 + 1) for i in range(size)])
    sampler = BucketBatchSampler(
        dataset, batch_size=8, bucket_size_multiplier=2, drop_last=drop_last
    )
    batches = list(sampler)
    indices = [index for batch in batches for index in batch]
    assert len(batches) == len(sampler)
    assert len(indices) == len(set(indices))
    assert all(0 <= index < size for index in indices)
    if drop_last:
        assert len(indices) == size // 8 * 8
        assert all(len(batch) == 8 for batch in batches)
    else:
        assert sorted(indices) == list(range(size))
        assert all(1 <= len(batch) <= 8 for batch in batches)


def test_shuffle_replays_by_seed_and_epoch_without_changing_global_rng():
    dataset = ToyTranslationDataset([(i + 1, i % 11 + 1) for i in range(65)])
    sampler = BucketBatchSampler(dataset, 4, bucket_size_multiplier=3, seed=42)
    rng_state = random.getstate()
    epoch_zero = list(sampler)
    assert list(sampler) == epoch_zero
    assert random.getstate() == rng_state

    sampler.set_epoch(1)
    epoch_one = list(sampler)
    assert epoch_one != epoch_zero
    assert list(sampler) == epoch_one
    assert random.getstate() == rng_state

    replay = BucketBatchSampler(dataset, 4, bucket_size_multiplier=3, seed=42)
    replay.set_epoch(1)
    assert list(replay) == epoch_one
    sampler.set_epoch(0)
    assert list(sampler) == epoch_zero


def test_different_seeds_produce_different_batches():
    dataset = ToyTranslationDataset([(i + 1, i % 7 + 1) for i in range(65)])
    first = BucketBatchSampler(dataset, 4, bucket_size_multiplier=3, seed=42)
    second = BucketBatchSampler(dataset, 4, bucket_size_multiplier=3, seed=43)
    assert list(first) != list(second)


def test_unshuffled_evaluation_preserves_original_order():
    dataset = ToyTranslationDataset([(30, 2), (1, 40), (20, 3), (2, 1), (8, 9)])
    sampler = BucketBatchSampler(dataset, 2, shuffle=False)
    assert list(sampler) == [[0, 1], [2, 3], [4]]
    sampler.set_epoch(9)
    assert list(sampler) == [[0, 1], [2, 3], [4]]


@pytest.mark.parametrize("vary_target", [False, True])
def test_length_bucketing_reduces_padding_on_either_language(vary_target):
    lengths = [2, 85, 3, 84, 4, 83, 5, 82, 6, 81, 7, 80]
    pairs = [(4, length) if vary_target else (length, 4) for length in lengths]
    dataset = ToyTranslationDataset(pairs)

    def padding_count(sampler):
        total = 0
        for indices in sampler:
            batch = collate_batch([dataset[index] for index in indices])
            total += int(batch["src_padding_mask"].sum())
            total += int(batch["tgt_out"].eq(PAD).sum())
        return total

    bucketed = BucketBatchSampler(dataset, 3, bucket_size_multiplier=50, seed=42)
    sequential = BucketBatchSampler(dataset, 3, shuffle=False)
    assert padding_count(bucketed) == 12
    assert padding_count(bucketed) < padding_count(sequential)


def test_dataloader_keeps_original_ids_pairs_and_target_shift():
    dataset = ToyTranslationDataset([(9, 2), (2, 12), (5, 4), (1, 8), (3, 3)])
    sampler = BucketBatchSampler(dataset, 2, seed=42)
    loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_batch)
    expected = {example["id"]: example for example in dataset.examples}
    seen_ids = []
    for batch in loader:
        assert batch["src_padding_mask"].equal(batch["src"].eq(PAD))
        for row, original_id in enumerate(batch["ids"].tolist()):
            seen_ids.append(original_id)
            example = expected[original_id]
            source_length = len(example["src"])
            target_length = len(example["tgt"]) - 1
            assert batch["src_lengths"][row].item() == source_length
            assert batch["src"][row, :source_length].tolist() == example["src"]
            assert batch["tgt_in"][row, :target_length].tolist() == example["tgt"][:-1]
            assert batch["tgt_out"][row, :target_length].tolist() == example["tgt"][1:]
    assert sorted(seen_ids) == sorted(expected)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"batch_size": 0},
        {"batch_size": -1},
        {"batch_size": 2.5},
        {"batch_size": True},
        {"bucket_size_multiplier": 0},
        {"seed": -1},
        {"shuffle": "yes"},
        {"drop_last": 1},
    ],
)
def test_invalid_settings_are_rejected(kwargs):
    settings = {"batch_size": 2, **kwargs}
    with pytest.raises(ValueError):
        BucketBatchSampler(ToyTranslationDataset([(2, 2)]), **settings)


@pytest.mark.parametrize("epoch", [-1, 1.5, True])
def test_invalid_epochs_are_rejected(epoch):
    sampler = BucketBatchSampler(ToyTranslationDataset([(2, 2)]), 2)
    with pytest.raises(ValueError, match="epoch"):
        sampler.set_epoch(epoch)


@pytest.mark.parametrize(
    "example",
    [
        {"src": [], "tgt": [BOS, EOS]},
        {"src": [EOS], "tgt": [BOS]},
        {"src": [EOS]},
    ],
)
def test_invalid_examples_are_rejected(example):
    dataset = ToyTranslationDataset([])
    dataset.examples = [example]
    with pytest.raises(ValueError, match="Example 0"):
        BucketBatchSampler(dataset, 2)
