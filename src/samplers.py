"""Length-aware batches for the shared translation dataset.

The sampler chooses sample indices; ``collate_batch`` still handles padding.
Build it after any agreed training-data filtering, because lengths are cached
once. Call ``set_epoch(epoch)`` before iterating each training epoch.
"""

from collections.abc import Iterator
import random

from torch.utils.data import Dataset, Sampler


def _check_integer(name: str, value: int, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


class BucketBatchSampler(Sampler[list[int]]):
    """Group unpadded source/target examples of similar lengths.

    Each dataset item must contain ``src`` (including EOS) and ``tgt``
    (including BOS and EOS), following ``TranslationDataset``. The length key
    is the larger of source length and decoder sequence length (target minus
    BOS). Vocabulary values and original sample IDs are never modified.

    With ``shuffle=True``, shuffle indices, sort within pools containing
    ``batch_size * bucket_size_multiplier`` samples, then shuffle the batches.
    With ``shuffle=False``, keep the original dataset order without bucketing,
    so the same sampler can also be used safely for ordered evaluation.

    Iteration is reproducible for a fixed seed and epoch and does not change
    Python's global random state. The dataset must remain fixed after creation.
    """

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int,
        bucket_size_multiplier: int = 50,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__()
        for name, value, minimum in (
            ("batch_size", batch_size, 1),
            ("bucket_size_multiplier", bucket_size_multiplier, 1),
            ("seed", seed, 0),
        ):
            _check_integer(name, value, minimum)
        if not isinstance(shuffle, bool) or not isinstance(drop_last, bool):
            raise ValueError("shuffle and drop_last must be booleans")

        self.batch_size = batch_size
        self.bucket_size = batch_size * bucket_size_multiplier
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.epoch = 0

        lengths = []
        for index in range(len(dataset)):
            example = dataset[index]
            try:
                source_length = len(example["src"])
                target_length = len(example["tgt"]) - 1
            except (KeyError, TypeError) as error:
                raise ValueError(
                    f"Example {index} must provide unpadded src and tgt sequences"
                ) from error
            if source_length < 1 or target_length < 1:
                raise ValueError(
                    f"Example {index} needs source EOS and target BOS/EOS"
                )
            lengths.append(max(source_length, target_length))
        self.lengths = tuple(lengths)

    def set_epoch(self, epoch: int) -> None:
        """Select the reproducible shuffle for this epoch (starting at zero)."""
        _check_integer("epoch", epoch, 0)
        self.epoch = epoch

    def __len__(self) -> int:
        size = len(self.lengths)
        if self.drop_last:
            return size // self.batch_size
        return (size + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        indices = list(range(len(self.lengths)))
        if self.shuffle:
            rng.shuffle(indices)

        # Drop before length sorting to avoid systematically dropping long
        # examples. The default keeps every example, including the final batch.
        if self.drop_last:
            usable_size = len(indices) - len(indices) % self.batch_size
            indices = indices[:usable_size]

        if self.shuffle:
            for start in range(0, len(indices), self.bucket_size):
                stop = start + self.bucket_size
                indices[start:stop] = sorted(
                    indices[start:stop], key=self.lengths.__getitem__
                )

        batches = [
            indices[start:start + self.batch_size]
            for start in range(0, len(indices), self.batch_size)
        ]
        if self.shuffle:
            rng.shuffle(batches)
        yield from batches
