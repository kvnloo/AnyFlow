import pytest
import torch

from anyflow.data.sampler import DistributedRangedSampler, DistributedResolutionBatchSampler


class Sized:
    def __init__(self, n, sizes=None):
        self.n, self.sizes = n, sizes

    def __len__(self):
        return self.n

    def get_resolution_buckets(self):
        buckets = {}
        for index, size in enumerate(self.sizes):
            buckets.setdefault(size, []).append(index)
        return buckets


@pytest.mark.parametrize('shuffle,chunk', [(False, None), (True, None), (False, 3)])
@pytest.mark.parametrize('n,world', [(10, 4), (8, 4), (3, 4)])
def test_ranks_cover_dataset(n, world, shuffle, chunk):
    seen = []
    for rank in range(world):
        sampler = DistributedRangedSampler(Sized(n), world, rank, shuffle=shuffle, shuffle_chunk_size=chunk)
        indices = list(sampler)
        assert len(indices) == len(sampler)
        seen += indices
    assert set(seen) == set(range(n))
    assert all(0 <= i < n for i in seen)


@pytest.mark.parametrize('shuffle,chunk', [(False, None), (True, None), (False, 4)])
def test_resume_continues_same_order(shuffle, chunk):
    sampler = DistributedRangedSampler(Sized(20), 2, 1, shuffle=shuffle, shuffle_chunk_size=chunk, seed=3)
    sampler.set_epoch(2)
    full = list(sampler)
    sampler.set_iter_index(4)
    assert list(sampler) == full[4:]


def test_resolution_batches_are_single_resolution_and_resumable():
    sizes = [(480, 832)] * 9 + [(832, 480)] * 8
    dataset = Sized(len(sizes), sizes)
    per_rank = [list(DistributedResolutionBatchSampler(dataset, 4, 2, rank, seed=1)) for rank in range(2)]
    assert len(per_rank[0]) == len(per_rank[1]) == 4  # 2 full global batches per bucket
    for a, b in zip(*per_rank):
        assert len({sizes[i] for i in a + b}) == 1 and not set(a) & set(b)
    sampler = DistributedResolutionBatchSampler(dataset, 4, 2, 0, seed=1)
    sampler.set_iter_index(2 * 2)  # two local batches of 2 samples
    assert list(sampler) == per_rank[0][2:]
    with pytest.raises(ValueError):
        DistributedResolutionBatchSampler(Sized(3, [(1, 1)] * 3), 4, 2, 0)


def test_shuffle_is_seeded():
    a = list(DistributedRangedSampler(Sized(50), 1, 0, shuffle=True, seed=7))
    torch.manual_seed(123)
    b = list(DistributedRangedSampler(Sized(50), 1, 0, shuffle=True, seed=7))
    assert a == b and a != list(range(50))
