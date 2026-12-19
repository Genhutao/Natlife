"""Round 6 tests: A2 expert hot-set pager and hierarchical FFN integration."""

from __future__ import annotations

import pytest
import torch

from natlife.hierarchical import (
    NatlifeHierarchicalSparseConfig, NatlifeHierarchicalSparseFFN,
)
from natlife.paging import ExpertPager
from natlife.sparse_core import Expert


def hcfg():
    return NatlifeHierarchicalSparseConfig(
        d_model=32, expert_hidden=48, shared_hidden=32,
        top_k=2, num_experts=8, num_groups=4, group_size=4, top_groups=1,
    )


def test_pager_lru_eviction_and_disk_cold_store(tmp_path):
    pager = ExpertPager(max_hot=2, cold_dir=tmp_path)
    for i in range(3):
        torch.manual_seed(i)
        expert = Expert(32, 48)
        pager.register(i, expert.state_dict())
    assert pager.cold_ids == [0, 1, 2]
    r1 = pager.ensure_hot([0, 1])
    assert r1["hot"] == [0, 1] and pager.hot_ids == [0, 1]
    r2 = pager.ensure_hot([1])  # hit, no load
    assert r2["loaded"] == [] and pager.hits == 1
    r3 = pager.ensure_hot([2])  # evicts LRU (0)
    assert r3["evicted"] == [0] and pager.hot_ids == [1, 2]
    assert pager.stats()["loads"] == 3 and pager.stats()["evictions"] == 1
    with pytest.raises(KeyError):
        pager.get(0)
    # A fresh pager with the same cold_dir can reload from disk.
    pager2 = ExpertPager(max_hot=1, cold_dir=tmp_path)
    r4 = pager2.ensure_hot([0])
    assert r4["loaded"] == [0] and pager2.disk_loads == 1
    state = pager2.get(0)
    assert set(state.keys()) == {"w1.weight", "w1.bias", "w2.weight", "w2.bias"}


def test_pager_more_requests_than_hot_capacity():
    pager = ExpertPager(max_hot=2)
    for i in range(3):
        pager.register(i, Expert(32, 48).state_dict())
    res = pager.ensure_hot([0, 1, 2])
    assert res["loaded"] == [0, 1, 2]
    assert res["evicted"] == [0]
    assert pager.hot_ids == [1, 2]
    assert len(pager.hot_ids) <= pager.max_hot


def test_hierarchical_ffn_pager_keeps_selected_experts_hot_and_matches_unpaged(tmp_path):
    torch.manual_seed(0)
    pager = ExpertPager(max_hot=2, cold_dir=tmp_path)
    paged = NatlifeHierarchicalSparseFFN(hcfg(), pager=pager).eval()
    plain = NatlifeHierarchicalSparseFFN(hcfg()).eval()
    plain.load_state_dict(paged.state_dict())
    x = torch.randn(2, 6, 32)
    with torch.no_grad():
        out_paged, _ = paged(x)
        out_plain, _ = plain(x)
    assert torch.allclose(out_paged, out_plain, atol=1e-7, rtol=1e-6)
    assert paged.last_pager is not None
    assert set(paged.last_active_experts) <= set(pager.hot_ids)
    assert len(pager.hot_ids) <= pager.max_hot
    assert pager.stats()["loads"] >= 2
    # Another input / forward still matches and keeps the hot set bounded.
    torch.manual_seed(3)
    x2 = torch.randn(2, 4, 32)
    with torch.no_grad():
        o1, _ = paged(x2)
        o2, _ = plain(x2)
    assert torch.allclose(o1, o2, atol=1e-7, rtol=1e-6)
    assert set(paged.last_active_experts) <= set(pager.hot_ids)
    assert len(pager.hot_ids) <= 2
    # Growth registers the new inert expert in the cold store.
    n0 = pager.stats()["cold_count"]
    paged.add_expert(zero_output=True)
    assert pager.stats()["cold_count"] == n0 + 1
