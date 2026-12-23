from unittest.mock import patch

import pytest
import torch

from natlife.lexical_fit import permute
from natlife.lexical_reader import LexicalReader, lookup
from natlife.lexical_teacher import affinity, index
from natlife.path_binder import PathBinder
from natlife.timeline import batch_text


def vocab():
    words = ("叶", "子", "黄", "茶", "叶子", "茶叶", "茶叶子", "叶子黄")
    ids = sorted(index(w) for w in words)
    return torch.tensor(ids), dict(zip(ids, range(1, len(ids) + 1), strict=True))


def test_overlapping_windows_and_document_edges():
    keys, pos = vocab()
    batch = batch_text(["茶叶子黄", "叶", "白"])[0]
    refs = lookup(keys, batch)
    assert refs.shape == (3, 6, 6)
    assert refs[0, 2].tolist() == [
        pos[index(w)] if w else 0 for w in ("叶", "茶叶", "叶子", None, "茶叶子", "叶子黄")
    ]
    assert refs[0, 3].tolist() == [
        pos[index(w)] if w else 0 for w in ("子", "叶子", None, "茶叶子", "叶子黄", None)
    ]
    assert refs[1, 1].tolist() == [pos[index("叶")], 0, 0, 0, 0, 0]
    assert torch.count_nonzero(refs[1]) == 1
    assert not refs[2].any()
    assert not refs[:, 0].any()
    assert not refs[0, -1].any()
    with pytest.raises(ValueError):
        lookup(keys, torch.zeros(2, 2))


def test_affinity_only_retains_normalized_concept_coordinates():
    terms = ["树", "高", "林", "桥", "溪"]
    vectors = torch.randn(5, 21, generator=torch.Generator().manual_seed(7369))
    keys, table = affinity(terms, vectors, groups=["树 林", "高 桥", "溪 林"])
    assert keys.tolist() == sorted(index(w) for w in terms)
    assert table.shape == (len(terms) + 1, 3)
    assert not table[0].any()
    torch.testing.assert_close(table[1:].norm(dim=1), torch.ones(len(terms)))
    with pytest.raises(ValueError):
        affinity(terms, vectors, groups=["溪 清"])


def test_permutation_preserves_length_class_and_rng():
    keys, _ = vocab()
    src = torch.arange(len(keys) + 1).view(-1, 1)
    state = torch.get_rng_state()
    dst = src.clone()
    permute(dst, keys, 983)
    assert torch.equal(torch.get_rng_state(), state)
    assert not torch.equal(dst, src)
    assert dst[0] == 0
    for n in (1, 2, 3):
        take = ((keys >= 32768 ** (n - 1)) & (keys < 32768**n)).nonzero().flatten() + 1
        assert sorted(dst[take].flatten().tolist()) == take.tolist()


def test_initialization_and_precomputed_indices_are_neutral():
    keys, _ = vocab()
    table = torch.randn(len(keys) + 1, 6)
    table[0].zero_()
    net = LexicalReader(keys, table).eval()
    base = PathBinder().eval()
    result = net.load_state_dict(base.state_dict(), strict=False)
    assert set(result.missing_keys) == {"features", "lexicon", "lexical.weight"}
    ids = batch_text(["叶子黄了", "茶叶"])[0]
    with torch.no_grad():
        reference = base(ids)
        original = net(ids)
        for ref, x in zip(reference, original, strict=True):
            torch.testing.assert_close(ref, x)
        net.lexical.weight.normal_()
        encoded = lookup(keys, ids)
        expected = net(ids)
        with patch(
            "natlife.lexical_reader.lookup", side_effect=AssertionError("unexpected repeated indexing")
        ):
            actual = net(ids, encoded)
        for ref, x in zip(expected, actual, strict=True):
            torch.testing.assert_close(ref, x)
        assert not torch.allclose(reference[0], actual[0])
    assert not any(k in ("lexicon", "features") for k, _ in net.named_parameters())
