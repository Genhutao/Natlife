from itertools import islice
from random import Random

import torch

from natlife.utterance_scope import LIMIT, ScopeNet
from natlife.utterance_transfer import bundle, stream
from natlife.utterance_transfer_audit import extra
from natlife.utterance_transfer_fit import data, extend


def test_transfer_only_adds_embeddings():
    with torch.random.fork_rng():
        torch.manual_seed(8172)
        base = ScopeNet("带 你好吗？").eval()
        current = extend(base, "带你出门学习").eval()
        assert current.vocab.startswith(base.vocab)
        assert len(current.ids) == len(set(current.vocab))
        for char, index in base.ids.items():
            assert current.ids[char] == index
        texts = ["你好", "？", "带 你", "好吗？"]
        assert torch.equal(base.encode(texts), current.encode(texts))
        with torch.no_grad():
            for a, b in zip(base(base.encode(texts)), current(current.encode(texts)), strict=True):
                assert torch.equal(a, b)


def test_contrast_does_not_mutate_its_core():
    r = Random(1108)
    for _ in range(140):
        direct, material, mixed = bundle(r)
        assert direct.shape == "whole"
        assert direct.text in material.text
        assert not material.spans
        assert mixed.text.startswith(material.text)
        assert mixed.spans[0][0] >= len(material.text)
        assert mixed.spans[0][1] == len(mixed.text)


def test_transfer_replay_and_alignment():
    a = list(islice(stream(92), 250))
    assert a == list(islice(stream(92), 250))
    for block in islice(data(52, 8), 12):
        assert len(block) == 8
        assert list(map(lambda ex: len(ex.text), block)) == sorted(len(ex.text) for ex in block)
        for ex in block:
            assert 0 < len(ex.text) <= LIMIT
            _, tags, _, _ = ex.labels()
            assert len(tags) == len(ex.text)
            assert sum(bool(t) for t in tags) == sum(end - start for start, end, _ in ex.spans)


def test_authored_test_has_true_pairs_and_no_duplicate_inputs():
    cases = extra()
    assert len(cases) == len({row.text for row in cases}) == 75
    for key in range(32):
        direct, material = [row for row in cases if row.pair == key]
        assert direct.text in material.text
        assert direct.spans and not material.spans
