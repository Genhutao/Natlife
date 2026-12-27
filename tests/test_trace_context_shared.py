"""Verify the shared reader's label boundary, held-out isolation and state effects."""

from collections import Counter
from hashlib import sha256
from random import Random
from types import SimpleNamespace

import torch

from natlife.occasion_model import WORDS
from natlife.occasion_verify_fit import signature
from natlife.occasion_verify_model import Verifier, encode
from natlife.trace_context_reader import ContextReader
from natlife.trace_context_shared import LABELS, SharedReader
from natlife.trace_context_shared_cases import WORDS as HELD
from natlife.trace_context_shared_cases import suite
from natlife.trace_context_shared_eval import prediction
from natlife.trace_context_shared_fit import batch, exclusions
from natlife.trace_context_shared_lessons import labels, sample


def test_lexical_span_mask_and_defer():
    raw = "我和<person>白苏</>到<place>青石巷</>吃了<food>冰糖银耳羹</>，觉得<feeling>开心</>。"
    text, record, spans = labels(raw, 3)
    assert record[:2] == (3, 0) and record[5:] == (1, 1, 1, 0, 1)
    assert len(spans) == len(text) and [
        ch for ch, x in zip(text, spans, strict=True) if x == 3
    ] == list("冰糖银耳羹")
    same, decline, mask = labels(raw)
    assert text == same and not any(decline) and not any(mask)
    diary = SimpleNamespace(
        shared_reader=SimpleNamespace(read=lambda text: SimpleNamespace(action="query"))
    )
    assert prediction(diary, text) is None


def test_no_world_entities_or_utterances_in_training_batches():
    words, rejected = exclusions()
    assert set(HELD).issubset(words)
    assert all(signature(row.line) in rejected for row in suite())
    digests = []
    for _ in range(2):
        seen = set()
        h = sha256()
        counts = Counter()
        rng = Random(63993799)
        for _ in range(5):
            x, y, spans = batch(rng, 72, seen, rejected, words, h, counts)
            assert x.shape == spans.shape
            assert y.shape == (len(x), 5 + len(WORDS))
        assert not seen.intersection(rejected)
        assert len(seen) > 350
        digests.append(h.hexdigest())
    assert digests[0] == digests[1]


def test_shared_heads_have_independent_presence_bits_and_tags():
    original = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        model = SharedReader(ContextReader(Verifier())).eval()
        ids = encode(["我坐公交车。", "今天我中午跟齐光去完美园吃过小馄饨。"])
        with torch.inference_mode():
            *parts, flags, masks = model(ids)
        assert [p.shape[1] for p in parts] == list(map(len, LABELS))
        assert flags.shape == (2, len(WORDS))
        assert masks.shape == (2, ids.size(1), len(WORDS) + 1)
        assert model.read("隔" * 100) is None
    finally:
        torch.set_num_threads(original)


def test_generator_all_positive_values_are_contiguous_and_ordered():
    r = Random(889013)
    kinds = Counter()
    for _ in range(2500):
        text, frame, spans = sample(r)
        kinds[frame[0]] += 1
        assert len(spans) == len(text)
        for k, present in enumerate(frame[5:], 1):
            positions = [i for i, x in enumerate(spans) if x == k]
            assert bool(positions) == bool(present)
            if present:
                assert positions == list(range(positions[0], positions[-1] + 1))
    assert set(kinds) == {0, 1, 2, 3}
