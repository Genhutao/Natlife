from random import Random

import torch

from natlife.native_binding import Proposal
from natlife.native_binding_lessons import annotated
from natlife.native_projection import LexicalProjection
from natlife.spoken_fit import SPEC, augment, example, load_data
from natlife.spoken_probe import pair_test
from natlife.timeline import batch_text, decode


def test_rewritten_lesson_slots_decode_to_the_original_entities():
    r = Random(87255)
    data = load_data()
    for group in SPEC:
        for _ in range(64):
            (event, w), (question, q) = example(data, r, group)
            assert len(w) == (2 if group == "route" else 1)
            assert w[0][:3] == q[0][:3]
            assert q[0][3] == "" and w[0][3] and w[0][3] not in question
            for row in ((event, w), (question, q)):
                text, y = annotated(row)
                ids, lengths = batch_text([text])
                assert lengths.item() <= 96
                for slot, (_, key, mod, val) in enumerate(row[1]):
                    for j, term in enumerate((key, mod, val)):
                        i = 3 + slot * 6 + j * 2
                        left, right = y[i : i + 2]
                        if term:
                            assert decode(ids[0, left : right + 1].tolist()) == term
                        else:
                            assert (left, right) == (0, 0)


def test_augmented_pairs_include_retractions_and_no_conversation_input():
    r = Random(551399)
    corpus = load_data()
    for i in range(48):
        batch = augment(corpus, r, i, 918571)
        assert len(batch) == 24
        for j, pair in enumerate(batch[14:16]):
            assert pair[0] == batch[j][0]
            assert pair[1][1] == ()
        for pair in batch[10:14]:
            assert not any(x[1] for x in pair)


class Tiny:
    vocab_size = 256

    @staticmethod
    def encode(x, allow_special):
        return list(x.encode("ascii"))


class Reader:
    def __init__(self, name):
        self.name = name

    def propose(self, s):
        return (
            Proposal(
                "read" if s == "which" else "write",
                "where",
                self.name,
                "",
                "" if s == "which" else s,
                1.0,
            ),
        )


def test_shared_mistake_cannot_earn_full_credit():
    basis = LexicalProjection(Tiny(), 0)
    row = dict(
        category="where",
        question="which",
        subject="z",
        condition="",
        events=["a", "b"],
        answers=["a", "b"],
    )
    with torch.no_grad():
        bad = pair_test(Reader("x"), basis, row, set())
        good = pair_test(Reader("z"), basis, row, set())
    assert bad["exact"] == 2 and bad["both"] == 0 and bad["grounded"] == 0
    assert good["both"] == 1 and good["grounded"] == 2
