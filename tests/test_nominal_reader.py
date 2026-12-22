"""No snapshots, profiles, network calls or GPU are needed for this curriculum."""

from random import Random
from types import SimpleNamespace

import pytest

from natlife import nominal_reader as lesson
from natlife import nominal_reader_eval as audit
from natlife import nominal_reader_guard as guard
from natlife import nominal_reader_guard_eval as second_audit
from natlife.growth_language import EDGES, LABELS, QUESTIONS, WIDTH
from natlife.sprout_train import prepare
from natlife.timeline import symbols


def test_exact_offsets_preserve_descriptors_not_owner():
    text, act, offsets, heat = lesson._fill(
        "先别管Z，我把X交给Y了", "绿色钥匙", "阿宁", "我的那把", "钥匙",
        act="carrier", heat=False,
    )
    assert text == "先别管钥匙，我把我的那把绿色钥匙交给阿宁了"
    assert act == "carrier" and not heat
    assert [text[a:b] for a, b in offsets] == ["绿色钥匙", "阿宁"]
    _, _, offsets, _ = lesson._fill("没有问X在哪", "钥匙", "", "我的", "", act="plain")
    assert offsets == [(), ()]


def test_augmentation_is_reproducible_and_has_valid_targets():
    rng = Random(90772)
    rows = [lesson.nominal(rng) for _ in range(1600)]
    repeat = Random(90772)
    assert rows[:15] == [lesson.nominal(repeat) for _ in range(15)]
    assert set(x[1] for x in rows) == {"plain", *EDGES, *QUESTIONS}
    for text, label, offsets, important in rows:
        assert label in LABELS and not any(c in text for c in "XYZ")
        assert 0 < len(tuple(symbols(text))) <= 94
        assert not important or label in EDGES
        assert sum(map(bool, offsets)) == (2 if label in EDGES else int(label != "plain"))
        for index, span in enumerate(offsets):
            if span:
                subject = text[slice(*span)]
                assert 1 <= len(tuple(symbols(subject))) <= WIDTH
                if index == 0:
                    assert "手表" not in subject
    batch = rows[:32]
    ids, _, _, labels, _ = prepare(batch)
    assert labels.shape == (*ids.shape, 2)
    expected = [[len(list(symbols(s[slice(*p)]))) if p else 0 for p in bounds] for s, _, bounds, _ in batch]
    assert labels.sum(dim=1).tolist() == expected


def test_training_calls_parent_with_frozen_addresses(tmp_path, monkeypatch):
    invoked = {}
    monkeypatch.setattr(lesson, "ROOT", tmp_path)
    monkeypatch.setattr(lesson, "train", lambda **kw: invoked.update(kw))
    lesson.run(steps=2)
    assert invoked["stable_addresses"] is True
    assert invoked["base"] == "n1_sprout_clues"
    assert invoked["name"] != invoked["base"]
    assert invoked["data"].sample is lesson.sample
    target = tmp_path / "adapters" / (lesson.NAME + ".pt")
    target.parent.mkdir()
    target.write_bytes(b"existing synthetic test file")
    with pytest.raises(FileExistsError):
        lesson.run(steps=2)


def test_lexical_score_requires_subject_and_runtime_threshold():
    class FixedReader:
        def parse(self, texts):
            return [
                SimpleNamespace(act="where", subject="我的罗盘", value="", confidence=0.95),
                SimpleNamespace(act="where", subject="罗盘", value="", confidence=0.8),
                SimpleNamespace(act="located", subject="罗盘", value="后院", confidence=0.95),
                SimpleNamespace(act="plain", subject="", value="", confidence=0.98),
            ]

    scores = audit._lexical(FixedReader(), [
        ("我的罗盘在哪", "where", "罗盘", ""), ("罗盘在哪里", "where", "罗盘", ""),
        ("罗盘可能在后院", "plain", "", ""), ("假设罗盘在后院", "plain", "", ""),
    ])
    assert scores["exact"] == 1 and scores["role"] == 2
    assert scores["false_writes"] == scores["false_trigger"] == 1


def test_independent_templates_and_nouns():
    training = {w for words in lesson.NOUNS.values() for w in words.split()}
    assert not training.intersection(audit.ITEMS)
    assert set(audit.OTHER) == set(QUESTIONS) - {"where"}
    assert set(audit.WRITE) == set(EDGES)
    assert not any(q in lesson.NEGATIVE.split("|") for q in audit.NON_FACTS)
    assert audit.THRESHOLD == 0.81


def test_holdout_filter_ignores_punctuation_but_keeps_diagnostic(monkeypatch):
    monkeypatch.setattr(audit, "sample", lambda r: ("我 的罗盘在哪？",))
    row = ("我的罗盘在哪", "where", "罗盘", "")
    other = ("我的罗盘放哪", "where", "罗盘", "")
    groups = {"oral": [row, other], "watch_diagnostic": [row]}
    overlap = audit.isolate(groups, {"seed": 5, "steps": 1, "batch": 1})
    assert overlap == {"oral": 1, "watch_diagnostic": 1}
    assert groups == {"oral": [other], "watch_diagnostic": [row]}


def test_guard_contrasts_do_not_write_and_preserve_subject():
    rng = Random(44901)
    counts = {"where": 0, "plain": 0}
    for _ in range(320):
        text, act, (subject, value), hot = guard.contrast(rng)
        counts[act] += 1
        assert not hot and not value
        assert bool(subject) == (act == "where")
        if subject:
            assert text[slice(*subject)]
    assert all(counts.values())
    panels = second_audit.paired()
    assert {k: len(v) for k, v in panels.items()} == {"direct": 256, "embedded": 256, "other": 256}
    assert not set(second_audit.NEW_ITEMS).intersection(audit.ITEMS)
