"""CPU-only source attribution invariants; no installed model or network needed."""

from dataclasses import fields
from random import Random

import pytest
import torch

from natlife import statement_source as ss
from natlife import statement_source_course as course
from natlife import statement_source_composed as composed
from natlife import statement_source_composed_eval as paired
from natlife import statement_source_metrics as metrics
from natlife import statement_source_train as trainer
from natlife import statement_source_transfer as transfer
from natlife import statement_source_eval as audit


@pytest.fixture(scope="module", autouse=True)
def limit_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(min(2, before))
    yield
    torch.set_num_threads(before)


def nested():
    row = course.Example()
    row.mark("source", "同名")
    row.add("说「")
    row.mark("source", "同名")
    row.add("提到『")
    first = row.emit("belief", "H以为X在P", h="同名", x="折叠扇", p="小站")
    row.close("』")
    row.add("，")
    row.emit("verified", "A核实它在P", a="白某", p="大站", prior=first)
    row.close("」")
    row.add("。")
    return row


def test_unicode_offsets_nested_closures_and_shared_subject():
    row = nested()
    tags = [0, *row.tags, 0]
    spans, scopes = ss._extract(row.text, tags, [1.0] * len(tags))
    first, last = row.claims
    assert len(scopes[first.place[0]+1]) == 2
    assert len(scopes[last.place[0]+1]) == 1
    positions = [s.start for s in spans["source"].values()]
    assert positions == [0, 4] and first.holder[0] > positions[-1]
    assert first.subject == last.subject
    assert first.chain[:1] == last.chain
    assert [s.text for s in spans["place"].values()] == ["小站", "大站"]
    assert ss.encode(["甲🙂乙"]).shape == (1, 5)


def test_training_targets_align_to_distinct_bindings():
    row = nested()
    ids, tags, status, anchors = trainer.targets([row])
    assert ids.shape == tags.shape == status.shape
    assert anchors.shape == (2, 5)
    assert anchors[0, 2] != 0 and anchors[1, 2] == 0
    assert anchors[0, 3] == anchors[1, 3] != 0
    assert anchors[0, 4] == 0 and anchors[1, 4] != 0
    for a, gold in zip(anchors, row.claims, strict=True):
        assert tags[0, a[1]] == ss.BEGIN["place"]
        assert status[0, a[1]] == ss.STATUS.index(gold.status)


def test_clear_action_is_independent_of_punctuation():
    row = course.Example()
    row.mark("source", "同名")
    row.add("捎话")
    row.emit("belief", "H认定X在P", h="青叶", x="物件", p="站台")
    row.separate("后来", reset=True)
    row.emit("verified", "A确认X在P", a="季风", x="物件", p="门口")
    _, scopes = ss._extract(row.text, [0, *row.tags, 0], [0.99] * (len(row.text)+2))
    assert list(map(len, scopes.values())) == [1, 0]


def test_generated_examples_bounded_and_complete():
    r = Random(77561)
    examples = [transfer.draw(r) for _ in range(850)]
    assert any(not ex.claims for ex in examples)
    assert {c.status for ex in examples for c in ex.claims} == set(ss.STATUS[1:])
    assert max(len(c.chain) for ex in examples for c in ex.claims) == course.MAX_DEPTH
    for ex in examples:
        assert len(ex.text) == len(ex.tags)
        for c in ex.claims:
            for role in (*ss.SLOTS, "place"):
                span = getattr(c, role)
                if span:
                    assert 0 <= span[0] < span[1] <= len(ex.text)
                    assert ex.tags[span[0]] == ss.BEGIN[role]
            assert c.subject is not None
            assert all(ex.tags[i] == ss.BEGIN["source"] for i, _ in c.chain)


def test_heads_receive_supervised_gradients_including_nulls():
    model = ss.SourceNet()
    loss, _, count = trainer.objective(model, [nested()], replace=0.0)
    assert torch.isfinite(loss) and count == 2
    loss.backward()
    for head in (model.tags, model.status[-1], model.query, model.key, model.null, model.relative[-1]):
        assert head.weight.grad.abs().sum() > 0
    empty = course.Example()
    empty.add("完全没有事件。")
    l, hits, n = trainer.objective(model, [empty])
    assert n == hits == 0 and torch.isfinite(l)


def test_padding_does_not_change_short_events():
    model = ss.SourceNet().eval()
    a = ss.encode(["字"])
    b = ss.encode(["字", "花" * 83])
    with torch.inference_mode():
        single, batch = model(a), model(b)
    for x, y in zip(single, batch, strict=True):
        torch.testing.assert_close(x[0], y[0, :a.size(1)], atol=2e-5, rtol=2e-5)


def test_model_file_and_raw_only_input(tmp_path):
    path = tmp_path / "copy.pt"
    model = ss.SourceNet()
    with torch.no_grad():
        model.tags.weight.zero_()
        model.tags.bias.zero_()
    trainer.save(model, path, 0.48)
    reader = ss.StatementReader.load(path)
    assert not reader.model.training
    assert reader.parse_many([]) == []
    assert reader.parse_many(["", "他说「某人相信水壶在山下」"]) == [ss.Statement((), (), 0.0)] * 2
    with pytest.raises(TypeError):
        reader.parse({"text": "不应接收元数据", "answer": 1})
    with pytest.raises(TypeError):
        reader.parse_many("不是字符串列表")
    torch.save({"format": -1}, path)
    with pytest.raises(ValueError, match="incompatible"):
        ss.StatementReader.load(path)
    assert "text" not in {f.name for f in fields(ss.Statement)}


def test_metrics_penalize_role_and_truth_confusion():
    ex = course.Example()
    ex.emit("belief", "H以为X在P", h="冬青", x="围巾", p="夜校")
    claim = ex.claims[0]

    def span(bound):
        return ss.Span(ex.text[slice(*bound)], *bound, 0.99)

    wrong = ss.Claim("fact", None, span(claim.subject), span(claim.place), (), 0.99)

    class Mismatched:
        def parse_many(self, texts):
            assert texts == [ex.text]
            return [ss.Statement((), (wrong,), 0.99)]

    counts, _ = metrics.measure(Mismatched(), [ex])
    assert counts["place"] == counts["subject"] == 1
    assert counts["holder"] == counts["claim_exact"] == counts["exact"] == 0
    assert counts["wrong_factual_pair"] == counts["wrong_high_confidence"] == 1


def test_audit_role_swaps_and_depth_are_real():
    samples = audit.cases(repeats=2)
    assert min(audit.DEPTHS) > course.MAX_DEPTH
    for n in audit.DEPTHS:
        for ex in samples["novel_relay_" + str(n)]:
            assert len(ex.claims[0].chain) == n
    a, b = samples["listener_pairs"][:2]
    first, second = a.claims[0], b.claims[0]
    assert a.text[slice(*first.chain[0])] == b.text[slice(*second.holder)]
    assert a.text[slice(*first.holder)] == b.text[slice(*second.chain[0])]
    assert a.text[slice(*first.place)] == b.text[slice(*second.place)]
    for ex in samples["still_quoted"]:
        assert [len(c.chain) for c in ex.claims] == [2, 1]
    for ex in samples["outside_quote"]:
        assert [len(c.chain) for c in ex.claims] == [2, 0]


def test_audit_normalization_keeps_semantic_changes():
    assert audit._normalized("甲说『 A３ 在车站 』。") == audit._normalized("甲说a3在车站")
    assert audit._normalized("甲说不在车站") != audit._normalized("甲说在车站")


def test_composition_curriculum_preserves_character_offsets_and_depth():
    rng = Random(526557)
    rows = [composed.compose(rng) for _ in range(400)]
    assert {0, 1, 2, 3, 4}.issubset({len(row.claims) for row in rows})
    for row in rows:
        assert len(row.tags) == len(row.text)
        for claim in row.claims:
            assert len(claim.chain) <= course.MAX_DEPTH
            for key in ("place", *ss.SLOTS):
                span = getattr(claim, key)
                if span:
                    start, end = span
                    assert 0 <= start < end <= len(row.text)
                    assert row.tags[start] == ss.BEGIN[key]
                    assert all(t == ss.BEGIN[key] + 1 for t in row.tags[start+1:end])


def test_composition_panel_is_new_and_varies_the_middle_subject():
    groups = paired.fresh()
    assert sum(map(len, groups.values())) == 704
    assert len(groups["three"]) == 160
    assert not any(row.claims for row in groups["negatives"])
    for depth in (8, 25):
        assert all(len(e.claims[0].chain) == depth for e in groups[f"long_{depth}"])
    before = {audit._normalized(e.text) for rows in audit.cases().values() for e in rows}
    after = {audit._normalized(e.text) for rows in groups.values() for e in rows}
    assert before.isdisjoint(after)
    changed = []
    for row in groups["three"]:
        assert tuple(c.status for c in row.claims) in paired.SEQUENCES
        x, y, z = (row.text[slice(*c.subject)] for c in row.claims)
        assert x == z
        changed.append(x != y)
        assert len({row.text[slice(*c.place)] for c in row.claims}) == 3
    assert any(changed) and not all(changed)


def test_missing_middle_claim_never_gets_full_credit():
    ex = paired.fresh()["three"][0]

    def span(bound):
        return ss.Span(ex.text[slice(*bound)], *bound, 0.99) if bound else None

    retained = tuple(
        ss.Claim(c.status, span(c.holder), span(c.subject), span(c.place), (), 0.99, span(c.agent))
        for c in ex.claims[::2]
    )

    class Incomplete:
        def parse_many(self, texts):
            assert texts == [ex.text]
            return [ss.Statement((), retained, 0.99)]

    scores, _ = metrics.measure(Incomplete(), [ex])
    assert scores["claim_exact"] == 2
    assert scores["claims"] == 3 and scores["exact"] == 0

