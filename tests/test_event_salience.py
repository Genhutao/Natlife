"""Offline tests for evidence selection. No local checkpoint is required."""

from collections import Counter
import random

import pytest
import torch

from natlife import event_salience as es
from natlife import event_salience_eval as audit
from natlife import event_salience_train as training
from natlife import event_salience_train_v2 as second


@pytest.fixture(scope="module", autouse=True)
def cpu_limit():
    old = torch.get_num_threads()
    torch.set_num_threads(min(2, old))
    yield
    torch.set_num_threads(old)


@pytest.fixture
def selector():
    # Tied scores exercise the stable order across transient blocks.
    net = es.EventNet()
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
    return es.EventSelector(net, {}, threshold=0.4)


def test_streaming_rows_and_chronology(selector):
    consumed = []

    def rows():
        for i in range(275):
            consumed.append(i)
            yield "" if i % 3 == 0 else f"第{i}件"

    memory = selector.remember(rows())
    assert len(consumed) == 275
    assert memory.indices == tuple(i for i in consumed if i % 3)[:es.MEMORY]
    assert memory.lines == tuple(f"第{i}件" for i in memory.indices)
    assert selector.recall(memory, ["找哪件？"], budget=3) == [1, 2, 4]
    assert selector.recall(memory, ["找哪件？", "之前呢？"]) == [1, 2, 4, 5, 7]
    assert selector.select(memory.lines, ["后来呢？"], budget=0) == []
    assert selector.select([], ["后来呢？"]) == []


def test_no_oracle_records_or_floating_queries(selector):
    with pytest.raises(TypeError):
        selector.select([{"text": "不要元数据"}], ["旧址？"])
    with pytest.raises(TypeError):
        selector.select(["一件"], [{"q": "在哪", "sources": [0]}])
    with pytest.raises(TypeError):
        selector.select("一段话", ["在哪？"])
    with pytest.raises(TypeError):
        selector.select(["一件"], "在哪？")
    for prefix in ([], ["问题", "  "]):
        with pytest.raises(ValueError):
            selector.select(["一件"], prefix)
    with pytest.raises(ValueError):
        selector.select(["一件"], ["在哪里？"], budget=-1)


def test_previous_question_carries_multi_hop_anchor():
    lines = ["鲜红玩偶进蓝木箱", "蓝木箱入紫铁柜", "紫铁柜交给大雄",
             "大雄去了西客站", "风铃放在市场"]
    no_context = es._links(lines, ["后来呢？"], {})
    linked = es._links(lines, ["鲜红玩偶在哪里？", "后来呢？"], {})
    assert not any(row[-1] for row in no_context)
    assert linked[0][-1] > 0 and linked[3][-1] > 0
    assert linked[1][-3] > 0 and linked[2][-3] == 0
    assert linked[3][-2] == 0 and linked[4][-1] == 0


def test_no_forced_answer_or_persistent_history(selector, monkeypatch):
    selector.threshold = 0.9
    monkeypatch.setattr(es, "_default", lambda: selector)
    assert es.select(["没有关键事件"], ["到哪？"]) == []
    assert set(vars(selector)) == {"net", "common", "threshold"}


def test_training_masks_and_sources():
    rng = random.Random(72)
    data = [training._example(0, rng), second.example(21, rng)]
    packed, links, labels, keep, mask = training._batch(data, training._frequency(data))
    assert packed[1].numel() == 2 * (es.MEMORY + 6) + 1
    assert links.shape == (2, 3, es.MEMORY, 15)
    assert sorted(labels[0].sum(-1).tolist()) == [3, 4, 4]
    assert labels[1].sum() == 3
    assert not (labels.bool() & ~mask[:, None]).any()
    assert not (labels.bool() & ~keep[:, None].bool()).any()


def test_training_round_trip_and_module_api(tmp_path, monkeypatch):
    path = tmp_path / "weights.pt"
    training.train(scenes=4, epochs=1, path=path)
    learned = es.EventSelector.load(path)
    assert not learned.net.training
    assert next(learned.net.parameters()).device.type == "cpu"
    rows = ["小陶把铃铛交给黎雪", "黎雪随后搬到了云南"]
    qs = ["那个铃铛呢？", "它归谁保管？"]
    monkeypatch.setattr(es, "_default", lambda: learned)
    out = es.select(iter(rows), qs)
    assert out == learned.recall(learned.remember(rows), qs)
    assert out == sorted(set(out)) and set(out) <= {0, 1}


def test_counts_include_empty_predictions_and_gram_baseline_budget():
    c = Counter()
    audit._accumulate(c, [], {0, 1}, [2, 4, 6], 12, None)
    audit._accumulate(c, [0, 2], {0}, [2, 4, 6], 12, None)
    result = audit._report(c)
    assert result["hits"] == 1 and result["exact"] == 0
    assert result["missed"] == 2 and result["distractors"] == 1
    assert result["false_share"] == 0.5
    assert result["false_positive_rate"] == round(1 / 3, 6)
    assert result["chars_removed"] == round(16 / 24, 6)


def test_interleaving_remaps_sources_without_changing_turn_order():
    lines, rows = audit._interleave(
        {"lines": ["一", "二", "三"]}, {"lines": ["甲", "乙", "丙"]}, random.Random(4)
    )
    assert [lines[i] for i in rows] == ["一", "二", "三"]
    assert [s for i, s in enumerate(lines) if i not in rows] == ["甲", "乙", "丙"]
