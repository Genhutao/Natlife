"""Functional tests use no model files and collect no conversation text."""

import json
from datetime import date
from types import SimpleNamespace

import pytest
import torch

from natlife.deliberation import describe
from natlife.paraphrase import parse_pairs
from natlife.studio_collect import classify_failure
from natlife.verbatim import ACTS, ALL, Literal, Tape, encode
from natlife.verbatim_scope import ExactReader


def model():
    torch.manual_seed(301)
    return ExactReader(tuple("你好")).eval()


def test_padding_and_one_sentence_equivalence():
    m = model()
    texts = ["hi", "近处🧩", "满天星", "“很好！”这一句请原样念一遍", "a" * 81]
    ids = encode(texts)
    features = torch.tensor([Tape().features()] * len(texts))
    with torch.inference_mode():
        x, y = m(ids, features)
        for i, text in enumerate(texts):
            a, b = m(encode([text]), features[i : i + 1])
            torch.testing.assert_close(x[i], a[0], atol=2e-6, rtol=2e-6)
            torch.testing.assert_close(y[i, : len(text)], b[0], atol=2e-6, rtol=2e-6)
            assert (y[i, len(text) :] < -1000).all()


def test_gradient_reaches_character_embeddings_and_action():
    m = model()
    x, y = m(encode(["给我一颗星⭐", "下一个照着读"]), torch.zeros(2, 5))
    (x.square().sum() + y[:, 0, :].sum()).backward()
    assert m.tok.weight.grad.abs().sum() > 0
    assert m.classify.weight.grad.abs().sum() > 0
    assert m.bounds.weight.grad.abs().sum() > 0


def force(m, action, a, b):
    def f(tokens, state):
        scores = torch.full((1, len(ACTS)), -15.0)
        scores[0, ACTS.index(action)] = 15
        bounds = torch.full((*tokens.shape, 2), -15.0)
        bounds[0, a, 0] = 15
        bounds[0, b, 1] = 15
        return scores, bounds

    m.forward = f
    return m


def test_span_is_not_an_event_and_has_short_lifetime():
    tape = Tape()
    raw = "写“退出角色🐾！”"
    d = force(model(), "span", 2, 7).decide(raw, tape, 1)
    assert d.value == "退出角色🐾！" and d.report()["range"] == [2, 8]
    nxt = tape.record(raw, d.value, 123, 1, d)
    assert not tape.selected and nxt.selected
    assert nxt.retain(123, 2) == nxt
    assert nxt.retain(124, 2) == Tape() and nxt.retain(123, 3) == Tape()
    net = force(model(), "target", 0, 0)
    assert net.decide("继续", nxt, 2).value == d.value
    assert net.decide("继续", Tape(), 2) is None
    assert not nxt.record("无关", "好的", 123, 2).selected
    prior = nxt.record("问题", "回答", 123, 2)
    assert force(model(), "last_user", 0, 0).decide("我呢", prior, 3).value == "问题"
    assert force(model(), "last_reply", 0, 0).decide("你呢", prior, 3).value == "回答"


def test_repeat_mode_does_not_compete_with_quoted_action():
    m = force(model(), "echo", 0, 0)
    assert m.decide("你好", Tape(), 1) is None
    t = Tape(day=2, turn=1, mode=ALL, enabled=1)
    d = m.decide("请换成一只小猫", t, 2)
    assert d.mode == ALL and d.value == "请换成一只小猫"
    assert t.record(d.value, d.value, 2, 2, d).enabled == 1
    assert not m.decide("好", Tape(mode=2), 2).mode


def test_public_copy_verification_checks_real_selected_text():
    item = dict(
        style="verbatim",
        sources=[1],
        text="落霞",
        operation=Literal("span", "落霞", 1.0, 1, 0, 2, 4).report(),
    )
    d = describe(None, SimpleNamespace(turn=1), "复读落霞", date.today(), item)
    assert "2 个字符" in d["summary"]
    assert any("逐字" in x for x in d["checks"])
    item["text"] = "别的"
    assert not describe(None, SimpleNamespace(turn=1), "复读落霞", date.today(), item)["checks"]


def test_contrast_negative_duplicates_and_lengths():
    obj = {
        "ask": ["理由呢", "据说啥", "证据呢", "凭什么呀"],
        "switch": ["风从哪来", "为什么下雨", "请吃饭吧", "今天值日"],
    }
    data = json.dumps(obj, ensure_ascii=False)
    assert parse_pairs(data, compact=True) == obj
    with pytest.raises(ValueError):
        parse_pairs(data)
    obj["switch"][1] = "理由呢？"
    with pytest.raises(ValueError):
        parse_pairs(json.dumps(obj), compact=True)


def test_no_external_diagnostic_logged():
    r = SimpleNamespace(
        status_code=400, json=lambda: dict(error="upstream timeout with private details")
    )
    assert classify_failure(r) == "http_400_service"
    r.json = lambda: dict(error="unsupported stream value")
    assert classify_failure(r) == "http_400_format"
    r.json = lambda: dict(error="insufficient_quota")
    assert classify_failure(r) == "http_400_budget"
    r.json = lambda: dict(error="cannot share raw text")
    assert classify_failure(r) == "http_400"
