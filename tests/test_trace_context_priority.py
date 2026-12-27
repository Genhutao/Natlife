"""Tests for the conservative preference-arbitration probe."""

import torch

from natlife.occasion_link import load
from natlife.trace_context import TraceBank
from natlife.trace_context_priority import inspect, propose


def test_two_readers_agree_on_three_grounded_events():
    torch.set_num_threads(1)
    bank = TraceBank.from_bank(load(capacity=24, verify=True), reader="n1_trace_context_a")
    diary = None
    lines = (
        "昨天我跟何芳在文化宫吃了炒面。",
        "我上午跟李明在新城吃了豆花。",
        "我下午跟何芳在青山路吃了煎饼。",
    )
    for turn, text in enumerate(lines, 1):
        pair = inspect(bank, text)
        assert pair is not None
        assert pair[0].words == pair[1].words
        result = propose(bank, diary, text, 730015, turn)
        assert result is not None
        diary, reply = result
        assert reply.details["event"] == "record"
        assert reply.sources == (turn,)
        assert diary.rows[-1].turn == turn
        assert tuple(bank.decode(diary.rows[-1].get(k)) for k in ("person", "place", "food")) == pair[0].words[:3]


def test_preference_negation_quote_and_questions_do_not_enter_probe():
    torch.set_num_threads(1)
    bank = TraceBank.from_bank(load(capacity=24, verify=True), reader="n1_trace_context_a")
    lines = (
        "我喜欢吃炒面，上次跟小王吃了炒面",
        "昨天我没跟何芳在文化宫吃炒面。",
        "据说昨天我跟何芳在文化宫吃了炒面。",
        "要是昨天我跟何芳在文化宫吃了炒面就好了。",
        "昨天我跟何芳在文化宫吃了炒面吗？",
    )
    for turn, text in enumerate(lines, 1):
        assert inspect(bank, text) is None
        assert propose(bank, None, text, 730015, turn) is None


def test_unavailable_and_forget_never_call_or_write():
    torch.set_num_threads(1)
    bank = TraceBank.from_bank(load(capacity=24, verify=True), reader="n1_trace_context_a")
    text = "昨天我跟何芳在文化宫吃了炒面。"
    assert propose(bank, None, text, 730015, 1, available=False) is None
    assert propose(bank, None, text, 730015, 1, forget=True) is None

def test_transparent_discourse_filler_keeps_both_event_readers_grounded():
    torch.set_num_threads(1)
    bank = TraceBank.from_bank(load(capacity=24, verify=True), reader="n1_trace_context_a")
    text = "今天中午还是在文化宫跟何芳吃锅贴。"
    pair = inspect(bank, text)
    assert pair is not None
    assert pair[0].words[:3] == ("何芳", "文化宫", "锅贴")
    diary, reply = propose(bank, None, text, 730015, 1)
    assert reply.details["event"] == "record" and reply.sources == (1,)
    assert tuple(bank.decode(diary.rows[-1].get(k)) for k in ("person", "place", "food")) == pair[0].words[:3]
