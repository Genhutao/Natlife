"""Two source readers share a proof, never a previous output string."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from natlife.claims_dynamics import Evidence
from natlife.place_order import OrderedLens, OrderedView
from natlife.place_runtime import PlaceLedger
from natlife.place_survey import Survey, SurveyLens, remember
from natlife.quantity_net import code
from natlife.statement_source_spatial import batches


def selected(mode="nearest"):
    key = ("thing", "胶带", "position")

    def claim(n, value, chain):
        return Evidence(key, value, "report", n, 23, "", chain)

    rows = (
        claim(1, "工坊", ("赵东", "汪任")),
        claim(2, "工坊", ("穆明", "汪任")),
        claim(3, "工坊", ("姚哲", "卢岚")),
        claim(4, "厂房", ("郑全", "王安")),
    )
    ledger = PlaceLedger(rows, key, 5, 4, 23, rows)
    reading = SimpleNamespace(
        committed=False, sources=(1,), action=mode,
        status="closest" if mode == "nearest" else "source",
    )
    return remember(ledger, reading)


def expert(state):
    attach, voice = Mock(), Mock()
    attach.select.return_value = {
        "via": state.rows, "mind": (), "unconfirmed": state.rows,
        "negative": (), "direct": (), "possible": (),
    }
    voice.utter.side_effect = lambda k, v, **kw: kw["K"] or k
    return Survey(Mock(), Mock(), Mock(), attach, voice)


def test_subtract_an_attributed_speaker_not_just_a_turn_or_whole_object():
    view = OrderedView("nearest", order="remaining")
    for act, refs, spoken in (("nearest", (3,), "卢岚"), ("outer", (2, 3), "穆明、姚哲")):
        state = selected(act)
        service = expert(state)
        with patch("natlife.place_survey.judge", return_value=(SimpleNamespace(strength=1, status="report"),)):
            after, answer = service.step(state, "后续提问", 6, 23, view=view)
        assert answer.text == spoken and tuple(answer.sources) == refs
        assert not answer.committed and after.rows == state.rows
        assert not getattr(after, "selection", None)
        assert state.selection.sources == (1,) and state.pointed == 5


def test_no_proof_without_a_recent_selection_and_matching_proposition():
    v = OrderedView("nearest", order="remaining")
    state = selected()
    e = expert(state)
    for turn, day, view, ablate in (
        (6, 24, v, ""), (7, 23, v, ""), (6, 23, v, "memory"), (6, 23, v, "focus"),
        (6, 23, replace(v, location="厂房"), ""), (6, 23, replace(v, entity="纸杯"), ""),
    ):
        assert e.step(state, "再问", turn, day, view=view, without=ablate) == (state, None)
    e.attach.select.assert_not_called()


def test_pretraining_activations_and_source_offsets():
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.manual_seed(29385)
        parent = OrderedLens().eval()
        student = SurveyLens.start(parent).eval()
        ids = code(["传话的人是谁呀", "人来了没有？"])
        for i, (x, y) in enumerate(zip(parent(*ids), student(*ids), strict=True)):
            torch.testing.assert_close(x, y[:, :-1] if i == 3 else y)
    stream = batches(4917, 20)
    for _ in range(240):
        rows = next(stream)
        assert len(rows) == 20
        for row in rows:
            assert len(row.text) == len(row.tags)
            for claim in row.claims:
                assert all(0 <= a < b <= len(row.text) for a, b in (*claim.chain, claim.place))
