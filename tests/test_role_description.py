"""A fictional performance has its own bounded, immutable addresses."""

from pathlib import Path
from random import Random

import pytest
import torch

from natlife.role_description import ADAPTER, Part, RoleDescription, Scene, advance
from natlife.role_description_data import sample, scripts
from natlife.role_description_eval import WEB


def test_argument_provenance_and_swaps():
    initial = advance(
        None, "cast", dict(role="画家", alias="星北", peer="模特", trait="慢热", tone="reserved"), 21, 4
    )
    swapped = advance(initial, "swap", {}, 21, 5)
    assert swapped.selection == 5
    assert swapped.actor == initial.peer
    assert swapped.peer == initial.actor
    assert initial.actor.alias == "星北" and not swapped.actor.alias
    other = advance(swapped, "cast", dict(role="船长"), 21, 7)
    assert not other.peer and other.actor.turn == 7
    previous = advance(other, "previous", {}, 21, 8)
    assert previous.actor == Part("模特", 4)
    assert previous.alternative == Part("船长", 7)
    assert not previous.actor.alias
    assert previous.valid(21, 9) and not previous.valid(22, 9)
    assert not previous.valid(21, 8) and not previous.valid(21, 19)


def test_no_phantom_characters():
    prior = Scene(1, 1, Part("同行", 1))
    assert not advance(prior, "swap", {}, 1, 2)
    assert not advance(prior, "previous", {}, 1, 2)
    assert not advance(prior, "cast", dict(trait="文静"), 1, 2)
    assert not advance(None, "act", dict(action="起身"), 1, 1)


def test_training_addresses_and_speech_operands():
    rng = Random(84)
    for _ in range(1500):
        row = sample(rng)
        for a, b in zip(row.positions[::2], row.positions[1::2]):
            assert (a == b == 0) or 0 < a <= b <= len(row.text)
    for (event, peer, tone, alias, _), text in scripts():
        assert ("A" in text) == (event in ("join", "act"))
        assert not ("T" in text and tone == "none")
        assert not ("P" in text and not peer)
        assert not ("N" in text and not alias)


@pytest.fixture(scope="module")
def model():
    name = ADAPTER + "_g"
    path = Path(__file__).resolve().parents[1] / "natlife" / "adapters" / (name + ".pt")
    if not path.exists():
        pytest.skip("optional N1 role description weights not installed")
    torch.set_num_threads(1)
    return RoleDescription.load(name)


def test_isolated_replay(model):
    _, start = model.scene(WEB, None, 21, 7, 0)
    assert start.state.actor.role == "同桌"
    assert start.state.actor.trait == "很欣赏我"
    assert not start.state.actor.alias and "我叫" not in start.text
    _, invite = model.scene("明天一起去排练好吗", start.state, 21, 8, 1)
    assert invite.event == "join" and "排练" in invite.text and invite.sources == (7, 8)
    _, stop = model.scene("别演了", invite.state, 21, 9, 0)
    assert stop.event == "exit" and not stop.state
    assert model.scene("明天一起去排练好吗", None, 21, 8, 1)[1] is None
    assert model.scene("明天一起去排练好吗", start.state, 22, 8, 1)[1] is None
    assert model.scene(WEB, None, 21, 7, 0, "cat")[1].release


def test_reassignment_provenance(model):
    _, initial = model.scene("现在我演客人，你演旅店老板", None, 1, 1, 1)
    _, swapped = model.scene("换一下角色吧", initial.state, 1, 2, 2)
    _, reply = model.scene("我的角色是什么", swapped.state, 1, 3, 0)
    assert reply.state.actor.role == "客人" and reply.state.peer.role == "旅店老板"
    assert reply.sources == (1, 2, 3)
    assert reply.report()["selection_source"] == 2


def test_addresses_cannot_share_a_character():
    from natlife.role_description import FIELDS, segments

    logits = torch.full((11, 2 * len(FIELDS)), -8.0)
    logits[0, :] = 0.0
    i = FIELDS.index("alternative") * 2
    logits[1, i] = logits[3, i + 1] = 9.0
    logits[1, 0] = 7.0
    logits[7, 0] = 6.0
    logits[9, 1] = 7.0
    chosen = segments(logits)
    assert chosen == {"alternative": (1, 3), "role": (7, 9)}
    assert segments(torch.zeros_like(logits)) == {}


def test_same_words_different_stage_supervision():
    from natlife.role_description_data import counterfactual

    r = Random(943)
    kinds = set()
    for _ in range(200):
        off, alone, pair = counterfactual(r)
        assert off.text == alone.text == pair.text
        assert off.kind == "pass" and not off.flags[0]
        assert alone.flags[:2] == (True, False)
        assert pair.flags[:2] == (True, True)
        assert alone.kind == ("pass" if pair.kind == "partner" else pair.kind)
        kinds.add(pair.kind)
    assert {"who", "partner", "company", "alias", "personality"} <= kinds


def test_intervention_identity_and_exit(model):
    _, start = model.scene("我当主编，你演摄影师", None, 9, 1, 0)
    assert start.state.actor.role == "摄影师" and start.state.peer.role == "主编"
    _, swap = model.scene("我们互换角色吧", start.state, 9, 3, 0)
    assert swap.state.actor.role == "主编" and swap.state.peer.role == "摄影师"
    _, self_question = model.scene("那你现在是什么身份", swap.state, 9, 4, 1)
    _, partner = model.scene("我呢", self_question.state, 9, 5, 1)
    assert self_question.event == "who" and "主编" in self_question.text
    assert partner.event == "partner" and "摄影师" in partner.text and partner.sources == (1, 3, 5)
    assert model.scene("我呢", None, 9, 5, 1)[1] is None
    assert model.scene("我呢", swap.state, 10, 5, 1)[1] is None
    _, exit = model.scene("不演了", partner.state, 9, 6, 0)
    assert exit.event == "exit" and exit.state is None
