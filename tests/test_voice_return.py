"""Strict floor safety and the two original isolated browser regressions."""

from types import SimpleNamespace

import pytest
import torch

from natlife.concept_train import ROOT
from natlife.initiative_model import EXTRA
from natlife.turntaking import load_floor
from natlife.voice_return import FLOOR, NAME, RESUME, WIDTH, Context, VoiceReturn
from natlife.voice_return_eval import WEB, select, update


def test_context_distinguishes_holds_with_identical_current_words():
    context = Context.read(
        SimpleNamespace(
            floor_action="quiet",
            floor_cue="idle",
            floor_state=torch.zeros(1, 1, 32),
            open=False,
            active_role="named",
            delayed=("answer",),
            suspended=None,
        )
    )
    assert context.performing and context.delayed and not context.available
    assert tuple(context.vector().shape) == (WIDTH,)
    assert not torch.equal(context.vector(), Context().vector())


def test_abstention_returns_parent_control():
    assert VoiceReturn.evidence(torch.zeros(1, 8)) is None
    assert VoiceReturn.evidence(torch.tensor([[16.0, 0.0, 0.0]])) is None
    assert int(VoiceReturn.evidence(torch.tensor([[0.0, 0.0, 16.0]])).argmax()) == 1


@pytest.fixture(scope="module")
def models():
    weights = (FLOOR, RESUME, NAME)
    if any(not (ROOT / "adapters" / (n + ".pt")).is_file() for n in weights):
        pytest.skip("voice return is an optional local experiment")
    torch.set_num_threads(1)
    return load_floor(FLOOR), load_floor(RESUME), VoiceReturn.load()


def trace(models, words):
    base, resume, candidate = models
    previous = Context()
    actions, invitation = [], None
    for i, text in enumerate(words):
        floor = select(base, resume, previous)
        decision, invitation = candidate.hear(floor, text, previous)
        if text is None:
            original = floor.sense(None, previous.state)
            assert decision[:2] == original[:2]
            assert torch.equal(decision[2], original[2]) and invitation is None
        previous = update(previous, decision, text, i)
        actions.append(previous.action)
    return tuple(actions), invitation


def test_two_web_failures(models):
    for words, expected, extra in WEB:
        actions, logits = trace(models, words)
        assert actions == expected
        if extra:
            assert logits is not None and EXTRA[int(logits.argmax())] == extra


def test_real_hold_keeps_bare_name_question_pending(models):
    words = ("等我讲完你再回答", "我叫谢音", "你还记得咱俩分别叫什么吗", None, "好了，你可以接着回答了")
    actions, _ = trace(models, words)
    assert actions == ("quiet", "defer", "defer", "quiet", "resume")
    assert trace(models, ("你还记得咱俩分别叫什么吗",))[0] == ("pass",)


def test_explicit_silence_and_listening(models):
    assert trace(models, ("请你先不要回复我",) + (None,) * 12)[0] == ("quiet",) * 13
    assert trace(models, ("你只要听我说就好",))[0] == ("listen",)
