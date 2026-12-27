"""Verify control sensitivity, copy grounding and independent delivery state."""

from types import SimpleNamespace as Bag

import pytest
import torch

from natlife.grounded_voice import MOODS, ROLES, SAMPLES, Voice, opening
from natlife.grounded_voice_course import course


@pytest.fixture(scope="module")
def voice():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield Voice.load("n1_grounded_voice_b")
    torch.set_num_threads(old)


def test_decoder_reconstructs_controls_not_user_prompts(voice):
    controls, lines = zip(*course(), strict=True)
    assert voice.generate(torch.tensor(controls)) == list(lines)
    for role in ROLES[1:]:
        openings = {voice.speak("enter", i, role=role) for i in range(SAMPLES)}
        assert len(openings) == SAMPLES and "" not in openings
        for v in range(SAMPLES):
            gestures = {voice.speak("enter", v, role=role, mood=m) for m in MOODS}
            assert len(gestures) == 4
        assert not voice.speak("event", 0, role=role, C="河堤", V="栗子")
        assert not voice.speak("prop", 0, role=role)
        assert "铜制X型螺丝" in voice.speak("prop", 0, role=role, X="铜制X型螺丝")
    assert not voice.speak("enter", 0)
    assert not voice.speak("habit", 2, C="河堤")
    answers = {voice.speak("habit", 5, mood=mood, C="河堤", V="栗子") for mood in MOODS}
    assert len(answers) == 1 and "栗子" in answers.pop()


def test_no_role_entry_for_undelivered_or_changed_direction(voice):
    frame = Bag(confidence=0.99, direction="actor", direction_score=0.99,
                kind="cat", action="护着", object="杏仁冻")
    c = Bag(system=Bag(role_entry=Bag(focus_frame=lambda t: frame), grounded_voice=voice),
            turn=4, active_role="cat", _origin=lambda name: 4)
    base = dict(role="cat", style="cat", mood="neutral", text="原句", ended=True, outgoing=True)
    for fields in (dict(ended=False), dict(tick=True), dict(corrected=True), dict(outgoing=False),
                   dict(resumed=True), dict(style="knight"), dict(role="none")):
        out = dict(base, stage={"kind": "cat"})
        out.update(fields)
        opening(c, "这场戏", out, 12)
        assert out["text"] == "原句" and not hasattr(c, "opening_count")
    out = dict(base, stage={"kind": "cat"})
    opening(c, "这场戏", out, 12)
    assert "杏仁冻" in out["text"] and c.opening_count == 1
    frame.direction = "peer"
    out = dict(base, stage={"kind": "cat"})
    opening(c, "这场戏", out, 13)
    assert "杏仁冻" not in out["text"] and c.opening_count == 2
