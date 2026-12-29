from dataclasses import dataclass

from natlife.affective_bridge import prioritize_self_affect


@dataclass
class Decision:
    active: bool = True
    action: str = "empathize"
    user: str = "sad"
    request: str = "plain"
    preference: str = "open"
    confidence: float = 0.99


class Model:
    def __init__(self, decision):
        self.decision = decision

    def step(self, trace, text, turn, day):
        return object(), self.decision


def test_only_high_confidence_direct_empathy_preempts_diary_acknowledgement():
    assert prioritize_self_affect(Model(Decision()), None, "我今天被老板骂了，很难过", 1, 1)
    for change in (
        dict(active=False),
        dict(action="advice"),
        dict(user="unknown"),
        dict(request="silence"),
        dict(preference="silence"),
        dict(confidence=0.89),
    ):
        assert not prioritize_self_affect(Model(Decision(**change)), None, "opaque", 1, 1), change
    assert not prioritize_self_affect(None, None, "我今天被老板骂了，很难过", 1, 1)
    assert not prioritize_self_affect(Model(Decision()), None, "", 1, 1)
