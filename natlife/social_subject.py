"""Self-directed questions, short-lived conversational repair and speaker attribution."""

from dataclasses import dataclass, field

import torch
from torch.nn import functional as F

from .affective_temporal import answer, previous_label
from .social_subject_model import (
    ACTS,
    ATTENTION,
    NAME,
    OWNERS,
    RESPONSES,
    TOPICS,
    ViewNet,
)
from .social_subject_voice import Utterance
from .timeline import batch_text


@dataclass(frozen=True)
class Focus:
    topic: str
    turn: int
    day: int


@dataclass(frozen=True)
class Reading:
    request: str
    owner: str
    expression: str
    topic: str
    attention: str
    sources: tuple
    confidence: float
    voice: object = field(repr=False, compare=False)
    prior: str = "unknown"
    current: str = "unknown"
    temporal: bool = False

    @property
    def signal(self):
        return "self_feel" if self.request == "mood" else "other"

    def realize(self, variant=0):
        if self.temporal:
            return self.voice.speak(self.expression, self.prior, self.current, variant)
        return self.voice.say(self.expression, variant)

    def metrics(self):
        return dict(
            request=self.request,
            owner=self.owner,
            expression=self.expression,
            topic=self.topic,
            attention=self.attention,
            confidence=round(self.confidence, 5),
            sources=list(self.sources),
        )


def context(previous, day, turn):
    if previous is None or previous.day != day or turn - previous.turn != 1:
        return "blank", "plain"
    state = "reflect" if previous.topic == "repair" else "engage"
    return previous.topic, state


def features(old, attention):
    return torch.cat(
        [
            F.one_hot(torch.tensor([items.index(value)]), len(items))
            for items, value in ((TOPICS, old), (ATTENTION, attention))
        ],
        1,
    ).float()


def describe_view(before, after, text, day, info, checks):
    """Summarize the public classification and verify the actual dependency."""
    summary = {
        "appetite": "这句在问我会不会饿，和问我喜欢吃什么有区别。",
        "eaten": "你问的是我有没有进食的经历。",
        "meal": "我把这句理解为一起吃饭时聊聊天的邀请。",
        "thirst": "这句在问我会不会觉得渴。",
        "sleep": "这句在问我是否会犯困或需要睡眠。",
        "tired": "你问的是我是否会疲惫。",
        "mood": "你在询问我当前的状态。这次没有据此改写你的心情。",
        "why": "你在追问上一句的意思。",
        "objection": "我把这句理解为对刚才答复的反馈。没有据此推断你的心情。",
        "permission": "你在问现在是否方便聊一件事。",
        "preference": "我把这句理解为询问口味偏好。",
        "current": "我在找你最近一次描述自己感受的记录。",
        "prior_self": "我在找你改口前描述的感受。",
        "prior_peer": "我在找另一位当事人较早的感受。",
        "difference": "这次比较了前后两次记录中的感受和当事人。",
    }[info["request"]]
    if info["sources"]:
        history = info["request"] in ("current", "prior_self", "prior_peer", "difference")
        alternate = before.system.self_view.observe(
            text,
            before.last_exchange,
            before.affect_trace,
            after.turn,
            day.toordinal(),
            without="memory" if history else "focus",
        )
        if alternate is None or alternate.expression != info["expression"]:
            checks.append(
                "移除情绪记录后，无法得出同一结论。"
                if history
                else "暂时移除上一轮话题后，模型的回答方式发生了变化。"
            )
    return summary


class SelfView:
    def __init__(self, model, voice, affect):
        self.model = model
        self.voice = voice
        self.affect = affect

    @classmethod
    def load(cls, affect, name=NAME):
        return cls(ViewNet.load(name), Utterance.load(), affect)

    @torch.inference_mode()
    def observe(self, text, previous, state, turn, day, *, without=""):
        old, attention = context(None if without in ("focus", "history") else previous, day, turn)
        ids = batch_text([text])[0]
        if ids.shape[1] > 96:
            return None
        logits = self.model(ids, features(old, attention))
        top = [v[0].softmax(-1).max(0) for v in logits]
        observation, owner, response, topic, refs = [
            labels[int(i)]
            for (_, i), labels in zip(top, (ACTS, OWNERS, RESPONSES, TOPICS, (False, True)), strict=True)
        ]
        certainty = min(float(p) for p, _ in top)
        if observation == "pass" or response == "pass" or certainty < 0.945:
            return None
        if refs and old == "blank":
            return None
        support = (previous.turn,) if refs else ()
        info = dict(
            request=observation, owner=owner, topic=topic, attention=attention, confidence=certainty
        )
        if response in ("change", "earlier_me", "earlier_peer", "to_user"):
            if without in ("memory", "history", "affect_history") or state is None or day != state.day:
                return None
            if response == "to_user":
                if not state.citations[0] or turn - state.stamped[0] >= 6:
                    return None
                current = previous_label(state, 0)
                return Reading(
                    **info,
                    sources=state.citations[0],
                    expression="ask_self",
                    voice=self.affect.base.words,
                    prior=current,
                    temporal=True,
                )
            relation = {"change": "delta", "earlier_me": "prior_self", "earlier_peer": "prior_peer"}[
                response
            ]
            identity = b""
            if relation == "prior_peer":
                # Do not treat a question about a different named participant
                # as a generic reference to the last person.
                from .affective_temporal import signature

                identity = signature(text, self.affect.extension.features(ids)[4:])
            mode, earlier, now, origins = answer(state, relation, identity)
            if not origins or any(turn - i >= 6 or i >= turn for i in origins):
                return None
            return Reading(
                **info,
                sources=origins,
                expression=mode,
                voice=self.affect.voice,
                prior=earlier,
                current=now,
                temporal=True,
            )
        return Reading(**info, sources=support, expression=response, voice=self.voice)
