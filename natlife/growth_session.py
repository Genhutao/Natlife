"""One N1 conversation state. New observations and questions share the same neural cursor."""

from dataclasses import dataclass, replace

import torch
from torch.nn import functional as F

from .attention_plan import AFFINITIES, QUESTS, FocusPolicy, Turn
from .dialogue_state import ROLES
from .dialogue_voice import DialogueVoice
from .discourse import Discourse, DiscourseForm
from .framing import PERFORM, Framing
from .growth_language import EDGES, QUESTIONS, GrowthEncoder, Reading
from .growth_memory import Experience, Growth, codes
from .meaning import ExchangeForm, Meaning
from .narrative import Narrative
from .neural_dialogue import entity_tensor, restore
from .preference_model import Preference
from .reactivation import Recollection
from .response_form import HISTORY, ResponseForm
from .timeline import decode


@dataclass(frozen=True)
class Cue:
    subject: tuple
    act: str
    turn: int
    day: int
    origin: int | None = None
    ticks: int = 0


@dataclass(frozen=True)
class Response:
    style: str
    word: tuple = ()
    sources: tuple = ()
    quality: float = 1.0
    evidence: str = ""
    trend: dict | None = None
    variation: int | None = None
    provenance: dict | None = None
    chain: tuple = ()
    edges: tuple = ()


@dataclass(frozen=True)
class Attention:
    recent: Cue | None = None
    previous: Turn | None = None
    question: Cue | None = None
    open_request: Cue | None = None
    candidate: Cue | None = None
    contact: int = 0
    choices: tuple = ()
    recall: Recollection | None = None


@dataclass(frozen=True)
class Acquired:
    memory: Experience = Experience()
    attention: Attention = Attention()
    tastes: tuple = ()
    preferences: tuple = ()

    def clear(self):
        return replace(self, attention=Attention())

    def metrics(self):
        mem = self.memory
        return dict(
            episodes=len(mem.episodic.key) if mem.episodic else 0,
            archived=len(mem.archive),
            groups=len(mem.trends),
            examples=sum(len(x.support) for x in mem.trends),
            dates=len({t.day for x in mem.trends for t in x.support}),
            parameters=sum(x.learned.weight.numel() for x in mem.trends)
            + sum(x.matrix.numel() for x in (*mem.drafts, *mem.bindings)),
            **(
                dict(
                    bindings=len(mem.bindings),
                    drafts=len(mem.drafts),
                    temporary_parameters=sum(x.matrix.numel() for x in mem.drafts),
                    draft_days=sum(len(x.witnesses) for x in mem.drafts),
                    consolidated=sum(x.matrix.numel() for x in mem.bindings),
                    encounters=sum(len(x.witnesses) for x in mem.bindings),
                )
                if mem.clock
                else {}
            ),
            habits=len(self.tastes),
            preferences=len(self.preferences),
        )


@dataclass(frozen=True)
class Change:
    state: Acquired
    topic: str
    interpretation: str
    confidence: float
    response: Response | None = None
    signal: str | None = None
    referent: int | None = None
    action: str | None = None
    form: str = "plain"
    form_confidence: float = 0.0

    @property
    def performance(self):
        return (
            self.topic in PERFORM
            and self.confidence >= 0.83
            and self.form not in ("casting", "quoted", "exit")
        )

    def without_speech(self):
        """Taking in a fact need not yield an utterance or queue a later interruption."""
        attention = replace(self.state.attention, candidate=None, open_request=None)
        return replace(
            self,
            state=replace(self.state, attention=attention),
            response=None,
            signal=None,
            action="notice",
        )

    def describe(self):
        data = dict(
            topic=self.topic,
            kind=self.interpretation,
            confidence=round(self.confidence, 5),
            referent=self.referent,
            action=self.action,
            form=self.form,
            form_confidence=round(self.form_confidence, 5),
        )
        if self.response is not None:
            r = self.response
            if r.provenance:
                data["provenance"] = r.provenance
            data.update(style=r.style, evidence=r.evidence, quality=round(r.quality, 5), trend=r.trend)
        return data


def load_voice(name):
    d = restore(name)
    if d["roles"] != ROLES:
        raise ValueError("incompatible voice")
    net = DialogueVoice(d["alphabet"], d["width"], styles=d["scenes"])
    net.load_state_dict(d["model"])
    return Narrative(None, net.eval(), d["scenes"])


class Learning:
    def __init__(self, graph, auxiliary, classifier, policy, voices):
        self.graph = graph
        self.auxiliary = auxiliary
        self.classifier = classifier
        self.policy = policy
        self.voices = voices

    @classmethod
    def load(cls, language="n1_sprout", topic="n1_predicate"):
        depth = topic == "n1_discourse_depth"
        extended = depth or topic == "n1_meaning"
        revised = extended or topic == "n1_redirect"
        graph = Growth.load(encoder=language, branches=revised)
        relative = GrowthEncoder.load("n1_sprout_wide")
        voices = [
            load_voice(k) for k in ("n1_growth_voice", "n1_orientation_voice", "n1_preference_voice")
        ]
        framed = revised or topic == "n1_framing"
        if framed:
            voices.append(load_voice("n1_intention_voice"))
        if extended:
            voices.append(load_voice("n1_concept_voice"))
        if depth:
            voices.append(load_voice("n1_depth_voice"))
        return cls(
            graph,
            relative,
            Discourse.load(topic)
            if depth
            else Meaning.load(topic)
            if extended
            else Framing.load(topic)
            if framed
            else Preference.load(topic),
            DiscourseForm.load("n1_exchange_depth")
            if depth
            else ExchangeForm.load("n1_exchange_form")
            if extended
            else ResponseForm.load("n1_factorial" if revised else "n1_purpose_form")
            if framed
            else FocusPolicy.load(),
            {style: v for v in voices for style in v.labels},
        )

    def speak(self, r, role, variant):
        if r.variation is not None:
            variant = r.variation
        if r.chain and r.edges and getattr(self, "attribution", None) is not None:
            text, ok = self.attribution.realize(r.chain, r.edges, role, variant)
            if ok:
                return text, ok
        voice = self.voices[r.style]
        text, ok = voice.realize(r.style, entity_tensor(decode(r.word)), role, variant)
        if r.word and (not ok or decode(r.word) not in text):
            # An unsupported copied span is never spoken as an answer.
            return self.voices["unsure"].realize("unsure", entity_tensor(None), role, variant)
        return text, ok

    def enable_recall(self, name):
        from .reactivation import Reinstater

        net = Reinstater.load(name)
        # Expanded response-form checkpoints may not contain a trained idle
        # head. The focus checkpoint has the same features and action labels.
        self.policy.agenda.load_state_dict(FocusPolicy.load().agenda.state_dict())
        self.graph.reactivation = net
        self.graph.sparse = True

    def read(self, memory, cue, day, turn, without="", recall=None):
        path = self.graph.query(memory, cue.subject, cue.act, day, without)
        if not path.settled and recall is not None:
            verified = recall.confirm(self.graph, memory, cue, day, turn, without)
            if verified is not None:
                return verified, recall.details()
        return path, None

    def answer(self, memory, cue, day, without="", *, recall=None, turn=None):
        path, review = self.read(memory, cue, day, turn or cue.turn, without, recall)
        src = tuple(
            dict.fromkeys(
                (*path.sources, *path.evidence.support, *((cue.origin,) if cue.origin else ()))
            )
        )
        provenance = (
            path.evidence.report() if self.graph.spread is not None or path.evidence.bindings else None
        )
        if path.settled:
            if review:
                provenance = dict(provenance or {}, recall=review)
                src = tuple(dict.fromkeys((*src, review["turn"])))
            return Response(
                cue.act,
                path.words[-1],
                src,
                path.confidence,
                "recalled" if review else "observed",
                provenance=provenance,
            )
        if path.guessed:
            refs = tuple(dict.fromkeys((*src, *(i for pair in path.trend["turns"] for i in pair))))
            style = "likely_trait" if cue.act == "property" else "likely_use"
            if provenance is not None:
                provenance.update(examples=path.trend["turns"])
            return Response(
                style,
                path.guessed,
                refs,
                path.trend["confidence"],
                "inferred",
                path.trend,
                provenance=provenance,
            )
        if path.words and path.confidence >= 0.7:
            return Response(
                "partial",
                path.words[-1],
                src,
                path.confidence,
                "partial",
                path.trend,
                provenance=provenance,
            )
        return Response("unsure", (), (), path.confidence, "unknown", path.trend)

    def interests(self, state, day):
        # A session can alter the prior only through cross-day, user-initiated activities.
        preset = torch.tensor([0.06, 0.82, 0.06, 0.06])
        if not state.tastes:
            return preset, ()
        learner = self.graph.learner
        fast = learner.start(preset[None])
        last = state.tastes[0][0]
        for stamp, index, turn in state.tastes:
            y = F.one_hot(torch.tensor([index]), 4).float()
            fast = learner.observe(fast, y, torch.tensor([float(stamp - last)]), torch.ones(1))
            last = stamp
        scores, logit = learner.predict(fast, torch.tensor([float(day - last)]))
        if logit.sigmoid().item() < 0.80:
            return preset, ()
        favored = int(scores.argmax())
        return 0.24 * scores.softmax(1)[0] + 0.76 * F.one_hot(torch.tensor(favored), 4), tuple(
            x[2] for x in state.tastes if x[1] == favored
        )

    def engage(self, state, signal, day, turn, observation=None):
        # Only record a user's activity, never model utterances or idle exercises.
        idx = {
            "imagine": 0,
            "stories": 0,
            "listen": 2,
            "companion": 2,
            "named": 3,
            "cat": 3,
            "knight": 3,
            "villain": 3,
        }.get(signal)
        if observation is not None and observation.interpretation in EDGES:
            idx = 1
        if idx is None or any(x[0] == day and x[1] == idx for x in state.tastes):
            return state
        return replace(state, tastes=(*state.tastes, (day, idx, turn))[-48:])

    @torch.inference_mode()
    def attend(self, state, text, turn, day, role, *, without="", event="", finding=None, variation=None):
        a = state.attention
        if without == "focus":
            a = Attention()
        t = self.classifier.read([text])[0]
        topic = t.name if t.confidence >= 0.72 else "pass"
        relative = t.referent if t.strength > 0.72 else "explicit"
        recent = a.recent if a.recent and a.recent.day == day and turn - a.recent.turn <= 3 else None
        reading = (
            self.auxiliary if relative != "explicit" else getattr(self, "reader", self.graph.encoder)
        ).parse([text])[0]
        if reading.confidence < 0.81 or event in ("hypothetical", "retract"):
            reading = Reading("plain", "", "", reading.confidence, 0.0)
        origin = None
        # The lexical model identifies an anaphor. Resolve it against a bounded, expiring address.
        if relative != "explicit" and (
            reading.act in (*EDGES, *QUESTIONS) or topic in (*QUESTIONS, "next")
        ):
            subject = recent.subject if recent else ()
            if relative == "class" and subject:
                category = self.graph.query(state.memory, subject, "kind", day)
                subject = category.words[-1] if category.settled else ()
            if recent:
                origin = recent.turn
            kind = topic if topic in QUESTIONS else reading.act
            if topic == "next" and a.question and a.question.day == day and turn - a.question.turn <= 3:
                kind = a.question.act
            if not subject or kind == "plain" or kind in EDGES and not reading.value:
                reading = Reading("plain", "", "", 0.0, 0.0)
            else:
                reading = replace(
                    reading,
                    act=kind,
                    subject=decode(subject),
                    value=reading.value if kind in EDGES else "",
                )
        affinity, habits = self.interests(state, day)
        current = reading.act != "plain"
        # Resolve action-target conflicts before updating any mutable weight.
        if topic not in ("pass", "definition", "next", *QUESTIONS):
            current = False
        if topic == "definition" and reading.act not in QUESTIONS:
            current = False
        if (
            role != "none"
            and not origin
            and not (reading.act in QUESTIONS and state.memory.episodic is not None)
        ):
            current = False
        form = getattr(t, "form", "plain") if getattr(t, "certainty", 0) >= 0.70 else "plain"
        options = dict(form=form) if isinstance(self.policy, ResponseForm) else {}
        retained = a.previous
        if retained and a.contact and turn - a.contact <= 2 and retained.day == day:
            # Refresh the reach of an actively discussed question without losing its original address.
            retained = replace(retained, source=a.contact)
        plan = self.policy.plan(topic, retained, affinity, turn, day, role, current, **options)
        style = plan.style
        if plan.confidence < 0.6:
            style = "pass"
        if (
            style == "food_memory"
            and finding is not None
            and finding.spoken()
            and finding.score() > 0.82
            and finding.form != "missing"
        ):
            style = "pass"
        mem = state.memory
        previous = a.previous
        question = a.question
        pending = a.open_request
        next_cue = None
        out = None
        if pending and (pending.day != day or turn - pending.turn > 3):
            pending = None
        # Only a still-focused, grounded answer can license its public explanation.
        # Re-read the actual graph, including the ablations used in causal tests.
        explain_net = getattr(self, "attribution", None)
        if (
            explain_net is not None
            # A newly grounded assertion/question changes the graph focus.
            # A reference to an older answer may only consume an unbound turn.
            and not (current and style == "evidence")
            and question
            and previous
            and previous.question == "evidence"
            and day == question.day
            and 0 < turn - question.turn <= 3
            and event not in ("hypothetical", "retract")
        ):
            score = explain_net.requests(text)
            if score >= 0.85:
                path, review = self.read(mem, question, day, turn, without, a.recall)
                if path.settled and path.relations and len(path.relations) == len(path.words):
                    refs = tuple(
                        dict.fromkeys(
                            (
                                *path.sources,
                                *path.evidence.support,
                                *((question.origin,) if question.origin else ()),
                                question.turn,
                            )
                        )
                    )
                    out = Response(
                        question.act,
                        path.words[-1],
                        refs,
                        min(score, path.confidence),
                        "recalled" if review else "observed",
                        provenance=dict(
                            path.evidence.report(), **({"recall": review} if review else {})
                        ),
                        chain=(question.subject, *path.words),
                        edges=path.relations,
                    )
                    ready = replace(a, contact=turn, open_request=None, candidate=None)
                    return Change(
                        replace(state, attention=ready),
                        "trace_basis",
                        question.act,
                        score,
                        out,
                        "other",
                        question.turn,
                        action="explain",
                    )
        if style == "evidence" and current:
            new = Cue(codes(reading.subject), reading.act, turn, day, origin)
            recent = new
            if reading.act in QUESTIONS:
                question = new
                out = self.answer(mem, new, day, without, recall=a.recall, turn=turn)
                pending = new if new.act == "where" and out.evidence in ("partial", "unknown") else None
                previous = Turn("evidence", turn, day)
            else:
                previous = None
                if reading.act == "introduce":
                    out = Response("new", new.subject, (turn,), reading.confidence, "introduced")
                    pending = None
                else:
                    mem = self.graph.record(mem, reading, day, turn, without, parent=origin)
                    sources = tuple(i for i in (origin, turn) if i)
                    out = Response(
                        reading.act + "_seen",
                        codes(reading.value),
                        sources,
                        reading.confidence,
                        "written",
                    )
                    if pending:
                        proposal = self.answer(mem, pending, day)
                        if turn in proposal.sources and proposal.evidence == "observed":
                            next_cue = pending
                            pending = None
                        elif turn not in proposal.sources:
                            pending = None
        elif style == "evidence":
            if question and question.day == day and turn - question.turn <= 3:
                out = self.answer(mem, question, day, without, recall=a.recall, turn=turn)
            else:
                out = Response("which")
        else:
            if plan.update == "drop":
                previous = None
            elif plan.update == "replace" and style != "pass":
                if style in getattr(self.policy, "history", HISTORY):
                    previous = Turn(style, turn, day)
                elif topic in getattr(self.policy, "history", QUESTS):
                    previous = Turn(topic, turn, day)
            if style != "pass":
                refs = (
                    (previous.source,)
                    if previous
                    and previous.source < turn
                    and plan.update == "retain"
                    and style != "hesitation"
                    else ()
                )
                if style in AFFINITIES:
                    refs = tuple(dict.fromkeys((*refs, *habits)))
                out = Response(style, (), refs, plan.confidence, "dialogue")
            if topic != "hesitation":
                pending = None
                question = None if previous is None or previous.question != "evidence" else question
                if topic not in QUESTIONS:
                    recent = None
        choices = dict(a.choices)
        if out and out.evidence == "dialogue":
            # Track surface choice by communicative act. The first realization
            # includes the conversation seed; later realizations advance only
            # after an actually delivered dialogue response.
            fallback = (turn if variation is None else variation) - 2
            variant = (choices.get(out.style, fallback) + 1) % 4
            choices[out.style] = variant
            out = replace(out, variation=variant)
        keep = a.recall if out and out.evidence == "recalled" and mem is state.memory else None
        a = Attention(recent, previous, question, pending, next_cue, turn, tuple(choices.items()), keep)
        after = replace(state, attention=a, memory=mem)
        return Change(
            after,
            topic,
            reading.act if current else "plain",
            t.confidence,
            out,
            plan.signal if out else None,
            origin,
            form=form,
            form_confidence=getattr(t, "certainty", 0.0),
        )

    @torch.inference_mode()
    def idle(self, state, turn, day, free, opened):
        a = state.attention
        cue = a.candidate
        if cue is None:
            return None
        evidence = self.answer(state.memory, cue, day, recall=a.recall, turn=turn)
        valid = day == cue.day and (
            (evidence.evidence == "observed" and turn in evidence.sources)
            or (evidence.evidence == "recalled" and turn == cue.turn)
        )
        action, score = self.policy.consider(
            evidence.quality,
            len(evidence.sources),
            turn - cue.turn,
            cue.ticks,
            free,
            valid,
            False,
            opened,
        )
        if not (free and opened and valid):
            action = "quiet"
        after = replace(
            state,
            attention=replace(
                a,
                candidate=replace(cue, ticks=1 + cue.ticks)
                if action == "consider" and cue.ticks < 2
                else None,
            ),
        )
        out = None
        if action == "report":
            out = replace(
                evidence,
                style="found" if cue.act == "where" else cue.act,
                sources=tuple(dict.fromkeys((cue.turn, *evidence.sources))),
            )
        return Change(after, "idle", cue.act, score, out, action=action)
