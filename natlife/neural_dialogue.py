"""Integrated N1 conversation. Keep latent states and provenance only, with no prompt construction."""

from copy import copy
from dataclasses import dataclass
from datetime import timedelta

import torch
from torch.nn import functional as F

from .concept_session import Session, load
from .concept_train import ROOT, pack, tokenizer
from .dialogue_state import (
    CHANNELS,
    MAX_NAME,
    MOODS,
    MOVES,
    ROLES,
    SIGNALS,
    STYLES,
    TRACKS,
    Deliberation,
    N,
    TurnEncoder,
    attribution,
)
from .dialogue_voice import VARIANTS, DialogueVoice
from .online_correction import Adaptation
from .timeline import DAYS, Observation, batch_text, segment_indices, symbols
from .trace_memory import Timeline, load_timeline
from .utterance import load_decoder, speak


def voice_for(version):
    return (
        "n1_empathy"
        if version in {"n1_attuned", "n1_coherence", "n1_speaker", "n1_attentive"}
        else "n1_speech"
    )


def update_incident(event, obs, decision):
    """Share the scalar affect write and decay gates with a distributed incident trace."""
    if event is None:
        return None
    slot = TRACKS.index("affect")
    kept = event * decision.update[:, slot : slot + 1]
    if obs is None:
        return kept
    return kept + decision.gate[:, slot : slot + 1].sigmoid() * obs.softmax(1)


def restore(name):
    return torch.load(ROOT / "adapters" / (name + ".pt"), map_location="cpu", weights_only=True)


@dataclass
class NeuralDialogue:
    encoder: TurnEncoder
    policy: Deliberation
    decoder: DialogueVoice
    mixture: object
    narrator: object
    calendar: object
    association: object | None = None

    @classmethod
    def load(
        cls,
        version="n1_resonance",
        mixture=None,
        narrator=None,
        calendar=None,
        policy="n1_mind",
        voice=None,
        associative=False,
    ):
        perception = restore(version)
        data = restore(policy)
        speech = restore(voice or voice_for(version))
        if perception["signals"] != SIGNALS or data["signals"] != SIGNALS or speech["styles"] != STYLES:
            raise ValueError("incompatible N1 checkpoints")
        if data["outputs"] != (MOODS, ROLES, STYLES, MOVES, CHANNELS, TRACKS):
            raise ValueError("incompatible actions")
        events = perception.get("events", 0)
        if speech.get("events", 0) != events or perception.get("incidents_sha256") != speech.get(
            "incidents_sha256"
        ):
            raise ValueError("different incident supervision in encoder and decoder")
        if version in {"n1_coherence", "n1_attentive"}:
            from .coherence import Coherence

            sensor = Coherence(events)
        else:
            sensor = TurnEncoder(events=events)
        sensor.load_state_dict(perception["model"])
        if data.get("revision"):
            from .revised_mood import Revisions

            dynamics=Revisions()
        else:
            dynamics = Deliberation()
        dynamics.load_state_dict(data["model"])
        words = DialogueVoice(speech["alphabet"], width=speech.get("width", 144), events=events)
        words.load_state_dict(speech["model"])
        base = ROOT / "adapters" / "n1_mixture.pt"
        calendar = calendar or load_timeline()
        association = None
        if associative:
            from .link_readout import load_association

            association = load_association(calendar, encoder_name="n1_bond")
        return cls(
            sensor.eval(),
            dynamics.eval(),
            words.eval(),
            mixture or load(base),
            narrator or load_decoder(base.with_name("n1_voice.pt"), base),
            calendar,
            association,
        )


def entity_tensor(text):
    ids = list(symbols(text)) if text else []
    if len(ids) > MAX_NAME:
        ids = []
    return torch.tensor([ids + [0] * (MAX_NAME - len(ids))])


class Conversation:
    """One person's bounded concept history, dated fast weights and shared decision recurrent state."""

    def __init__(self, model):
        self.model = model
        self.incident = torch.zeros(1, model.encoder.events) if model.encoder.events else None
        self.state = model.policy.start()
        self.history = None
        self.turn = 0
        self.ticks = 0
        self.person = torch.zeros((1, MAX_NAME), dtype=torch.long)
        self.concepts = Session(model.mixture)
        self.calendar = Timeline(model.calendar)
        self.pending = None
        self.concept_sources = ()
        self.steps = ()
        self.cue = None
        self.adaptation = Adaptation.empty(model.encoder)
        self.latest = None
        self.undo = None

    def branch(self):
        # All tensors are replaced, never mutated. A superseded in-flight result can be dropped.
        branch = copy(self)
        branch.concepts = copy(self.concepts)
        branch.calendar = copy(self.calendar)
        return branch

    def remember_date(self, text, day, *, feeling=None):
        from .trace_memory import Calendar

        obs = self.model.calendar.event(text)
        if feeling is not None:
            # In conversation the affect is also a candidate event. The calendar must agree on
            # its type and day. Its own decay and salience predictions still apply.
            if obs.slot.softmax(0)[6] < 0.5 or int(obs.age.argmax()) >= DAYS or not feeling.value.any():
                return False
            flags = obs.flags.clone()
            flags[0] = torch.logit(feeling.kind.softmax(0)[7], eps=1e-5)
            obs = Observation(obs.slot, obs.age, flags, feeling.spans, feeling.value, obs.peer)
        if obs.flags[0] <= 0 or int(obs.age.argmax()) >= DAYS or not obs.value.any():
            return False
        state = self.calendar.state or self.model.calendar.empty(day)
        self.calendar.state = Calendar(state.weights, state.day, self.turn - 1)
        self.calendar.write(obs, day)
        self.cue = None
        age = int(obs.age.argmax())
        if age < DAYS and obs.flags[0] > 0:
            self.cue = (obs.slot, day - timedelta(days=age), self.turn)
            return True
        return False

    def recap(self, day):
        if self.cue is not None:
            slot, origin, source = self.cue
            gap = (day - origin).days
            if gap < 0 or gap >= DAYS:
                return None, None
            age = slot.new_full((DAYS + 2,), -50)
            age[gap] = 50
            empty = slot.new_empty(0)
            cue = Observation(
                slot,
                age,
                slot.new_full((4,), -50),
                empty,
                empty,
                slot.new_zeros(4, self.model.calendar.d),
            )
            row = self.calendar.predict(cue, day, no_cue=True, internal=True)
            if row["source"] == source:
                return row["token"], source
        elif self.concepts.state is not None:
            out = self.model.mixture(*pack([None]), memory=self.concepts.state)
            first = int(out["first"][0].argmax())
            if first < len(self.concept_sources):
                vec = F.normalize(out["traces"][0, 1], dim=0)
                sim = F.normalize(self.model.mixture.tok_emb.weight, dim=-1) @ vec
                word = tokenizer().decode([int(sim.argmax())])
                if float(sim.max()) > 0.65 and "�" not in word:
                    return word, self.concept_sources[first]
        return None, None

    @torch.inference_mode()
    def step(
        self,
        text,
        day,
        *,
        ablate="",
        variant=None,
        contribution=None,
        name_override=None,
        role_confidence=None,
        social_read=None,
        boundary=None,
    ):
        event = []
        association = self.model.association
        request = None
        feeling = None
        if text is not None:
            ids, lengths = batch_text([text])
            logits, name, key, *event = self.model.encoder.sense(
                ids, lengths, features=True, return_event=self.incident is not None
            )
            if association is not None:
                relation = association.parse(text)
                request = association.query(relation, self.pending, day, self.turn + 1)
                probabilities = relation.kind.softmax(0)
                query = probabilities[1:4].sum() if request is not None else probabilities.new_zeros(())
                read = query + probabilities[5]
                write = probabilities[4]
                named = probabilities[6]
                kind = int(probabilities.argmax())
                if kind == 7:
                    feeling = relation
                if kind == 6:
                    pos = segment_indices(relation.spans[:, 0][None], MAX_NAME)
                    name = F.pad(ids, (0, 1)).gather(1, pos)
                signal_mix = logits.softmax(1) * (1 - read - write - named)
                signal_mix[:, SIGNALS.index("named")] += named
                signal_mix[:, SIGNALS.index("time_ask")] += read
                signal_mix[:, SIGNALS.index("time_write")] += write
                logits = signal_mix.clamp_min(1.0e-10).log()
            if role_confidence is not None:
                # Blend an independent posterior for "no role change" with the
                # single-turn role predictions, ahead of session corrections.
                role_ids = [SIGNALS.index(x) for x in (*ROLES[1:], "role_exit")]
                scores = logits.softmax(1)
                unwanted = scores[:, role_ids] * role_confidence
                scores[:, role_ids] -= unwanted
                scores[:, SIGNALS.index("other")] += unwanted.sum(1)
                logits = scores.clamp_min(1.0e-10).log()
            if social_read is not None:
                logits = social_read.observe(logits)
            if contribution is not None:
                neutral, extras = contribution
                logits = (logits.softmax(1) * neutral + extras).clamp_min(1e-10).log()
            signal = self.adaptation.apply(key, logits).softmax(-1)
            if name_override is not None and int(signal.argmax()) == SIGNALS.index("named"):
                name = name_override
            prior = self.branch()
            prior.latest = prior.undo = None
            self.latest = (prior, logits, key, name, day)
            self.undo = None
            self.turn += 1
            self.ticks = 0
        else:
            signal = F.one_hot(torch.tensor([SIGNALS.index("idle")]), N).float()
            name = torch.zeros_like(self.person)
            self.ticks += 1
        return self._decide(
            text, day, signal, name, ablate, variant, event[0] if event else None, request, feeling,
            affect=social_read.parallel_write(signal) if social_read is not None else None,
            boundary=boundary,
        )

    @torch.inference_mode()
    def correct(self, turn, intent):
        if self.latest is None or turn != self.turn:
            raise ValueError("only the latest user turn can be corrected")
        prior, logits, key, name, day = self.latest
        candidate = prior.branch()
        candidate.adaptation = self.adaptation.update(key, logits, intent)
        candidate.turn = self.turn
        candidate.ticks = 0
        previous = self.branch()
        previous.undo = None
        candidate.undo = previous
        signal = candidate.adaptation.apply(key, logits).softmax(-1)
        if SIGNALS[int(signal.argmax())] != intent:
            raise ValueError("invalid intent after feedback")
        # The corrected social intent needs neither a new message nor a second memory write.
        result = candidate._decide(None, day, signal, name, "", None)
        result.update(corrected=True)
        return candidate, result

    def rollback(self, turn):
        if turn != self.turn or self.undo is None:
            raise ValueError("feedback snapshot is stale")
        return self.undo

    def _vocalize(self, style, role, mood, choice, entity, event):
        return self.model.decoder.generate(style, role, mood, choice, entity, event=event)[0]

    def _decide(self, text, day, signal, name, ablate, variant, event=None, request=None, feeling=None, *, affect=None, boundary=None):
        temporal={} if boundary is None else dict(boundary=boundary)
        result = self.model.policy(signal, self.state, ablate=ablate, affect=affect,**temporal)
        self.incident = update_incident(self.incident, event, result)
        if self.incident is not None and ablate in {"concept", "affect"}:
            self.incident = torch.zeros_like(self.incident)
        self.history = attribution(self.history, result)
        self.steps = (*self.steps, self.turn if not self.ticks else None)[-256:]
        self.state = result.mind
        predicted = SIGNALS[int(signal.argmax())]
        track = int(result.evidence.argmax())
        idx = int(self.history[0, track].argmax())
        source = self.steps[idx] if float(self.history[0, track, idx]) > 0.45 else None
        if result.gate[0, TRACKS.index("actor")] > 0:
            # Only a named role carries an addressable identity. An incidental
            # span on a cat or knight cue is not a name.
            self.person = name if predicted == "named" else torch.zeros_like(name)
        # Only selected writes update the relevant memory. Source tags count all user turns.
        if text is not None and predicted == "place_write":
            self.concepts.record(text)
            self.concept_sources = (*self.concept_sources, self.turn)[-self.concepts.capacity :]
            self.cue = None
        dated = False
        if text is not None and (
            predicted == "time_write" or (feeling is not None and predicted in MOODS[1:])
        ):
            dated = self.remember_date(text, day, feeling=feeling)
        channel = CHANNELS[int(result.channel.argmax())]
        move = MOVES[int(result.move.argmax())]
        # Respect the voice head's training interface. An arbitrary name span
        # on an affective reply can shift the GRU into introductions.
        speaking_style = STYLES[int(result.style.argmax())]
        named = ROLES[int(result.role.argmax())] == "named"
        use_name = (
            speaking_style == "named"
            or named
            and speaking_style
            in ("identity", "affection", "role_keep", "surprise", "role_talk", "greet")
        )
        entity = self.person if use_name else torch.zeros_like(self.person)
        feedback = None
        detail = None
        references = []
        linked = False
        if not self.ticks:
            self.pending = None
        if channel == "calendar":
            if request is not None:
                row = self.model.association.recall(self.calendar, request, day)
                linked = True
                references = row["sources"]
                if row["token"] is None:
                    self.pending = request
            elif text:
                observed = self.model.calendar.event(text)
                row = self.calendar.predict(observed, day)
                if row["token"] is None and self.model.association is not None:
                    self.pending = self.model.association.pending(observed, day, self.turn)
            else:
                row = {}
            entity = entity_tensor(row.get("token"))
            source = row.get("source")
            detail = row.get("score")
        elif channel == "recap":
            word, source = self.recap(day)
            entity = entity_tensor(word)
        elif channel == "concept":
            if self.concepts.state is not None:
                response = speak(self.model.narrator, self.concepts, text)
                meta = self.concepts.predict(text)
                key = meta.get("second") or meta.get("first")
                if key:
                    start = self.concepts.turn - len(self.concept_sources) + 1
                    source = self.concept_sources[key - start]
                    references = list(
                        dict.fromkeys(
                            self.concept_sources[i - start]
                            for i in (meta.get("first"), meta.get("second"))
                            if i
                        )
                    )
                else:
                    source = None
                feedback = response["text"], response["ended"]
            else:
                entity = entity_tensor(None)
        if channel == "quiet":
            feedback = ("", True)
        if feedback is None:
            variation = (
                (getattr(self, "speech_seed", 0) + self.turn + self.ticks - 1) % VARIANTS
                if variant is None
                else variant
            )
            choice = F.one_hot(torch.tensor([variation]), VARIANTS).float()
            feedback = self._vocalize(
                result.style.softmax(1),
                result.role.softmax(1),
                result.mood.softmax(1),
                choice,
                entity,
                event=self.incident,
            )
        return dict(
            text=feedback[0],
            ended=feedback[1],
            turn=self.turn,
            tick=self.ticks,
            signal=predicted,
            confidence=round(float(signal.max()), 4),
            channel=channel,
            move=move,
            mood=MOODS[int(result.mood.argmax())],
            role=ROLES[int(result.role.argmax())],
            style=STYLES[int(result.style.argmax())],
            source=source,
            sources=references or ([source] if source else []),
            linked=linked,
            track=TRACKS[track],
            review=round(float(result.route.sigmoid()), 4),
            match=detail,
            recorded=dated,
            adapted=self.adaptation.parameters,
            units=self.adaptation.rank,
            can_feedback=self.latest is not None,
            can_undo=self.undo is not None,
        )
