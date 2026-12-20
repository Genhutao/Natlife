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
from .timeline import DAYS, Observation, batch_text, symbols
from .trace_memory import Timeline, load_timeline
from .utterance import load_decoder, speak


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

    @classmethod
    def load(
        cls,
        version="n1_resonance",
        mixture=None,
        narrator=None,
        calendar=None,
        policy="n1_mind",
        voice="n1_speech",
    ):
        perception = restore(version)
        data = restore(policy)
        speech = restore(voice)
        if perception["signals"] != SIGNALS or data["signals"] != SIGNALS or speech["styles"] != STYLES:
            raise ValueError("incompatible N1 checkpoints")
        if data["outputs"] != (MOODS, ROLES, STYLES, MOVES, CHANNELS, TRACKS):
            raise ValueError("incompatible actions")
        sensor = TurnEncoder()
        sensor.load_state_dict(perception["model"])
        dynamics = Deliberation()
        dynamics.load_state_dict(data["model"])
        words = DialogueVoice(speech["alphabet"])
        words.load_state_dict(speech["model"])
        base = ROOT / "adapters" / "n1_mixture.pt"
        return cls(
            sensor.eval(),
            dynamics.eval(),
            words.eval(),
            mixture or load(base),
            narrator or load_decoder(base.with_name("n1_voice.pt"), base),
            calendar or load_timeline(),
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
        self.state = model.policy.start()
        self.history = None
        self.turn = 0
        self.ticks = 0
        self.person = torch.zeros((1, MAX_NAME), dtype=torch.long)
        self.concepts = Session(model.mixture)
        self.calendar = Timeline(model.calendar)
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

    def remember_date(self, text, day):
        obs = self.model.calendar.event(text)
        self.calendar.write(obs, day)
        self.cue = None
        age = int(obs.age.argmax())
        if age < DAYS and obs.flags[0] > 0:
            self.cue = (obs.slot, day - timedelta(days=age), self.turn)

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
    def step(self, text, day, *, ablate="", variant=None):
        if text is not None:
            ids, lengths = batch_text([text])
            logits, name, key = self.model.encoder.sense(ids, lengths, features=True)
            signal = self.adaptation.apply(key, logits).softmax(-1)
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
        return self._decide(text, day, signal, name, ablate, variant)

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

    def _decide(self, text, day, signal, name, ablate, variant):
        result = self.model.policy(signal, self.state, ablate=ablate)
        self.history = attribution(self.history, result)
        self.steps = (*self.steps, self.turn if not self.ticks else None)[-256:]
        self.state = result.mind
        predicted = SIGNALS[int(signal.argmax())]
        track = int(result.evidence.argmax())
        idx = int(self.history[0, track].argmax())
        source = self.steps[idx] if float(self.history[0, track, idx]) > 0.45 else None
        if result.gate[0, TRACKS.index("actor")] > 0:
            self.person = name
        # Only selected writes update the relevant memory. Source tags count all user turns.
        if text is not None and predicted == "place_write":
            self.concepts.record(text)
            self.concept_sources = (*self.concept_sources, self.turn)[-self.concepts.capacity :]
            self.cue = None
        if text is not None and predicted == "time_write":
            from .trace_memory import Calendar

            state = self.calendar.state or self.model.calendar.empty(day)
            self.calendar.state = Calendar(state.weights, state.day, self.turn - 1)
            self.remember_date(text, day)
        channel = CHANNELS[int(result.channel.argmax())]
        move = MOVES[int(result.move.argmax())]
        entity = self.person
        feedback = None
        detail = None
        if channel == "calendar":
            row = self.calendar.recall(text, day) if text else {}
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
                else:
                    source = None
                feedback = response["text"], response["ended"]
            else:
                entity = entity_tensor(None)
        if channel == "quiet":
            feedback = ("", True)
        if feedback is None:
            variation = (self.turn + self.ticks - 1) % VARIANTS if variant is None else variant
            choice = F.one_hot(torch.tensor([variation]), VARIANTS).float()
            feedback = self.model.decoder.generate(
                result.style.softmax(1), result.role.softmax(1), result.mood.softmax(1), choice, entity
            )[0]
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
            track=TRACKS[track],
            review=round(float(result.route.sigmoid()), 4),
            match=detail,
            adapted=self.adaptation.parameters,
            units=self.adaptation.rank,
            can_feedback=self.latest is not None,
            can_undo=self.undo is not None,
        )
