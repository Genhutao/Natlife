"""Combine the learned initiative, message decoder, conversation and voluntary device work."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .dialogue_state import MOODS, ROLES, SIGNALS, TRACKS
from .dialogue_voice import VARIANTS, DialogueVoice
from .gauge_memory import GaugeMemory
from .initiative_model import (
    EXTRA,
    MODES,
    PACE,
    SAY,
    Openness,
    features,
    load_controller,
)
from .neural_dialogue import Conversation, entity_tensor, restore
from .timeline import batch_text

# Translate between two neural heads' label spaces. No textual trigger list or response table.
ALIGNED = ("other", "task_done", "companion", "imagine", "silence", "correct")


@dataclass
class InitiativeSystem:
    base: object
    controller: object
    sensor: object
    decoder: object
    agency: object = None
    version: str = "n1_timing"

    @classmethod
    def load(cls, base, devices=False, version="n1_timing"):
        e = restore(version)
        w = restore("n1_initiative_voice")
        if e["signals"] != EXTRA or w["styles"] != SAY:
            raise ValueError("different speech inventory")
        network = Openness()
        network.load_state_dict(e["model"])
        voice = DialogueVoice(w["alphabet"], 144, styles=SAY)
        voice.load_state_dict(w["model"])
        agent = None
        if devices:
            from .action_model import load_agency

            agent = load_agency()
        return cls(base, load_controller(), network.eval(), voice.eval(), agent, version)

    def perceive(self, text):
        logits = self.sensor(*batch_text([text]))[0]
        weights = logits.softmax(1)
        if weights.argmax() == 0:
            return "plain", None
        # Separate, calibrated invitation classifier. The prior gets all ordinary speech.
        extra = weights.new_zeros((1, len(SIGNALS)))
        extra[:, [SIGNALS.index(x) for x in ALIGNED]] = weights[:, 1:]
        return EXTRA[int(weights.argmax())], (weights[:, :1], extra)

    def express(self, style, variant, entity):
        device = next(self.decoder.parameters()).device

        def code(k, n):
            return F.one_hot(torch.tensor([k], device=device), n).float()

        return self.decoder.generate(
            code(SAY.index(style), len(SAY)),
            torch.zeros((1, len(ROLES)), device=device),
            torch.zeros((1, len(MOODS)), device=device),
            code(variant, VARIANTS),
            entity.to(device),
            limit=64,
        )[0]


class InitiatedConversation(Conversation):
    """State is branchable so an interruption can invalidate a whole speculative turn."""

    def __init__(self, system):
        super().__init__(system.base)
        self.system = system
        self.drive = None
        self.open = True
        self.sequence = 0
        self.story_variant = -1
        self.simulation = None
        self.gauges = GaugeMemory()
        self.pending_voice = None
        self.preview = None

    def _vocalize(self, style, role, mood, choice, entity, event):
        # Defer decoding until the send decision. Silent steps do not draft a message.
        self.pending_voice = (style, role, mood, choice, entity, event)
        return "", True

    def _parallel(self, speak, expected):
        """Use independent workers for the current words and the next latent decision."""
        started = threading.Event()

        @torch.inference_mode()
        def write():
            started.set()
            begin = time.perf_counter_ns()
            message = speak()
            return message, begin, time.perf_counter_ns()

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(write)
            if not started.wait(10):
                raise TimeoutError("speech did not start")
            before = time.perf_counter_ns()
            decision = self.system.controller(torch.tensor([[expected]]), self.drive)
            after = time.perf_counter_ns()
            message, a, b = future.result()
        self.preview = (expected, decision)
        return message, max(0, min(after, b) - max(before, a)) / 1000

    def branch(self):
        other = super().branch()
        other.gauges = GaugeMemory.restore(self.gauges.snapshot())
        if self.simulation is not None:
            other.simulation = self.simulation.branch()
        return other

    def _origin(self, track):
        if self.history is None:
            return None
        coefficient = self.history[0, TRACKS.index(track)]
        return self.steps[int(coefficient.argmax())] if coefficient.max() > 0.45 else None

    @torch.inference_mode()
    def step(self, text, day, *, ablate="", variant=None):
        special = "plain"
        contribution = None
        if text is not None:
            special, contribution = self.system.perceive(text)
        output = super().step(text, day, ablate=ablate, variant=variant, contribution=contribution)
        act = output["signal"]
        if special != "plain" and act == ALIGNED[EXTRA.index(special) - 1]:
            act = special
        return self.express(output, act, day)

    @torch.inference_mode()
    def correct(self, turn, intent):
        edited, row = super().correct(turn, intent)
        return edited, edited.express(row, intent, self.latest[-1])

    def express(self, out, act, day):
        work = "none"
        work_mode = "wait"
        device = None
        event = None
        if act == "idle" and self.simulation is not None:
            event = self.simulation.tick(self.system.agency, self.gauges)
            # A prior language-only correction cannot rewind a published action or its lesson.
            self.latest = self.undo = None
            out.update(can_feedback=False, can_undo=False)
            out["calibration"] = self.gauges.snapshot()
            work = event["report"]
            work_mode = event["mode"]
            device = event["device"]
            out["device"] = event
            if event["finished"]:
                self.simulation = None
        present = self.cue is not None or self.concepts.state is not None
        x = features(act, out["mood"], out["role"], present, work, work_mode, self.open)
        reuse = self.preview is not None and act == "idle" and x == self.preview[0]
        result = self.preview[1] if reuse else self.system.controller(torch.tensor([[x]]), self.drive)
        self.preview = None
        pending = self.pending_voice
        self.pending_voice = None
        self.drive = result.hidden
        mode = MODES[int(result.mode.argmax())]
        pace = PACE[int(result.pace.argmax())]
        speech = SAY[int(result.say.argmax())]
        if act != "idle":
            self.open = act not in ("silence", "listen", "pause", "bye")
        self.sequence += 1
        variant = (self.sequence - 1) % VARIANTS
        # Keep a single realization across a story; a silent thought does not consume one.
        if speech == "spark":
            self.story_variant = (self.story_variant + 1) % VARIANTS
        if speech in ("spark", "story", "twist"):
            variant = max(0, self.story_variant)
        source = self.turn
        entity = entity_tensor(None)
        track = "focus"
        if speech in ("recall", "memory_question"):
            value, source = self.recap(day)
            entity = entity_tensor(value)
            track = "episode"
        elif speech in ROLES[1:]:
            track = "actor"
            entity = self.person
            source = self._origin(track)
        elif speech.startswith(("warm_", "step_")):
            track = "affect"
            source = self._origin(track)
        elif event:
            track = "work"
            source = None
            entity = entity_tensor(device)
        out.update(overlap_us=0.0, used_preview=reuse)

        def render(speak):
            if mode != "both":
                return speak()
            expected = features("idle", out["mood"], out["role"], present, "none", "wait", self.open)
            message, out["overlap_us"] = self._parallel(speak, expected)
            return message

        if speech == "reply" and act != "idle" and pending is not None:
            out["text"], out["ended"] = render(lambda: Conversation._vocalize(self, *pending))
        elif speech == "quiet" or (act == "idle" and speech == "reply"):
            out.update(text="", ended=True, channel="quiet", style="quiet", source=None, sources=[])
        elif speech != "reply":
            requires_name = speech in ("named", "memory_question", "recall") or event is not None
            if requires_name and not entity.any():
                text, complete = "", True
            else:
                text, complete = render(lambda: self.system.express(speech, variant, entity))
            refs = list(dict.fromkeys([n for n in (source, self.turn if event is None else None) if n]))
            out.update(
                text=text,
                ended=complete,
                channel="speak" if text else "quiet",
                style=speech,
                track=track,
                source=source,
                sources=refs,
            )
        if event is not None and not self.open:
            out.update(text="", channel="quiet", style="quiet", source=None, sources=[])
        out.update(
            activity=mode,
            pace=pace,
            voluntary=bool(act == "idle" and out["text"]),
            thought_step=self.sequence,
            outgoing=bool(out["text"]),
            intention=act,
            delivery=round(float(1 - result.say.softmax(-1)[0, 0, 0]), 4),
            pending_work=self.simulation is not None,
        )
        return out
