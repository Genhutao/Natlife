"""Combine the learned initiative, message decoder, conversation and voluntary device work."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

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
    floor: object = None
    reader: object = None
    theatre: object = None
    continuation: object = None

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
        self.floor_state = None
        self.floor_action = "pass"
        self.floor_cue = "ordinary"
        self.delayed = None
        self.suspended = None
        self.story_source = None
        self.drive_source = None
        self.active_role = "none"
        self.subject = None
        self.cast_weights = self.third_party = None
        self.book = None
        if system.reader is not None:
            from .fact_session import Book

            self.book = Book()

    def clear_plan(self, *, new_day=False):
        self.subject = None
        self.drive = self.preview = self.suspended = self.drive_source = self.story_source = None
        if new_day:
            self.delayed = self.floor_state = None
            self.floor_action = "pass"
            self.floor_cue = "ordinary"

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
        if self.system.floor is not None:
            self.floor_cue, self.floor_action, self.floor_state = self.system.floor.sense(
                text, self.floor_state
            )
        reading = name_override = binding = view = role_confidence = None
        finding = None
        if self.book is not None and text is not None:
            finding = self.book.recall(self.system.reader, text, day)
        if text is not None:
            special, contribution = self.system.perceive(text)
            floor_takes_turn = self.floor_action == "listen" or (
                self.floor_cue == "release" and (self.suspended is not None or self.delayed is not None)
            )
            signal = None
            if self.system.theatre is not None and (
                self.system.theatre.perspective is not None
                or (not floor_takes_turn and self.floor_action != "quiet")
            ):
                if self.system.theatre.perspective is not None:
                    from .ensemble_cast import interpret

                    view = interpret(
                        self.system.theatre,
                        text,
                        self.active_role,
                        self.cast_weights,
                        self.third_party,
                        day,
                        self.turn + 1,
                        ablate=ablate,
                    )
                    binding = view.proposal
                    role_confidence = view.confidence
                    signal = binding.signal
                    name_override = view.name
                    if binding.route != "inherit":
                        reading = (view.reading, binding)
                else:
                    scene = self.system.theatre.perceive(text)
                    if self.system.theatre.memory is None:
                        signal, reading, name_override = self.system.theatre.project(
                            scene, self.active_role
                        )
                    else:
                        binding = self.system.theatre.memory.binding.propose(
                            scene, self.active_role, self.cast_weights, day, self.turn + 1, ablate=ablate
                        )
                        signal = binding.signal
                        if signal == "named":
                            name_override = scene.entity
                        if binding.route != "inherit":
                            reading = (scene, binding)
            # Yielding the floor affects speech, but a change of role still updates
            # the session. Otherwise a quiet exit can leave an old alias active.
            if floor_takes_turn and (
                view is None
                or signal is None
                or signal not in (*ROLES[1:], "role_exit")
                and not view.terse
            ):
                signal = "listen" if self.floor_action == "listen" else "other"
            if signal is not None:
                # Project onto the joint neural state *before* per-session supervised corrections.
                labels = torch.zeros(1, len(SIGNALS))
                labels[0, SIGNALS.index(signal)] = 1
                contribution = (torch.zeros(1, 1), labels)
                special = "plain"
        output = super().step(
            text,
            day,
            ablate=ablate,
            variant=variant,
            contribution=contribution,
            name_override=name_override,
            role_confidence=role_confidence,
        )
        act = output["signal"]
        if binding is not None:
            if binding.signal is None or act == binding.signal:
                self.cast_weights = binding.updated
                if view is not None:
                    self.third_party = view.other
            else:
                reading = None
        if (
            self.active_role != "none"
            and output["role"] != self.active_role
            and self.cast_weights is not None
            and (binding is None or binding.signal != act)
        ):
            # The base or corrected role head can win even when the scene head missed
            # the transition. Apply its transition to fast weights in the same turn.
            from .theatre_model import Interpretation

            gate = self.system.theatre.memory.binding
            cue = "exit" if output["role"] == "none" else "enter_" + output["role"]
            entity = self.person if output["role"] == "named" else torch.zeros_like(self.person)
            self.cast_weights = gate.propose(
                Interpretation(cue, entity, 1.0),
                self.active_role,
                self.cast_weights,
                day,
                self.turn,
                ablate=ablate,
                same_message=True,
            ).updated
        if special != "plain" and act == ALIGNED[EXTRA.index(special) - 1]:
            act = special
        if finding is not None:
            self.book = self.book.add(self.system.reader, text, day, self.turn)
            output["reader"] = dict(
                kind=finding.kind,
                certainty=round(finding.score(), 5),
                stored=len(self.book.notes),
                bytes=sum(n.size for n in self.book.notes),
            )
        if text is not None and self.system.continuation is not None:
            from .afterthought import Focus

            self.subject = None
            if (
                view is not None
                and reading is not None
                and self.floor_action == "pass"
                and not output.get("linked")
            ):
                self.subject = Focus(
                    view.reading.cue, self.turn, view.terse, variant=self.sequence % VARIANTS
                )
        return self.express(output, act, day, finding=finding, reading=reading)

    @torch.inference_mode()
    def correct(self, turn, intent):
        edited, row = super().correct(turn, intent)
        edited.subject = None
        edited.book = self.book
        edited.floor_action = "pass"
        edited.delayed = None
        edited.suspended = None
        return edited, edited.express(row, intent, self.latest[-1])

    def express(self, out, act, day, *, finding=None, reading=None):
        self.active_role = out["role"]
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
        deferred_turn = None
        resume = None
        if self.system.floor is not None and act != "idle":
            if self.floor_action == "quiet" and self.suspended is None and self.drive is not None:
                self.suspended = (self.drive, self.drive_source or self.turn - 1)
            elif self.floor_cue == "release" and self.suspended is not None and self.delayed is None:
                resume = self.suspended
            if self.floor_action != "quiet":
                self.suspended = None
            if self.floor_action == "defer":
                # Preserve a vocalization state rather than a second copy of the input.
                fields = {
                    k: out[k]
                    for k in (
                        "text",
                        "ended",
                        "style",
                        "source",
                        "sources",
                        "channel",
                        "track",
                        "mood",
                        "role",
                        "move",
                        "linked",
                        "match",
                    )
                }
                self.delayed = (self.turn, act, self.pending_voice, fields, finding, reading)
            elif self.floor_action == "resume" and self.delayed is not None:
                deferred_turn, act, self.pending_voice, fields, finding, reading = self.delayed
                out.update(fields)
                out["resumed"] = deferred_turn
                self.delayed = None
            elif self.floor_action != "quiet":
                self.delayed = None
        present = self.cue is not None or self.concepts.state is not None
        x = features(act, out["mood"], out["role"], present, work, work_mode, self.open)
        reuse = self.preview is not None and act == "idle" and x == self.preview[0]
        result = self.preview[1] if reuse else self.system.controller(torch.tensor([[x]]), self.drive)
        if resume is not None and event is None:
            prior, origin = resume
            continuation = features("idle", out["mood"], out["role"], present, "none", "wait", True)
            candidate = self.system.controller(torch.tensor([[continuation]]), prior)
            if MODES[int(candidate.mode.argmax())] != "wait":
                result = candidate
                deferred_turn = origin
                out["resumed"] = origin
        self.preview = None
        pending = self.pending_voice
        self.pending_voice = None
        self.drive = result.hidden
        mode = MODES[int(result.mode.argmax())]
        pace = PACE[int(result.pace.argmax())]
        speech = SAY[int(result.say.argmax())]
        if self.system.floor is not None:
            out.update(floor=self.floor_action, timing_cue=self.floor_cue)
            if self.floor_action in ("quiet", "defer"):
                speech = "quiet"
                if event is None:
                    pace = "rest"
                    mode = "wait"
        if act != "idle":
            self.drive_source = deferred_turn or self.turn
            self.open = act not in ("silence", "listen", "pause", "bye")
        self.sequence += 1
        variant = (self.sequence - 1) % VARIANTS
        # Keep a single realization across a story; a silent thought does not consume one.
        if speech == "spark":
            self.story_source = deferred_turn or self.turn
            self.story_variant = (self.story_variant + 1) % VARIANTS
        if speech in ("spark", "story", "twist"):
            variant = max(0, self.story_variant)
        source = deferred_turn or self.turn
        if speech in ("story", "twist") and self.story_source:
            source = self.story_source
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
        addition = None
        if act == "idle" and (self.floor_action != "pass" or event is not None or not self.open):
            self.subject = None
        if (
            self.subject is not None
            and act == "idle"
            and self.open
            and event is None
            and self.floor_action == "pass"
            and self.system.continuation is not None
        ):
            focus = self.subject
            if focus.turn != self.turn:
                self.subject = None
            else:
                narrative = self.system.theatre.narrative
                pick, sequence = self.system.continuation.consider(
                    focus,
                    out["mood"],
                    self.cast_weights,
                    self.system.theatre.memory.binding,
                    day,
                    narrative,
                )
                out.update(continuation=pick.action, continuation_confidence=round(pick.probability, 4))
                if pick.word is not None:
                    addition = pick
                    mode, pace, speech = "act", "rest", "anchored"
                    if narrative is not None and pick.narrative_step:
                        variant = focus.variant
                        mode, pace = "both", "normal"
                    source = pick.source
                    track = "episode"
                elif pick.action == "consider":
                    mode, pace, speech = "think", "soon", "quiet"
                elif pick.action == "quiet":
                    mode, pace, speech = "wait", "rest", "quiet"
                self.subject = replace(
                    focus, ticks=focus.ticks + 1, sent=focus.sent or addition is not None, state=sequence
                )
                if pick.action in ("inherit", "quiet"):
                    self.subject = None
        out.update(overlap_us=0.0, used_preview=reuse)

        def render(speak):
            if mode != "both":
                return speak()
            expected = features("idle", out["mood"], out["role"], present, "none", "wait", self.open)
            message, out["overlap_us"] = self._parallel(speak, expected)
            return message

        if addition is not None:
            if narrative is not None and addition.narrative_step:
                text, complete = render(
                    lambda: narrative.realize(addition.style, addition.word, out["role"], variant)
                )
            else:
                text, complete = render(
                    lambda: self.system.continuation.speak(addition, out["role"], variant)
                )
            refs = list(dict.fromkeys(i for i in (source, self._origin("actor"), self.turn) if i))
            out.update(
                text=text if complete else "",
                ended=complete,
                channel="speak" if complete and text else "quiet",
                style="anchored",
                track=track,
                source=source,
                sources=refs,
                linked=True,
            )
        elif (
            reading is None
            and finding
            and finding.words
            and finding.score() >= 0.70
            and speech != "quiet"
        ):
            # Pointer outputs contain only source spans, no synthesized evidence.
            refs = list(dict.fromkeys(finding.sources))
            if finding.bridge and finding.weight > 0.70:
                out["reader"]["candidate"] = finding.bridge
                out["reader"]["candidate_weight"] = round(finding.weight, 4)
            out.update(
                text="、".join(finding.words),
                ended=True,
                channel="concept",
                style="recall",
                track="episode",
                source=refs[0],
                sources=refs,
                linked=True,
                match=round(finding.score(), 5),
            )
        elif speech == "reply" and act != "idle" and pending is not None:
            if reading is not None and not out.get("linked"):
                scene, proposal = reading if isinstance(reading, tuple) else (reading, None)
                if proposal is None or proposal.route == "scene":
                    text, complete = render(
                        lambda: self.system.theatre.speak(scene, out["role"], variant)
                    )
                else:
                    text, complete = render(
                        lambda: self.system.theatre.memory.speak(proposal, out["role"], variant)
                    )
                if text and complete:
                    origin = proposal.source if proposal else None
                    role_turn = self._origin("actor") if out["role"] != "none" else None
                    refs = list(dict.fromkeys(i for i in (origin, role_turn, source) if i))
                    out.update(
                        text=text,
                        ended=True,
                        style="theatre",
                        scene=scene.cue,
                        track="actor",
                        channel="speak",
                        source=origin or role_turn or source,
                        sources=refs,
                        linked=bool(origin),
                    )
                else:
                    out["text"], out["ended"] = Conversation._vocalize(self, *pending)
            else:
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
        if act != "idle" and self.subject is not None and out.get("style") != "theatre":
            self.subject = None
        if deferred_turn and out.get("text") and not out.get("linked"):
            out.update(source=deferred_turn, sources=[deferred_turn])
        if event is not None and not self.open:
            out.update(text="", channel="quiet", style="quiet", source=None, sources=[])
        out.update(
            activity=mode,
            pace=pace,
            voluntary=bool(act == "idle" and out["text"]),
            thought_step=self.sequence,
            outgoing=bool(out["text"]),
            intention=act,
            delivery=0.0
            if self.floor_action in ("defer", "quiet")
            else (
                round(addition.probability, 4)
                if addition
                else 0.0
                if out.get("continuation") in ("quiet", "consider")
                else round(float(1 - result.say.softmax(-1)[0, 0, 0]), 4)
            ),
            pending_work=self.simulation is not None,
            pending_focus=self.subject is not None,
        )
        return out
