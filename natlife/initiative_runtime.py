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
from .live_activity import notify_parallel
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
    stance: object = None
    reflection: object = None
    learning: object = None
    verbatim: object = None
    affective: object = None
    resumption: object = None
    voice_return: object = None
    referent_share: object = None
    day_reader: object = None
    episode_graph: object = None
    utterance_scope: object = None
    listening: object = None
    claims: object = None
    places: object = None
    situational: object = None
    situation_voice: object = None
    frames: object = None
    quantities: object = None
    motives: object = None
    outcomes: object = None
    self_view: object = None
    practical: object = None
    occasions: object = None
    impulse: object = None
    impulse_voice: object = None
    impulse_composer: object = None
    novelty: object = None
    resonance: object = None
    link_voice: object = None
    continuity: object = None
    invite_voice: object = None
    invitation: object = None
    action_cue: object = None
    action_voice: object = None
    purpose: object = None
    purpose_voice: object = None
    joint_voice: object = None
    gist: object = None
    tasks: object = None
    interaction: object = None
    moment: object = None
    moment_voice: object = None
    imitation: object = None
    imitation_voice: object = None
    word_use: object = None
    word_voice: object = None
    episode: object = None
    episode_voice: object = None
    episode_axis: object = None
    exchange: object = None
    acting: object = None
    gesture: object = None
    adjustment: object = None
    reception: object = None
    inquiry: object = None
    sharing: object = None
    role_follow: object = None
    appraisal: object = None
    relationships: object = None
    role_entry: object = None
    grounded_voice: object = None
    basis_reader: object = None
    affect_follow: object = None
    stage_view: object = None
    program_sketch: object = None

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

    def perceive(self, text, invitation=None):
        logits = self.sensor(*batch_text([text]))[0]
        if getattr(self.floor, "coupled", False):
            # The correction shares its encoder with the floor controller.
            # Only this turn is read. Pending tasks retain their recurrent state.
            logits = logits + self.floor.readouts([text])[1]
        if invitation is not None:
            logits = invitation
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
        self.description_state = None
        self.day_memory = None
        self.episodes = None
        self.share_trace = None
        self.scene_focus = None
        self.recall_basis = None
        self.affect_follow_trace = None
        self.stage_view_state = None
        self.program_sketch_state = None
        from .recent_plan import RecentPlan

        self.plan_state = RecentPlan()
        self.conditional_state = None
        self.object_trace_state = None
        self.procedure_state = None
        self.volition_state = None
        self.nested_pronoun_state = None
        self.quoted_state = None
        self.environment_state = None
        self.reminder_state = None
        self.repair_state = None
        self.recent_utterances = ()
        self.definition_state = None
        self.tease_state = None
        self.opening_seed = self.opening_count = 0
        self.listening_state = None
        self.impressions = None
        self.book = None
        self.acquired = None
        self.tape = None
        self.frame_state = self.quantity_state = self.motive_state = None
        self.claim_state = self.place_state = self.situation_state = None
        self.affect_trace = self.outcome_state = self.last_exchange = None
        self.practical_state = None
        self.request_record = self.disposition = None
        self.interaction_memory = self.interaction_review = None
        self.diary = None
        self.live_flow = None
        self.allow_speech = False
        self.occasion_ready = None
        self.defer_occasion = False
        self.impulse_offer = None
        if getattr(system, "verbatim", None) is not None:
            from .verbatim import Tape

            self.tape = Tape()
        if system.learning is not None:
            from .growth_session import Acquired

            self.acquired = Acquired()
        if system.reader is not None:
            from .fact_session import Book

            self.book = Book()

    def seeded_variant(self, offset=0):
        """Stateful surface variation; seed zero preserves deterministic tests."""
        return (getattr(self, "speech_seed", 0) + offset) % VARIANTS

    def clear_plan(self, *, new_day=False):
        self.subject = None
        self.drive = self.preview = self.suspended = self.drive_source = self.story_source = None
        if getattr(self, "acquired", None) is not None:
            self.acquired = self.acquired.clear()
        if new_day:
            self.recent_utterances = ()
            self.episodes = self.share_trace = self.scene_focus = None
            self.recall_basis = None
            self.affect_follow_trace = None
            self.stage_view_state = None
            self.program_sketch_state = None
            self.listening_state = None
            self.occasion_ready = None
            self.impulse_offer = None
            if getattr(self, "diary", None) is not None:
                self.diary = replace(self.diary, focus=None, pending=None, previous=0)
            self.frame_state = self.quantity_state = self.motive_state = None
            self.claim_state = self.place_state = self.situation_state = None
            self.affect_trace = self.last_exchange = None
            self.practical_state = None
            self.request_record = self.disposition = None
            self.interaction_review = None
            if getattr(self, "outcome_state", None) is not None:
                self.outcome_state = self.outcome_state.clear()
            if getattr(self, "tape", None) is not None:
                from .verbatim import Tape

                self.tape = Tape()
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
            notify_parallel()
            before = time.perf_counter_ns()
            decision = self.system.controller(torch.tensor([[expected]]), self.drive)
            after = time.perf_counter_ns()
            message, a, b = future.result()
        self.preview = (expected, decision)
        return message, max(0, min(after, b) - max(before, a)) / 1000

    def branch(self):
        other = super().branch()
        other.recent_utterances = tuple(getattr(self, "recent_utterances", ()))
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
    def step(self, text, day, *, ablate="", variant=None, idea=None):
        role_before = self.active_role
        phrasing = self.seeded_variant(self.turn) if variant is None else variant
        plan_reading = correction_reading = nested_reading = quoted_reading = environment_reading = reminder_reading = forget_reading = condition_reading = object_reading = procedure_reading = volition_reading = time_reading = None
        if (
            text and not ablate and self.active_role == "none"
            and not getattr(getattr(self, "tape", None), "mode", 0)
            and self.simulation is None and self.delayed is None and self.suspended is None
            and self.floor_action in ("pass", "single")
        ):
            if self.acquired is not None or (
                getattr(self.system, "occasions", None) is not None and self.diary is not None
            ):
                from .memory_forget import apply as forget_memory

                self.diary, self.acquired, forget_reading = forget_memory(
                    getattr(self.system, "occasions", None), self.diary,
                    self.acquired, text, day.toordinal(), self.turn + 1, phrasing,
                )
            from .nested_pronoun import step as nested_turn

            self.nested_pronoun_state, nested_reading = nested_turn(
                self.nested_pronoun_state, text, self.turn + 1, phrasing
            )
            from .quoted_statement import step as quoted_turn

            self.quoted_state, quoted_reading = quoted_turn(
                self.quoted_state, text, self.turn + 1, phrasing
            )
            from .environment_query_dialogue import step as environment_turn

            self.environment_state, environment_reading = environment_turn(
                self.environment_state, text, day.toordinal(), self.turn + 1, phrasing
            )
            from .reminder_dialogue import step as reminder_turn

            self.reminder_state, reminder_reading = reminder_turn(
                self.reminder_state, text, day.toordinal(), self.turn + 1, phrasing
            )
            from .recent_plan import step as plan_turn

            self.plan_state, plan_reading = plan_turn(
                self.plan_state, text, day.toordinal(), self.turn + 1, phrasing
            )
            from .conditional_plan import step as condition_turn

            self.conditional_state, condition_reading = condition_turn(
                self.conditional_state, text, day.toordinal(), self.turn + 1, phrasing
            )
            from .object_trace import step as object_turn

            self.object_trace_state, object_reading = object_turn(
                self.object_trace_state, text, day.toordinal(), self.turn + 1, phrasing
            )
            from .procedure_plan import step as procedure_turn

            self.procedure_state, procedure_reading = procedure_turn(
                self.procedure_state, text, day.toordinal(), self.turn + 1, phrasing
            )
            from .volition_attribution import step as volition_turn

            self.volition_state, volition_reading = volition_turn(
                self.volition_state, text, day.toordinal(), self.turn + 1, phrasing
            )
            occasions = getattr(self.system, "occasions", None)
            if occasions is not None:
                from .event_time_correction import apply as move_event_date
                from .event_correction import apply as correct_event

                self.diary, time_reading = move_event_date(
                    occasions, self.diary, text, day.toordinal(), self.turn + 1, phrasing
                )
                self.diary, correction_reading = correct_event(
                    occasions, self.diary, text, day.toordinal(), self.turn + 1, phrasing
                )
        if forget_reading is not None:
            self.witness = self.delivery_option = None
            out = self._operate(
                day, forget_reading.text, "forget", forget_reading.report(),
                forget_reading.sources, ablate, phrasing,
            )
        elif nested_reading is not None:
            self.witness = self.delivery_option = None
            out = self._operate(
                day, nested_reading.text, "nested", nested_reading.report(),
                nested_reading.sources, ablate, phrasing,
            )
        elif quoted_reading is not None:
            self.witness = self.delivery_option = None
            out = self._operate(
                day, quoted_reading.text, "quote", quoted_reading.report(),
                quoted_reading.sources, ablate, phrasing,
            )
        elif environment_reading is not None:
            self.witness = self.delivery_option = None
            out = self._operate(
                day, environment_reading.text, "environment", environment_reading.report(),
                environment_reading.sources, ablate, phrasing,
            )
        elif reminder_reading is not None:
            self.witness = self.delivery_option = None
            out = self._operate(
                day, reminder_reading.text, "reminder", reminder_reading.report(),
                reminder_reading.sources, ablate, phrasing,
            )
        elif condition_reading is not None:
            self.witness = self.delivery_option = None
            out = self._operate(
                day, condition_reading.text, "condition", condition_reading.report(),
                condition_reading.sources, ablate, phrasing,
            )
        elif object_reading is not None:
            self.witness = self.delivery_option = None
            out = self._operate(
                day, object_reading.text, "object_trace", object_reading.report(),
                object_reading.sources, ablate, phrasing,
            )
        elif procedure_reading is not None:
            self.witness = self.delivery_option = None
            out = self._operate(
                day, procedure_reading.text, "procedure", procedure_reading.report(),
                procedure_reading.sources, ablate, phrasing,
            )
        elif volition_reading is not None:
            self.witness = self.delivery_option = None
            out = self._operate(
                day, volition_reading.text, "volition", volition_reading.report(),
                volition_reading.sources, ablate, phrasing,
            )
        elif time_reading is not None:
            self.witness = self.delivery_option = None
            out = self._operate(
                day, time_reading.text, "time_correction", time_reading.report(),
                time_reading.sources, ablate, phrasing,
            )
        elif correction_reading is not None:
            self.witness = self.delivery_option = None
            out = self._operate(
                day, correction_reading.text, "correction", correction_reading.report(),
                correction_reading.sources, ablate, phrasing,
            )
        elif plan_reading is not None:
            self.witness = self.delivery_option = None
            out = self._operate(
                day, plan_reading.text, "plan", plan_reading.report(),
                plan_reading.sources, ablate, phrasing,
            )
        elif text and not ablate and getattr(self.system, "utterance_scope", None) is not None:
            from .scoped_turn import step

            self.witness = self.delivery_option = None
            out = step(self, text, day, variant, idea)
        else:
            out = self._read_turn(text, day, ablate=ablate, variant=variant, idea=idea)
        if text and out.get("role") in ROLES[1:]:
            from .role_manner import parse as parse_manner
            from .role_manner import speak as speak_manner

            role_manner = parse_manner(text)
            if role_manner is not None:
                # Only an explicit user-requested role manner is applied. It
                # never becomes a persistent default personality.
                line = speak_manner(
                    role_manner,
                    variant if variant is not None else self.seeded_variant(self.turn),
                )
                out.update(text=line, ended=True, outgoing=True,
                           channel="speak", style=out["role"])
                out["role_manner"] = dict(role=role_manner.role,
                                          trait=role_manner.trait,
                                          scold=role_manner.scold,
                                          default_persona=False)
        if getattr(self.system, "basis_reader", None) is not None:
            from .recall_basis import after

            self.recall_basis = after(self, out, day.toordinal(), forget=bool(ablate))
        if getattr(self.system, "affect_follow", None) is not None:
            from .affect_follow import accept

            if ablate or out.get("corrected") or self.active_role != "none":
                self.affect_follow_trace = None
            elif text is not None or out.get("outgoing") or out.get("text"):
                self.affect_follow_trace = accept(self, out, day.toordinal(), time.monotonic())
        if getattr(self.system, "stage_view", None) is not None:
            from .stage_view import accept as stage_accept

            self.stage_view_state = None if ablate else stage_accept(
                self, out, day.toordinal(), time.monotonic()
            )
        if text and not ablate:
            role_after = self.active_role
            if role_before != role_after or (role_before != "none" and role_after != "none"):
                self.recent_utterances = ()
            elif out.get("style") not in ("verbatim", "role_prompt", "role_keep", "role_exit"):
                prior = tuple(getattr(self, "recent_utterances", ()))
                number = int(out.get("turn", getattr(self, "turn", 0)))
                self.recent_utterances = (*prior, (number, str(text)))[-2:]
        return out

    def _read_turn(self, text, day, *, ablate="", variant=None, idea=None):
        self.witness = None
        self.delivery_option = None
        performance_exit = None
        exit_variant = self.seeded_variant(self.turn) if variant is None else variant
        if text is not None and not ablate and self.active_role == "none":
            from .performance_exit_dialogue import EXIT_LINES, Split, split

            exit_direction = split(text)
            if exit_direction is not None and not exit_direction.remainder:
                return self._operate(
                    day,
                    EXIT_LINES[exit_variant % len(EXIT_LINES)],
                    "role_exit",
                    dict(
                        event="performance_exit",
                        action="clear_performance",
                        command=exit_direction.command,
                        released=True,
                        written=False,
                        confidence=0.98,
                    ),
                    (self.turn + 1,),
                    ablate,
                    variant,
                )
            if exit_direction is not None:
                performance_exit = Split(exit_direction.command, exit_direction.remainder)
                text = exit_direction.remainder
        program = getattr(self.system, "program_sketch", None)
        if (
            program is not None and text is not None and not ablate
            and self.active_role == "none" and self.delayed is None and self.suspended is None
            and self.simulation is None and self.floor_action in ("pass", "single")
            and not getattr(getattr(self, "tape", None), "mode", 0)
        ):
            from .self_question_dialogue import propose as self_question_early

            guard_variant = self.seeded_variant(self.turn) if variant is None else variant
            clarify_self = self_question_early(text, self.turn + 1, guard_variant) is not None
            if clarify_self:
                reply = None
            else:
                reply, self.program_sketch_state = program.step(
                    text, getattr(self, "program_sketch_state", None)
                )
            if reply is not None:
                return self._operate(
                    day, reply.text, "program", reply.report, (self.turn + 1,), ablate, variant
                )
        if (text and variant is None and not ablate and getattr(self.system, "adjustment", None)
                and self.live_flow is not None and self.floor_action == "pass"):
            from .word_adjustment_session import preference

            self.delivery_option = preference(self, day.toordinal())
        if text is None and getattr(self, "occasion_ready", None) is not None:
            from .occasion_review import follow

            return follow(self, day, self._converse(None, day, ablate=ablate, variant=variant))
        if text is None and getattr(self, "impulse_offer", None) is not None:
            from .impulse_session import draft

            return draft(
                self, day, self._converse(None, day, ablate=ablate, variant=variant), self.impulse_offer
            )
        if text is not None:
            self.occasion_ready = self.impulse_offer = None
        if text is None:
            return self._converse(text, day, ablate=ablate, variant=variant)
        from .verbatim import Tape

        now = day.toordinal()
        tape = (
            self.tape.retain(now, self.turn + 1)
            if self.tape is not None and ablate != "focus"
            else Tape()
        )
        copy = self.system.verbatim.decide(text, tape, self.turn + 1) if self.tape is not None else None
        frames = getattr(self.system, "frames", None)
        reading = None
        trace = getattr(self, "frame_state", None)
        counts = getattr(self, "quantity_state", None)
        quantity = getattr(self.system, "quantities", None)
        ledger = getattr(self, "claim_state", None)
        claims = getattr(self.system, "claims", None)
        place_trace = getattr(self, "place_state", None)
        places = getattr(self.system, "places", None)
        link = None
        task_trace = getattr(self, "situation_state", None)
        situation = getattr(self.system, "situational", None)
        task = None
        practical = getattr(self.system, "practical", None)
        # Updated only from utterances. Quoted commands and role-play are
        # outside this session's real plans. An interruption may discard
        # the entire branch, including tentative changes of topic.
        earlier = getattr(self, "practical_state", None)
        plans = None
        phrasing = self.seeded_variant(self.turn) if variant is None else variant
        style = "participants"
        occasion_checked = False
        # Explicit preference statements and definition questions are kept
        # distinct before the broad conversational-topic classifier. The
        # former is a persistent typed value; the latter must never be
        # mislabeled as an interest/preference question.
        if (
            reading is None and text is not None and self.active_role == "none"
            and copy is None and not tape.mode and not ablate
            and self.simulation is None and not self.delayed and not self.suspended
            and self.floor_action in ("pass", "single")
        ):
            from .dialogue_repair import propose as repair_turn

            from .gratitude_dialogue import propose as gratitude_turn

            gratitude_result = gratitude_turn(text, self.turn + 1, phrasing)
            if gratitude_result is not None:
                reading, style = gratitude_result, "gratitude"
            repair_result = repair_turn(self.repair_state, text, self.turn + 1, phrasing) if reading is None else None
            if repair_result is not None:
                reading, style = repair_result, "repair"
            if reading is None:
                from .tease_dialogue import propose as tease_turn
                from .touch_dialogue import propose as touch_turn

                touch_result = touch_turn(text, self.turn + 1, phrasing)
                if touch_result is not None:
                    reading, style = touch_result, "touch"
                else:
                    tease_result = tease_turn(
                        self.tease_state, text, self.turn + 1, phrasing
                    )
                    if tease_result is not None:
                        reading, style = tease_result, "tease"
                    if reading is None:
                        from .intimate_semantics import propose as intimate_turn

                        intimate_result = intimate_turn(text, self.turn + 1, phrasing)
                        if intimate_result is not None:
                            reading, style = intimate_result, "intimacy"
                    if reading is None:
                        from .self_question_dialogue import propose as self_question_turn

                        self_question_result = self_question_turn(text, self.turn + 1, phrasing)
                        if self_question_result is not None:
                            reading, style = self_question_result, "self_question"
                    if reading is None:
                        from .comparison_dialogue import propose as comparison_turn

                        comparison_result = comparison_turn(text, self.turn + 1, phrasing)
                        if comparison_result is not None:
                            reading, style = comparison_result, "comparison"
                    if reading is None:
                        from .utterance_link_dialogue import propose as utterance_link_turn

                        link_result = utterance_link_turn(
                            text, getattr(self, "recent_utterances", ()), self.turn + 1, phrasing
                        )
                        if link_result is not None:
                            reading, style = link_result, "utterance_link"
                    if reading is None:
                        from .clarify_input_dialogue import propose as clarify_turn

                        clarify_result = clarify_turn(text, self.turn + 1, phrasing)
                        if clarify_result is not None:
                            reading, style = clarify_result, "clarify_input"
                    if reading is None:
                        from .user_identity_dialogue import propose as user_identity_turn

                        identity_result = user_identity_turn(text, self.turn + 1, phrasing)
                        if identity_result is not None:
                            reading, style = identity_result, "user_identity"
                    if reading is None:
                        from .translation_dialogue import propose as translation_turn

                        translation_result = translation_turn(text, self.turn + 1, phrasing)
                        if translation_result is not None:
                            reading, style = translation_result, "translation"
            emotion_priority = False
            if (
                reading is None and text and not ablate
                and self.active_role == "none"
                and getattr(self.system, "affective", None) is not None
            ):
                from .affective_bridge import prioritize_self_affect

                emotion_priority = prioritize_self_affect(
                    self.system.affective, getattr(self, "affect_trace", None), text,
                    self.turn + 1, now,
                )
            if reading is None and getattr(self.system, "occasions", None) is not None:
                from . import salient_memory
                from .occasion_dialogue import habit_request

                habit_field = habit_request(text)
                if habit_field is not None and self.diary is not None:
                    from .occasion_dialogue import present as present_occasion

                    state, outcome = self.system.occasions.step(
                        self.diary, text, now, self.turn + 1,
                        threshold=0.55, mode="walk", budget=12,
                    )
                    self.diary = state
                    answered = present_occasion(self.system.occasions, state, outcome)
                    if answered is None:
                        from .occasion_dialogue import Recall

                        answered = Recall(
                            "眼下没有足够的习惯记录，我不能把某个单次经历当成长期习惯。",
                            (), dict(event="missing", field=habit_field, habit=False,
                                     verified=True, confidence=1.0),
                        )
                    reading, style = answered, "occasion"
                    occasion_checked = True
                elif salient_memory.statement(text):
                    from .occasion_dialogue import hear as hear_occasion

                    self.diary, salient = hear_occasion(
                        self.system.occasions, self.diary, text, now, self.turn + 1,
                        available=True, background=False,
                    )
                    if salient is not None and salient.details.get("event") in (
                        "record", "append", "amend"
                    ):
                        if not emotion_priority:
                            reading, style = salient, "occasion"
                        occasion_checked = True
                elif salient_memory.question(text):
                    state, outcome = self.system.occasions.step(
                        self.diary, text, now, self.turn + 1,
                        threshold=0.55, mode="walk", budget=12,
                    )
                    self.diary = state
                    if outcome is not None and outcome.status == "answer":
                        from .occasion_dialogue import present as present_occasion

                        answered = present_occasion(self.system.occasions, state, outcome)
                        if answered is not None:
                            reading, style = answered, "occasion"
                            occasion_checked = True
            if reading is None and self.acquired is not None:
                from .preference_dialogue import propose as preference_turn

                preference_result = preference_turn(
                    self.acquired, text, now, self.turn + 1, phrasing
                )
                if preference_result is not None:
                    self.acquired = preference_result.state
                    reading, style = preference_result, "preference"
            if reading is None:
                from .definition_dialogue import follow as definition_follow
                from .definition_dialogue import propose as definition_turn

                definition_result = definition_follow(
                    self.definition_state, text, self.turn + 1, phrasing
                )
                if definition_result is None:
                    definition_result = definition_turn(text, phrasing, self.turn + 1)
                if definition_result is not None:
                    reading, style = definition_result, "definition"
            if reading is None and getattr(self.system, "occasions", None) is not None:
                from .occasion_bank import Focus
                from .occasion_dialogue import compound_answer
                from .occasion_dialogue import present as present_occasion
                from .occasion_dialogue import requested_fields

                fields = requested_fields(text)
                model = self.system.occasions
                item = model.reader.read(text) if fields else None
                if item is not None and item.action == "query" and item.confidence >= 0.65:
                    trial = outcome = None
                    follow = any(k in text for k in ("那次", "那顿", "刚才那", "上一件"))
                    if (follow and self.diary is not None and self.diary.focus is not None
                            and self.diary.focus.episode > 0):
                        current = model.advance(self.diary, now, self.turn + 1)
                        number = current.focus.episode - 1
                        if 0 <= number < len(current.rows):
                            row = current.rows[number]
                            focus = Focus(
                                item.target, tuple(c for c in row.cells if c.field != item.target),
                                self.turn + 1, now,
                            )
                            trial, outcome = model.answer(
                                current, focus, mode="walk", budget=12, batch=3
                            )
                    if outcome is None:
                        trial, outcome = model.step(
                            self.diary, text, now, self.turn + 1,
                            threshold=0.65, mode="walk", budget=12,
                        )
                    if (outcome is not None and outcome.status == "answer"
                            and outcome.trust >= 0.95):
                        answered = present_occasion(model, trial, outcome)
                        if answered is not None:
                            combined = compound_answer(model, trial, outcome, text) if len(fields) >= 2 else None
                            self.diary = trial
                            reading, style = (combined or answered), "occasion"
                            occasion_checked = True
        tasks = getattr(self.system, "tasks", None)
        social = None
        # A live, attributed location can answer a focused source question
        # before a discourse reader treats a short "who" as a new speaker.
        # Candidate states stay immutable and still need the floor projection.
        without = "memory" if ablate == "focus" else ""
        if (getattr(self, "recall_basis", None) and not ablate and copy is None and not tape.mode
                and not self.description_state):
            from .recall_basis import propose as cite_recollection

            reading = cite_recollection(self, text, now, phrasing)
            if reading is not None:
                style = "word_use"
        if (
            reading is None and place_trace is not None
            and getattr(getattr(places, "view", None), "location_reader", False)
            and copy is None and not tape.mode and not ablate
            and (idea is None or idea[1] is None)
            and self.active_role == "none" and not self.description_state
            and self.simulation is None and not self.delayed and not self.suspended
            and self.floor_action in ("pass", "single")
        ):
            if getattr(self, "acquired", None) is not None:
                from .place_bridge import ConceptLink

                link = ConceptLink(self.system.learning.graph, self.acquired.memory, ablate)
            place_trace, reading = places.anchored(
                place_trace, text, self.turn + 1, now, variant=phrasing, link=link
            )
            if reading is not None:
                style = "place"
        # Consult the actor's short-lived scene before the generic echo and
        # gesture readers. An explicit copy or a held floor takes precedence.
        actor = getattr(self.system, "role_entry", None)
        if (reading is None and getattr(self.system, "stage_view", None) is not None
                and copy is None and not tape.mode and not ablate):
            from .stage_view import propose as in_scene

            reading = in_scene(self, text, now, phrasing, time.monotonic())
            if reading is not None:
                style = "role_prompt" if reading.details.get("release") else "word_use"
        if (reading is None and hasattr(actor, "propose_scene")
                and self.active_role != "none"
                and copy is None and not tape.mode and not ablate
                and self.simulation is None and not self.delayed and not self.suspended
                and self.floor_action in ("pass", "single")):
            recalled = actor.propose_scene(self, text, now, phrasing, time.monotonic())
            if recalled is not None:
                reading, style = recalled, "word_use"
        # A complete witnessed event must be offered to the episode reader
        # before a short preference/link reader can turn one food mention into
        # a lasting taste claim. The occasion reader remains optional and has
        # no effect when the utterance is not an admissible event or query.
        occasions = getattr(self.system, "occasions", None)
        if (reading is None and not occasion_checked and occasions is not None and copy is None and not tape.mode
                and not ablate and self.active_role == "none"):
            from .occasion_dialogue import hear

            background = getattr(self, "defer_occasion", False) and self.simulation is None
            priority = None
            if getattr(occasions, "context_reader", None) is not None:
                from .trace_context_priority import propose as priority_propose

                priority = priority_propose(
                    occasions, getattr(self, "diary", None), text, now, self.turn + 1,
                    available=True, forget=False, background=background,
                )
            if priority is not None:
                self.diary, option = priority
            else:
                self.diary, option = getattr(occasions, "hear", hear)(
                    occasions, getattr(self, "diary", None), text, now, self.turn + 1,
                    available=True, forget=ablate == "focus", background=background,
                )
            occasion_checked = True
            if option is not None:
                reading, style = option, "occasion"
        # A delivered, attributed affect reply gives its short follow-up
        # question a more specific owner than the generic turn-link reader.
        if (reading is None and getattr(self.system, "affect_follow", None) is not None
                and copy is None and not tape.mode and not ablate and self.active_role == "none"):
            from .affect_follow import propose as affect_reply

            response = affect_reply(self, text, now, phrasing, time.monotonic())
            if response is not None:
                reading, style = response, "word_use"
        if (reading is None and getattr(self.system, "turn_link", None) is not None and copy is None and not tape.mode
                and not ablate and self.simulation is None and not self.delayed and not self.suspended
                and self.floor_action in ("pass", "single")):
            from .turn_link_session import propose as link_reply

            linked = link_reply(self, text, now, phrasing, time.monotonic())
            if linked is not None:
                reading, style = linked, "word_use"
        # Address lookup competes with starting an echo, never with a running
        # tape, an explicit span, a pending task or a suspended conversation.
        if (reading is None and getattr(self.system, "inquiry", None) and not tape.mode and not ablate
                and self.simulation is None and not self.delayed and not self.suspended
                and self.floor_action in ("pass", "single", "quiet")
                and (copy is None or copy.kind in ("continuous", "once", "last_user", "last_reply"))):
            from .word_inquiry_session import propose as inquire

            query = inquire(self, text, now, phrasing, time.monotonic())
            if query and (not copy or query.report()["move"] == "speech"):
                reading, style, copy = query, "word_use", None
        if (
            reading is None
            and getattr(self.system, "purpose", None) is not None
            and not tape.mode
            and copy is None
            and not ablate
        ):
            from .purpose_session import interpret

            imitation = getattr(self.system, "imitation", None)
            if getattr(self.system, "word_use", None):
                from .word_use_session import propose

                social = propose(self, text, now, phrasing)
            if imitation and social is None:
                from .imitation_session import respond

                social = respond(self, imitation, self.system.imitation_voice, text, now, phrasing)
            if social is None:
                social = interpret(self, text, now, phrasing)
        feedback = getattr(self.system, "interaction", None)
        if reading is None and feedback and not ablate and copy is None and not tape.mode:
            reading = feedback.propose(self, text, now, phrasing)
            if reading is not None:
                # A query with no consolidated habit may still have a recent
                # witnessed answer. Never commit a long-term preference from it.
                proposed = social.report() if social is not None else {}
                missing = reading.report()
                if (missing.get("intent") == "query" and missing.get("angle") == "unclear"
                        and proposed.get("intent") == "adjustment"
                        and proposed.get("attitude") != "none" and proposed.get("origin")):
                    reading, style = social, "word_use"
                else:
                    style = "interaction"
        if reading is None and tasks is not None and not tape.mode and ablate != "tasks":
            reading = tasks.propose(self, text, now, phrasing, ablate=ablate, dialogue=social)
            if reading is not None:
                style = "request"
                copy = None
                if getattr(self.system, "purpose", None) is not None and not ablate:
                    from .purpose_session import witness

                    witness(self, reading, text)
        performing = self.description_state and self.description_state.valid(now, self.turn + 1)
        native = self.day_memory
        reader = getattr(self.system, "day_reader", None)
        # A short-lived preference and a slower acquired tendency may both
        # observe this turn. Neither gets to treat a quotation as an event.
        short = reading.report() if style == "word_use" and reading is not None else {}
        move = short.get("move") if short.get("intent") == "link" else None
        joint = move in ("like", "change", "avoid", "erase", "missing", "recall", "ask")
        if (reader is not None and (reading is None or joint) and not copy and not tape.mode and not ablate
                and self.simulation is None and not performing and self.active_role == "none"
                and not self.suspended and not self.delayed and self.floor_action in ("pass", "single")):
            context = getattr(getattr(self, "live_flow", None), "context", None)
            native, learned = reader.turn(
                native, text, day, self.turn + 1,
                move=move, origin=short.get("origin", 0), variant=phrasing,
                mood=getattr(context, "mood", None),
            )
            # Keep listening to the short channel for a direct assertion
            # and for a witnessed episodic reply before a habit has formed.
            if learned is not None and (not joint or move == "missing"
                    or (move in ("recall", "ask") and learned.report().get("selected"))):
                reading, style = learned, "day_memory"
        episodes = getattr(self, "episodes", None)
        graph = getattr(self.system, "episode_graph", None)
        if (graph is not None and reading is None and not copy and not tape.mode and not ablate
                and self.simulation is None and not performing and not self.suspended and not self.delayed
                and self.floor_action in ("pass", "single")):
            from .episode_session import propose as trace_episode

            episodes, grounded = trace_episode(self, text, now, phrasing, time.monotonic())
            if grounded is not None:
                reading, style = grounded, "episode"
        if reading is None and social is not None and not performing:
            reading = social
            style = reading.report()["event"]
        entry = None
        if (
            actor
            and reading is None
            and not copy
            and not tape.mode
            and not ablate
            and self.simulation is None
        ):
            if hasattr(actor, "scene"):
                entry, direction = actor.scene(
                    text, self.description_state, now, self.turn + 1, phrasing, self.active_role
                )
                if (direction is not None and not self.suspended and not self.delayed
                        and self.floor_action in ("pass", "single")):
                    reading, style = direction, "role_prompt"
            else:
                entry = actor.perceive(text)
            if self.active_role == "none" and entry.kind in ("exit", "stay"):
                # Without a current performance there is no role to renew or end.
                entry = None
            if (
                entry
                and entry.kind == "describe"
                and not self.suspended
                and self.floor_action in ("pass", "single")
            ):
                from .occasion_dialogue import Recall

                style = "role_prompt"
                reading = Recall(
                    actor.describe(phrasing),
                    (self.turn + 1,),
                    dict(event=style, intent="clarify_role", confidence=entry.confidence),
                )
        if reading is None and social is not None:
            # A role-specific reading may depend on both sides of a cast.
            # Unrelated utterances keep the ordinary dialogue proposal.
            reading = social
            style = reading.report()["event"]
        if (
            reading is None
            and copy is None
            and not tape.mode
            and self.active_role == "none"
            and (not entry or entry.kind in ("pass", "block"))
        ):
            if idea and ablate != "focus":
                reader, displayed = idea
                reading = reader.answer(text, displayed)
                if reading is not None:
                    style = "reverie"
            if reading is None and getattr(self.system, "action_cue", None) is not None:
                from .action_follow import follow

                reading = follow(self, text, now, self.live_flow if not ablate else None, phrasing)
                if reading is not None:
                    style = "action_follow"
            if reading is None and getattr(self.system, "invitation", None) is not None:
                from .invite_session import invitation

                reading = invitation(self, text, now, self.live_flow if not ablate else None, phrasing)
                if reading is not None:
                    style = "invitation" if reading.act in ("invite", "new_topic", "take") else "contact"
            if reading is None and places is not None:
                if getattr(self, "acquired", None) is not None:
                    from .place_bridge import ConceptLink

                    link = ConceptLink(self.system.learning.graph, self.acquired.memory, ablate)
                place_trace, reading = places.step(
                    place_trace, text, self.turn + 1, now, without=without, variant=phrasing, link=link
                )
                if reading is not None:
                    style = "place"
            if reading is None and claims is not None:
                ledger, reading = claims.step(
                    ledger,
                    text,
                    self.turn + 1,
                    now,
                    without=without,
                    variant=self.seeded_variant(self.turn) if variant is None else variant,
                )
                if reading is not None:
                    style = "claim"
            trials = getattr(self.system, "outcomes", None)
            if reading is None and trials is not None:
                reading = trials.step(
                    getattr(self, "outcome_state", None),
                    text,
                    self.turn + 1,
                    now,
                    variant=phrasing,
                    without=without,
                )
                if reading is not None:
                    style = "outcome"
            if reading is None and situation is not None:
                task_trace, task = situation.step(task_trace, text, self.turn + 1, now, without=without)
                if task and not task.committed and task.known and task.text:
                    reading = task
                    style = "situation"
            if reading is None and frames is not None:
                trace, reading = frames.step(trace, text, self.turn + 1, now, without=without)
            if reading is None and quantity is not None:
                style = "quantity"
                counts, reading = quantity.step(
                    counts,
                    text,
                    self.turn + 1,
                    now,
                    without=without,
                    variant=variant if variant is not None else self.seeded_variant(self.turn),
                )
            if practical is not None:
                plans, option = practical.step(
                    None if ablate == "focus" else earlier, text, self.turn + 1
                )
                if reading is None and option is not None:
                    reading = option
                    style = "practical"
        if occasions is not None and not occasion_checked and short.get("intent") != "recall_basis":
            from .occasion_dialogue import hear

            self.diary, option = getattr(occasions, "hear", hear)(
                occasions,
                getattr(self, "diary", None),
                text,
                now,
                self.turn + 1,
                available=reading is None
                and copy is None
                and not tape.mode
                and self.active_role == "none",
                forget=ablate == "focus",
                background=getattr(self, "defer_occasion", False) and self.simulation is None,
            )
            if option is not None:
                reading, style = option, "occasion"
        if practical is not None:
            # A different expert can suspend the current focus without
            # turning its utterance into a new planning fact.
            if (
                (reading is not None and style != "practical")
                or copy is not None
                or tape.mode
                or self.active_role != "none"
            ):
                if earlier is not None and ablate != "focus":
                    from .practical_model import State

                    plans = State(earlier.topics, self.turn + 1, 0)
                else:
                    plans = None
            self.practical_state = plans
        directed = style in (
            "request",
            "purpose",
            "conversation",
            "interaction",
            "role_prompt",
            "day_memory",
            "episode",
            "imitation",
            "word_use",
            "preference",
            "definition",
            "repair",
            "touch",
            "tease",
        ) or (style == "action_follow" and reading is not None and reading.intent == "again")
        projection = (
            self._projection(
                text,
                single=style == "quantity",
                directed=directed,
                yielding=bool(style == "word_use" and reading.report().get("release")),
                inquiry=bool(style == "word_use" and reading.report().get("intent") == "inquiry"),
            )
            if reading is not None
            else None
        )
        if projection is not None:
            message = reading.text
            if style == "situation":
                pattern = {"ask_goal": "task", "ask_limit": "obstacle", "ask_both": "together"}[
                    task.action
                ]
                message = self.system.situation_voice.utter(
                    pattern, phrasing, T=task.goal, V=task.constraint
                )
            result = self._operate(
                day, message, style, reading.report(), reading.sources, ablate, variant
            )
            if style == "role_prompt" and hasattr(reading, "state"):
                self.description_state = reading.state
            if style == "repair":
                self.repair_state = reading.state
            if style == "comparison":
                self.repair_state = reading.state
            if style == "definition":
                self.definition_state = reading.state
            if style == "tease":
                self.tease_state = reading.state
            if style == "word_use":
                self.witness = getattr(reading, "witness", None)
            if style == "word_use" and reading.binding is not None:
                self.cast_weights = reading.binding.updated
                result.update(scene=reading.details["intent"])
            if style == "interaction":
                self.interaction_memory, self.interaction_review = reading.memory, reading.revision
                self.disposition = reading.disposition
            if style == "request":
                self.request_record, self.disposition = reading.record, reading.disposition
                if not reading.text:
                    result.update(
                        channel="quiet",
                        intention="silence",
                        outgoing=False,
                        delivery=0.0,
                        activity="wait",
                        pace="rest",
                    )
            if style == "invitation" and reading.act == "take":
                result.update(intention="listen")
            if style == "contact":
                if reading.act in ("withhold", "withdraw"):
                    result.update(intention="silence")
                elif reading.act == "solitude":
                    result.update(intention="lonely", mood="lonely")
                elif reading.act == "unsure":
                    result.update(intention="listen")
            if style == "occasion" and self.diary.pending is not None:
                self.open = True
            if (
                style in ("place", "claim")
                and frames is not None
                and reading.committed
                and any(v in ("hearsay", "attributed", "belief") for v in reading.views)
            ):
                # Both experts describe this one event. Only the selected one
                # speaks. The second stores participant roles, not world facts.
                trace, also = frames.alongside(trace, text, self.turn, now, without=without)
                if also is not None:
                    result["participant_observation"] = also
            if style == "outcome":
                self.outcome_state = reading.state
            if style == "place":
                self.place_state = place_trace
                if link is not None:
                    self.acquired = link.commit(self.acquired, place_trace, reading, self.turn, now)
                    result["growth"] = self.acquired.metrics()
            if style == "situation":
                self.situation_state = task_trace
            if style == "claim":
                self.claim_state = ledger
            if self.system.floor is not None:
                # Each accepted answer consumes the recurrent read exactly once.
                self.floor_cue, self.floor_action, self.floor_state = projection
                result.update(floor=self.floor_action, timing_cue=self.floor_cue)
        elif copy is None:
            result = self._converse(text, day, ablate=ablate, variant=variant, entry=entry)
            # Listening can accept a task without granting permission to speak.
            if (
                task
                and task.committed
                and self.active_role == "none"
                and self.floor_action in ("pass", "listen")
            ):
                self.situation_state = task_trace
                result["situation"] = task.report()
        else:
            refs = tuple(
                dict.fromkeys(i for i in (copy.source, tape.enabled if copy.kind == "echo" else 0) if i)
            )
            result = self._operate(day, copy.value, "verbatim", copy.report(), refs, ablate, variant)
        if result.get("role", "none") != "none":
            self.description_state = None
        if result.get("style") != "interaction":
            self.interaction_review = None
        if (result.get("role", "none") == "none" and
                result.get("style") not in ("role_prompt", "verbatim", "request")):
            self.day_memory = native
        if ablate == "focus":
            self.episodes = self.share_trace = self.scene_focus = None
            self.listening_state = None
        if graph is not None and not ablate:
            from .episode_session import accept as accept_episode

            self.episodes = accept_episode(self, episodes, result, day=now)
        if getattr(self.system, "referent_share", None) is not None and not ablate:
            from .referent_share_session import observe as observe_share

            stamp = time.monotonic()
            self.share_trace = observe_share(self, text, now, result, stamp)
            actor = getattr(self.system, "role_entry", None)
            if hasattr(actor, "seed_sharing"):
                self.share_trace = actor.seed_sharing(self, text, now, result, stamp, self.share_trace)
        self.frame_state, self.quantity_state = trace, counts
        if performance_exit is not None:
            from .performance_exit_dialogue import apply as apply_exit

            result = apply_exit(
                result,
                dict(
                    event="performance_exit",
                    command=performance_exit.command,
                    remainder=performance_exit.remainder,
                ),
                exit_variant,
            )
        if self.tape is not None:
            self.tape = tape.record(text, result.get("text", ""), now, self.turn, copy)
        return result

    def _floor_model(self):
        # Both encoders were trained against an identical recurrent state space.
        # Spend the specialized resumption read only during an actual hold.
        expert = getattr(self.system, "resumption", None)
        if expert is not None and (
            self.floor_action in ("quiet", "defer", "listen") or self.delayed is not None
        ):
            return expert
        return self.system.floor

    def _hear_floor(self, text):
        advisor = getattr(self.system, "voice_return", None)
        if advisor is not None and text is not None:
            listener = getattr(self.system, "listening", None)
            proposer = getattr(getattr(listener, "reader", None), "suggest", None)
            if proposer is not None:
                proposed = proposer(self, text)
                if proposed is not None:
                    return proposed, None
            return advisor.consider(self, text)
        return self._floor_model().sense(text, self.floor_state), None

    def _projection(self, text, *, single=False, directed=False, yielding=False, inquiry=False):
        if (inquiry and self.floor_action == "quiet" and not self.suspended
                and self.delayed is None and self._floor_model() is not None):
            decision = self._hear_floor(text)[0]
            return decision if decision[1] == "pass" and decision[0] in ("ordinary", "release") else None
        if yielding:
            # A temporary pause may end only with a learned release. Keep the
            # existing floor and its stored response for all deferred tasks.
            if self.floor_action != "quiet" or self.delayed is not None:
                return None
            floor = self._floor_model()
            if floor is None:
                return None
            decision = self._hear_floor(text)[0]
            return decision if decision[:2] == ("release", "pass") else None
        if self.delayed is not None or self.floor_action in ("quiet", "defer"):
            return None
        floor = self._floor_model()
        if floor is None:
            return "ordinary", "pass", None
        choice = self._hear_floor(text)[0]
        cue, action, _ = choice
        if (
            directed
            and self.floor_action in ("pass", "single")
            and not self.suspended
            and not self.delayed
        ):
            # The task reader was trained on identical operands in active,
            # quoted and withheld requests. Feed its current cue to the same
            # recurrent controller; an existing hold still owns the floor.
            distribution = floor.choose.weight.new_zeros(1, 1, len(floor.cues))
            distribution[0, 0, floor.cues.index("ordinary")] = 1.0
            logits, new = floor(distribution, self.floor_state)
            choice = ("ordinary", floor.actions[int(logits.argmax())], new)
            cue, action, _ = choice
        # "release" with no outstanding hold has no pending message to
        # consume the turn. The recurrent action is authoritative. A prior
        # listen may end only when this turn actually passes the floor.
        released = cue == "release" and self.suspended is None
        if ((cue == "ordinary" or released) and action == "pass") or (
            single and cue == "limit" and action == "single" and self.floor_action != "listen"
        ):
            return choice
        return None

    def _operate(self, day, value, style, report, refs, ablate, variant):
        # A span selected as text to copy cannot also assert a new fact, change
        # a character, or enter a mood into long-term memory. Advance the same
        # learned turn state without passing the operand into event encoders.
        self.latest = self.undo = None
        self.turn += 1
        self.ticks = 0
        self.clear_plan()
        self.pending_voice = self.floor_state = self.delayed = None
        self.floor_action = "pass"
        self.floor_cue = "ordinary"
        release = style == "role_prompt" and report.get("release", False)
        if release and self.cast_weights is not None:
            from .theatre_model import Interpretation

            self.cast_weights = self.system.theatre.memory.binding.propose(
                Interpretation("exit", torch.zeros_like(self.person), 1.0),
                self.active_role,
                self.cast_weights,
                day,
                self.turn,
                ablate=ablate,
            ).updated
        cue = "role_exit" if release else "other"
        signal = F.one_hot(torch.tensor([SIGNALS.index(cue)]), len(SIGNALS)).float()
        row = self._decide(None, day, signal, torch.zeros_like(self.person), ablate, variant)
        self.pending_voice = None
        if self.active_role != row["role"]:
            self.scene_focus = None
        self.active_role = row["role"]
        self.sequence += 1
        self.open = False
        self.drive_source = self.turn
        row.update(
            text=value,
            ended=True,
            activity="act",
            pace="rest",
            voluntary=False,
            style=style,
            channel="speak",
            track="focus",
            intention=style,
            thought_step=self.sequence,
            outgoing=True,
            source=refs[0] if refs else None,
            sources=list(refs),
            linked=any(x != self.turn for x in refs),
            review=0.0,
            match=report["confidence"],
            confidence=report["confidence"],
            operation=report,
            recorded=False,
            pending_focus=False,
            pending_work=self.simulation is not None,
            overlap_us=0.0,
            delivery=1.0,
            floor="pass",
            timing_cue="ordinary",
            used_preview=False,
        )
        if self.acquired is not None:
            row["growth"] = self.acquired.metrics()
        return row

    def _converse(self, text, day, *, ablate="", variant=None, entry=None):
        from .impression_model import REGISTERS

        special = "plain"
        memory_event, confidence = "plain", 1.0
        if self.system.reflection is not None:
            memory_event, confidence = self.system.reflection.inspect(text)
        querying = memory_event in REGISTERS
        staging = entry is not None and entry.kind != "pass"
        if staging and entry.kind in ("cat", "knight", "villain", "exit", "stay"):
            memory_event = "plain"
            querying = False
        contribution = None
        social_read = None
        if text is not None and self.system.stance is not None:
            from .social_read import SocialRead

            social_read = SocialRead.infer(self.system.stance, text)
        invitation = None
        if self.system.floor is not None:
            decision, invitation = self._hear_floor(text)
            self.floor_cue, self.floor_action, self.floor_state = decision
        affect = trace = None
        addressed = None
        self_view = getattr(self.system, "self_view", None)
        if (
            self_view
            and text
            and self.active_role == "none"
            and self.floor_action in ("pass", "single")
            and not getattr(self.tape, "mode", None)
            and ablate != "self_view"
        ):
            addressed = self_view.observe(
                text,
                self.last_exchange,
                self.affect_trace,
                self.turn + 1,
                day.toordinal(),
                without=ablate,
            )
        if addressed is not None:
            # A question about the assistant or our last response is not a new
            # report of the user's mood. Leave both dated memories untouched.
            social_read = None
            querying = False
            memory_event = "plain"
        elif text is not None and getattr(self.system, "affective", None) is not None:
            trace, affect = self.system.affective.step(
                getattr(self, "affect_trace", None),
                text,
                self.turn + 1,
                day.toordinal(),
                ablate="history"
                if ablate == "affect_history"
                else ablate.removeprefix("affect_")
                if ablate.startswith("affect_")
                else "",
            )
            social_read = affect.project(social_read)
        reading = name_override = binding = view = role_confidence = None
        finding = None
        if self.book is not None and text is not None:
            finding = self.book.recall(self.system.reader, text, day)
        change = None
        if self.acquired is not None and text is not None:
            change = self.system.learning.attend(
                self.acquired,
                text,
                self.turn + 1,
                day.toordinal(),
                self.active_role,
                without=ablate,
                event=memory_event,
                finding=finding,
                variation=(
                    self.seeded_variant(self.turn) if variant is None else variant
                ),
            )
        seeking = finding is not None and memory_event == "lookup"
        if text is not None:
            special, contribution = (
                self.system.perceive(text, invitation) if invitation is not None else self.system.perceive(text)
            )
            floor_takes_turn = self.floor_action == "listen" or (
                self.floor_cue == "release" and (self.suspended is not None or self.delayed is not None)
            )
            signal = None
            if (
                not querying
                and self.system.theatre is not None
                and (
                    self.system.theatre.perspective is not None
                    or (not floor_takes_turn and self.floor_action != "quiet")
                )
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
                    if staging:
                        view = self.system.role_entry.revise(
                            entry,
                            view,
                            self.system.theatre,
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
                    if staging and signal is None:
                        signal = "other"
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
            if (
                getattr(self.system, "word_use", None) is not None
                and binding is not None
                and binding.route == "hello_peer"
                and not ablate
                and not staging
            ):
                # The joint head owns explicit self-introductions. A rejected
                # parse cannot be committed by the older role-only reader.
                reading = name_override = binding = view = signal = None
            if seeking and not (
                binding is not None and binding.source and binding.source < self.turn + 1
            ):
                # A question may read a pre-existing cast address. If a different
                # expert interpreted it as a gift/name assignment, don't write it.
                reading = name_override = binding = view = signal = None
            # A line spoken in a scene can mention leaving without ending
            # the scene. Let a valid, recent scene distinguish the two. A
            # new cast, recall, exact copy, correction and the floor still win.
            continuity = getattr(getattr(self.system, "motives", None), "signal", None)
            if (
                continuity
                and not staging
                and self.motive_state is not None
                and text
                and ablate != "focus"
                and self.active_role != "none"
                and not querying
                and not seeking
                and memory_event != "retract"
                and signal not in ROLES[1:]
                and not getattr(self.tape, "mode", None)
                and (change is None or change.form not in ("casting", "repeat"))
            ):
                scope = continuity(
                    self.motive_state, text, self.turn + 1, day.toordinal(), self.active_role
                )
                if scope in ("role_keep", "role_exit"):
                    signal = scope
                    reading = name_override = binding = view = role_confidence = change = None
            # Yielding the floor affects speech, but a change of role still updates
            # the session. Otherwise a quiet exit can leave an old alias active.
            if floor_takes_turn and (
                view is None
                or signal is None
                or signal not in (*ROLES[1:], "role_exit")
                and not view.terse
            ):
                signal = "listen" if self.floor_action == "listen" else "other"
            if querying:
                signal = "other"
            elif memory_event == "retract":
                signal = "deny"
            elif memory_event == "hypothetical" and signal is None:
                signal = "other"
            if (
                staging
                and change is not None
                and (entry.kind != "block" or change.performance or change.form in ("casting", "exit"))
            ):
                change = None
            if change is not None and change.response is not None:
                if (
                    not floor_takes_turn
                    and self.floor_action != "quiet"
                    and not (
                        querying and change.topic not in ("state", "about", "continuity", "interests")
                    )
                    and (
                        signal not in (*ROLES[1:], "role_exit")
                        or change.performance
                        # A continuation with an explicit focus address can outrank a
                        # speculative new alias. Keep explicit casting and exits intact.
                        or (
                            signal == "named"
                            and change.form not in ("casting", "quoted", "exit")
                            and change.confidence >= 0.85
                            and change.response.evidence == "dialogue"
                            and bool(change.response.sources)
                        )
                    )
                ):
                    signal = change.signal
                    reading = name_override = binding = view = role_confidence = None
                    if querying:
                        memory_event = "plain"
                        querying = False
                elif (
                    (self.floor_action == "quiet" or floor_takes_turn)
                    and not querying
                    and signal not in (*ROLES[1:], "role_exit")
                    and change.response.evidence in ("introduced", "written")
                ):
                    change = change.without_speech()
                else:
                    change = None
            if addressed is not None:
                if signal in (*ROLES[1:], "role_exit") or (
                    change is not None and change.form in ("casting", "quoted", "exit")
                ):
                    addressed = None
                else:
                    signal = addressed.signal
                    reading = name_override = binding = view = role_confidence = change = finding = None
            if (
                getattr(self.system, "reception", None) and not ablate and not querying
                and affect and affect.active and affect.action == affect.request
                and affect.request in ("advice", "listen") and self.active_role == "none"
                and signal in (None, "other", "listen", "advice") and addressed is None
                and self.floor_action in ("pass", "single", "listen") and not self.suspended
                and not self.delayed and not (change and change.response)
            ):
                from .reception_source import Interest

                intent = self.system.reception.decide(text, "empty")
                if (isinstance(intent, Interest) and intent.event == "tell"
                        and intent.act == "user" and intent.user == affect.request):
                    signal = intent.user
            if signal is not None:
                # Project onto the joint neural state *before* per-session supervised corrections.
                labels = torch.zeros(1, len(SIGNALS))
                labels[0, SIGNALS.index(signal)] = 1
                contribution = (torch.zeros(1, 1), labels)
                special = "plain"
        boundary = None
        if self.system.reflection is not None and hasattr(self.model.policy, "temporal"):
            from .revised_mood import context

            boundary = context(self.impressions, day, memory_event)
        output = super().step(
            text,
            day,
            ablate=ablate,
            variant=variant,
            contribution=contribution,
            name_override=name_override,
            role_confidence=role_confidence,
            social_read=social_read,
            boundary=boundary,
        )
        if affect is not None:
            # Commit after super().step captures the undo branch. Rejected
            # corrections and speculative branches cannot leak into the prior.
            self.affect_trace = trace
            output["affective"] = affect.metrics()
        if social_read is not None:
            output["social"] = social_read.metrics()
        act = output["signal"]
        if addressed is not None and act != addressed.signal:
            addressed = None  # A supervised correction has precedence.
        if self.acquired is not None and text is not None:
            if output.get("style") in ("preference", "definition", "repair", "comparison", "condition", "object_trace", "time_correction", "procedure", "volition"):
                change = None
                output["growth"] = self.acquired.metrics()
            elif change is not None and (change.signal is None or change.signal == act):
                self.acquired = change.state
                output["focus"] = change.describe()
                if change.response is not None:
                    finding = None
            else:
                change = None
                self.acquired = self.acquired.clear()
            self.acquired = self.system.learning.engage(
                self.acquired, act, day.toordinal(), self.turn, change
            )
            output["growth"] = self.acquired.metrics()
        if (
            text and isinstance(text, str) and self.repair_state is None
            and not output.get("linked") and output.get("style") != "repair"
        ):
            focus_info = output.get("focus") or {}
            low_confidence = (
                focus_info.get("kind") == "plain"
                and float(focus_info.get("confidence", 1.0)) < 0.70
            )
            if output.get("style") == "other" or low_confidence:
                from .dialogue_repair import remember

                self.repair_state = remember(self.repair_state, text, self.turn)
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
        impression = None
        if self.system.reflection is not None:
            from .reflection import describe

            if querying and act != "other":
                # Explicit user feedback takes priority over a prior readout.
                memory_event = "plain"
            self.impressions, impression = self.system.reflection.update(
                self.impressions,
                day,
                self.turn,
                act,
                output["role"],
                self.person,
                social_read,
                memory_event,
                confidence,
                ablate,
            )
            output["reflection"] = describe(self.impressions, impression)
            output["reflection"]["event"] = memory_event
        # A dated recall uses the fast calendar with its age and participant
        # constraints. A generic pointer has no such constraints and must not
        # overwrite that retrieval, or treat a question as a new experience.
        if act == "time_ask" and output.get("channel") == "calendar":
            finding = None
        if finding is not None:
            if not querying and (
                getattr(self.system.reader, "keep_questions", False)
                or finding.kind == "ordinary"
                or finding.confidence < 0.55
                or not self.book.notes
            ):
                self.book = self.book.add(self.system.reader, text, day, self.turn)
            output["reader"] = dict(
                kind=finding.kind,
                certainty=round(finding.score(), 5),
                form=finding.form,
                perspective=round(finding.perspective, 4),
                stored=len(self.book.notes),
                bytes=sum(n.size for n in self.book.notes),
            )
            # A pointer is evidence for a retrieval request. An unrelated old
            # span cannot stand in for a newly reported, self-attributed mood.
            if (act in MOODS[1:] and not querying and not seeking) or memory_event in (
                "address",
                "statement",
                "retract",
                "hypothetical",
                "past_report",
            ):
                finding = None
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
                    view.reading.cue, self.turn, view.terse, variant=self.seeded_variant(self.sequence)
                )
        scene_reply = None
        motives = getattr(self.system, "motives", None)
        if text is not None and motives is not None:
            candidate, scene_reply = motives.step(
                None if ablate == "focus" else self.motive_state,
                text,
                self.turn,
                day.toordinal(),
                output["role"],
            )
            if self.floor_action not in ("pass", "single") or memory_event == "retract":
                # Yielding the floor is not agreement, refusal or a move in
                # the scene. Honour genuine changes of cast, including exits.
                if output["role"] != self.active_role:
                    self.motive_state = candidate
                scene_reply = None
            else:
                self.motive_state = candidate
        spoken = self.express(
            output,
            act,
            day,
            addressed=addressed,
            scene_reply=scene_reply,
            finding=finding,
            reading=reading,
            impression=impression,
            change=change,
            affect=affect,
        )
        if staging:
            spoken["stage"] = dict(kind=entry.kind, confidence=round(entry.confidence, 6))
            if not ablate and getattr(self.system, "grounded_voice", None) is not None:
                from .grounded_voice import SAMPLES, opening

                seed = self.opening_seed + (2 * SAMPLES + 1) * self.opening_count
                opening(self, text, spoken, seed if variant is None else variant)
        if self_view and text:
            from .social_subject import Focus as ExchangeFocus

            self.last_exchange = (
                ExchangeFocus(addressed.topic, self.turn, day.toordinal())
                if addressed and spoken.get("style") == "social_subject" and spoken.get("text")
                else None
            )
        return spoken

    @torch.inference_mode()
    def correct(self, turn, intent):
        edited, row = super().correct(turn, intent)
        edited.subject = None
        edited.episodes = edited.share_trace = edited.scene_focus = None
        edited.recall_basis = None
        edited.affect_follow_trace = None
        edited.stage_view_state = None
        edited.program_sketch_state = None
        edited.book = self.book
        if edited.acquired is not None:
            edited.acquired = edited.acquired.clear()
            row["growth"] = edited.acquired.metrics()
        if self.system.reflection is not None:
            from .reflection import describe

            edited.impressions, _ = self.system.reflection.update(
                edited.impressions,
                self.latest[-1],
                turn,
                intent,
                row["role"],
                edited.person,
                None,
                "plain",
                1.0,
            )
            row["reflection"] = describe(edited.impressions, None)
        edited.floor_action = "pass"
        edited.delayed = None
        edited.suspended = None
        return edited, edited.express(row, intent, self.latest[-1])

    def express(
        self,
        out,
        act,
        day,
        *,
        finding=None,
        reading=None,
        impression=None,
        change=None,
        affect=None,
        scene_reply=None,
        addressed=None,
    ):
        if self.active_role != out["role"]:
            self.request_record = self.disposition = None
            self.interaction_review = None
            self.scene_focus = None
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
                self.delayed = (
                    self.turn,
                    act,
                    self.pending_voice,
                    fields,
                    finding,
                    reading,
                    impression,
                    change,
                    affect,
                )
            elif self.floor_action == "resume" and self.delayed is not None:
                (
                    deferred_turn,
                    act,
                    self.pending_voice,
                    fields,
                    finding,
                    reading,
                    impression,
                    change,
                    affect,
                ) = self.delayed
                out.update(fields)
                if affect is not None:
                    out["affective"] = affect.metrics()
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
        variant = self.seeded_variant(self.sequence - 1)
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
        if act == "idle" and self.acquired is not None:
            change = self.system.learning.idle(
                self.acquired,
                self.turn,
                day.toordinal(),
                free=event is None and addition is None and self.floor_action == "pass",
                opened=self.open,
            )
            if change is not None:
                self.acquired = change.state
                out["focus"] = change.describe()
                if change.response is not None:
                    speech = "anchored"
                    mode, pace = "act", "rest"
                elif change.action == "consider":
                    mode, pace, speech = "think", "soon", "quiet"
                elif event is None and addition is None:
                    mode, pace, speech = "wait", "rest", "quiet"
            out["growth"] = self.acquired.metrics()
        out.update(overlap_us=0.0, used_preview=reuse)

        def render(speak):
            if mode != "both":
                return speak()
            expected = features("idle", out["mood"], out["role"], present, "none", "wait", self.open)
            message, out["overlap_us"] = self._parallel(speak, expected)
            return message

        vocal = ""
        if scene_reply is None and affect is not None and speech != "quiet" and not out.get("corrected"):
            from .affective_bridge import eligible

            if eligible(affect, out, change, act):
                vocal = render(lambda: affect.realize(variant))
        if addressed is not None and speech != "quiet" and not out.get("corrected"):
            vocal = render(lambda: addressed.realize(variant))
        if addressed is not None and vocal:
            refs = list(addressed.sources)
            self.subject = self.preview = self.story_source = None
            out.update(
                text=vocal,
                ended=True,
                style="social_subject",
                channel="speak",
                track="focus",
                source=refs[0] if refs else None,
                sources=refs,
                linked=bool(refs),
                match=round(addressed.confidence, 5),
                speaker_view=addressed.metrics(),
            )
        elif scene_reply is not None and speech != "quiet":
            # A scene goal uses the same floor and one send path. Drop the idle
            # continuation of the unrelated generic scene after a goal update.
            self.subject = self.preview = self.story_source = None
            mode, pace = "act", "rest"
            refs = list(scene_reply.sources)
            out.update(
                text=scene_reply.text,
                ended=True,
                channel="speak",
                style="role_goal",
                track="actor",
                source=refs[0] if refs else None,
                sources=refs,
                linked=any(x < self.turn for x in refs),
                match=round(scene_reply.confidence, 5),
                operation=scene_reply.report(),
                overlap_us=0.0,
            )
        elif vocal:
            refs = list(affect.sources)
            out.update(
                text=vocal,
                ended=True,
                style="affective",
                channel="speak",
                track="affect",
                source=refs[0] if refs else None,
                sources=refs,
                linked=any(t < self.turn for t in refs),
                match=round(affect.confidence, 5),
            )
        elif addition is not None:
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
        elif change is not None and change.response is not None and speech != "quiet":
            chosen = change.response
            text, complete = render(lambda: self.system.learning.speak(chosen, out["role"], variant))
            refs = list(chosen.sources)
            concept = chosen.evidence != "dialogue"
            if not concept and out["role"] != "none":
                active_source = self._origin("actor")
                if active_source and active_source not in refs:
                    refs.append(active_source)
            out.update(
                text=text if complete else "",
                ended=complete,
                channel=("concept" if concept else "speak") if complete and text else "quiet",
                style=chosen.style,
                track="episode" if concept else "focus",
                source=refs[0] if refs else None,
                sources=refs,
                linked=bool(refs),
                match=round(chosen.quality, 5),
            )
        elif impression is not None and speech != "quiet":
            text, complete = render(
                lambda: self.system.reflection.decoder.realize(
                    impression.style, impression.entity, out["role"], variant
                )
            )
            origin = impression.reference
            out.update(
                text=text if complete else "",
                ended=complete,
                style="impression",
                track="affect" if impression.query != "last_role" else "actor",
                channel="concept" if complete and text else "quiet",
                source=origin,
                sources=[origin] if origin else [],
                linked=bool(origin),
                match=round(impression.strength, 5),
            )
        elif (
            finding
            and act != "role_exit"
            and (
                reading is None
                or (
                    isinstance(reading, tuple)
                    and not reading[1].source
                    and finding.form in ("peer", "self", "copy", "implicit_peer")
                    and finding.perspective >= 0.85
                )
            )
            and finding.spoken()
            and finding.form != "missing"
            and finding.score() >= 0.70
            and speech != "quiet"
        ):
            # Pointer outputs contain only source spans, no synthesized evidence.
            refs = list(dict.fromkeys(finding.sources))
            if finding.bridge and finding.weight > 0.70:
                out.setdefault("reader", {})["candidate"] = finding.bridge
                out["reader"]["candidate_weight"] = round(finding.weight, 4)
            out.update(
                text="、".join(finding.spoken()),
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
                if getattr(self, "delivery_option", None):
                    from .word_adjustment_session import regular

                    out["text"], out["ended"] = render(lambda: regular(self, pending, out))
                else:
                    out["text"], out["ended"] = render(lambda: Conversation._vocalize(self, *pending))
        elif (act == "idle" and event is None and getattr(self.system, "role_follow", None)
                and self.active_role in ROLES[1:]
                and (speech in ROLES[1:] or (
                    (speech in ("quiet", "reply", "share") or speech.startswith(("warm_", "step_")))
                    and addition is None and change is None and not self.subject and self.simulation is None
                ))):
            from .role_follow_session import express as on_stage

            mode, pace = on_stage(self, day.toordinal(), out, time.monotonic())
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
            pending_focus=self.subject is not None
            or bool(self.acquired is not None and self.acquired.attention.candidate),
        )
        if (out.get("operation") or {}).get("event") == "role_follow":
            out["delivery"] = out["operation"]["willingness"]
        elif out.get("role_review"):
            out["delivery"] = 0.0
        if act == "idle" and self.live_flow is not None and self.system.continuity is not None:
            from .invite_session import revisit

            revisit(self.system, self.live_flow, out, variant, entity)
        return out
