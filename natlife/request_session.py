"""Transient task understanding and the decision whether to carry it out.

Only a parsed numeric proposal, its sources, the decision and two changing
numbers survive a turn. A proposal is not a past action. Its answer, if any,
is computed only after a decision to attempt it. Branches share no mutable
operands or state. This memory is intentionally absent from user profiles.
"""

from dataclasses import dataclass
from time import monotonic

from .expression import LIMIT, Reader
from .request_program import Incomplete, compile_program, execute, show
from .request_voice import SLOTS, Words
from .response_attitude import Attitude
from .willingness import Disposition, Willingness


@dataclass(frozen=True)
class Record:
    day: int
    turn: int
    role: str
    time: float
    program: object
    refs: tuple
    result: object
    decision: str
    form: str
    action_turn: int
    instruction: str = "plain"
    initial: object = None
    versions: tuple = ()
    truncated: bool = False


@dataclass(frozen=True)
class Proposal:
    text: str
    sources: tuple
    operation: dict
    record: object
    disposition: Disposition

    def report(self):
        return self.operation


class Tasks:
    def __init__(self, reader, attitude, policy, voice, machine, followup=None, editor=None):
        self.editor = editor
        self.followup = followup
        self.reader = reader
        self.attitude = attitude
        self.policy = policy
        self.voice = voice
        self.machine = machine

    @classmethod
    def load(
        cls,
        machine,
        *,
        reader="n1_expression_ellipsis",
        attitude="n1_response_attitude_tone",
        followup=None,
        editor=None,
    ):
        if editor:
            from .expression_edit import Editor

            editor = Editor.load(editor)
        return cls(
            Reader.load(reader),
            Attitude.load(attitude),
            Willingness.load("n1_willingness_carry"),
            Words.load(),
            machine,
            Attitude.load(followup) if followup else None,
            editor,
        )

    def propose(self, c, text, day, variant, *, ablate="", now=None, dialogue=None):
        if (
            not text
            or len(text) > LIMIT
            or c.simulation is not None
            or c.delayed
            or c.suspended
            or c.floor_action not in ("pass", "single")
        ):
            return None
        if now is None:
            now = monotonic()
        turn = c.turn + 1
        role = c.active_role
        prev = c.request_record
        if prev and (
            prev.role != role
            or prev.day != day
            or not (0 < turn - prev.turn <= 6)
            or not (0 <= now - prev.time < 600)
            or ablate == "focus"
        ):
            prev = None
        sem = self.reader.interpret([text])[0]
        attitude, confidence = self.attitude.read(text)
        edit = None
        if self.editor is not None and prev and ablate != "editor":
            edit = self.editor.read(text, prev.program, prev.result)
            if (
                edit
                and edit.action == "carry"
                and sem.act == "carry"
                and edit.fail == "clarify"
                and sem.aligned >= 0.95
                and sem.confidence >= 0.95
            ):
                # The independent reader can see a longer, uniquely bound
                # continuation than a single replacement span can express.
                try:
                    compile_program(text, sem, prev.result)
                except (Incomplete, LookupError):
                    pass
                else:
                    edit = None
        # While referring to an earlier proposal, let a second learned
        # view corroborate an uncertain reading. No new intent may be
        # introduced by this view, especially an execution command.
        if self.followup is not None and prev and sem.act == "other" and 0.65 <= confidence < 0.87:
            alt, strength = self.followup.read(text)
            if alt == attitude and strength >= 0.99:
                confidence = strength
        if confidence < 0.87:
            attitude = "plain"
        silent = attitude == "silent" and confidence >= 0.96 and sem.act in ("compute", "carry", "wait")
        # A valid, aligned proposal may be deliberately deferred. Decode
        # the slots so that it can be discussed without producing a value.
        withheld = (
            self.followup is not None
            and sem.act == "wait"
            and sem.aligned >= 0.95
            and attitude in ("describe", "no_result")
            and confidence >= 0.98
        )
        fresh = silent or withheld or (sem.act in ("compute", "carry") and sem.confidence >= 0.63)
        current = sem.act == "value" and sem.confidence > 0.97
        if edit:
            fresh = True
            current = False
            withheld = False
            confidence = edit.confidence
            attitude = edit.attitude
            if attitude == "inherit":
                if prev.instruction in (
                    "permission",
                    "offer",
                    "no_result",
                    "describe",
                    "interpret",
                    "silent",
                ):
                    attitude = prev.instruction
                else:
                    attitude = "plain" if prev.result is not None else "describe"
            silent = attitude == "silent"
        # Both readers may recognize an operand query. It is the same
        # describe action, including the normal no-execution receipt.
        if dialogue and dialogue.report().get("anchor") == "prior_formula" and prev and not fresh:
            attitude = "recall"
            confidence = dialogue.report()["confidence"]
            dialogue = None
        # A reply about the reason for asking is not authorization to
        # perform a pending task. Arbitrate before any call to execute.
        if dialogue and dialogue.report().get("anchor") in (
            "obliged",
            "discretion",
            "physical",
            "prior_request",
            "prior_done",
            "inverse_request",
            "initial_request",
            "initial_done",
            "request_owner",
            "prior_formula",
            "relationship",
            "moment",
        ):
            return None
        if dialogue is not None and not fresh:
            turn_report = dialogue.report()
            if turn_report.get("intent") in (
                "gesture",
                "tell",
                "recall",
                "state",
                "replace",
                "deny",
                "attribute",
                "suppose",
                "check",
                "confirm",
                "withdraw",
                "exclude",
                "doubt",
                "refute",
                "stop_guess",
            ) or (
                turn_report.get("event") == "conversation"
                and turn_report.get("intent") not in ("justify", "binary", "read")
            ):
                return None
        active_discussion = False
        last = None
        if prev and c.live_flow and not ablate:
            from .action_follow import recent

            last = next(
                (a for a in reversed(recent(c.live_flow, day, c.turn, now)) if a.kind != "initiative"),
                None,
            )
            active_discussion = bool(
                last
                and last.kind == "math"
                and last.turn == prev.turn
                and last.role == role
                and last.updated == c.turn
                and last.updated > last.turn
            )
        retry = (
            prev is not None
            and prev.result is None
            and (turn - prev.action_turn <= 3 or active_discussion)
        )
        # A bare request for justification points to an adjacent decision,
        # never to an arbitrary earlier problem or an intervening initiative.
        if (
            retry
            and last
            and last.kind == "math"
            and last.role == role
            and last.turn == prev.turn == c.turn
            and not getattr(c.live_flow, "sends", 0)
            and not fresh
            and sem.act == "other"
            and attitude in ("plain", "unrelated")
            and not dialogue
            and getattr(getattr(c, "system", None), "purpose", None)
            and prev.decision in ("tease", "decline", "offer", "ack", "describe")
        ):
            from .purpose_session import phase

            sense = c.system.purpose.read(text, phase(last, c.turn))
            if sense.valid and sense.act == "justify" and sense.score >= 0.965:
                attitude, confidence = "reason", sense.score
        # A request to finish an already verified task can reuse its value.
        # Do not spend an extra execution, revive an expired proposal or
        # interpret a general change in tone as a numerical request.
        if (
            not fresh
            and attitude == "retry"
            and confidence >= 0.98
            and sem.act == "other"
            and sem.confidence > 0.94
            and prev is not None
            and prev.result is not None
            and turn - prev.action_turn <= 3
        ):
            current = True
        recall = prev is not None and (
            confidence >= 0.96
            and (attitude == "recall" or (turn - prev.action_turn <= 2 and attitude == "interpret"))
        )
        follow = retry and attitude in (
            "retry",
            "urgent",
            "serious",
            "cancel",
            "reason",
            "no_result",
            "offer",
        )
        social = (
            attitude in ("play", "serious", "permission")
            and confidence > 0.97
            and sem.act == "other"
            and sem.confidence > 0.94
            and (role != "none" or (prev and attitude == "permission"))
        )
        if not (fresh or recall or follow or current or social) or (
            not silent
            and not edit
            and not withheld
            and sem.act
            in (
                "quote",
                "wait",
                "reported",
            )
        ):
            return None
        if not fresh and (current or recall or follow) and not prev:
            return None
        if fresh and attitude in ("unrelated", "cancel", "reason", "retry"):
            return None
        program = None
        refs = []
        fail = ""
        form = "plain"
        if edit:
            refs.extend(prev.refs)
            refs.append(prev.turn)
            program = edit.program
            fail = edit.fail
        elif fresh:
            if sem.form_score > 0.8:
                form = sem.form
            if sem.act == "carry" and prev:
                refs.extend(prev.refs)
            try:
                if sem.aligned < 0.48:
                    raise Incomplete
                program = compile_program(text, sem, prev.result if prev else None)
            except Incomplete:
                if sem.confidence < 0.91 and not silent:
                    return None
                fail = "bad"
            except LookupError:
                fail = "unresolved" if prev else "missing"
        elif current or recall or follow:
            program = prev.program
            refs.extend(prev.refs)
            refs.append(prev.action_turn)
            if current and prev.result is None:
                fail = "unresolved"
            if recall:
                attitude = "recall"
        elif not social:
            return None
        memory = c.disposition
        if (
            not memory
            or memory.role != role
            or memory.day != day
            or not (0 < turn - memory.turn <= 6)
            or not (0 <= now - memory.at < 600)
            or ablate in ("focus", "disposition")
        ):
            memory = Disposition(at=now)
        signals = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        f = c.live_flow
        if f and f.context.turn == c.turn and f.context.day == day and ablate != "affect":
            signals = f.state
        motive = c.motive_state
        active = bool(motive and motive.valid(role, day, turn))
        pressure = active and motive.phase in ("moving", "blocked")
        serious = active and motive.mood in ("uneasy", "sad", "anger")
        previous_no = bool(
            prev and prev.decision in ("tease", "decline") and turn - prev.action_turn <= 2
        )
        old_value = bool(prev and prev.result is not None)
        repeat = bool(prev and program == prev.program)
        features = dict(
            strict=form != "plain",
            missing=bool(fail),
            pending=retry,
            concern=max(signals[0], float(serious)),
            delight=signals[1],
            curiosity=signals[3],
            occupation=pressure,
            repeat=repeat,
            previous_no=previous_no,
            previous_yes=old_value,
            elapsed=min(1.0, (now - memory.at) / 165 + (turn - memory.turn - 1) * 0.18)
            if memory.turn
            else 0.0,
        )
        initial, prior = memory.state, None
        feedback = getattr(getattr(c, "system", None), "interaction", None)
        if feedback is not None and not ablate:
            initial, prior = feedback.adjust(
                c,
                day,
                attitude,
                memory,
                features,
                eligible=bool(
                    fresh and not edit and sem.act == "compute" and program and not fail and not silent
                ),
            )
        decision, probability, state = self.policy.choose(role, attitude, initial, **features)
        if prior:
            # Counterfactual evaluation ends before execution, and is never committed.
            baseline = self.policy.choose(role, attitude, memory.state, **features)[0]
            prior.update(baseline=baseline, changed=decision != baseline)
            if prior["changed"]:
                refs.extend(prior["sources"])
        source = turn if attitude in ("play", "serious", "urgent", "permission") else memory.source
        temper = Disposition(state, role, turn, day, now, source)
        if not (current or follow or fresh or recall):
            decision = {"permission": "free", "serious": "serious", "play": "play"}[attitude]
        elif silent:
            decision = "quiet"
        elif fail:
            decision = fail
        elif current and not fresh:
            decision = "answer"
        elif decision == "quiet":
            return None
        if not fresh and decision == "why" and prev:
            if prev.decision in ("describe", "ack", "quiet"):
                decision = "omitted"
            if prev.decision == "offer":
                decision = "not_requested"
        if (
            attitude in ("describe", "interpret", "recall", "no_result", "offer")
            and decision == "answer"
            and not current
        ):
            # A decision to solve is invalid without a request to do so.
            return None
        if withheld and (fail or program is None or decision == "answer"):
            return None
        if role != "none":
            origin = c._origin("actor")
            if origin:
                refs.append(origin)
        if memory.source and turn - memory.source <= 5:
            refs.append(memory.source)
        if active and (serious or pressure):
            refs.append(motive.updated)
        executed = False
        value = None
        if decision == "answer":
            if current and not fresh:
                value = prev.result
            else:
                executed = True
                try:
                    value = execute(self.machine, program)
                except ZeroDivisionError:
                    decision = "zero"
                except ArithmeticError:
                    decision = "unverified"
        if decision in ("tease", "decline", "answer") and previous_no:
            refs.append(prev.action_turn)
        if decision == "quiet":
            words = ""
        elif value is not None:
            v = show(value, form)
            if form == "equation":
                v = program.display() + "=" + v
            words = v if form != "plain" else self.voice.express(role, decision, variant, V=v)
        elif SLOTS[decision]:
            if not program:
                return None
            words = self.voice.express(role, decision, variant, E=program.display(), K=program.kind)
        else:
            words = self.voice.express(role, decision, variant)
        refs = tuple(dict.fromkeys([n for n in refs if n and n < turn] + [turn]))
        record = prev
        if decision == "cancel" or (fresh and not program and not edit):
            record = None
        elif program and (fresh or executed):
            from dataclasses import replace

            initial = None
            versions, truncated = (), False
            revision = bool(edit or (fresh and sem.act == "carry"))
            chronology = getattr(getattr(c, "system", None), "moment", None) is not None
            if prev and (not fresh or (revision and chronology)):
                initial = prev.initial or replace(prev, versions=(), truncated=False)
            if chronology and prev and (revision or not fresh):
                from .moment_session import snapshots

                versions, truncated = snapshots(prev, day, role, turn, now, revision=revision)
            record = Record(
                day,
                turn,
                role,
                now,
                program,
                refs[-10:],
                value,
                decision,
                form,
                turn,
                attitude,
                initial,
                versions,
                truncated,
            )
        op = dict(
            event="request",
            action=decision,
            attitude=attitude,
            kind=program.kind if program else "none",
            confidence=round(sem.confidence if fresh and not edit else confidence, 5),
            commitment=round(probability, 5),
            form=form,
            verified=value is not None,
            executed=executed,
            committed=record is not prev,
            prior=not fresh,
            recognized=program is not None,
            expression=program.display() if program else "",
            stance_turn=memory.source or None,
            steps=len(program.code) if program else 0,
        )
        if edit:
            op.update(edit=edit.action, edit_source=prev.turn)
        if prior:
            op["experience"] = prior
        return Proposal(words, refs, op, record, temper)
