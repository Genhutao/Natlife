"""Use the learned scope once, before any conversation expert sees a proposition.

The active weights are shared with the day reader; language-only turns decode
without live memory. Neither the original utterance nor generated language is
passed back to the episodic write interfaces. The optional verbatim tape is L1.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import torch

from .timeline import symbols
from .utterance_scope import UtteranceScope
from .verbatim import Tape

ROOT = Path(__file__).resolve().parent


def load_scope(tag):
    if tag not in ("utterance_scope", "utterance_scope_v2", "utterance_scope_v3", "utterance_scope_v4", "utterance_scope_v6"):
        raise ValueError("unknown utterance reader")
    report = json.loads((ROOT / "results" / f"{tag}_train.json").read_text("utf8"))
    if report["steps"] != report["requested_steps"] or report["checkpoint"] != tag + ".pt":
        raise ValueError("incomplete speech reader")
    return UtteranceScope.load(ROOT / "adapters" / (tag + ".pt"), expected_sha256=report["sha256"])


def short(text):
    return len(text) <= 94 and sum(1 for _ in symbols(text)) <= 94


def decode(day_reader, text):
    from .batch_decode import greedy
    from .distill import messages_to_prompt_ids

    # At most one inference using this shared handle. The native reader
    # restores each profile independently under the very same lock.
    with day_reader.lock:
        fw = day_reader.runtime.fw
        prompt = messages_to_prompt_ids(fw.tokenizer, [dict(role="user", content=text)])
        ids = greedy(fw, [prompt], limit=64)[0]
        return fw.tokenizer.decode(ids).strip(), len(prompt), len(ids)


def reported(c, text, now, variant):
    """Attribution can be kept only if an evidence reader recovered the source modality."""
    if c.active_role != "none":
        return None
    turn = c.turn + 1
    for name, slot, style in (("places", "place_state", "place"), ("claims", "claim_state", "claim")):
        expert = getattr(c.system, name, None)
        if expert is None or (style == "claim" and not short(text)):
            continue
        state, reading = expert.step(getattr(c, slot, None), text, turn, now, variant=variant)
        if not reading or not reading.committed or turn not in reading.sources:
            continue
        records = [x for x in state.rows if x.turn == turn]
        if records and all(x.mode in ("report", "belief") for x in records):
            return slot, state, style, reading
    return None


def scene_report(c, raw, scope, day, variant, tape):
    """Project a character's reported intention without asserting a real event."""
    if (not getattr(c.system, "stage_view", None) or c.active_role == "none"
            or c.floor_action not in ("pass", "single") or c.suspended is not None
            or c.delayed is not None or tape.mode):
        return None
    from .stage_view import reported as attribute

    now = day.toordinal()
    offer = attribute(c, raw, scope, now, variant, time.monotonic())
    if offer is None:
        return None
    projection = c._projection(raw, directed=True)
    if projection is None:
        return None
    c.occasion_ready = c.impulse_offer = None
    result = c._operate(day, offer.text, "word_use", offer.report(), offer.sources, "", variant)
    c.floor_cue, c.floor_action, c.floor_state = projection
    result.update(floor=c.floor_action, timing_cue=c.floor_cue)
    c.interaction_review = None
    if result.get("outgoing") and result.get("text") == offer.text:
        c.witness = offer.witness
    if c.tape is not None:
        c.tape = tape.record(raw, result.get("text", ""), now, c.turn)
    return result


def use_text(c, raw, scope, day, variant, tape, copy, *, report_only=False, extended=False):
    now = day.toordinal()
    # A delivered resumption is a past action. It must not silence a new
    # independent request. A genuinely pending plan still owns the floor.
    held = (
        c.suspended is not None
        or c.delayed is not None
        or c.floor_action not in ("pass", "single", "resume")
    )
    local = (
        reported(c, scope.text, now, c.turn if variant is None else variant)
        if report_only and not held
        else None
    )
    refs = (c.turn + 1,)
    update = None
    style = "language"
    report = dict(event="language", confidence=scope.confidence, extended=extended, committed=False)
    value = ""
    if not held:
        if copy is not None:
            value, style, report = copy.value, "verbatim", copy.report()
            refs = tuple(
                dict.fromkeys(t for t in (copy.source, tape.enabled if copy.kind == "echo" else 0) if t)
            )
        elif local:
            slot, state, style, reading = local
            update = (slot, state)
            value, refs, report = reading.text, reading.sources, reading.report()
        else:
            value, n, m = decode(c.system.day_reader, raw)
            report.update(input_tokens=n, output_tokens=m, model="studio224")
    # The outer turn is real even when its embedded statements are not.
    # A quoted instruction cannot release a hold or cancel an outstanding plan.
    parked = (
        {
            name: getattr(c, name, None)
            for name in (
                "suspended",
                "delayed",
                "floor_state",
                "floor_cue",
                "floor_action",
                "drive",
                "drive_source",
                "preview",
                "open",
                "subject",
                "pending_voice",
                "story_source",
                "acquired",
                "occasion_ready",
                "impulse_offer",
            )
        }
        if held
        else {}
    )
    result = c._operate(day, value, style, report, refs, "", variant)
    if update:
        setattr(c, *update)
    if held:
        for key, v in parked.items():
            setattr(c, key, v)
    if held or not value:
        result.update(
            text="",
            channel="quiet",
            outgoing=False,
            delivery=0.0,
            activity="wait",
            pace="rest",
            intention="silence",
            floor=c.floor_action,
            timing_cue=c.floor_cue,
            pending_focus=bool(c.suspended is not None or c.delayed is not None),
        )
    if c.tape is not None and not held:
        c.tape = tape.record(raw, value, now, c.turn, copy)
    if c.episodes is not None and c.system.episode_graph is not None:
        from .episode_session import accept

        c.episodes = accept(c, c.episodes, result, day=now)
    c.interaction_review = None
    return result


@torch.inference_mode()
def step(c, raw, day, variant, idea):
    reader = c.system.utterance_scope
    scope = reader.read(raw)
    tape = c.tape.retain(day.toordinal(), c.turn + 1) if c.tape is not None else Tape()
    extended = not short(raw)
    # Preserve exact copying, including active multi-turn echo. Never send an
    # oversized expression to a fixed-width encoder.
    copy = (
        c.system.verbatim.decide(raw, tape, c.turn + 1) if c.tape is not None and not extended else None
    )
    listening = getattr(c.system, "listening", None)
    if listening is not None and copy is None:
        from .listening_session import before, opening

        if opening(c, scope):
            # No factual specialist should write a speaking instruction to
            # the day model or turn a predicted hold into an ordinary answer.
            c.occasion_ready = c.impulse_offer = None
            out = c._converse(scope.text, day, variant=variant)
            if c.tape is not None:
                c.tape = tape.record(raw, out.get("text", ""), day.toordinal(), c.turn)
            from .listening_session import after

            after(c, day, scope, None, out)
            out["utterance_scope"] = scope.report()
            return out
        proposed = before(c, scope, raw, day, variant, tape)
        if proposed is not None:
            proposed["utterance_scope"] = scope.report()
            return proposed
    material = scope.kind == "material"
    report_only = bool(scope.spans and all(s.kind == "report" for s in scope.spans))
    mixed = scope.kind == "mixed"
    if copy is not None and (material or mixed or report_only):
        out = use_text(c, raw, scope, day, variant, tape, copy)
    elif material or report_only or not short(scope.text):
        out = scene_report(c, raw, scope, day, variant, tape) if report_only and not extended else None
        if out is None:
            out = use_text(
                c, raw, scope, day, variant, tape, None, report_only=report_only, extended=extended
            )
    elif mixed and len(scope.spans) > 1 and any(s.kind == "report" for s in scope.spans):
        # Joining unrelated speakers could erase attribution. Keep the spans
        # separate in telemetry and withhold this ambiguous combined write.
        out = use_text(c, raw, scope, day, variant, tape, None, extended=extended)
    else:
        # Only admitted text reaches every old reader, its fallback and the
        # independent day and occasion update paths. Never repeat a model turn.
        out = c._read_turn(scope.text, day, variant=variant, idea=idea)
        if mixed and c.tape is not None:
            c.tape = tape.record(raw, out.get("text", ""), day.toordinal(), c.turn)
    if listening is not None:
        from .listening_session import after

        after(c, day, scope, copy, out)
    out["utterance_scope"] = scope.report()
    return out
