"""Independent channel tests for role turns, name swaps, distractors and ablations."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

import torch

from .concept_train import ROOT
from .continual import digest
from .participant_cases import CASES
from .participant_frame import Frames, parse

# These fixed, uncommon names are never imported by the event generator.
CASTS = (
    ("温渔", "小鹭", "桥笙", "阿策", "俞瑛", "珂棋"),
    ("方拂青", "钟幼南", "宁嘉攸", "周锦央", "师乐芽", "田微舟"),
    ("小釉", "小岔", "小识", "小幽", "小朔", "小记"),
    ("阿冬", "谢梦舒", "汐", "宇桐", "盛恬", "莉"),
)


def mapping(cast):
    return str.maketrans(dict(zip("ABCDEF", cast, strict=True)))


def quote(case):
    # Only the fixed probe annotation uses delimiters. Model reads no delimiters here.
    for text in case.turns[:-1]:
        for a, b in (("「", "」"), ("『", "』"), ("“", "”"), ("‘", "’")):
            if a in text and b in text:
                return text.split(a, 1)[1].rsplit(b, 1)[0]
    return ""


def score(case, cast, answer):
    if case.request == "pass":
        return dict(
            available=True,
            view=answer is None,
            content=answer is None,
            refs=answer is None,
            joint=answer is None,
        )
    if answer is None:
        return dict(available=False, view=False, content=False, refs=False, joint=False)
    refs = set(answer.sources) == set(case.refs)
    if case.request == "missing":
        view = not answer.known
        content = not any(n in answer.text for n in cast)
    else:
        view = answer.act == case.request or case.request == "ask" and answer.act == "ask_topic"
        content = True
        rest = answer.text
        for ch in case.mentions:
            value = quote(case) if ch == "Q" else ch.translate(mapping(cast))
            if not value or value not in rest:
                content = False
                break
            rest = rest.split(value, 1)[1]
        if case.request == "quote" and quote(case) != answer.text:
            content = False
        content = content and not any(
            ch.translate(mapping(cast)) in answer.text for ch in case.forbidden
        )
    return dict(available=True, view=view, content=content, refs=refs, joint=view and content and refs)


def packed(reader, texts):
    unique = list(dict.fromkeys(texts))
    decoded = []
    for i in range(0, len(unique), 48):
        decoded.extend(parse(reader, unique[i : i + 48]))
    return dict(zip(unique, decoded, strict=True))


def dialogue(net, readings, case, cast, without):
    state = None
    answer = None
    for turn, utterance in enumerate(case.turns, 1):
        state, answer = net.apply(
            state, readings[utterance.translate(mapping(cast))], turn, 101, without=without
        )
    return answer


def generations():
    for i, case in enumerate(CASES):
        for c, cast in enumerate(CASTS):
            for swap in (False, True):
                yield i, c, swap, case, (cast[2], cast[1], cast[0], *cast[3:]) if swap else cast


def stream(encoder):
    from .clue_lessons import sample as language
    from .sprout_lessons import sample as base
    from .verbatim_scope import example as echo

    gen = Random(917652)
    return {
        k: [f(gen)[0] for _ in range(768)]
        for k, f in (("clue", language), ("base", base), ("verbatim", echo))
    }


def audit(name, verbose=False):
    net = Frames.load(name)
    defs = list(generations())
    inputs = [s.translate(mapping(cast)) for _, _, _, case, cast in defs for s in case.turns]
    readings = packed(net.reader, inputs)
    summary = {}
    for without in ("", "memory", "join", "pov"):
        table = defaultdict(Counter)
        pairs = {}
        for i, c, swap, case, cast in defs:
            answer = dialogue(net, readings, case, cast, without)
            checks = score(case, cast, answer)
            if verbose and not without and not swap and c == 0:
                print(
                    i,
                    case.group,
                    case.request,
                    checks["joint"],
                    answer and (answer.text, answer.sources, answer.act),
                )
            group = "known" if case.request not in ("pass", "missing") else "unsupported"
            for key in (case.group, "all", group):
                table[key].update(total=1, **checks)
            pairs.setdefault((i, c), []).append(checks["joint"])
        table["both_swaps"] = dict(total=len(pairs), joint=sum(all(v) for v in pairs.values()))
        summary[without or "full"] = dict(table)
        print(without or "full", table["known"], table["unsupported"], flush=True)
    control = {}
    for k, lines in stream(net.reader).items():
        readings = packed(net.reader, lines)
        answers = [net.apply(None, readings[line], 1, 101)[1] for line in lines]
        control[k] = dict(
            total=len(lines),
            activated=sum(bool(a) for a in answers),
            claims=sum(bool(a and a.known) for a in answers),
        )
        if verbose:
            print(k, [(s, a.text) for s, a in zip(lines, answers, strict=True) if a][:5])
    print("unrelated", control, flush=True)
    info = dict(
        model=name,
        groups=len(CASES),
        sessions=len(defs),
        turns=len(inputs),
        scope="Frozen 57 diagnostic dialogues, four casts and reversed roles per cast. No teacher answers. Shared forms and related casts are not independent estimates of generalization. Isolated participant head only.",
        hashes={
            str(f.name): digest(f)
            for f in (
                ROOT / "adapters" / (name + ".pt"),
                ROOT / "adapters/n1_participant_frames_voice.pt",
                Path(__file__),
                ROOT / "participant_frame.py",
                ROOT / "participant_cases.py",
            )
        },
        report=summary,
        controls=control,
    )
    path = ROOT / "results" / ("participant_frame_audit_" + name + ".json")
    path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")
    return info


if __name__ == "__main__":
    torch.set_num_threads(2)
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="n1_participant_frames")
    ap.add_argument("--verbose", action="store_true")
    audit(**vars(ap.parse_args()))
