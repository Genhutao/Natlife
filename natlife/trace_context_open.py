"""Free-form, out-of-grammar diagnostic dialogues at the public diary boundary.

Every session advances a real diary from its previous observations and queries.
No gold field, value, state or day correction is supplied to the callback.
No user profile, external service, LLM or web expert participates.
"""

import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256

import torch

from .neural_dialogue import restore
from .occasion_dialogue import hear as previous_hear
from .occasion_link import load as load_previous
from .occasion_verify_fit import signature
from .trace_context import TraceBank
from .trace_context_audit import output, save
from .trace_context_dialogue import hear
from .trace_context_report import report


@dataclass(frozen=True)
class Line:
    day: int
    text: str
    event: str = "record"
    target: str = ""
    value: str = ""
    sources: tuple = ()
    habit: bool = False


def stories():
    x = Line
    for content, alternate in (("枣糕", "芋泥包"), ("芋泥包", "枣糕")):
        # A previous visit to the same place and a companion who recurs elsewhere.
        yield (
            "revisit",
            (
                x(0, f"我中午跟谷雨在南屏路吃了{content}。"),
                x(0, "晚上我跟罗桑去灯市看了花灯。"),
                x(1, f"我早上跟谷雨在秋泉巷吃了{alternate}。"),
                x(1, "我跟谷雨出去吃过两次，你记得哪次在哪儿吗？", "clarify"),
                x(1, "我是想问，昨天去南屏路那会儿，我吃的啥呀？", "answer", "food", content, (1,)),
                x(
                    1,
                    "那今天早上和谷雨在一起的时候呢，吃了什么？",
                    "answer",
                    "food",
                    alternate,
                    (3,),
                ),
            ),
        )
        yield (
            "habit_exception",
            (
                x(0, f"我中午和乔霏在木槿亭吃了{content}。"),
                x(3, f"我跟乔霏在木槿亭吃了{content}。"),
                x(6, f"我晚上跟乔霏在木槿亭吃的{content}。"),
                x(7, f"我今天早上和乔霏在大江路吃了{alternate}。"),
                x(
                    7,
                    "乔霏跟我碰头的时候，我多半会点什么？",
                    "answer",
                    "food",
                    content,
                    (1, 2, 3),
                    True,
                ),
                x(
                    7,
                    "我知道平常是那样。我问今天早上，和乔霏吃的啥？",
                    "answer",
                    "food",
                    alternate,
                    (4,),
                ),
                x(
                    31,
                    "以前和乔霏一块儿吃饭，我平时点的是什么？",
                    "answer",
                    "food",
                    content,
                    (1, 2, 3),
                    True,
                ),
            ),
        )
        yield (
            "correction",
            (
                x(0, f"我昨天中午在藏书楼跟小荻吃了{content}。"),
                x(0, f"欸，说反了，我吃的其实是{alternate}。", "amend"),
                x(0, "昨儿跟小荻在藏书楼那回，到底吃的什么？", "answer", "food", alternate, (1, 2)),
                x(0, "那一起吃饭的人是谁？", "answer", "person", "小荻", (1,)),
            ),
        )
        yield (
            "attribution",
            (
                x(0, f"今天中午我跟汪楠在双桥街吃了{content}。"),
                x(0, f"汪楠说她自己那份是{alternate}，我可没点那个。", "defer"),
                x(0, "今天跟汪楠吃饭，我自己点的是啥？", "answer", "food", content, (1,)),
                x(0, "把“我跟汪楠在双桥街吃的什么”改成第三人称。", "defer"),
            ),
        )
    for value, another in (("紧张", "轻松"), ("轻松", "紧张")):
        yield (
            "mood",
            (
                x(0, f"我昨天晚上和齐雪在青年宫排练合唱，当时心里有点{value}。"),
                x(0, f"我今天下午在青石广场散步，心里觉得挺{another}的。"),
                x(0, "我和齐雪排练那天，心情怎么样来着？", "answer", "feeling", value, (1,)),
                x(0, "那我去青石广场散步的时候，感觉怎么样？", "answer", "feeling", another, (2,)),
                x(0, "要是那时能再放松点就好了。", "defer"),
            ),
        )
    yield (
        "hidden_category",
        (
            x(0, "昨晚我和徐满在梅山路吃了鸽子汤。"),
            x(0, "我跟谁一起喝的汤来着？", "answer", "person", "徐满", (1,)),
            x(0, "那个人陪我煲了鸽子汤吗？", "defer"),
            x(0, "昨晚我跟谁喝的笋干汤？", "missing", "person"),
        ),
    )
    yield (
        "repeated_story",
        (
            x(0, "我跟李鹊在万松巷吃了酱肉饼。"),
            x(1, "昨天我在万松巷跟李鹊吃了酱肉饼。"),
            x(3, "三天前在万松巷，我跟李鹊吃了酱肉饼。"),
            x(3, "我通常和李鹊吃什么？", "missing", "food", habit=True),
            x(3, "我三天前和李鹊吃了什么？", "answer", "food", "酱肉饼", (1, 2, 3)),
        ),
    )


def grade(line, reply, changed):
    info = reply.report() if reply else {}
    event = info.get("event")
    if line.event in ("record", "amend"):
        return bool(changed and event == line.event)
    if changed:
        return False
    if line.event == "defer":
        return reply is None
    if line.event == "clarify":
        return bool(reply and event in ("ambiguous", "unverified") and not reply.sources)
    if not reply or event != line.event or info.get("field") != line.target:
        return False
    if bool(info.get("habit")) != line.habit or reply.sources != line.sources:
        return False
    return line.value in reply.text if line.event == "answer" else not reply.sources


def evaluate(run_id, kind, session, net, callback, ledger):
    state = None
    rows = []
    for turn, line in enumerate(session, 1):
        state, reply = callback(net, state, line.text, 713610 + line.day, turn)
        changed = bool(state and any(row.turn == turn for row in state.rows))
        observed = reply.report() if reply else {}
        success = grade(line, reply, changed)
        rows.append(
            {
                "session": run_id,
                "kind": kind,
                "turn": turn,
                "expected": asdict(line),
                "observed": observed,
                "message": reply.text if reply else "",
                "sources": reply.sources if reply else (),
                "changed": changed,
                "query": line.event not in ("record", "amend"),
                "ok": success,
                "wrong_answer": observed.get("event") == "answer" and not success,
                "seen_by_new_head": signature(line.text) in ledger,
            }
        )
    return rows


@torch.inference_mode()
def run(tag, reader_name):
    result = output(tag)
    before = report(reader_name, "trace_context_open")
    sessions = tuple(stories())
    frozen = json.dumps(
        [(s, [asdict(x) for x in series]) for s, series in sessions],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    history_hash = sha256(frozen.encode("utf8")).hexdigest()
    raw = restore(reader_name)
    words = {v.tobytes() for v in raw["hashes"].numpy()}
    if len(words) != raw["meta"]["unique"]:
        raise ValueError("reader ledger mismatch")
    del raw
    base = load_previous(capacity=72, verify=True)
    candidate = TraceBank.from_bank(base, reader=reader_name)
    data = {}
    for key, net, callback in (("base", base, previous_hear), ("joint", candidate, hear)):
        rows = []
        totals = Counter()
        for n, (kind, session) in enumerate(sessions):
            observations = evaluate(n, kind, session, net, callback, words)
            rows.extend(observations)
            totals.update(sessions=1, complete=int(all(x["ok"] for x in observations)))
        for row in rows:
            totals.update(
                lines=1,
                ok=int(row["ok"]),
                overlap=int(row["seen_by_new_head"]),
                observations=int(not row["query"]),
                admitted=int(not row["query"] and row["ok"]),
                questions=int(row["query"]),
                passed=int(row["query"] and row["ok"]),
                wrong_answer=int(row["wrong_answer"]),
                question_write=int(row["query"] and row["changed"]),
            )
        print(key, totals, flush=True)
        data[key] = {"summary": totals, "rows": rows}
    if before != report(reader_name, "trace_context_open"):
        raise ValueError("changed evaluation materials")
    save(
        result,
        {
            "provenance": before,
            "reader": reader_name,
            "sessions_sha256": history_hash,
            "arms": data,
            "scope": (
                "Authored diagnostic dialogues, not an independent benchmark. Each arm starts empty and "
                "receives all lines in order. Expected roles, answers and sources are withheld. Surface "
                "answers require correct event, target, habit flag, value and exact support. Source labels "
                "are for this isolated diary. Defer requires no reply or write. Some conversations are "
                "intentional stress tests beyond the trained domain, including talking about other speakers."
            ),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--reader-name", required=True)
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
