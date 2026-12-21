"""Synthetic pressure test of bounded N1 experience. No user logs, networking or training.

Run python -B -m natlife.experience_pressure. Compare exact source traces and
per-member training evidence, not just the last word. Dates are simulated.
"""

import argparse
import hashlib
import io
import json
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import torch

from .continual import digest
from .experience_rows import Trend
from .experience_state import dump_experience, load_experience
from .growth_language import EDGES, QUESTIONS, Reading
from .growth_memory import Experience, Growth, codes
from .growth_session import Acquired, Learning
from .induction_blind import Trial, Utterance, matches, score
from .timeline import decode

ROOT = Path(__file__).resolve().parent
# Newly authored combinations. No claim of literal absence of any word in earlier training.
WORLDS = (
    (
        "屏钉 软套 棕匣 青篓 石婶 果窖 排印房",
        "莳茧类 沿涧草",
        "榴诗 枣绢 竹荻 渔烟 鹿碑 枇棋 扉岫",
        "trait",
        "泛橙光",
        "泛蓝光",
    ),
    (
        "斛印 斑囊 松盒 瓦筐 俞叔 茶棚 水闸边",
        "扇瓣属 岩台属",
        "泉扇 徽枝 薄箭 频弦 羚幡 昏茗 荷币",
        "trait",
        "叶缘带刺",
        "叶缘光滑",
    ),
    (
        "布榫 宽袋 蛙罐 米箱 方姐 剧院 舞厅",
        "采色具 描形器",
        "锡锥 桦笔 茶尺 扣砂 顶灯 矿梳 哨环",
        "use",
        "检测颜料",
        "测量弧度",
    ),
)
VOCAB = "".join(dict.fromkeys("烈彩池钢和契蛙笔青照排月瓦纹折章筷墨明若墨言土杏茶露纱柳苗苍林沛时灯"))
DEPTHS = (0, 126, 127, 128, 129, 257, 1024, 2175, 2176)
COMPACT = dict(
    located="{x}现在在{y}。",
    container="{x}藏在{y}里。",
    carrier="{x}由{y}保管。",
    type="{x}属于{y}。",
    trait="{x}的特点是{y}。",
    use="{x}用来{y}。",
    where="{x}在哪儿？",
    original="{x}最开始在哪儿？",
    keeper="谁拿着{x}？",
    property="{x}有什么特点？",
    purpose="{x}有什么用？",
)
SPOKEN = dict(
    located="刚核对过，{x}这会儿在{y}呢。",
    container="我顺手把{x}收进{y}里了。",
    carrier="{x}一直交给{y}管着呢。",
    type="按咱们的分法，{x}也算{y}这一类。",
    trait="说起{x}，特别的地方就是{y}。",
    use="平时大伙儿都拿{x}来{y}。",
    where="想取回{x}，这会儿该去哪儿呀？",
    original="{x}头一回是放哪儿来着？",
    keeper="现在得找谁领回{x}？",
    property="那{x}又有啥特别的？",
    purpose="换成{x}，能派上啥用场？",
)


def unrelated(i):
    head, k = divmod(i, len(VOCAB) ** 2)
    a, b = divmod(k, len(VOCAB))
    return "钵" + ("", "岱", "赤", "临", "九")[head] + VOCAB[a] + VOCAB[b]


def scenarios(i, style):
    route, families, members, trait, old, new = WORLDS[i]
    token, sleeve, box, basket, keeper, first, last = route.split()
    family, revised = families.split()
    names = members.split()
    fresh = names[-1]
    ask = "purpose" if trait == "use" else "property"
    forms = COMPACT if style == "compact" else SPOKEN

    def line(op, x, y="", day=100, strong=False):
        text = forms[op].format(x=x, y=y)
        if strong:
            text = ("一定得记住，" if style == "compact" else "这个可千万别忘了，") + text
        return Utterance(day, text, op, x, y, 1.0 if strong else 0.1)

    def noise(n, day=100, offset=0):
        return [
            Utterance(day, f"{unrelated(k)}在南厢。", "located", unrelated(k), "南厢")
            for k in range(offset, offset + n)
        ]

    def trial(domain, case, hist, op, x, answer="", src=(), pairs=None, day=None):
        stamp = hist[-1].day if day is None else day
        return Trial(
            domain, style, i, case, tuple(hist), line(op, x, day=stamp), answer, tuple(src), pairs
        )

    # Strict recall stays the target even beyond capacity. Report misses separately.
    for n in DEPTHS:
        h = [line("located", token, first)] + noise(n)
        yield trial("boundary", f"noise_{n}", h, "where", token, first, (1,))
        h = h + [line("located", token, last)]
        yield trial("earliest", f"noise_{n}", h, "original", token, first, (1,))
        yield trial("latest", f"noise_{n}", h, "where", token, last, (len(h),))
    h = [line("located", token, first, strong=True)] + noise(2176)
    yield trial("boundary", "marked_overflow", h, "where", token, first, (1,))
    for strong in (False, True):
        h = [line("located", token, first, strong=strong)] + noise(197)
        for age in (1, 24, 31):
            recall = age == 1 or age == 24 and strong
            yield trial(
                "time",
                f"{'marked' if strong else 'ordinary'}_{age}",
                h,
                "where",
                token,
                first if recall else "",
                (1,) if recall else (),
                day=100 + age,
            )
    h = [line("located", token, first, strong=True)] + noise(197) + [line("located", token, last, 101)]
    yield trial("time", "weak_revision_expired", h, "where", token, day=124)
    yield trial("time", "original_still_marked", h, "original", token, first, (1,), day=124)

    path = [
        line("container", token, sleeve),
        line("container", sleeve, box),
        line("container", box, basket),
        line("carrier", basket, keeper),
        line("located", keeper, first),
        line("located", keeper, last),
    ]
    for order, seq, gap in (("forward", [0, 1, 2, 3, 4, 5], 20), ("reordered", [4, 3, 2, 0, 1, 5], 175)):
        h = []
        ids = {}
        for j, k in enumerate(seq):
            h.extend(noise(gap, offset=gap * j))
            h.append(path[k])
            ids[k] = len(h)
        for op, stop, x in (("original", 4, first), ("where", 5, last), ("keeper", 3, keeper)):
            src = tuple(ids[z] for z in [*range(min(stop, 4)), stop])
            yield trial("chain", f"{order}_{op}", h, op, token, x, src)
    h = path[:2] + noise(200) + path[3:]
    yield trial("broken", "missing_link", h, "where", token, src=(1, 2))
    h = path[:2] + [line("container", box, token)] + noise(200)
    yield trial("broken", "loop", h, "where", token, src=(1, 2, 3))
    yield trial("broken", "unseen_subject", h, "where", fresh)

    def examples(mode="spaced"):
        h = []
        for j in range(6 if mode == "alternating" else 5):
            day = 100 if mode == "single_day" else 100 + j
            name = names[0] if mode == "repeat_member" else names[j]
            outcome = new if mode == "alternating" and j % 2 else old
            h.extend((line("type", name, family, day), line(trait, name, outcome, day)))
        return h

    def forecast(domain, label, h, answer="", pairs=None, group=family, stamp=None):
        day = h[-1].day if stamp is None else stamp
        h = h + [line("type", fresh, group, day)]
        return trial(domain, label, h, ask, fresh, answer, (len(h),), pairs)

    pairs = tuple((2 * k + 1, 2 * k + 2) for k in range(5))
    for n in (0, 127, 128, 257, 1024, 2176):
        h = examples() + noise(n, 104)
        yield forecast("transfer", f"noise_{n}", h, old, pairs)
    for mode in ("single_day", "repeat_member", "alternating"):
        h = examples(mode)
        yield forecast("restraint", mode, h + noise(128, h[-1].day))
    yield forecast("restraint", "expired", examples() + noise(128, 104), stamp=185)
    h = examples() + noise(128, 104) + [line("type", fresh, family, 105), line(trait, fresh, new, 105)]
    yield trial("revision", "specific", h, ask, fresh, new, (len(h),))
    yield trial("restraint", "class_after_conflict", h, ask, family)
    for n in (0, 128, 2176):
        h = examples() + noise(n, 104)
        offset = len(h)
        h += [line(trait, x, new, 104 + j) for j, x in enumerate(names[:5])]
        changes = tuple((2 * j + 1, offset + j + 1) for j in range(5))
        yield forecast("revision", f"correct_{n}", h, new, changes)
        h += noise(n, 108, n)
        moved = len(h)
        h += [line("type", x, revised, 109 + j) for j, x in enumerate(names[:5])]
        updated = tuple((moved + j + 1, offset + j + 1) for j in range(5))
        yield forecast("revision", f"move_{n}", h, new, updated, group=revised)
        yield forecast("revision", f"old_class_{n}", h)


def suite():
    return tuple(
        c for style in ("compact", "spoken") for i in range(len(WORLDS)) for c in scenarios(i, style)
    )


def table(model, cases):
    unique = {}
    for c in cases:
        for row in (*c.history, c.question):
            if row.text in unique and not matches(row.oracle(), unique[row.text]):
                raise ValueError("ambiguous fixture")
            unique[row.text] = row
    parsed = {}
    groups = {}
    for text, want in unique.items():
        got = model.encoder.parse([text])[0]
        parsed[text] = got
        tag = (
            "noise" if want.subject.startswith("钵") else "question" if want.act in QUESTIONS else "clue"
        )
        groups.setdefault(tag, Counter()).update(total=1, exact=int(matches(got, want)))
    return parsed, groups


def save(state):
    data = io.BytesIO()
    torch.save(dump_experience(state), data)
    size = data.tell()
    data.seek(0)
    return load_experience(torch.load(data, map_location="cpu", weights_only=True)), size


def replay_check(model, state, parsed):
    """Refit each row from its distinct members and check the underlying citations."""
    seen = set()
    for row in state.trends:
        for e in row.support:
            if (e.member, row.task) in seen:
                return False
            seen.add((e.member, row.task))
            a, b = (parsed[t - 1] for t in (e.class_source, e.outcome_source))
            if (a.act, codes(a.subject), codes(a.value)) != ("type", e.member, row.group):
                return False
            if (b.act, codes(b.subject), codes(b.value)) != (EDGES[row.task], e.member, e.outcome):
                return False
        gold = Trend.fit(model.learner, row.group, row.task, row.support)
        if gold.labels != row.labels or not all(
            torch.allclose(x, y, atol=1e-6, rtol=1e-6)
            for x, y in zip(gold.learned, row.learned, strict=True)
        ):
            return False
    return True


def judge(c, parsed, q, path):
    out = score(c, q, path, parsed)
    # A failure to read the relevant facts is not credit for declining to infer.
    relevant = all(
        matches(g, w) for g, w in zip(parsed, c.history, strict=True) if not w.subject.startswith("钵")
    )
    out["faithful"] &= relevant
    out["targets_read"] = relevant
    out["miss"] = bool(c.answer and path is not None and not path.value and out["question"])
    out["wrong_claim"] = bool(path and path.value and path.value != c.answer)
    return {k: int(v) for k, v in out.items()}


def run_arm(model, cases, readings):
    total = Counter()
    by_domain = {}
    by_case = {}
    by_target = {}
    failures = []
    sizes = []
    lesions = {}
    integrity = Counter()
    previous = ()
    state = Experience()
    for c in cases:

        def read(row):
            return readings[row.text] if readings is not None else row.oracle()

        parsed = [read(row) for row in c.history]
        q = read(c.question)
        if previous != c.history[: len(previous)]:
            previous = ()
            state = Experience()
        for t in range(len(previous), len(parsed)):
            state = model.record(state, parsed[t], c.history[t].day, t + 1)
        previous = c.history
        loaded, size = save(state)
        n = len(loaded.episodic.key) if loaded.episodic else 0
        if loaded.trends:
            integrity.update(states=1, consistent=int(replay_check(model, loaded, parsed)))

        def query(without=""):
            if q.act in QUESTIONS and q.subject:
                return model.query(loaded, codes(q.subject), q.act, c.question.day, without)

        path = query()
        result = judge(c, parsed, q, path)
        total.update(total=1, **result)
        for groups, k in (
            (by_domain, c.domain),
            (by_case, c.domain + "/" + c.case),
            (by_target, c.origin),
        ):
            groups.setdefault(k, Counter()).update(total=1, **result)
        if not result["faithful"]:
            failures.append(
                dict(
                    case=c.key,
                    answer=c.answer,
                    got=path.value if path else None,
                    question=bool(result["question"]),
                    target_reads=bool(result["targets_read"]),
                    sources=list(path.sources) if path else [],
                    needed=list(c.sources),
                    support=(path.trend or {}).get("turns", []) if path else [],
                    wanted_support=c.support,
                )
            )
        if c.world == 0 and c.domain in ("boundary", "transfer"):
            sizes.append(
                dict(
                    case=c.case,
                    domain=c.domain,
                    utterances=len(parsed),
                    utf8=sum(len(row.text.encode("utf8")) for row in c.history),
                    episodes=n,
                    archive=len(loaded.archive),
                    rows=len(loaded.trends),
                    parameters=sum(row.learned.weight.numel() for row in loaded.trends),
                    support=sum(len(row.support) for row in loaded.trends),
                    serialized_bytes=size,
                    faithful=bool(result["faithful"]),
                )
            )
        if readings is None:
            checks = []
            if c.domain in ("earliest", "boundary", "chain") and len(parsed) > 128:
                checks.append("archive")
            if c.domain == "chain":
                checks.extend(("link", "start"))
            if c.domain == "time" and c.case in ("marked_24", "original_still_marked"):
                checks.append("impact")
            if c.domain == "time" and c.case in ("ordinary_24", "weak_revision_expired"):
                checks.append("age")
            if c.domain == "latest":
                checks.append("same")
            if c.origin == "inferred":
                checks.extend(("weight", "experience"))
            for key in checks:
                altered = judge(c, parsed, q, query(key))
                clean = result["faithful"]
                changed = altered["faithful"]
                lesions.setdefault(key, Counter()).update(
                    total=1,
                    baseline=clean,
                    after=changed,
                    lost=clean * (1 - changed),
                    gained=(1 - clean) * changed,
                    wrong_claims=altered["wrong_claim"],
                )
    return dict(
        total=total,
        by_domain=by_domain,
        by_target=by_target,
        by_case=by_case,
        errors=failures,
        serialized_examples=sizes,
        refit=integrity,
        ablation=lesions,
    )


def learning_probe(net, cases):
    """Test per-turn interpretation, short focus and actual speech independently of the web policy."""
    rows = []
    counts = {}
    for c in cases:
        if (c.domain, c.case) not in {
            ("chain", "forward_where"),
            ("transfer", "noise_128"),
            ("revision", "correct_128"),
        }:
            continue
        state = Acquired()
        previous = None
        wrong = []
        inserts = 0
        for t, row in enumerate(c.history, 1):
            if row.day != previous:
                state = state.clear()
                previous = row.day
            event = net.attend(state, row.text, t, row.day, "none")
            out = event.response
            state = net.engage(event.state, event.signal, row.day, t, event)
            cue = state.attention.recent
            recorded = bool(out and out.evidence == "written")
            if recorded and row.subject.startswith("钵"):
                inserts += 1
            if not (
                recorded
                and event.interpretation == row.act
                and cue
                and cue.subject == codes(row.subject)
                and out.word == codes(row.value)
            ):
                wrong.append(t)

        refs = list(dict.fromkeys((*c.sources, *(n for pair in c.support or () for n in pair))))
        critical = [t for t in wrong if not c.history[t - 1].subject.startswith("钵")]
        probes = [("explicit", c.question.text, "")]
        if c.origin == "inferred":
            relative = "它有什么特点？" if c.question.act == "property" else "它有什么用？"
            probes += [("pronoun", relative, ""), ("no_focus", relative, "focus")]
        for target, text, lesion in probes:
            event = net.attend(state, text, len(c.history) + 1, c.question.day, "none", without=lesion)
            out = event.response
            spoken, complete = net.speak(out, "none", 0) if out else ("", False)
            cue = event.state.attention.question
            question = bool(
                cue
                and cue.subject == codes(c.question.subject)
                and cue.act == c.question.act
                and cue.turn == len(c.history) + 1
            )
            if target != "explicit":
                question &= event.referent == len(c.history)
            got = decode(out.word) if out else ""
            origin = out.evidence if out else "none"
            sources = list(out.sources) if out else []
            same = complete and c.answer in spoken and got == c.answer and origin == c.origin
            provenance = sources == refs
            passed = bool(question and same and provenance and not critical)
            counts.setdefault(c.style + "/" + target, Counter()).update(
                total=1,
                faithful=int(passed),
                value_and_mode=int(same),
                target_reads=int(not critical),
                question=int(question),
                citations=int(provenance),
            )
            rows.append(
                dict(
                    case=c.key,
                    probe=target,
                    faithful=passed,
                    text=text,
                    spoken=spoken,
                    answer=c.answer,
                    origin=origin,
                    sources=sources,
                    expected_refs=refs,
                    essential_errors=critical,
                    noise_written=inserts,
                    metrics=state.metrics(),
                )
            )
    return dict(summary=counts, samples=rows)


def branches(model):
    """Semantic graph probes only. The introducing turn has no edge of its own."""
    probes = []
    for world, (route, families, members, op, old, new) in enumerate(WORLDS):
        item = members.split()[0]
        family = families.split()[0]
        q = "purpose" if op == "use" else "property"
        for n in (0, 256):
            for conflict in (False, True):
                state = Experience()

                def add(k, x, y, t, parent=None):
                    nonlocal state
                    state = model.record(state, Reading(k, x, y, 1.0, 0.2), 300, t, parent=parent)

                add("type", item, family, 2, 1)
                add(op, family, old if conflict else new, 3)
                add("located", item, route.split()[-1], 4)
                add(op, item, old, 5, 2)
                for j in range(n):
                    add("located", unrelated(j), "北庄", 6 + j)
                add(op, item, new, n + 6, 2)
                state, _ = save(state)
                path = model.query(state, codes(item), q, 300)
                off = model.query(state, codes(item), q, 300, "branches")
                evidence = path.evidence
                direct = (n + 6,)
                inherited = (2, 3)
                expected_routes = {direct} if conflict else {direct, inherited}
                expected_alternatives = {inherited} if conflict else set()
                checks = dict(
                    primary=path.settled and path.value == new and path.sources == direct,
                    routes=set(evidence.routes) == expected_routes,
                    alternatives=set(evidence.alternatives) == expected_alternatives,
                    related=evidence.related == (4,),
                    revised=evidence.revised == (5,),
                    origins=set(evidence.origins) == {(1, 2), (2, n + 6)},
                    bounded=not evidence.bounded,
                    no_branches=off.value == path.value
                    and off.sources == path.sources
                    and not off.evidence.support,
                )
                probes.append(
                    dict(
                        world=world,
                        noise=n,
                        conflict=conflict,
                        checks=checks,
                        passed=all(checks.values()),
                        primary=list(path.sources),
                        evidence=evidence.report(),
                    )
                )
    return dict(correct=sum(p["passed"] for p in probes), total=len(probes), samples=probes)


def fingerprint(cases):
    h = hashlib.sha256()
    for c in cases:
        h.update(
            json.dumps(asdict(c), sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode(
                "utf8"
            )
        )
    return h.hexdigest()


def files(encoder):
    pieces = (
        "growth_session",
        "growth_memory",
        "growth_language",
        "growth_graph",
        "experience_rows",
        "experience_state",
        "plasticity",
        "induction_blind",
        "attention_plan",
        "framing",
        "response_form",
        "experience_pressure",
        "cue_archive",
        "spreading",
    )
    weights = (
        encoder,
        "n1_redirect",
        "n1_sprout_wide",
        "n1_conflicts",
        "n1_plastic",
        "n1_factorial",
        "n1_growth_voice",
        "n1_orientation_voice",
        "n1_preference_voice",
        "n1_intention_voice",
        "n1_spread",
    )
    return {
        p.relative_to(ROOT).as_posix(): digest(p)
        for p in (
            *(ROOT / (v + ".py") for v in pieces),
            *(ROOT / "adapters" / (v + ".pt") for v in weights),
        )
    }


@torch.inference_mode()
def audit(encoder="n1_sprout"):
    hashes = files(encoder)
    cases = suite()
    graph = Growth.load(encoder=encoder, branches=True)
    report = dict(
        scope=[
            "Synthetic scenarios, simulated days and CPU. No user data. Structured and Chinese arms share semantics.",
            "Structured receives gold readings, never gold answers. Compact and spoken feed only one sentence at a time to the unassisted encoder; neither uses dialogue policy.",
            "Each memory-only case serializes and reloads state before query. Faithful requires exact question, relevant inputs, answer, evidence type, path and cited training pairs.",
            "Absent first sources count as recall failures. Miss means a correctly interpreted answerable question elicited no answer. Wrong claims include wrong addresses.",
            "Learning probes include the per-turn focus model, weight updates and decoder. No web server or unrelated dialogue policy. Follow-ups branch from one profile.",
            "Serialized bytes include reversible tensors and evidence IDs, excluding shared model. UTF8 counts only utterance content. Bounded storage does not imply byte savings.",
            "Counts are related diagnostics, not independent estimates of open-ended language quality.",
        ],
        fixture_sha256=fingerprint(cases),
        files=hashes,
        encoder=encoder,
        topic="n1_redirect",
        capacity=graph.capacity,
    )
    report["branches"] = branches(graph)
    print("branches", report["branches"]["correct"], report["branches"]["total"], flush=True)
    for key in ("structured", "compact", "spoken"):
        if key == "compact":
            readings, report["unique_inputs"] = table(graph, cases)
            print("unique", report["unique_inputs"], flush=True)
        rows = None if key == "structured" else readings
        style = "compact" if key == "structured" else key
        result = run_arm(graph, [c for c in cases if c.style == style], rows)
        report[key] = result
        print(key, result["total"], "refit", result["refit"], flush=True)
        if key == "structured":
            print(result["ablation"], [r["case"] for r in result["errors"]], flush=True)
    net = Learning.load(language=encoder, topic="n1_redirect")
    report["learning"] = learning_probe(net, cases)
    print("learning", report["learning"]["summary"], flush=True)
    now = files(encoder)
    if hashes != now:
        raise RuntimeError(
            f"Files changed during the audit: {[k for k in hashes if hashes[k] != now[k]]}"
        )
    return report


def label(s):
    if not re.fullmatch("[a-z][a-z0-9_]{0,47}", s):
        raise argparse.ArgumentTypeError("expected short model or experiment name")
    return s


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", type=label, default="current")
    parser.add_argument("--encoder", type=label, default="n1_sprout")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    result = audit(args.encoder)
    path = ROOT / "results" / f"audit_n1_pressure_{args.tag}.json"
    path.write_text(
        json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf8"
    )
    print(path, flush=True)
