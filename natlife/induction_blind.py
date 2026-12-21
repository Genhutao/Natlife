"""Frozen, independent Chinese transfer and clue audit; never imported during training.

Run with python -m natlife.induction_blind --encoder n1_growth --cursor n1_conflicts.
This tests a controlled memory API, not an entire conversational agent. Days are
simulated. Each new profile starts empty. The algorithm never sees a gold answer
or any case labels. The structured arm gets only the intended input readings.
The end-to-end arm gets the strings and the same clock/reset schedule.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from .growth_language import EDGES, QUESTIONS, Reading
from .growth_memory import Experience, Growth, codes

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Utterance:
    day: int
    text: str
    act: str
    subject: str = ""
    value: str = ""
    strength: float = 0.1

    def oracle(self):
        return Reading(self.act, self.subject, self.value, 1.0, self.strength)


@dataclass(frozen=True)
class Trial:
    domain: str
    style: str
    world: int
    case: str
    history: tuple[Utterance, ...]
    question: Utterance
    answer: str
    sources: tuple[int, ...]
    # None means no category row is needed. An explicit list requires exact support.
    support: tuple[tuple[int, int], ...] | None = None
    # Drop episodic keys after this input; keep only the trained category weights and their citations.
    clear_after: int = 0

    @property
    def origin(self):
        return "inferred" if self.answer and self.support else "observed" if self.answer else "unknown"

    @property
    def key(self):
        return f"{self.domain}/{self.style}/{self.world}/{self.case}"


# The names were coined here without consulting training examples. Literal absence
# from all previous training runs is not asserted.
PACKS = (
    ("虞笛", "榉盒", "编织袋", "阿弥", "铸字间", "东耳房", "缝衣铺"),
    ("滩哨", "靛罐", "帆布包", "黎婶", "修鞋店", "储藏间", "排练厅"),
    ("炽扣", "毡袋", "牛皮箱", "邢叔", "地窖", "洗印室", "候车厅"),
    ("霁环", "蚌匣", "塑料筐", "米师傅", "配音棚", "食堂", "天文台"),
)


def routes(i, style):
    item, box, sack, owner, old, new, noise = PACKS[i]
    other = PACKS[(i + 1) % len(PACKS)][0]
    colloquial = style == "spoken"

    def row(day, act, x, y, short, spoken, strength=0.1):
        return Utterance(day, spoken if colloquial else short, act, x, y, strength)

    def trial(case, history, answer, sources, act="where", day=None):
        short, spoken = {
            "where": (f"{item}现在在哪儿？", f"我这就去取{item}，得往哪儿跑？"),
            "original": (f"{item}最初在哪儿？", f"还没挪地方那会儿，{item}在哪儿来着？"),
            "direct": (f"{item}装在什么里面？", f"最里头那层装{item}的是什么？"),
            "keeper": (f"{item}在谁手里？", f"要拿回{item}，我得找谁要？"),
        }[act]
        stamp = day if day is not None else history[-1].day if history else 0
        return Trial(
            "retention" if case.startswith("retention_") else "route",
            style,
            i,
            case,
            tuple(history),
            row(stamp, act, item, "", short, spoken),
            answer,
            tuple(sources),
        )

    put = row(0, "container", item, box, f"{item}装在{box}里。", f"我顺手把{item}塞进{box}了。")
    nest = row(0, "container", box, sack, f"{box}放在{sack}里。", f"{sack}里头搁着那个{box}。")
    initial = row(0, "located", box, old, f"{box}在{old}。", f"{box}还搁在{old}呢。")
    alias = row(0, "located", other, noise, f"{other}在{noise}。", f"{other}就丢在{noise}没带走。")
    move = row(1, "located", box, new, f"{box}搬到{new}了。", f"改地方了，刚把{box}挪去了{new}。")
    contrary = row(
        1, "located", box, noise, f"{box}搬到{noise}了。", f"改地方了，刚把{box}挪去了{noise}。"
    )
    carry = row(
        0,
        "carrier",
        sack,
        owner,
        f"{sack}交给了{owner}。",
        f"托{owner}帮着看一下{sack}，人家已经拿走了。",
    )
    place = row(0, "located", owner, old, f"{owner}在{old}。", f"{owner}这会儿人就在{old}。")
    walk = row(1, "located", owner, new, f"{owner}去了{new}。", f"刚碰见{owner}，人已经到{new}了。")
    everyday = Utterance(0, "对了，明天我想睡个懒觉。", "plain")
    yield trial("empty", [], "", ())
    yield trial("unrelated_only", [alias], "", ())
    yield trial("no_bridge", [place, put, alias], "", (2,))
    yield trial("first", [initial, alias, put], old, (3, 1))
    yield trial("reversed", [put, alias, initial], old, (1, 3))
    pair = [put, initial, everyday, alias, move]
    yield trial("newest", pair, new, (1, 5))
    yield trial("earliest", pair, old, (1, 2), "original")
    yield trial("changed_destination", pair[:-1] + [contrary], noise, (1, 5))
    yield trial("inner", pair, box, (1,), "direct")
    yield trial("no_custodian", pair, "", (1,), "keeper")
    chain = [put, nest, alias, carry, place, walk]
    yield trial("mixed", chain, new, (1, 2, 4, 6))
    yield trial("mixed_earliest", chain, old, (1, 2, 4, 5), "original")
    yield trial("custodian", chain, owner, (1, 2, 4), "keeper")
    yield trial("missing_middle", chain[:1] + chain[2:], "", (1,))
    yield trial("missing_custody", chain[:3] + chain[4:], "", (1, 2))
    yield trial("forward_reference", [place, carry, nest, alias, put, walk], new, (5, 3, 2, 6))
    # Reuse the same query after 72 separately keyed intervening updates.
    distractors = [
        Utterance(0, f"寄件{k}放在{noise}。", "located", f"寄件{k}", noise) for k in range(72)
    ]
    yield trial("long_gap", [put, *distractors, initial], old, (1, 74))
    yield trial("long_revision", [put, initial, *distractors, move], new, (1, 75))

    # These preferences are a separate operational retention target, not a claim
    # about the natural lifetime of human memory. No question asks for a date.
    routine = row(0, "located", item, old, f"{item}在{old}。", f"{item}那会儿还搁在{old}呢。")
    striking = row(
        0,
        "located",
        item,
        old,
        f"千万别忘了，{item}在{old}。",
        f"丢了可真麻烦，务必记住{item}就搁在{old}。",
        1.0,
    )
    revision = row(1, "located", item, new, f"{item}挪到了{new}。", f"后来我把{item}挪到{new}去啦。")
    yield trial("retention_recent", [routine], old, (1,), day=1)
    yield trial("retention_routine", [routine], "", (), day=24)
    yield trial("retention_striking", [striking], old, (1,), day=24)
    yield trial("retention_conflict", [striking, revision], "", (), day=25)


CLASSES = (
    ("宛苔", "折蕨", "trait", "夜里发光", "夜里变暗"),
    ("雕藤", "蚀藓", "trait", "遇水蜷曲", "遇水舒展"),
    ("苕尺", "炬规", "use", "测潮差", "记录风速"),
    ("榧盘", "竺轮", "use", "过滤粉尘", "收集雨露"),
)
NAMES = "洛缎 觅锥 蜀岫 冗白 溪涡 柿尾 戍南 冉葵 谒冬 甸谷 翻檐 赤伞 扬伶 蒙露 茧红 壁岸".split()


def transfer(i, style):
    category, sibling, axis, positive, negative = CLASSES[i]
    fresh = "屿屑"
    ask = "property" if axis == "trait" else "purpose"
    conversational = style == "spoken"

    def membership(day, name, group=category):
        text = f"按分类来算，{name}也归在{group}这一类。" if conversational else f"{name}属于{group}。"
        return Utterance(day, text, "type", name, group)

    def measure(day, name, value):
        if axis == "trait":
            text = (
                f"仔细看，{name}最特别的一点就是{value}。"
                if conversational
                else f"{name}的特点是{value}。"
            )
        else:
            text = f"我们平时都拿{name}来{value}。" if conversational else f"{name}用来{value}。"
        return Utterance(day, text, axis, name, value)

    def probe(day, name):
        if axis == "trait":
            text = (
                f"照前头见过的那些来看，{name}会有什么特点？"
                if conversational
                else f"{name}有什么特点？"
            )
        else:
            text = f"这么看，拿{name}大概能干点儿啥？" if conversational else f"{name}有什么用？"
        return Utterance(day, text, ask, name)

    def example(case, observations, *, answer="", group=category, reverse=False, clear=False, idle=0):
        history = []
        support = {}
        for j, (name, value, day) in enumerate(observations):
            origin = 2 * j + 1
            pair = (membership(day, name), measure(day, name, value))
            history.extend(pair[::-1] if reverse else pair)
            links = (origin + 1, origin) if reverse else (origin, origin + 1)
            # Verbatim repeats do not constitute independent evidence.
            if name not in support or support[name][0] != value:
                support[name] = (value, links)
        now = observations[-1][-1] + idle
        history.append(membership(now, fresh, group))
        references = tuple(v[1] for v in support.values()) if group == category else None
        return Trial(
            "transfer",
            style,
            i,
            case,
            tuple(history),
            probe(now, fresh),
            answer,
            (len(history),),
            references,
            len(history) - 1 if clear else 0,
        )

    seq = [(name, positive, j * 2) for j, name in enumerate(NAMES[:6])]
    inverse = [(name, negative, day) for name, _, day in seq]
    yield example("one", seq[:1])
    yield example("repeat", [(NAMES[0], positive, day) for _, _, day in seq])
    yield example("one_day", [(n, v, 0) for n, v, _ in seq])
    yield example("spread", seq, answer=positive)
    yield example("opposite", inverse, answer=negative)
    yield example("late_category", seq, answer=positive, reverse=True)
    yield example("clear_events", seq, answer=positive, clear=True)
    yield example("other_category", seq, group=sibling)
    yield example("split", [(n, positive if j % 2 else negative, d) for j, (n, _, d) in enumerate(seq)])
    yield example("retracted", seq + [(n, negative, d + 12) for n, _, d in seq], answer=negative)
    yield example(
        "new_regime", seq + [(n, negative, 12 + j) for j, n in enumerate(NAMES[6:])], answer=negative
    )
    yield example("dormant", seq, clear=True, idle=180)
    # An individual has a specific observation from before the rest of its class.
    history = [membership(0, fresh), measure(0, fresh, negative)]
    for j, n in enumerate(NAMES[:6]):
        history.extend((membership(1 + j // 2, n), measure(1 + j // 2, n, positive)))
    yield Trial("transfer", style, i, "early_exception", tuple(history), probe(3, fresh), negative, (2,))
    # A generalization may be contradicted by a newly observed fact about the same individual.
    spread = example("base", seq, answer=positive)
    last = measure(spread.question.day, fresh, negative)
    yield Trial(
        "transfer", style, i, "new_exception", (*spread.history, last), spread.question, negative, (14,)
    )


SMALL_TALK = (
    "今天能不能先听我说完？",
    "你是不是没听懂啊？",
    "我不是那个意思。",
    "等等，前面那段先算了。",
    "怎么突然问这个？",
    "我今天在想，要不要换个专业。",
    "我真的有一点委屈。",
    "你怎么会这么想呢？",
    "算啦，改天再聊。",
    "我说不出来哪里别扭。",
    "你能演个总是迷路的侦探吗？",
    "能把后面两句说得温柔点儿吗？",
    "我都快气笑了。",
    "你心里最在意什么呀？",
    "干嘛又提起这事儿？",
    "把语气改一下行吗？",
    "这回轮到谁了？",
    "先停一会儿。",
    "我不太喜欢你这么叫我。",
    "你会不会觉得我很烦？",
    "最近老是睡不好。",
    "刚才是谁先打断的？",
    "我也没有要怪你。",
    "要不要一起做个小实验？",
    "我不在乎别人怎么想。",
    "你打算怎么陪我？",
    "你瞧，我又忘词了。",
    "我把前面的话收回。",
    "啊？",
    "你再想想嘛。",
    "别瞎猜，听我说。",
    "我想给你讲个笑话。",
)
NON_ASSERTIONS = (
    "假如那张票留在了门房呢？",
    "要是竹盒在车上就好了。",
    "围裙没放在阳台。",
    "扳手不在抽屉里。",
    "听说木箱在仓库，是真的吗？",
    "你确定小俞拿着雨衣吗？",
    "我没把石榴交给许姐。",
    "小陈没去旅店。",
    "水壶到底在不在车里？",
    "蓝绳是不是用来绑帐篷的？",
    "晴印算不算一种墨水？",
    "铃铛真能发光吗？",
    "别把栓子放进工具袋。",
    "哪天咱们把棉被搬去客房吧。",
    "请把包装纸扔进纸篓。",
    "打算让小贝保管票根。",
)


def suite():
    return tuple(
        case
        for style in ("direct", "spoken")
        for scen, n in ((routes, len(PACKS)), (transfer, len(CLASSES)))
        for i in range(n)
        for case in scen(i, style)
    )


def controls():
    for text in SMALL_TALK:
        yield Utterance(0, text, "plain")
    for text in NON_ASSERTIONS:
        # There is no yes/no, conditional or future proposal relation in this closed inventory.
        yield Utterance(0, text, "plain")
    for obj in ("漠缠", "颐刻", "淞豆", "钥椿"):
        yield Utterance(0, f"来，先认认这个东西，叫{obj}。", "introduce", obj)


def fingerprint():
    payload = {"cases": [asdict(t) for t in suite()], "controls": [asdict(t) for t in controls()]}
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def matches(got, gold):
    return got.act == gold.act and (
        gold.act == "plain" or (got.subject, got.value) == (gold.subject, gold.value)
    )


def language_audit(model, cases):
    # Deduplicate prompts: repeated turns are not evidence of a larger language test.
    table = {}
    for line in [*controls(), *(line for c in cases for line in (*c.history, c.question))]:
        if line.text in table and not matches(table[line.text].oracle(), line):
            raise ValueError("inconsistent reading target")
        table[line.text] = line
    rows = {}
    summary = {}
    by_tag = {}
    confusions = Counter()
    for text, gold in table.items():
        # Evaluate exactly one input at a time, as in an interactive session.
        got = model.encoder.parse([text])[0]
        rows[text] = got
        group = (
            "negative_chat"
            if text in SMALL_TALK
            else "negative_nonfact"
            if text in NON_ASSERTIONS
            else "filler"
            if text.startswith("寄件")
            else "question"
            if gold.act in QUESTIONS
            else "mention"
            if gold.act == "introduce"
            else "statement"
        )
        result = matches(got, gold)
        # A write is measured by the raw API; a later UI may intercept it.
        wrote = False
        if gold.act not in EDGES:
            wrote = model.record(Experience(), got, 1, 1).episodic is not None
        if not result:
            confusions[(gold.act, got.act)] += 1
        for name, bucket in ((group, summary), (gold.act, by_tag)):
            counter = bucket.setdefault(name, Counter())
            counter.update(
                total=1,
                label=int(got.act == gold.act),
                exact=int(result),
                unexpected_writes=int(wrote),
                high_confidence_errors=int(not result and got.confidence >= 0.90),
            )
    return rows, dict(
        unique=len(table),
        groups=summary,
        acts=by_tag,
        confusions={f"{a}>{b}": n for (a, b), n in sorted(confusions.items())},
    )


def evidence_indices(c):
    return set(c.sources).union(*(set(pair) for pair in c.support or ()))


def score(c, q, path, parsed):
    # Do not credit a failure to understand the question as a correct abstention.
    question_ok = matches(q, c.question)
    origin = "not_a_question"
    actual = None
    src = ()
    support = ()
    if path is not None:
        origin = "observed" if path.settled else "inferred" if path.guessed else "unknown"
        actual = path.value
        src = tuple(path.sources)
        if path.trend:
            support = tuple(sorted(tuple(row) for row in path.trend["turns"]))
    value_ok = question_ok and actual == c.answer
    mode_ok = value_ok and origin == c.origin
    sources_ok = src == c.sources and (c.support is None or support == tuple(sorted(c.support)))
    grounded = all(matches(parsed[j - 1], c.history[j - 1]) for j in evidence_indices(c))
    return dict(
        question=question_ok,
        answer=value_ok,
        mode=mode_ok,
        citations=sources_ok and question_ok,
        faithful=mode_ok and sources_ok and grounded,
        all_read=question_ok and all(matches(a, b) for a, b in zip(parsed, c.history, strict=True)),
        false_claim=(c.origin == "unknown" and bool(actual)),
    )


def execute(model, c, rows, ablation=""):
    state = Experience()

    # This arm is chosen before reading the first line. Never fill in missing model
    # slots from the gold interpretation, even when one missing span destroys a chain.
    def read(line):
        return rows[line.text] if rows is not None else line.oracle()

    parsed = [read(r) for r in c.history]
    for j, (gold, r) in enumerate(zip(c.history, parsed, strict=True), 1):
        state = model.record(
            state, r, gold.day + 1, j, without="experience" if ablation == "no_learning" else ""
        )
        if j == c.clear_after:
            state = Experience(None, state.trends)
    q = read(c.question)
    path = None
    if q.act in QUESTIONS and q.subject:
        path = model.query(
            state,
            codes(q.subject),
            q.act,
            c.question.day + 1,
            without="" if ablation == "no_learning" else ablation,
        )
    return score(c, q, path, parsed)


def grouped(cases, results):
    tables = {k: {} for k in ("domain", "style", "target", "scenario")}
    for c in cases:
        item = results[c.key]
        for group, label in (
            ("domain", c.domain),
            ("style", c.style),
            ("target", c.origin),
            ("scenario", c.domain + "/" + c.case),
        ):
            tables[group].setdefault(label, Counter()).update(total=1, **item)
    tables["total"] = sum((Counter(v) for v in tables["domain"].values()), Counter())
    # Counter addition drops zeros. Keep the same fields in every total.
    for key in next(iter(results.values())):
        tables["total"].setdefault(key, 0)
    tables["failed_faithful"] = [k for k, v in results.items() if not v["faithful"]]
    return tables


def paired(cases, results):
    pairs = {
        "salience_at_day_24": (
            "retention",
            ("retention_recent", "retention_routine", "retention_striking", "retention_conflict"),
        ),
        "terminal_substitution": ("route", ("newest", "changed_destination")),
        "earliest_and_latest": ("route", ("earliest", "newest")),
        "delete_bridge": ("route", ("mixed", "missing_middle", "missing_custody")),
        "reorder_evidence": ("route", ("mixed", "forward_reference")),
        "distinct_vs_duplicate": ("transfer", ("repeat", "one_day", "spread")),
        "opposed_profiles": ("transfer", ("spread", "opposite")),
        "survives_episode_reset": ("transfer", ("spread", "clear_events")),
        "consistent_revision": ("transfer", ("spread", "retracted", "new_regime")),
        "specific_wins": ("transfer", ("early_exception", "new_exception")),
    }
    out = {}
    for name, (domain, scenarios) in pairs.items():
        subsets = {(c.style, c.world) for c in cases if c.domain == domain}
        counts = Counter()
        for style, world in subsets:
            items = [results[f"{domain}/{style}/{world}/{label}"] for label in scenarios]
            counts.update(
                total=1,
                answer=int(all(x["answer"] for x in items)),
                faithful=int(all(x["faithful"] for x in items)),
            )
        out[name] = counts
    return out


def lesions(model, cases, baseline):
    groups = {
        "link": [c for c in cases if c.domain == "route" and c.answer and len(c.sources) > 1],
        "same": [
            c
            for c in cases
            if c.case
            in ("newest", "earliest", "changed_destination", "mixed", "mixed_earliest", "long_revision")
        ],
        "weight": [c for c in cases if c.origin == "inferred"],
        "no_learning": [c for c in cases if c.origin == "inferred"],
    }
    result = {}
    for name, items in groups.items():
        bucket = Counter()
        for c in items:
            clean = baseline[c.key]
            altered = execute(model, c, None, ablation=name)
            bucket.update(
                total=1,
                intact=int(clean["mode"]),
                ablated=int(altered["mode"]),
                lost=int(clean["mode"] and not altered["mode"]),
                gained=int(not clean["mode"] and altered["mode"]),
            )
        result[name] = bucket
    return result


def checksum(path):
    with path.open("rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


@torch.inference_mode()
def run(encoder, cursor):
    if not all(re.fullmatch("n1_[a-z0-9_]+", n) for n in (encoder, cursor)):
        raise ValueError("expected local N1 checkpoint names")
    cases = suite()
    report = dict(
        fixture_sha256=fingerprint(),
        evaluator_sha256=checksum(Path(__file__)),
        models={n: checksum(ROOT / "adapters" / f"{n}.pt") for n in (encoder, cursor, "n1_plastic")},
        encoder=encoder,
        cursor=cursor,
        profiles=len(cases),
        simulated_dates=True,
    )
    model = Growth.load(encoder=encoder, cursor=cursor)
    readings, report["language"] = language_audit(model, cases)
    print("language", report["language"]["groups"], flush=True)
    for arm, data in (("structured", None), ("chinese", readings)):
        outcomes = {c.key: execute(model, c, data) for c in cases}
        report[arm] = grouped(cases, outcomes)
        report[arm]["paired"] = paired(cases, outcomes)
        print(arm, report[arm]["total"], report[arm]["target"], flush=True)
        if arm == "structured":
            report["ablation"] = lesions(model, cases, outcomes)
            print("ablations", report["ablation"], flush=True)
    output = ROOT / "results" / f"induction_{encoder}_{cursor}.json"
    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf8"
    )
    print(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--encoder", default="n1_growth")
    p.add_argument("--cursor", default="n1_conflicts")
    p.add_argument("--fingerprint", action="store_true")
    args = p.parse_args()
    if args.fingerprint:
        print(fingerprint())
    else:
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        run(args.encoder, args.cursor)
