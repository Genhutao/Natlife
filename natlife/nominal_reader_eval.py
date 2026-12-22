"""Paired lexical and multi-turn checks, entirely synthetic and in memory."""

import argparse
from collections import Counter
import json
from random import Random
import unicodedata

import torch

from . import clue_lessons, growth_lessons, sprout_lessons, terse_lessons
from .concept_train import ROOT
from .continual import digest
from .discourse import Discourse, DiscourseForm
from .growth_language import EDGES, GrowthEncoder
from .growth_memory import Growth
from .growth_session import Acquired, Learning
from .nominal_reader import BASE, NAME, sample
from .timeline import decode


THRESHOLD = 0.81
SEED = 701953
# Held apart from the new training lexicon and phrase generator.
ITEMS = "罗盘 香囊 车铃 发夹 墨盒 台历 砚台 袖扣 护腕 票夹 书立 鼻烟壶 登机牌 长柄勺 记事簿 水平仪 耳线盒 放大镜 行李牌 计步器 橙色夹板 银边挂坠".split()
ASK = [
    "我的X搁在什么地方啦？", "我的X现在放在哪边啊？", "能帮我回忆一下，我把X放哪儿去了？",
    "咦，我的X去哪了呢？", "我把X搁什么地方了呀？", "我把X搁哪来着啊？",
    "我刚刚把X给放到哪了？", "我这会儿上哪儿才能找着X？", "我的X还记得在哪吗？",
    "我上哪去拿我的X才对？", "麻烦想想，X我放哪儿啦？", "我那件X究竟搁哪了？",
    "你还记得我的X被放在哪儿了吗？", "先前提到的X现在在哪儿呢？",
    "前面我说的那个X在啥地方？", "我的X给我落哪儿了？", "我们家的X现在在哪放着？",
    "她那件X现在跑哪儿去啦？", "你那儿能查到我的X在哪吗？", "小张的X在什么位置呀？",
    "先别管雨伞，我的X在哪？", "问的是我的X，究竟搁哪了？",
    "刚说的不是水壶，X到哪儿去了？", "收拾完我把X搁在哪儿了？",
]
OTHER = {
    "original": ("我的X当初是在哪放着的？", "最初那次我把X搁哪儿了？", "没搬之前我的X在哪儿？"),
    "keeper": ("我的X现在交谁看管？", "有谁帮我拿着X呢？", "我的X在谁手头？"),
    "direct": ("我的X塞进的是什么盒子？", "哪只箱子里装了我的X？", "我的X是用哪个容器装的？"),
    "kind": ("我这个X算是哪一类？", "我说的X属于什么类型？", "你能说说这个X归哪一类吗？"),
    "property": ("我的X有什么显著特点呢？", "我那件X特别在哪？", "我提到的X主要特征是什么？"),
    "purpose": ("我的X能拿来做啥？", "我这件X具体能用来干什么呢？", "我说的X到底有何用途？"),
}
WRITE = {
    "container": [("我的X就放在Y里面。", "木匣"), ("我已把X装进Y里了。", "纸盒")],
    "located": [("我的X现在搁在Y。", "窗台"), ("后来我将X挪到了Y。", "客厅")],
    "carrier": [("我的X暂时让Y保管。", "晓云"), ("Y手上拿着我的X。", "陈林")],
    "type": [("我说的X是一种Y。", "物件")],
    "trait": [("我这个X的特点是Y。", "防潮")],
    "use": [("我的X主要是用来Y的。", "计时")],
}
NON_FACTS = [
    "我可没问过我的X在哪儿。", "刚才那人问我，X放哪里了。", "我记得自己把X搁哪了。",
    "我已经知道我的X在哪里了。", "我也说不准我的X在哪。", "别再问我的X放哪儿了。",
    "我才不管X现在搁哪儿。", "你知道我的X是不是在门外吗？", "你到底有没有拿走我的X？",
    "我只是猜我的X在楼上。", "要是把我的X放进盒子就好了。", "没说我的X在抽屉里。",
    "我不打算把X放在柜台。", "你别碰我的X。", "这是我买的X。", "我的X你用着顺手吗？",
    "谁的X落下了？", "X是我的，谁也别拿走。", "买我的X花了多少钱？", "我的X几时能修好？",
    "我很想再买个X。", "我的X怎么就坏了呀？", "你是不是也喜欢我那件X？",
    "我把X搁在桌边行不行？", "我X坏了，有点难过。", "我的X怎么用才不会坏？",
    "如果X就在窗台，你会拿走吗？", "我在想，X明天会不会到。", "我没打听过谁保管X。",
    "你上次说的其实不是我的X。", "有人把X搁在哪儿都忘了。", "把我的X放好吧。",
]
REGRESSION = [
    ("手表在抽屉里。", "container", "手表", "抽屉"), ("抽屉在窗台。", "located", "抽屉", "窗台"),
    ("手表在哪？", "where", "手表", ""), ("我的手表在哪？", "where", "手表", ""),
    ("我把手表搁哪儿来着？", "where", "手表", ""),
]


def lexical_sets():
    groups = {
        "watch_diagnostic": REGRESSION,
        "oral": [(s.replace("X", x), "where", x, "") for s in ASK for x in ITEMS],
        "other_queries": [
            (s.replace("X", x), act, x, "")
            for act, sentences in OTHER.items() for s in sentences for x in ITEMS
        ],
        "owned_writes": [
            (s.replace("X", x).replace("Y", y), act, x, y)
            for act, examples in WRITE.items() for s, y in examples for x in ITEMS
        ],
        "distractors": [(s.replace("X", x), "plain", "", "") for s in NON_FACTS for x in ITEMS],
    }
    for j, source in enumerate((growth_lessons, sprout_lessons, clue_lessons, terse_lessons)):
        rng = Random(SEED + j)
        rows = []
        for _ in range(500):
            text, label, spans, _ = source.sample(rng)
            x, y = [text[slice(*span)] if span else "" for span in spans]
            rows.append((text, label, x, y))
        groups[source.__name__.split(".")[-1]] = rows
    return groups


def _key(s):
    return "".join(
        c for c in unicodedata.normalize("NFKC", s).casefold()
        if not c.isspace() and not unicodedata.category(c).startswith("P")
    )


def isolate(groups, metadata):
    """Replay the new fine-tune's PRNG, dropping normalized surface collisions."""
    rng = Random(metadata["seed"])
    seen = {_key(sample(rng)[0]) for _ in range(metadata["steps"] * metadata["batch"])}
    overlaps = {}
    for name, rows in groups.items():
        clean = [row for row in rows if _key(row[0]) not in seen]
        overlaps[name] = len(rows) - len(clean)
        if name in ("oral", "other_queries", "owned_writes", "distractors"):
            groups[name] = clean
    return overlaps


def _lexical(model, rows):
    counters = Counter()
    roles = {}
    for i in range(0, len(rows), 24):
        batch = rows[i:i+24]
        out = model.parse([s for s, *_ in batch])
        for (_, label, x, y), got in zip(batch, out, strict=True):
            predicted = got.act if got.confidence >= THRESHOLD else "plain"
            role = roles.setdefault(label, Counter())
            exact = predicted == label and (label == "plain" or (x, y) == (got.subject, got.value))
            for c in (counters, role):
                c["n"] += 1
                c["exact"] += int(exact)
                c["role"] += int(predicted == label)
                c["false_writes"] += int(label not in EDGES and predicted in EDGES)
                c["false_trigger"] += int(label == "plain" and predicted != "plain")
    return dict(counters, by_role=roles)


def make_session():
    # No speech synthesis or profiles are needed to observe the actual attention,
    # fact writer, cursor, evidence sources and unknown handling.
    return Learning(
        Growth.load(encoder=BASE, branches=True),
        GrowthEncoder.load("n1_sprout_wide"),
        Discourse.load("n1_discourse_depth"),
        DiscourseForm.load("n1_exchange_depth"),
        {},
    )


def _probe(session, state, turn, text):
    return session.attend(state, text, turn, 1, "none")


def dialogue(session, reader):
    session.reader = reader
    report = {}
    for key in ("bare", "owner", "spoken", "reference", "distracted", "unknown", "near_name"):
        report[key] = Counter()
    for i, item in enumerate(["手表", *ITEMS]):
        # Every branch receives the same two real writes. None receives a corrected
        # reading, an expected answer in place of a prediction or another profile.
        a = _probe(session, Acquired(), 1, f"{item}在抽屉里。")
        b = _probe(session, a.state, 2, "抽屉在窗台。")
        prompts = {
            "bare": f"{item}在哪？",
            "owner": f"我的{item}在哪？",
            "spoken": f"我把{item}搁哪儿来着？",
            "reference": f"刚才我提到的{item}在哪？",
            "distracted": f"先不问手机，我的{item}现在在哪？",
            "unknown": f"我的{ITEMS[(i+4) % len(ITEMS)]}在哪？",
            "near_name": f"我的紫色{item}在哪？",
        }
        for key, text in prompts.items():
            row = report[key]
            change = _probe(session, b.state, 3, text)
            response = change.response
            value = decode(response.word) if response and response.word else ""
            row["n"] += 1
            row["both_writes"] += int(a.interpretation == "container" and b.interpretation == "located")
            row["where"] += int(change.interpretation == "where")
            row["answer"] += int(bool(value))
            row["two_source_answer"] += int(
                value == "窗台" and response.evidence == "observed" and set(response.sources) == {1, 2}
            )
            row["explicit_unknown"] += int(bool(response and response.evidence == "unknown"))
            row["accidental_write"] += int(change.interpretation in EDGES)
    return report


@torch.inference_mode()
def run(name=NAME):
    torch.set_num_threads(2)
    if not name.startswith("n1_sprout_") or not name.replace("_", "").isalnum() or name == BASE:
        raise ValueError("choose an independent sprout checkpoint")
    groups = lexical_sets()
    metadata = json.loads((ROOT / "results" / ("train_" + name + ".json")).read_text(encoding="utf8"))
    if metadata["sha256"] != digest(ROOT / "adapters" / (name + ".pt")):
        raise ValueError("training record does not match candidate")
    if metadata["parent_sha256"] != digest(ROOT / "adapters" / (BASE + ".pt")):
        raise ValueError("training record does not match parent")
    if metadata["sources"]["nominal_reader.py"] != digest(ROOT / "nominal_reader.py"):
        raise ValueError("the training generator has changed")
    overlaps = isolate(groups, metadata)
    session = make_session()
    report = dict(
        seed=SEED, confidence=THRESHOLD, parent=BASE, candidate=name,
        normalized_training_overlaps=overlaps,
        scope="Synthetic lexical contrasts plus isolated Learning.attend. Counts only. No speech, API or browser.",
        readers={},
    )
    for version in (BASE, name):
        model = session.graph.encoder if version == BASE else GrowthEncoder.load(version)
        same = torch.equal(model.tok_emb.weight, session.graph.encoder.tok_emb.weight)
        if not same:
            raise ValueError("embedding addresses changed")
        lex = {k: _lexical(model, rows) for k, rows in groups.items()}
        live = dialogue(session, model)
        report["readers"][version] = dict(
            sha256=digest(ROOT / "adapters" / (version + ".pt")),
            same_addresses=same, lexical=lex, dialogue=live,
        )
        print(version, {k: (v["exact"], v["n"]) for k, v in lex.items()}, flush=True)
        print({k: (v["two_source_answer"], v["explicit_unknown"], v["answer"]) for k, v in live.items()}, flush=True)
    target = ROOT / "results" / ("nominal_reader_" + name + ".json")
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default=NAME)
    torch.set_num_interop_threads(1)
    run(**vars(parser.parse_args()))

