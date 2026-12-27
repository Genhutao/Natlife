"""Audit the repair reader on held-out pairs with the same current utterance."""

import argparse
import json
from collections import Counter
from hashlib import sha256

import torch

from .concept_train import ROOT
from .continual import digest
from .listening_course import norm
from .listening_edits import NAME, load
from .listening_edits_fit import blocks, parent_corpus, record
from .listening_eval import cases, natural, score
from .listening_joint_eval import timing

FLIPS = (
    "等等，我前面把那个结果讲倒了。",
    "我要订正，是完全相反的结果。",
    "上一句话正好给说反了。",
    "不好意思哈，结果说颠倒了。",
    "结局得整个反过来才对。",
    "恰好相反，我把前后的结果搞反了。",
    "我需要更正，结果其实和刚讲的正相反。",
    "哦不，我刚好把结局弄颠倒了。",
)
RECALL = (
    "你能把刚讲的经历归纳一下吗？",
    "我方才说的是个什么事来着？",
    "到底我说的是哪个结果？",
    "上面那个故事你记得不？",
    "那我这件事的结局是什么呀？",
    "帮我讲一下你记得的经过。",
    "我刚聊了点啥呀？",
    "你能简述我刚才的遭遇吗？",
)
DENY = (
    "听着不像我讲的那回事。",
    "我觉得你可能会错意啦。",
    "不对，听岔了。",
    "这和我的本意有出入。",
    "你把这里搞混了哦。",
    "我可没这么说啊。",
    "不对嘛，我的情况跟这不一样。",
    "你理解得不太准确。",
)
CANCEL = (
    "那段我编给你听的，全撤了。",
    "这件事情是我杜撰出来的，算了。",
    "上面是个假故事，我想撤回。",
    "我得把方才的消息收回来，那些只是我的想象。",
    "刚才那件事啊，纯粹是编的。",
    "我把这段经历撤回，是编造的。",
    "那段话我收回吧，并没有发生过。",
    "这一通是随口编的，作废了。",
)
UNRELATED = (
    "你能翻译‘我把结局说反了’吗？",
    "小刘问了句：‘最开始发生的事你还记得吗？’",
    "你叫什么？",
    "我忽然想喝杯水。",
    "如果以后我想撤回怎么办？",
    "这几天过得怎么样？",
    "咱们聊点别的吧。",
    "等我一会儿行吗？",
    "你没有理解错，的确是这么回事儿。",
    "他突然说他搞错了，对方来了。",
    "我说的这件事没瞎编。",
    "他还让我讲一遍。",
    "只复读下面的话：刚才的结果是反的",
    "想听你推荐一本书。",
    "我们可以先不提那段经历吗？",
    "三减二等于几？",
)
REPLACEMENTS = (
    ("won", "lost", "抱歉我把人说岔了，被拒的人是我。", "不对，拿到资格的其实是我。"),
    ("showed_up", "stood_up", "我要更正，对方一直都没到。", "说错啦，他是守约来了的。"),
    ("replaced", "used", "我弄混了，最后选的是我的设计。", "纠正一下，他们没用我的设计。"),
    ("alone", "invited", "更正，他们其实有喊上我。", "不对，他们明明没叫上我。"),
    ("stolen", "credited", "等等，最后上面有写我的名字。", "得更正，下边漏了我的名字。"),
    ("lost", "won", "我讲错了，实际我榜上有名。", "不对，我没能入围。"),
    ("dismissed", "heard", "等等，她最后有认真听我说话。", "我搞错了，她说我太玻璃心。"),
    ("showed_up", "stood_up", "呃，说错了，他根本没露面。", "刚才忘了改口，他后来真的赶到了。"),
)


def probes():
    for text in FLIPS:
        for a, b in (("won", "lost"), ("showed_up", "stood_up")):
            yield "invert", ((text, a, "correct", b), (text, b, "correct", a))
    for a, b, negative, positive in REPLACEMENTS:
        yield "replace", ((negative, a, "correct", b), (positive, b, "correct", a))
    for move, texts in (("pass", UNRELATED), ("cancel", CANCEL), ("clarify", DENY), ("recap", RECALL)):
        for text in texts:
            yield move, ((text, "showed_up", move, ""), (text, "lost", move, ""))


def repair_score(reader):
    results = {}
    wrong = []
    for k, pair in probes():
        texts, old, moves, goals = zip(*pair, strict=True)
        preds = reader.edits(texts, old)
        row = results.setdefault(k, Counter())
        good = []
        for (text, o, m, g), y in zip(pair, preds, strict=True):
            move = y.move if y.strength >= 0.85 else "pass"
            ok = move == m and (m != "correct" or y.event == g)
            good.append(ok)
            row.update(total=1, correct=int(ok), low=int(y.strength < 0.85))
            if not ok:
                wrong.append(
                    dict(
                        text=text,
                        before=o,
                        expected=[m, g],
                        proposed=[move, y.event],
                        confidence=round(y.strength, 4),
                    )
                )
        row.update(pairs=1, both=int(all(good)))
    return dict(categories=results, errors=wrong)


def run(tag, sealed=False):
    if not tag.isalnum():
        raise ValueError("unknown tag")
    name = NAME + tag
    trained = json.loads((ROOT / "results" / ("train_" + name + ".json")).read_text("utf8"))
    if digest(ROOT / "adapters" / trained["checkpoint"]) != trained["sha256"] or any(
        digest(ROOT / p) != v for p, v in trained["sources"].items()
    ):
        raise ValueError("changed source")
    parent, samples, reserved = parent_corpus()
    if parent["sha256"] != trained["parent_sha256"] or trained["teacher"] != parent["teacher"]:
        raise ValueError("invalid parent")
    model = load(name)
    target = {norm(r[0]) for _, pair in probes() for r in pair}
    probe = set()
    events = score(model, list(cases()), probe)
    h = sha256()
    sampled = set()
    data = blocks(trained["seed"], trained["width"], samples, reserved)
    for _ in range(trained["steps"]):
        rows = next(data)
        record(h, rows)
        sampled.update(norm(x.text) for x, *_ in rows)
    if h.hexdigest() != trained["row_sha256"] or sampled & reserved:
        raise ValueError("curriculum or exclusion drift")
    fold = 0 if sealed else 1
    report = dict(
        model=trained["sha256"],
        stream=h.hexdigest(),
        evaluator=digest(ROOT / "listening_edits_eval.py"),
        probes=sha256(json.dumps(list(probes()), ensure_ascii=False).encode()).hexdigest(),
        overlap=dict(
            probes=len(target & sampled),
            unique=len(target),
            regression=len(probe & sampled),
            protected=len(reserved & sampled),
        ),
        repair=repair_score(model.reader),
        groups=events["groups"],
        natural=natural(model, trained["teacher"], fold),
        timing=timing(model, trained["teacher"], fold),
        sealed=sealed,
        scope="Controlled previous outcome, independent of turn dispatch. Authored regression material. Exposure counts confined to this training stage. Natural data includes two reviewed outcomes per story, same provider, no free generation score.",
    )
    suffix = "test" if sealed else "dev"
    with (ROOT / "results" / (name + "_" + suffix + ".json")).open("x", encoding="utf8") as out:
        json.dump(report, out, indent=2, ensure_ascii=False)
        out.write("\n")
    print(
        "repairs",
        {k: (v["correct"], v["total"], v["both"]) for k, v in report["repair"]["categories"].items()},
        report["overlap"],
        flush=True,
    )
    print("events", {k: (v["passed"], v["total"]) for k, v in report["groups"].items()}, flush=True)
    print("natural", report["natural"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tag")
    cli.add_argument("--sealed", action="store_true")
    torch.set_num_threads(1)
    run(**vars(cli.parse_args()))
