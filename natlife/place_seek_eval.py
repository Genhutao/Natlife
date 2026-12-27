"""Separate observation, query, evidence and final response on paired scenes.

The original transfer set is now diagnostic. Fresh questions also invert
which person spoke and which place was verified. No input consists of a
history string. The scored system gets one current utterance at a time.
"""

import argparse
import json
from collections import Counter
from hashlib import sha256

import torch

from .concept_train import ROOT
from .continual import digest
from .conversation_transfer_eval import Case, correct
from .place_dialogue import DialogueSurvey
from .place_order_fit import update as query_record
from .place_runtime import records
from .place_seek_fit import data as query_data
from .place_survey_eval import compare, episodes, legacy, replay
from .statement_source_observed import batches as observation_data
from .statement_source_spatial import update as obs_record
from .utterance_scope_eval import normalized

# Authored after the query and source courses were frozen. These crossed
# worlds test interactions across eight forms, not 32 independent prompts.
SCENES = """阮岚 沙松 蒋睿 雨靴 走廊尽头 走廊拐角 门房 舞蹈厅
白琳 林拓 罗曼 幻灯片 绿箱子里 绿箱子外 暖房 仪器室
何晏 连翘 言宁 气筒 车棚旁 车棚后 小院 球馆
容怡 晓晓 赵江 号码牌 布兜底下 布兜上面 操场看台 练琴房
江畅 冯闻 荀子 围脖 大门右边 大门左边 石桥边 戏台
苏培 郭桐 宁桦 便签本 架子下 架子上 地下室 客房
吴俊 柯景 刘丹 胶卷 卧室门后 卧室门前 暗房 餐桌旁
林清 石竹 尤英 印泥 木箱内 木箱外 店门口 办公区"""
OBSERVED = (
    "我折回去瞧了一眼，", "我刚好亲眼看到", "我到现场核对完了，",
    "我仔细找了一圈，原来", "我回头亲眼发现", "我凑近看过了，",
    "我在现场亲自确认过，", "我走过去一看，",
)
SEEK = (
    "等会儿得把{}取走，我往哪儿去？", "我上哪儿才能找到{}啊？",
    "{}我有用，去哪个地方能拿到？", "我现在出发去取{}，去哪里好？",
    "我要把{}带回去用，该上哪找啊？", "真要去找{}，你会让我去哪？",
    "如果想取回{}，首先要去哪里？", "{}等下就要用，我去哪儿拿呀？",
)
AGAIN = (
    "刚才说的那个人先放一边，还有人跟他讲的一样吗？", "除开这一位，还有谁提过同一个位置？",
    "那还听见谁这么说过？", "另有谁也说了这件事？",
    "除去你刚说的那人，谁还这样讲过呀？", "你记得其他人也这么讲过吗？",
    "刚说的这个人之外，还有谁这样说的？", "再想一下，还有没有人也提到了那里？",
)
DISTRACT = (
    "把刚才的话改写成一首诗。", "那还有人愿意替他跑一趟吗？",
    "你觉得去哪里度假比较好？", "这次还有谁没赶上车？",
    "我一会儿得拿个主意，你怎么看？", "问你别的事，周末去哪看电影好？",
    "剩下的人也都同意吗？", "他还愿意帮忙找吗？",
)


def fresh():
    for i, row in enumerate(SCENES.splitlines()):
        one, two, third, x, p, foil, z, w = row.split()
        for a, b in ((one, two), (two, one)):
            for actual in (z, w):
                history = (
                    f"{a}说{x}在{p}。", f"{third}说{x}在{foil}。", f"{b}说{x}在{p}。",
                    f"{a}又说{x}在{p}。", OBSERVED[i] + f"{x}在{actual}。",
                )
                probes = (
                    Case("initial", f"最早提到{x}在{p}的是哪位？", (1,), (a,)),
                    Case("follow", AGAIN[i], (3,), (b,)),
                    Case("truth", SEEK[i].format(x), (5,), (actual,)),
                    Case("both", f"提到{x}在{p}的人都有哪些？", (1, 3, 4), (a, b)),
                    Case("opposite", f"那{x}在{foil}又是听谁说的？", (2,), (third,)),
                    Case("outside", DISTRACT[i], (), ()),
                )
                yield i, history, probes, (x, a, b, third, p, foil, actual)


def analyze(engine, stream):
    totals, passed, missed, flips = Counter(), Counter(), [], {}

    def score(k, ok):
        totals[k] += 1
        passed[k] += int(ok)
        flips.setdefault((i, k), []).append(bool(ok))

    for i, history, questions, names in stream():
        x, a, b, other, p, foil, z = names
        state = None
        for turn, text in enumerate(history, 1):
            state, _ = engine.step(state, text, turn, 8)
        raw = records(engine.source.parse(history[4]), 5, 8)
        seen = any(
            r.mode == "verified" and r.value == z and r.key[1] == x and r.observer == "我"
            for r in raw
        )
        written = bool(state and any(r in state.rows for r in raw if r.mode == "verified")) and seen
        score("parsed", seen)
        score("written", written)
        first, result = engine.step(state, questions[0].text, 6, 8)
        ok = correct(questions[0], result) and b not in result.text and other not in result.text
        score("initial", ok)
        _, second = engine.step(first, questions[1].text, 7, 8)
        score("follow", ok and correct(questions[1], second) and a not in second.text and other not in second.text)
        _, unrelated = engine.step(first, questions[5].text, 7, 8)
        score("outside", unrelated is None)
        _, forgotten = engine.step(first, questions[1].text, 7, 8, without="focus")
        score("cut", forgotten is None or not forgotten.sources)
        _, stale = engine.step(first, questions[1].text, 7, 9)
        score("stale", stale is None or not stale.sources)
        for q in questions[2:5]:
            view = engine.view.read([q.text])[0]
            _, out = engine.step(state, q.text, 6, 8)
            if q.kind == "truth":
                score("understood", bool(view and view.act == "truth" and view.entity == x))
            valid = correct(q, out)
            if valid and q.kind in ("opposite", "both"):
                valid = all(w not in out.text for w in (a, b, other) if w not in q.mentions)
            score(q.kind, valid)
            if not valid and len(missed) < 18:
                missed.append(dict(scene=i, kind=q.kind, parsed=seen, written=written,
                                   act=view.act if view else None, entity=view.entity if view else None,
                                   source=out.sources if out else (), status=out.status if out else None))
    return dict(
        totals=totals, passed=passed,
        robust=Counter(k for (_, k), values in flips.items() if all(values)),
        scenes=len({i for i, _ in flips}), examples=missed,
    )


def verify(name, source, targets):
    file = name + "_train" if source else "train_" + name
    meta = json.loads((ROOT / "results" / (file + ".json")).read_text("utf8"))
    if name in ("n1_place_surveya", "statement_source_spatiala"):
        return replay(meta, source, targets)
    if any(digest(ROOT / key) != val for key, val in meta["sources"].items()):
        raise ValueError("changed training source")
    if digest(ROOT / "adapters" / meta["checkpoint"]) != meta["sha256"]:
        raise ValueError("changed weights")
    parent = (ROOT / "adapters" / meta["parent"]).with_suffix(".pt")
    if digest(parent) != meta["parent_sha256"]:
        raise ValueError("changed parent")
    seq = observation_data(meta["seed"], meta["batch"]) if source else query_data(meta["seed"])
    h, matched = sha256(), set()
    for _ in range(meta["steps"]):
        rows = next(seq)
        if len(rows) != meta["batch"]:
            raise ValueError("batch size drift")
        (obs_record if source else query_record)(h, rows)
        for item in rows:
            norm = normalized(item.text if source else item[0].text)
            if norm in targets:
                matched.add(norm)
    if h.hexdigest() != meta["row_sha256"]:
        raise ValueError("changed rows")
    return dict(weights=meta["sha256"], history=h.hexdigest(), matched=len(matched), targets=len(targets))


def main(tag):
    if not tag.isalnum():
        raise ValueError("bad tag")
    output = ROOT / "results" / ("place_seek_" + tag + ".json")
    if output.exists():
        raise FileExistsError(output)
    tests = {normalized(t) for series in (episodes, fresh) for _, h, qs, _ in series()
             for t in (*h, *(q.text for q in qs))}
    sources = ("statement_source_spatiala", "statement_source_observedb")
    lenses = ("n1_place_surveya", "n1_place_surveyb")
    result = {"audits": {}, "models": {}}
    for source in sources:
        for lens in lenses:
            engine = DialogueSurvey.load(source, lens)
            name = source + "/" + lens
            summary = dict(**legacy(engine), diagnostic=compare(engine),
                           stages=analyze(engine, episodes), transfer=analyze(engine, fresh))
            result["models"][name] = summary
            print(name, summary["regression"], summary["order"], summary["stages"]["passed"],
                  summary["transfer"]["passed"], flush=True)
    for name in (*sources, *lenses):
        record = verify(name, name in sources, tests)
        result["audits"][name] = record
        print(name, record, flush=True)
    result["scope"] = (
        "Synthetic isolated reader. Diagnostics were already examined. Eight new scenes with two speaker permutations "
        "and two verification values each. Robust counts require all four. Observations and probes are separate. "
        "Normalized overlap audit covers the four indicated streams, not all ancestor courses."
    )
    result["code"] = {f: digest(ROOT / f) for f in
                      ("place_seek_eval.py", "place_survey_eval.py", "place_dialogue.py", "place_runtime.py")}
    with output.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tag")
    torch.set_num_threads(1)
    main(**vars(cli.parse_args()))
