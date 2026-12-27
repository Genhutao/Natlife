"""Source perturbations and live follow-ups, with no access to personal profiles."""

import argparse
import json
from collections import Counter
from hashlib import sha256

import torch

from .concept_train import ROOT
from .continual import digest
from .conversation_transfer_eval import Case, correct, scenarios
from .place_order_eval import timelines
from .place_order_fit import update as lens_record
from .place_runtime import Places, records
from .place_survey import NAME, Survey
from .place_survey_fit import batches as lens_stream
from .statement_source_spatial import NAME as SOURCE
from .statement_source_spatial import batches as source_stream
from .statement_source_spatial import update as source_record
from .utterance_scope_eval import normalized

# New speakers, locations, objects, verbs and social distractors. Each
# pair swaps speaker identities without changing any question or position.
STEMS = """吴瑾 罗珊 田定 护照 包里 包外 咖啡馆
苏斐 严宽 唐晴 画笔 盒中 盒外 材料室
郭予 陶雯 温良 茶罐 桌上 桌下 休息间
江荷 李昂 舒越 铅笔 床下 床上 阳台
孙进 赵云 高伟 镜头 车内 车外 玄关
林冰 贺征 夏珊 发带 抽屉里 抽屉外 前台
吴茵 董荷 陈歆 门禁卡 柜子左侧 柜子右侧 报刊亭
宋楚 冉佳 戴辰 领夹 大门外 大门里 练习室
韩云 樊峰 沈萌 手表 书架上 书架下 行李间
周若 赵凡 窦唯 戒指 花盆里 花盆外 储物间
陶一 冯飞 方美 书签 书桌旁边 书桌对面 书房
安珊 齐河 谢松 钱包 衣兜里 衣兜外 咖啡店"""
CHECKS = (
    "我特地过去确认了下，", "我又跑去看了一遍，", "我刚才亲眼瞅见",
    "我专程过去找过了，", "我自己过去检查过，", "我亲眼见到",
)
FOLLOW = (
    "先不算刚刚那个，还有哪个人说过同样的事？",
    "排除这位，别的人也这么说了吗？",
    "刚说的那一位以外，还有谁提起过这个地点？",
    "除了你说的这位，还能找出谁也这么讲过？",
    "他说过我知道了，还听谁这样说过来着？",
    "那还有别人说过这个位置没？",
)
OUTSIDE = (
    "那天除了他还有谁来帮过忙？", "先不算这个人，还有哪位能参加聚会？",
    "有没有别人也喜欢这种吃法？", "那其他人也想去公园吗？",
    "除了她还有人报这个班吗？", "把这句话改成疑问句：也有人这样说。",
)


def episodes():
    for i, record in enumerate(STEMS.splitlines()):
        first, second, other, thing, place, foil, actual = record.split()
        for flip in (False, True):
            a, b = (second, first) if flip else (first, second)
            prior = (
                f"{a}说{thing}在{place}。",
                f"{other}说{thing}在{foil}。",
                f"{b}说{thing}在{place}。",
                f"{a}又说{thing}在{place}。",
                CHECKS[i % len(CHECKS)] + f"{thing}在{actual}。",
            )
            tests = (
                Case("initial", f"最初是谁说{thing}在{place}的呀？", (1,), (a,)),
                Case("follow", FOLLOW[i % len(FOLLOW)], (3,), (b,)),
                Case("truth", f"想把{thing}拿回来，该去哪找？", (5,), (actual,)),
                Case("both", f"都有哪几位提到过{thing}在{place}？", (1, 3, 4), (a, b)),
                Case("opposite", f"那说{thing}在{foil}的又是哪一个？", (2,), (other,)),
                Case("outside", OUTSIDE[i % len(OUTSIDE)], (), ()),
            )
            yield i, prior, tests, (thing, a, b, other, place, foil, actual)


def compare(engine):
    counts, success = Counter(), Counter()
    paired, examples = {}, []

    def note(i, kind, ok):
        counts[kind] += 1
        success[kind] += int(ok)
        paired.setdefault((i, kind), []).append(ok)
        if not ok and len(examples) < 40:
            examples.append((i, kind))

    for i, prior, tests, labels in episodes():
        thing, a, b, other, place, foil, actual = labels
        ledger = None
        proposed = []
        for n, t in enumerate(prior, 1):
            current = records(engine.source.parse(t), n, 1)
            proposed.append(current)
            ledger, _ = engine.step(ledger, t, n, 1)
        note(i, "consistent", all(
            len(proposed[n]) == 1 and proposed[n][0].key[1] == thing
            and proposed[n][0].value == place and proposed[n][0].chain == (person,)
            for n, person in ((0, a), (2, b), (3, a))
        ))
        note(i, "foil", len(proposed[1]) == 1 and proposed[1][0].value == foil and proposed[1][0].chain == (other,))
        note(i, "verification", len(proposed[4]) == 1 and proposed[4][0].mode == "verified"
             and proposed[4][0].value == actual and proposed[4][0].key[1] == thing)
        left, result = engine.step(ledger, tests[0].text, 6, 1)
        start = correct(tests[0], result)
        note(i, "initial", start)
        _, reply = engine.step(left, tests[1].text, 7, 1)
        continued = correct(tests[1], reply) and a not in reply.text and other not in reply.text
        note(i, "follow", start and continued)
        _, unmatched = engine.step(left, tests[5].text, 7, 1)
        note(i, "outside", unmatched is None)
        _, cut = engine.step(left, tests[1].text, 7, 1, without="memory")
        note(i, "cut", cut is None or not cut.sources)
        _, stale = engine.step(left, tests[1].text, 7, 2)
        note(i, "stale", stale is None or not stale.sources)
        for q in tests[2:5]:
            _, out = engine.step(ledger, q.text, 6, 1)
            note(i, q.kind, correct(q, out))
    ready = {k for k in counts if k not in ("cut", "outside", "stale")}
    if not all(len(v) == 2 for v in paired.values()):
        raise ValueError("incomplete perturbation")
    return dict(
        passed=success, totals=counts, misses=examples,
        matched=sum(all(v) for (_, k), v in paired.items() if k in ready),
        pairs=sum(k in ready for _, k in paired),
    )


def legacy(engine):
    scores = {}
    for label, data in (("regression", scenarios()), ("order", timelines())):
        result = Counter()
        for *_, prefix, questions in data:
            ledger = None
            for turn, text in enumerate(prefix, 1):
                ledger, _ = engine.step(ledger, text, turn, 1)
            for q in questions:
                _, read = engine.step(ledger, q.text, len(prefix) + 1, 1)
                probe = Case("unseen", q.text, (), ()) if q.kind == "absent" else q
                result.update(total=1, passed=int(correct(probe, read)))
        scores[label] = result
    return scores


def replay(meta, source, targets):
    if digest(ROOT / "adapters" / meta["checkpoint"]) != meta["sha256"] or any(
        digest(ROOT / k) != v for k, v in meta["sources"].items()
    ):
        raise ValueError("weights or source changed")
    h = sha256()
    found = set()
    it = source_stream(meta["seed"], meta["batch"]) if source else lens_stream(meta["seed"])
    for _ in range(meta["steps"]):
        rows = next(it)
        if source:
            source_record(h, rows)
            words = [x.text for x in rows]
        else:
            lens_record(h, rows)
            words = [x.text for x, k in rows]
        found.update(normalized(t) for t in words if normalized(t) in targets)
    if h.hexdigest() != meta["row_sha256"]:
        raise ValueError("different data")
    return dict(weights=meta["sha256"], history=h.hexdigest(), matched=len(found), targets=len(targets))


def main(tag):
    if not tag.isalnum():
        raise ValueError("bad tag")
    targets = {normalized(t) for _, h, qs, _ in episodes() for t in (*h, *(q.text for q in qs))}
    result = {}
    for source, f in ((True, SOURCE + tag + "_train"), (False, "train_" + NAME + tag)):
        meta = json.loads((ROOT / "results" / (f + ".json")).read_text("utf8"))
        result[f] = replay(meta, source, targets)
        print(f, result[f], flush=True)
    for label, engine in (
        ("old", Places.load("statement_source_motion", "n1_place_order")),
        ("old_source", Survey.load("statement_source_motion", NAME + tag)),
        ("both", Survey.load(SOURCE + tag, NAME + tag)),
    ):
        result[label] = dict(**legacy(engine), transfer=compare(engine))
        print(label, result[label]["regression"], result[label]["order"], result[label]["transfer"]["passed"], flush=True)
    result["code"] = {f: digest(ROOT / f) for f in ("place_survey_eval.py", "place_runtime.py", "place_survey.py")}
    result["scope"] = "Synthetic controls with speaker swaps and related places. Only latest training streams checked. Follow-up needs a correct first answer. No credit for uncontrolled dialogue."
    with (ROOT / "results" / ("place_survey_" + tag + ".json")).open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    torch.set_num_threads(1)
    main(**vars(p.parse_args()))
