"""Read the same place testimony with three lenses and an independent scope audit.

All probes are authored, synthetic, and run locally. The evidence tests share
a ledger prefix but each question starts from that snapshot. Swapping speakers
changes the supporting turns, never the question. This is a component check,
not a claim that a web dispatcher or a decoder would give the same answers.
"""

import json
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from itertools import islice

import torch

from .conversation_transfer import BASE, INNER, LENS, OUTER, SEED, STEPS, blocks
from .place_bound_fit import fingerprint as update_inner
from .place_runtime import Places
from .utterance_scope import ROOT, UtteranceScope
from .utterance_scope_cases import development, holdout
from .utterance_scope_eval import fingerprint, metrics, normalized, verify_model
from .utterance_scope_train import digest, rows
from .utterance_transfer_audit import check_training, extra
from .utterance_transfer_fit import data


@dataclass(frozen=True)
class Case:
    kind: str
    text: str
    support: tuple[int, ...]
    mentions: tuple[str, ...]


CAST = """棉棉 海宁 夏野 旗子 车站 球场 书房 画室
魏明 苏晴 安然 画袋 花房 前厅 食堂 水房
月月 晓云 王松 球拍 北门 校门 车库 讲台
钟琪 蓝蓝 飞宇 琴谱 餐厅 天台 侧门 中庭
徐平 秋雨 陈兰 纸箱 值班室 练功房 小卖部 休息室
柳柳 齐远 瑞秋 护腕 游泳馆 活动室 传达室 储藏室
小金 石头 何冰 奖章 戏院 书店 花园 旅店
董宁 张青 小薛 竹篮 雨棚 窗边 舞台 台阶"""


def scenarios():
    for i, line in enumerate(CAST.splitlines()):
        a, b, c, o, x, y, z, w = line.split()
        for flipped in (False, True):
            first, second = (y, x) if flipped else (x, y)
            prefix = (
                f"{a}说{o}在{first}。",
                f"{b}说{o}在{second}。",
                f"{c}说{o}在{x}。",
                f"我核实过了，{o}在{z}。",
            )
            common = (2, 3) if flipped else (1, 3)
            solo = (1,) if flipped else (2,)
            people = (b, c) if flipped else (a, c)
            person = (a,) if flipped else (b,)
            probes = (
                Case("multiple", f"谁说{o}在{x}？", common, people),
                Case("other", f"有谁说{o}在{y}？", solo, person),
                Case("unseen", f"谁提过{o}在{w}？", (), ()),
                Case("implicit", f"谁说在{x}？", common, people),
                Case("paraphrase", f"提到{y}那地方的是谁来着？", solo, person),
                Case("indirect", f"那{x}这个说法最初是听谁讲的？", common[:1], people[:1]),
                Case("truth", f"{o}实际在哪儿？", (4,), (z,)),
                Case("closure", "我今天不想再聊这件事了。", (), ()),
            )
            yield i, flipped, prefix, probes


def correct(probe, read):
    if probe.kind == "closure":
        return read is None
    if read is None or read.committed or tuple(read.sources) != probe.support:
        return False
    if probe.kind == "unseen":
        return read.status == "no_chain"
    kind = ("confirmed",) if probe.kind == "truth" else ("closest", "source")
    return read.status in kind and all(n in read.text for n in probe.mentions)


def evidence(model, source="statement_source_motion"):
    engine = Places.load(source, model)
    total = Counter()
    passed = Counter()
    siblings = {}
    misses = []
    for i, arm, prefix, qs in scenarios():
        ledger = None
        for turn, s in enumerate(prefix, 1):
            ledger, _ = engine.step(ledger, s, turn, 1)
        for q in qs:
            _, read = engine.step(ledger, q.text, 5, 1)
            success = correct(q, read)
            siblings.setdefault((i, q.kind), []).append(success)
            total[q.kind] += 1
            passed[q.kind] += int(success)
            if not success:
                misses.append(
                    dict(
                        scene=i,
                        arm=arm,
                        kind=q.kind,
                        expected=q.support,
                        actual=read.sources if read else None,
                        status=read.status if read else None,
                    )
                )
    return dict(
        model=model,
        source=source,
        counts=total,
        passed=passed,
        complete_pairs=sum(len(v) == 2 and all(v) for v in siblings.values()),
        pairs=len(siblings),
        correct=sum(passed.values()),
        total=sum(total.values()),
        misses=misses,
    )


def validate(tag, outer):
    name = tag + "_train.json" if outer else "train_" + tag + ".json"
    meta = json.loads((ROOT / "results" / name).read_text("utf8"))
    path = ROOT / "adapters" / (tag + ".pt")
    if digest(path) != meta["sha256"] or meta["checkpoint"] != path.name:
        raise ValueError("checkpoint drift")
    if digest(path.with_name(meta["parent"] + ".pt")) != meta["parent_sha256"]:
        raise ValueError("parent drift")
    if any(digest(ROOT / p) != h for p, h in meta["sources_sha256"].items()):
        raise ValueError("source drift")
    if meta["steps"] != meta["requested_steps"] or (
        tag in (INNER, OUTER)
        and (
            meta["steps"] != STEPS or meta["seed"] != SEED or meta["parent"] != (BASE if outer else LENS)
        )
    ):
        raise ValueError("training schedule drift")
    return path, meta


def assess():
    torch.set_num_threads(1)
    splits = {"development": development(), "regression": holdout(), "dialogue": extra()}
    surfaces = {normalized(c.text) for split in splits.values() for c in split}
    report = dict(
        scope="Synthetic component evaluation. First-source, all-source, absence and direct observation have distinct expected support. No conversation logs.",
        audit=digest(ROOT / "conversation_transfer_eval.py"),
        splits={k: fingerprint(v) for k, v in splits.items()},
        scope_checks={},
        places={},
    )
    for tag in ("v2", BASE, OUTER):
        if tag == "v2":
            net, meta, _ = verify_model("v2", True)
            stream = rows(meta["seed"], meta["batch"], tag)
        else:
            path, meta = validate(tag, True)
            net = UtteranceScope.load(path, expected_sha256=meta["sha256"])
            stream = blocks(tag) if tag == OUTER else data()
        seen = check_training(meta, stream, surfaces)
        item = report["scope_checks"][tag] = dict(
            checkpoint=net.sha256, training=meta["row_sha256"], normalized_overlap=len(seen)
        )
        for name, split in splits.items():
            item[name] = metrics(split, net.read_many([c.text for c in split]))
            print(tag, name, len(seen), item[name]["counts"], flush=True)
    _, meta = validate(INNER, False)
    h = sha256()
    # Measure overlap with the newest transfer data. Earlier lens studies share
    # a domain, so this benchmark is a regression, never an unseen-domain claim.
    target = {normalized(q.text) for _, _, _, qs in scenarios() for q in qs}
    seen = set()
    for batch in islice(blocks(INNER), meta["steps"]):
        update_inner(batch, h)
        seen.update(normalized(r.text) for r in batch if normalized(r.text) in target)
    if h.hexdigest() != meta["row_sha256"]:
        raise ValueError("lens replay mismatch")
    report["lens_overlap"] = dict(matched=len(seen), unique=len(target), sha256=h.hexdigest())
    for tag in ("n1_place_view_attribution", LENS, INNER):
        item = report["places"][tag] = evidence(tag)
        print(tag, item["correct"], item["total"], item["complete_pairs"], item["passed"], flush=True)
    out = ROOT / "results" / "conversation_transfer_eval.json"
    with out.open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    assess()
