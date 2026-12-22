"""Post-training audit. Uses only local, independently scripted source-binding cases.

The curriculum never imports this module. No dialogue profiles, external
teachers, long-context benchmark scenes or generated answers are used.
"""

import argparse
from collections import Counter
import json
from random import Random
import unicodedata

import torch

from .statement_source import CHECKPOINT, ROOT, STATUS, StatementReader
from .statement_source_course import Example
from .statement_source_metrics import expected, measure, predicted
from .statement_source_refine import extra
from .statement_source_train import digest
from .statement_source_transfer import draw


SEED = 283731
DEPTHS = (6, 9, 14, 23, 36)
PEOPLE = "邬萌 沈灿 潘衡 龙畅 荆瑜 戚芝 茹佳 沈颂 陶宏 姚韵 夏松 薛南 项笙 陶轩 夏溶 秦韶 郑昭 姜浔 郝畅 尹胜 朱莹 尹彤".split()
THINGS = "陶笛 绒帽 蒲扇 行程卡 藤编筐 衣架 放映带 风向标 雪纹石盘 紫铜奖章 黑边眼镜 黄杨木梳 茶色镜框 雕花别针 折页画 护目镜 铜铃 长柄匙 纸风车".split()
SITES = "月堤 丹枫馆 听潮阁 白石湾 观瀑台 松径 飞虹桥 紫薇亭 栖云庄 莲花埠 枫津 竹坞 云来楼 曲水街 晓星港 鹤鸣村 樱桃林 南澜池".split()
QUOTES = (("“", "”"), ("「", "」"), ("『", "』"))
KNOWN = "说 提到 转述道 在电话里说 跟我讲 补充说 在信上讲 留言说 告诉我 向我透露 讲".split()
NEW = "曾对我说 转头对我说 在明信片上写道 悄声告诉我 给我留言说 回忆说 电话里提过 写信提到 又转告我 给我讲 发来消息说 轻声说 又补充道".split()
SHORT = {
    "belief": ("H猜想X就在P啊", "H本以为X留在P呀", "H总觉得X搁在P", "H那会儿认定X在P"),
    "hearsay": ("H听说X大约在P", "H听人讲X在P呢", "据说X还搁在P", "听说X留在P了"),
    "hypothetical": ("要是明儿下雨，A就把X带去P", "A打算将X搬去P", "若下雪，A会把X运到P", "假设X就在P呢"),
    "verified": ("查实了，X就在P", "A确认过，X确实在P", "A查到了，X就在P", "A核实过了，X放在P"),
    "correction": ("改正一下，X是在P", "A纠正了，X现放在P", "A更正说X其实在P", "订正一下，X还在P"),
    "fact": ("X搁在P", "X在P呢", "A把X拿到了P", "X被送去P了"),
    "rejected": ("X可不在P", "X并没有去P", "X在P那条已作废", "X放在P是误传"),
}
DISTRACTORS = (
    "A可没说X在P", "A未曾说过X放在P", "请问A说过X在P吗", "说X在P的那个人是谁",
    "你能查到X在不在P吗", "我想知道X现在在哪儿", "有人见过A的X吗", "A有没有听说X在P",
    "A在P聊起了X", "A在P替X拍了张照", "A在P修理X", "A去P买了个X",
    "A说X看起来很好", "A刚才告诉我X丢了", "A觉得X太贵了", "A说P的风景很美",
    "A在写字", "A在修理东西", "A在想事情", "A在打电话", "X在发热", "X在晃动",
    "A一直以为我会回来", "我不知道是不是A把X收走了", "别把X带到P去", "帮忙把X移到P好不好",
)


def _open(r, ex, names, forms):
    ends = []
    for speaker in names:
        left, right = r.choice(QUOTES)
        ex.mark("source", speaker)
        ex.add(r.choice(forms) + r.choice(("", "", "：")) + left)
        ends.append(right)
    return ends


def _close(ex, ends):
    for symbol in reversed(ends):
        ex.close(symbol)


def _long(r, n, shift):
    ex = Example()
    speakers = [r.choice(PEOPLE) for _ in range(n)]
    ends = _open(r, ex, speakers, NEW if shift else KNOWN)
    holder = r.choice(PEOPLE)
    form = r.choice(("H误以为X还在P", "H原先认为X放在P", "H一直相信X在P"))
    ex.emit("belief", form, h=holder, x=r.choice(THINGS), p=r.choice(SITES))
    _close(ex, ends)
    ex.add("。")
    return ex


def _short(r, status):
    ex = Example()
    ex.emit(status, r.choice(SHORT[status]), x=r.choice(THINGS), h=r.choice(PEOPLE),
            p=r.choice(SITES), a=r.choice(PEOPLE))
    ex.add(r.choice(("。", "！", "")))
    return ex


def _roles(r, flip=False):
    a, b, c = r.sample(PEOPLE, 3)
    x, p = r.choice(THINGS), r.choice(SITES)
    form = r.choice(("H一直误认为X在P", "H曾经以为X还在P", "H觉得X其实在P"))
    def make(left, right):
        ex = Example()
        ex.mark("source", left)
        ex.add("听")
        ex.mark("source", b)
        ex.add("讲，" if flip else "说")
        ex.emit("belief", form, h=right, x=x, p=p)
        ex.add("。")
        return ex
    return make(a, c), make(c, a)


def _multi(r, inside=False):
    a, b, h, v = r.sample(PEOPLE, 4)
    x = r.choice(THINGS)
    p, q = r.sample(SITES, 2)
    ex = Example()
    ends = _open(r, ex, [a, b], KNOWN)
    sub = ex.emit("belief", r.choice(("H误以为X留在P", "H先前认为X还在P")), h=h, x=x, p=p)
    if inside:
        ex.close(ends.pop())
    else:
        _close(ex, ends)
        ends.clear()
    ex.add(r.choice(("。后来", "，不过", "；随后")))
    form = r.choice(("A亲自查证，X实际在P", "A复核后确认，X确实在P", "A核实过了，它在P"))
    ex.emit("verified", form, a=v, x=x, p=q, prior=sub)
    _close(ex, ends)
    ex.add("。")
    return ex


def _revision(r):
    x = r.choice(THINGS)
    p, q = r.sample(SITES, 2)
    ex = Example()
    sub = ex.emit("rejected", r.choice(("X并不是在P", "X没在P", "X并没有放在P")), x=x, p=p)
    ex.add("，")
    ex.emit("correction", r.choice(("而是在P", "更正后的位置在P", "正确地点应是P")), prior=sub, p=q)
    ex.add("。")
    return ex


def _triple(r):
    x = r.choice(THINGS)
    a, b, c = r.sample(PEOPLE, 3)
    p, q, z = r.sample(SITES, 3)
    ex = Example()
    ex.emit("hearsay", "H听说X还在P", h=a, x=x, p=p)
    ex.add("，")
    ex.emit("belief", "H却一直以为X在P", h=b, x=x, p=q)
    ex.add("。随后")
    ex.emit("correction", "A核对后更正，X其实在P", a=c, x=x, p=z)
    ex.add("。")
    return ex


def _distractor(r, template):
    ex = Example()
    s = template.replace("A", r.choice(PEOPLE)).replace("X", r.choice(THINGS)).replace("P", r.choice(SITES))
    ex.add(s + ("？" if any(w in s for w in ("谁", "吗", "好不好")) else "。"))
    return ex


def cases(seed=SEED, repeats=32):
    r = Random(seed)
    groups = {}
    for shift in (False, True):
        for n in DEPTHS:
            key = ("novel_relay_" if shift else "familiar_relay_") + str(n)
            groups[key] = [_long(r, n, shift) for _ in range(repeats)]
    for role in STATUS[1:]:
        groups["oral_" + role] = [_short(r, role) for _ in range(2 * repeats)]
    groups["listener_pairs"] = [
        ex for i in range(2 * repeats) for ex in _roles(r, flip=i % 2)
    ]
    groups["outside_quote"] = [_multi(r) for _ in range(3 * repeats)]
    groups["still_quoted"] = [_multi(r, True) for _ in range(3 * repeats)]
    groups["correction_pair"] = [_revision(r) for _ in range(3 * repeats)]
    groups["three_claims"] = [_triple(r) for _ in range(3 * repeats)]
    groups["distractors"] = [_distractor(r, s) for s in DISTRACTORS for _ in range(8)]
    return groups


def _normalized(s):
    return "".join(c for c in unicodedata.normalize("NFKC", s).casefold()
                   if not c.isspace() and not unicodedata.category(c).startswith("P"))


def verify_split(groups, meta):
    candidates = {_normalized(e.text) for panel in groups.values() for e in panel}
    maximum = 0
    courses = [(meta, draw)]
    if "second_pass" in meta:
        courses.append((meta["second_pass"], extra))
    for course, generate in courses:
        rng = Random(course["seed"])
        for _ in range(course["batch"] * course["steps"]):
            event = generate(rng)
            if _normalized(event.text) in candidates:
                raise ValueError("normalized panel overlap")
            if event.claims:
                maximum = max(maximum, *(len(c.chain) for c in event.claims))
    if maximum != meta["max_depth"]:
        raise ValueError("incorrect training depth")
    return maximum


def _sum(scores):
    rows = Counter()
    for score in scores:
        rows.update(score)
    rows["longest"] = max(score["longest"] for score in scores)
    return dict(rows)


def run(path=CHECKPOINT, repeats=32):
    torch.set_num_threads(2)
    model = StatementReader.load(path)
    sha = digest(path)
    meta = json.loads((ROOT / "results" / (path.stem + "_train.json")).read_text(encoding="utf8"))
    if sha != meta["sha256"] or not all(digest(ROOT / s) == v for s, v in meta["sources"].items()):
        raise ValueError("checkpoint or training sources changed")
    groups = cases(repeats=repeats)
    depth = verify_split(groups, meta)
    report = dict(
        sha256=sha, seed=SEED, threshold=model.threshold, max_training_chain=depth,
        normalized_train_overlap=0, repeats=repeats, groups={}, totals={},
        scope="Independent synthetic text. Exact semantic roles and Unicode offsets. No generation, external corpora or long-context benchmark data.",
    )
    for key, rows in groups.items():
        score = measure(model, rows)[0]
        report["groups"][key] = score
        print(key, score["exact"], "/", score["events"], "wrong facts", score.get("wrong_factual_pair", 0), flush=True)
    for prefix in ("familiar_relay_", "novel_relay_", "oral_", ""):
        selected = [v for key, v in report["groups"].items() if key.startswith(prefix)]
        report["totals"][prefix.strip("_") or "all"] = _sum(selected)
    both = 0
    pair_rows = groups["listener_pairs"]
    for i in range(0, len(pair_rows), 2):
        pair = pair_rows[i:i+2]
        predictions = model.parse_many([ex.text for ex in pair])
        both += int(all(
            [predicted(c) for c in out.claims] == [expected(c) for c in case.claims]
            for case, out in zip(pair, predictions, strict=True)
        ))
    report["both_role_swaps_correct"] = [both, len(pair_rows) // 2]
    if digest(path) != sha:
        raise RuntimeError("checkpoint changed during evaluation")
    out = ROOT / "results" / (path.stem + "_eval.json")
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=32)
    parser.add_argument("--refined", action="store_true")
    torch.set_num_interop_threads(1)
    args = parser.parse_args()
    run(CHECKPOINT.with_name("statement_source_refined.pt") if args.refined else CHECKPOINT, args.repeats)

