"""A separate paired audit after the earlier test exposed composition failures."""

import json
from random import Random

import torch

from .statement_source import ROOT, StatementReader
from .statement_source_composed import COMPOSED, PARENT, compose
from .statement_source_course import Example
from .statement_source_eval import _normalized, _sum, cases
from .statement_source_metrics import measure
from .statement_source_refine import extra
from .statement_source_train import digest
from .statement_source_transfer import draw


SEED = 569717
PEOPLE = "傅彤 乐盈 陈诺 王燕 贺琦 侯宇 廖棋 沈馥 钮璐 商薇 叶健 欧宇 乔明 胡诚 高博 戴帆 田滢 韩祎 郎真".split()
ITEMS = "印泥 香盒 银簪 蚕丝被 蜂蜡板 圆珠印章 毛绒毯 旧木牌 长筒靴 迷你音响 胡桃夹 磨刀石 绒布袋 纪念盘 胸花".split()
PLACES = "落雁洲 风荷园 晴郊 东关 庆丰街 景宁镇 小溪湾 洪桥 杏花坞 星湖 丹泉 保安室 双溪 枫桥镇 板厂".split()
REPORT = "跟大家说 提了一句 这样说过 给我写信说 在信中提起 对我转述 转述给我说 留下字条说 向我提起 低声说 讲给大家听 曾在电话里说".split()
FORMS = {
    "belief": ("H当初以为X仍在P", "H其实以为X在P", "H反而相信X在P"),
    "hearsay": ("H听说X大概在P", "H听人说X在P", "H听说X留在P"),
    "verified": ("A重新确认，X在P", "A已核实X实际在P", "A查过了，X在P"),
    "correction": ("A更正了说法，X其实在P", "A改口称X放在P", "A更正，X现存于P"),
    "rejected": ("X没有被送到P", "X根本不在P", "X在P的那条记录作废了"),
    "hypothetical": ("如果降温，A会带X去P", "A原来打算把X送往P", "要是起风，A会把X放在P"),
    "fact": ("A将X放在P", "X还放在P", "X现在留在P"),
}
SEQUENCES = (
    ("hearsay", "belief", "verified"),
    ("belief", "hearsay", "correction"),
    ("fact", "hypothetical", "verified"),
    ("rejected", "hearsay", "correction"),
)
NEGATIVE = (
    "A在P办手续", "A并没有讲过X放在P", "谁知道X是否在P", "A有说过X在P吗",
    "A没告诉我X在哪个地方", "X是在P买的吗", "A在P做什么", "A想了解X的来历",
    "A说X还没到期", "A在拍照", "A在泡茶", "A在看电视",
    "A说他想去P看看X", "A以为X是旧款", "别忘了把X送到P去", "我没问X在哪啊",
)


def _emit(ex, r, label, x, a, p):
    ex.emit(label, r.choice(FORMS[label]), x=x, h=a, a=a, p=p)


def _chain(r, depth):
    ex = Example()
    ends = []
    for _ in range(depth):
        speaker = r.choice(PEOPLE)
        left, right = r.choice((("“", "”"), ("「", "」")))
        ex.mark("source", speaker)
        ex.add(r.choice(REPORT) + left)
        ends.append(right)
    ex.emit("belief", "H一直以为X放在P", h=r.choice(PEOPLE), x=r.choice(ITEMS), p=r.choice(PLACES))
    for end in reversed(ends):
        ex.close(end)
    ex.add("。")
    return ex


def _three(r, seq):
    ex = Example()
    x, y = r.sample(ITEMS, 2)
    speakers = r.sample(PEOPLE, 3)
    sites = r.sample(PLACES, 3)
    for i, label in enumerate(seq):
        if i:
            ex.add(r.choice(("。", "，而", "；后来", "。之后", "，不过", "，")))
        _emit(ex, r, label, y if i == 1 and r.random() < 0.4 else x, speakers[i], sites[i])
    ex.add("。")
    return ex


def _listener(r):
    a, b, c = r.sample(PEOPLE, 3)
    ex = Example()
    ex.mark("source", a)
    ex.add("从")
    ex.mark("source", b)
    ex.add("那里听说，")
    ex.emit("belief", "H一直以为X在P", h=c, x=r.choice(ITEMS), p=r.choice(PLACES))
    ex.add("。")
    return ex


def _simple(r, label):
    ex = Example()
    _emit(ex, r, label, r.choice(ITEMS), r.choice(PEOPLE), r.choice(PLACES))
    ex.add("。")
    return ex


def _noise(r, template):
    ex = Example()
    ex.add(template.replace("A", r.choice(PEOPLE)).replace("X", r.choice(ITEMS)).replace("P", r.choice(PLACES)))
    return ex


def fresh():
    r = Random(SEED)
    return {
        "three": [_three(r, seq) for seq in SEQUENCES for _ in range(40)],
        "listener": [_listener(r) for _ in range(96)],
        "short": [_simple(r, k) for k in FORMS for _ in range(32)],
        "long_8": [_chain(r, 8) for _ in range(48)],
        "long_25": [_chain(r, 25) for _ in range(48)],
        "negatives": [_noise(r, s) for s in NEGATIVE for _ in range(8)],
    }


def ensure_separate(panels, metadata):
    candidates = {_normalized(e.text) for rows in panels.values() for e in rows}
    earlier = {_normalized(e.text) for rows in cases().values() for e in rows}
    if earlier.intersection(candidates):
        raise ValueError("overlap with historical diagnostic")
    stages = [(metadata, draw), (metadata["second_pass"], extra), (metadata["third_pass"], compose)]
    for phase, fn in stages:
        r = Random(phase["seed"])
        for _ in range(phase["batch"] * phase["steps"]):
            if _normalized(fn(r).text) in candidates:
                raise ValueError("overlap with training")


def run():
    torch.set_num_threads(2)
    info = json.loads((ROOT / "results" / (COMPOSED.stem + "_train.json")).read_text(encoding="utf8"))
    if digest(COMPOSED) != info["sha256"] or digest(PARENT) != info["third_pass"]["parent_sha256"]:
        raise ValueError("mismatched checkpoint")
    if not all(digest(ROOT / s) == v for s, v in info["sources"].items()):
        raise ValueError("modified training module")
    new = fresh()
    ensure_separate(new, info)
    report = dict(
        seed=SEED, normalized_overlap=0,
        scope="Paired fresh wording. Original three-claim rows listed separately as a historical diagnostic.",
        models={},
    )
    for path in (PARENT, COMPOSED):
        net = StatementReader.load(path)
        scores = {k: measure(net, v)[0] for k, v in new.items()}
        historical = measure(net, cases()["three_claims"])[0]
        report["models"][path.stem] = dict(
            sha256=digest(path), groups=scores, all=_sum(list(scores.values())),
            previous_triples=historical,
        )
        print(path.stem, {k: (v["exact"], v["events"]) for k, v in scores.items()},
              "old diagnostic", historical["exact"], flush=True)
    output = ROOT / "results" / (COMPOSED.stem + "_eval.json")
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    torch.set_num_interop_threads(1)
    run()

