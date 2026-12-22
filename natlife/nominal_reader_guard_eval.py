"""Independent direct-versus-embedded contrasts and a paired audit of the guard reader."""

from collections import Counter
import json
from random import Random

import torch

from . import nominal_reader as first
from . import nominal_reader_guard as guard
from . import nominal_reader_eval as audit
from .concept_train import ROOT
from .continual import digest
from .growth_language import GrowthEncoder
from .growth_session import Acquired
from .timeline import decode


NEW_ITEMS = "针线包 领带夹 磨刀石 折叠凳 文件夹 水壶盖 望远镜 指挥棒 唇膏 签字笔 照度计 折页卡 挂绳 温度计 玻璃罩 茶漏".split()
DIRECT = (
    "我找不着我的X了，在哪呢？", "我把X给搁在啥地方了呀？", "记不清了，我把X搁哪儿了？",
    "X我给收哪儿去啦？", "我的X究竟被放哪儿了呀？", "我这件X怎么找，放在哪？",
    "我想确认的是，我的X现在哪儿呢？", "我刚才说起的那个X在什么位置？",
    "能不能提醒我一下，我的X放在哪里来着？", "我想问问，X我到底搁哪了？",
    "我刚放下的X现在在哪儿？", "我那件X的位置你知道吗？",
    "问下，X上哪儿找比较好？", "我的X到底被我放哪了呢？",
    "阿琴的X是落在哪里来着？", "外婆那个X在什么地方呢？",
)
INDIRECT = (
    "我已经想起来我的X放在哪儿了。", "他昨天问过我的X在哪里。", "我没打算问我的X在哪。",
    "我的X在哪，刚才就告诉过你啦。", "我刚说的可不是问X去哪儿了。",
    "人家想知道X给我放哪了，我没回答。", "我倒是不关心我的X在哪。", "你不用解释我的X搁在哪儿。",
    "我能说出我的X在哪里。", "他没说X搁在什么地方。", "我没记清她把X收在哪了。",
    "我并没有问X在什么位置。", "我不想讨论X到底在哪儿。",
    "刚才她问的原话是‘我的X哪去了’。", "我回答了我的X在哪这个问题。", "我可没说X已经到了柜台。",
)
OTHER = (
    "你能替我把X收到冰柜里去吗？", "我的X是不是也能放在台面？", "谁买了这个X？",
    "我只是想把我的X带去教室。", "要是我的X在门口就省事了。", "你觉得哪种X值得买？",
    "我没有把自己的X放在架子上。", "我的X是在哪个商场买到的？", "这件X我在哪儿能买到？",
    "你拿的那个X是不是我的？", "我还没决定把X放在什么地方。", "我的X出了什么状况？",
    "我的X不可以放在潮湿的地方。", "我把X放到阳台好不好？", "哪儿能修好我的X？", "我没有要你帮我找X。",
)


def paired():
    panels = {}
    for k, prompts in (("direct", DIRECT), ("embedded", INDIRECT), ("other", OTHER)):
        act = "where" if k == "direct" else "plain"
        panels[k] = [
            (q.replace("X", x), act, x if act == "where" else "", "")
            for q in prompts for x in NEW_ITEMS
        ]
    return panels


def verify_sources():
    seen = set()
    for module, parent in ((first, first.BASE), (guard, first.NAME)):
        meta = json.loads((ROOT / "results" / ("train_" + module.NAME + ".json")).read_text(encoding="utf8"))
        if meta["sha256"] != digest(ROOT / "adapters" / (module.NAME + ".pt")):
            raise ValueError("mismatched training record")
        if meta["parent_sha256"] != digest(ROOT / "adapters" / (parent + ".pt")):
            raise ValueError("mismatched parent")
        for name, checksum in meta["sources"].items():
            if digest(ROOT / name) != checksum:
                raise ValueError(f"source changed since training: {name}")
        r = Random(meta["seed"])
        seen.update(audit._key(module.sample(r)[0]) for _ in range(meta["batch"] * meta["steps"]))
    return seen


def regression(session, reader):
    session.reader = reader
    state = Acquired()
    prompts = [
        "手表在抽屉里。", "抽屉在窗台。", "我的手表在哪？", "我把手表搁哪儿来着？", "手表在哪？",
        "我的黑色手表在哪？", "我的罗盘在哪？",
    ]
    results = Counter()
    for turn, text in enumerate(prompts, 1):
        change = audit._probe(session, state, turn, text)
        state = change.state
        out = change.response
        if turn < 3:
            results["written"] += int(bool(out and out.evidence == "written"))
        elif turn < 6:
            results["two_sources"] += int(bool(
                out and out.word and decode(out.word) == "窗台" and out.evidence == "observed"
                and set(out.sources) == {1, 2}
            ))
        else:
            results["explicit_unknown"] += int(bool(out and out.evidence == "unknown" and not out.word))
            results["wrong_transfer"] += int(bool(out and out.word))
    return results


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    seen = verify_sources()
    panels = paired()
    overlaps = {}
    for section, rows in panels.items():
        novel = [row for row in rows if audit._key(row[0]) not in seen]
        overlaps[section] = len(rows) - len(novel)
        panels[section] = novel
    stable = audit.lexical_sets()
    session = audit.make_session()
    report = dict(
        scope="Synthetic held-out wording, historical diagnostic replay and isolated Learning.attend. No user data.",
        confidence=audit.THRESHOLD, excluded_matches=overlaps, readers={},
    )
    for name in (first.BASE, first.NAME, guard.NAME):
        net = session.graph.encoder if name == first.BASE else GrowthEncoder.load(name)
        if not torch.equal(net.tok_emb.weight, session.graph.encoder.tok_emb.weight):
            raise ValueError("changed concept addresses")
        fresh = {k: audit._lexical(net, rows) for k, rows in panels.items()}
        row = dict(
            sha256=digest(ROOT / "adapters" / (name + ".pt")), same_addresses=True,
            fresh=fresh, regression=regression(session, net),
        )
        if name == guard.NAME:
            row["lexical"] = {k: audit._lexical(net, rows) for k, rows in stable.items()}
            row["dialogue"] = audit.dialogue(session, net)
        report["readers"][name] = row
        print(name, {k: v["exact"] for k, v in fresh.items()}, row["regression"], flush=True)
    target = ROOT / "results" / "nominal_reader_guard.json"
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    torch.set_num_interop_threads(1)
    run()

