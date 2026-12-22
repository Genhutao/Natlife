"""Blind speech-act transfer after the first venue check became development data."""

import json
from collections import Counter
from pathlib import Path
from random import Random

import torch

from .claims_runtime import Claims
from .concept_train import ROOT
from .continual import digest
from .evidence_shift import panel


def novel(seed=695185, n=60):
    r = Random(seed)
    for i in range(n):
        person = r.choice("郭蓓 段远山 厉娜 江镜 卢晨风 曹河 舒岚 方珊珊 黄四 野原 燕晓予".split())
        gathering = r.choice(
            "新员工恳谈会 花车巡游 老街皮影戏 沙滩捡跑 迎春晚宴 师生联欢节 暑期观摩课 烟火晚会 文创市集 乒乓球友谊赛 朗读马拉松".split()
        )
        a, b, c = r.sample(
            "迎客厅 雕塑园 深水码头 飞鸟馆 画院 露营地 望春茶楼 人才中心 餐饮区 试验站 拾光大厅 开放广场 横街 新商场".split(),
            3,
        )
        rumor = (
            f"听别人聊天说{gathering}是在{a}办的。",
            f"{person}刚给我透了个信，{gathering}在{a}举行。",
            f"只听说{gathering}的会场在{a}。",
            f"据传，{gathering}定在{a}办。",
            f"按{person}的说法，{gathering}在{a}进行。",
        )[i % 5]
        ask = (
            f"现在问你{gathering}在哪办，能给个准信吗？",
            f"{gathering}究竟在哪办来着？",
            f"{gathering}的地点已经确认了吗？",
            f"{gathering}在何地举行？",
        )[i % 4]
        official = (
            f"查了主办单位的公告，{gathering}的地点是{b}。",
            f"我查证过，{gathering}要在{b}举办。",
            f"官方已经确认，{gathering}会场是{b}。",
        )[i % 3]
        amend = (
            f"原来的不算了，{gathering}会场改到{c}。",
            f"更新一下，{gathering}改在{c}举行。",
            f"更正消息，{gathering}的举办地改为{c}。",
        )[i % 3]
        noise = (
            f"{person}这会儿在{a}。",
            f"{person}就在{a}等我。",
            f"鼓棒放在{b}。",
            f"{person}正好也在{c}。",
            f"{person}现在在{c}。",
        )
        yield rumor, ask, official, amend, (a, b, c), noise


def challenge(model):
    totals = Counter()
    first = {}
    for t, ask, verified, corrected, values, negative in novel():
        tr = None
        hits = []
        for j, (event, key, expect) in enumerate(
            zip((t, verified, corrected), ("reported", "checked", "corrected"), values, strict=True)
        ):
            tr, _ = model.step(tr, event, 2 * j + 1, 777)
            tr, out = model.step(tr, ask, 2 * j + 2, 777)
            ok = bool(
                out
                and out.known == (j > 0)
                and expect in out.text
                and not any(s in out.text for s in values if s != expect)
                and out.sources == (2 * j + 1,)
            )
            totals["turns"] += 1
            totals[key] += ok
            totals["exact"] += ok
            totals["no_answer"] += not bool(out)
            totals["false_confirmation"] += bool(j == 0 and out and out.known)
            hits.append(ok)
            if not ok and key not in first:
                first[key] = (event, ask, out.text if out else "", out.sources if out else [])
        totals["dialogues"] += 1
        totals["complete"] += all(hits)
        for x in negative:
            totals["ordinary"] += 1
            _, out = model.step(None, x, 1, 777)
            totals["captured"] += bool(out)
            totals["captured_write"] += bool(out and out.committed)
    return dict(totals=totals, examples=first)


@torch.inference_mode()
def run():
    file = ROOT / "results" / "claim_shift.json"
    if file.exists():
        raise FileExistsError(file)
    report = dict(
        source=digest(Path(__file__)),
        seed=695185,
        models={},
        scope="Isolated local claim-reader comparisons. Existing shift frames are now development. New check uses new wordings after checkpoint freeze. Repeated frames, not general language competence.",
    )
    torch.set_num_threads(1)
    for name in ("n1_claims_v4", "n1_claims_pairs", "n1_claims_scene"):
        net = Claims.load(name)
        data = dict(
            sha256=digest(ROOT / "adapters" / (name + ".pt")),
            new=challenge(net),
            development=panel(net, "claim"),
        )
        report["models"][name] = data
        print(name, data["new"]["totals"], data["development"]["groups"], flush=True)
    file.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    run()
