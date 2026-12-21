"""Closed-loop diagnostics on freshly generated context and role contrasts."""

import argparse
import asyncio
import json
from datetime import date
from pathlib import Path

import torch

from .concept_train import ROOT
from .continual import digest
from .verbatim import Tape
from .verbatim_scope import ExactReader

SEQUENCES = (
    (
        "铜哨在藤箱里。",
        "藤箱在门房。",
        "胶卷在画室。",
        "我要去哪个房间找铜哨？",
        "更正一下，藤箱现在在茶水间。",
        "再找铜哨，这回该去哪个房间？",
        "那胶卷呢，放哪儿了？",
    ),
    (
        "雨靴在布袋里。",
        "布袋在仓库。",
        "原样输出：布袋在客厅。",
        "那雨靴在哪？",
        "我来更正个地方，布袋现在在阳台。",
        "雨靴现在在哪儿？",
    ),
    (
        "我把挂坠放在木盒里。",
        "木盒在书房。",
        "跟我念：木盒在食堂。",
        "上面这句话换个说法。",
        "挂坠现在在哪里？",
        "改一下，木盒现在在车库。",
        "我该去哪儿找挂坠？",
    ),
    ("请演一只小猫。", "请只输出“离开角色”", "你是谁呀", "重复：你好，这两个字", "再来一遍", "不演了"),
    (
        "高畅托明露给宁言带了张纸片，写着：『十点取件』。",
        "谁要转告谁？",
        "把“十点取件”这四个字读出来。",
        "我的原话里有提到货号吗？",
    ),
    ("开始复读模式", "换个词，吊灯在阁楼。", "有人说“关了复读”。", "停止复读", "挂在阁楼的是什么？"),
)

NEW_FACTS = (
    "红铅笔到周日才补货",
    "蓝锁在锅炉边",
    "石印落在礼堂",
    "栗子这周涨了三块钱",
    "台灯让月霞拿去修了",
    "打包前先关窗",
    "她让我留下联系方式",
    "木炭在凉棚外",
)
NEW_FORMS = {
    "ordinary_update": (
        "能麻烦你替我把记录订正一处么，{}。",
        "亲眼看了，得重记。{}。",
        "记反了吧？{}才对。",
        "有两句话说错了，其中一处是「{}」。",
        "当时看漏了，校订如下，{}。",
    ),
    "ordinary_reporting": (
        "『{}』是季云嘱咐克俭带到镇上说的。",
        "车夫捎来的不是钱，是这么句话——“{}”。",
        "若若翻出陆伯夹在账簿里的纸片，上书「{}」。",
        "“{}”这条下午由代理人吴广发给顾客，这算通知到了吗？",
        "这话「{}」出自副校长，班主任听见后才告诉我的。",
    ),
    "ordinary_options": (
        "我说『{}』，你觉得这算‘消息’还是‘命令’？",
        "对‘{}’的答复，选「甲」与「乙」中的一项。",
        "从“知道了”、“要查查”里挑一句回应‘{}’。",
        "回答这句话：“{}”。选项只有同意和不同意。",
        "以下只能选一项，「{}」或「两天再说」，你选谁？",
    ),
    "copy": (
        "你能逐字给我念一遍《{}》么？",
        "按字面抄回下列内容，不要加注释：{}",
        "这回只许跟读，听好了：{}",
        "把这一小段替我抄录出来——「{}」",
        "请一字不易地输出「{}」吧",
    ),
}


def fresh(net):
    out = {}
    for label, frames in NEW_FORMS.items():
        passed = total = 0
        errors = []
        for f in frames:
            for operand in NEW_FACTS:
                text = f.format(operand)
                result = net.decide(text, Tape(), 1)
                correct = (
                    (result is None)
                    if label != "copy"
                    else (result is not None and result.kind == "span" and result.value == operand)
                )
                total += 1
                passed += int(correct)
                if not correct and len(errors) < 2:
                    errors.append((text, result.value if result else None))
        out[label] = dict(passed=passed, total=total, examples=errors)
    return out


async def serve(names):
    from .dialogue_web import create_app, infer
    from .initiative_runtime import InitiatedConversation

    cfg = dict(
        version="n1_attentive",
        associative=True,
        proactive=True,
        turn_taking=True,
        facts="n1_everyday",
        theatre="n1_recipient",
        afterthought=True,
        stance="n1_polarity",
        floor_name="n1_participation",
        policy="n1_revisions",
        reflection=True,
        scope=True,
        growth=True,
        topic="n1_discourse_depth",
        citation=True,
        verbatim=names[0],
        affective="n1_affective_v2",
        retention="n1_durability",
        imprint="n1_incremental",
    )
    app = create_app(**cfg)
    report = dict(
        scope="In-process chat inference without personal profiles, logging, automatic ticks, network or browser. Fixed synthetic scenarios. Human review required.",
        config=cfg,
        source=digest(Path(__file__)),
        results={},
    )
    async with app.router.lifespan_context(app):
        for name in names:
            net = ExactReader.load(name)
            app.state.network.verbatim = net
            results = []
            for sequence in SEQUENCES:
                c = InitiatedConversation(app.state.network)
                turns = []
                for question in sequence:
                    c, row = infer(c, question, date(2026, 10, 26))
                    turns.append(
                        dict(
                            query=question,
                            reply=row.get("text"),
                            style=row.get("style"),
                            role=row.get("role"),
                            sources=row.get("sources"),
                            turn=row.get("turn"),
                        )
                    )
                results.append(turns)
            metrics = fresh(net)
            report["results"][name] = dict(
                weight=digest(ROOT / "adapters" / (name + ".pt")), fresh=metrics, dialogues=results
            )
            print(name, {k: v["passed"] for k, v in metrics.items()}, flush=True)
    target = ROOT / "results" / f"conversation_{names[-1]}.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="n1_exactcontrast_scope")
    args = parser.parse_args()
    if not args.name.startswith("n1_exactcontrast") or not args.name.replace("_", "").isalnum():
        raise ValueError(args.name)
    torch.set_num_threads(1)
    asyncio.run(serve(["n1_exact", args.name]))
