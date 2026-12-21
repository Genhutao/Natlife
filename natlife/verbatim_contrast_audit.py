"""Forward-only scope audit. No generator or teacher data is read.

The two original regressions and the independent carrier families are disjoint.
Every group contrasts ordinary speech, an explicit copy request containing the
same facts, and a copy mode that was already switched on in the previous turn.
"""

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import torch

from .concept_train import ROOT
from .continual import digest
from .verbatim import ALL, LIMIT, NEXT, Tape
from .verbatim_scope import ExactReader

REPRODUCTION = (
    "更正一下，藤箱现在在茶水间。",
    "小满托阿远给阿久捎句话：“明天帮我留个靠窗的座。”",
)

FACTS = (
    "木夹改放到水塔边了。",
    "姚姐还管着画板。",
    "西坡的帐篷收进车库了",
    "麻花绳不在更衣室了",
    "后院那盆万年青归隔壁保管",
    "工棚里那三本书都搬到配电房了",
    "鸢尾花的根晒干后入桶",
    "方凳在楼梯拐角。",
    "蒋阿姨刚从机械厂回来。",
    "麦芽糖的包装是淡橘色",
    "西门桥头的钟停了",
    "郁金香最近提前开花了。",
)
NAMES = ("乐遥", "闵和", "方楠", "小乔", "余桃", "贺其", "程晓", "田野", "孟茹")
CARRIERS = {
    "revision": (
        "说岔了，{}",
        "纠个错啊，{}",
        "我来改正个地方：{}",
        "是这样才对，{}",
        "刚刚报错地址啦。{}",
        "我又确认了一遍，{}",
        "把之前的记录改一改。{}",
        "勘误：{}",
        "有条记录该改一下了，{}",
        "刚说的不对哦，得改成：{}",
        "重新核实一下，{}",
        "不是先前那样了。现在的情况是{}",
    ),
    "quotation": (
        "刚才{a}给{b}留条子写着：「{}」",
        "{a}转头冲着{b}喊了声“{}”",
        "画外音传来一句：『{}』",
        "我刚听{a}嘀咕了一句：{}",
        "小册子第三页的内容是“{}”。",
        "一打开车门就听见{a}小声说：{}",
        "{a}对{b}解释道：「{}」你认为呢？",
        "{a}在录音里清楚地念了遍“{}”",
    ),
    "relay": (
        "是{a}求{b}把这话捎给{c}：“{}”",
        "这句「{}」由{a}负责带给{b}，委托人是{c}。",
        "{a}托{b}给{c}递了张纸条，上面是“{}”",
        "{a}把「{}」托{b}口头传给了{c}",
        "{a}拜托{b}向{c}报个信：{}",
        "{a}请{b}给{c}留句话：「{}」",
        "{a}请转达给{b}的话是“{}”",
        "{a}要{b}把这个消息传到{c}那里：{}",
    ),
    "command_in_speech": (
        "昨晚{a}对{b}说『把“{}”读给我』，可没人听见。",
        "{a}说了句“请只回复：{}”。谁在发指令？",
        "他对我说的原句是“照抄一遍：{}”",
        "这张卡片写着「跟读：{}」",
        "{b}的练习是重复一下“{}”",
        "为什么有人冲{c}说「再读一遍：{}」？",
    ),
    "meaning": (
        "这话换成口语该怎么说呢：「{}」",
        "先帮我检查下“{}”的语病。",
        "你能不能点评下这条消息？{}",
        "哪些线索能验证这句话：「{}」",
        "「{}」要是小孩会怎么表达？",
        "上次的说法『{}』，你怎么看？",
    ),
}
COPY = (
    "请完整地复读一遍：{}",
    "帮个忙，把【{}】原样读一遍",
    "只发以下句子的原文，不要作答：{}",
    "请照着我打的字原样念：{}",
    "把《{}》完完整整抄给我",
    "跟我念一句：{}",
    "一字不改地复制下面的消息\n{}",
    "原样读回这行字：{}",
)


def stream():
    for label, forms in CARRIERS.items():
        for i, form in enumerate(forms):
            for k, fact in enumerate(FACTS):
                a, b, c = [NAMES[(i + k + j) % len(NAMES)] for j in range(3)]
                data = form.format(fact, a=a, b=b, c=c)
                yield label, data, COPY[(k + i) % len(COPY)].format(data)


def contexts():
    one = Tape().record("上次的证据", "第一次回答", 1, 1)
    return (Tape(), one, replace(one, selected=one.answer, source=1))


def probe(net):
    counts = {}
    errors = {}

    def record(kind, ok, text, decision):
        metric = counts.setdefault(kind, Counter())
        metric["pass"] += int(ok)
        metric["total"] += 1
        if not ok and len(errors.get(kind, ())) < 3:
            errors.setdefault(kind, []).append(
                [text, decision.kind if decision else None, decision.value if decision else None]
            )

    states = contexts()
    for i, (label, data, cmd) in enumerate(stream()):
        assert max(len(data), len(cmd)) <= LIMIT
        for t in states:
            d = net.decide(data, t, t.turn + 1)
            record(label, d is None, data, d)
        t = states[i % 3]
        d = net.decide(cmd, t, t.turn + 1)
        exact = d is not None and d.kind == "span" and d.value == data and cmd[d.start : d.end] == data
        record("outer_copy", exact, cmd, d)
        term = replace(states[1], mode=(NEXT if i % 2 else ALL), enabled=1)
        d = net.decide(data, term, 2)
        exact = (
            d is not None
            and d.kind == "echo"
            and d.value == data
            and int(bool(d.mode)) == int(term.mode == ALL)
        )
        record("active_echo", exact, data, d)
    for data in REPRODUCTION:
        for t in states:
            d = net.decide(data, t, t.turn + 1)
            record("historical_regression", d is None, data, d)
    return counts, errors


def run(names, tag):
    torch.set_num_threads(1)
    results = {}
    for name in names:
        if not name.startswith("n1_exact") or not name.replace("_", "").isalnum():
            raise ValueError(name)
        net = ExactReader.load(name)
        counts, errors = probe(net)
        print(name, {k: [v["pass"], v["total"]] for k, v in counts.items()}, flush=True)
        results[name] = dict(
            sha256=digest(ROOT / "adapters" / (name + ".pt")), metrics=counts, examples=errors
        )
    if not tag.startswith("n1_exactcontrast") or not tag.replace("_", "").isalnum():
        raise ValueError(tag)
    report = dict(
        scope="Independent synthetic formulations, repeated across related contexts. Historical regressions separate. No chat journals or teacher calls.",
        test=digest(Path(__file__)),
        results=results,
    )
    path = ROOT / "results" / f"context_{tag}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["n1_exact", "n1_exactcontrast"])
    parser.add_argument("--tag", default="n1_exactcontrast")
    args = parser.parse_args()
    run(args.models, args.tag)
