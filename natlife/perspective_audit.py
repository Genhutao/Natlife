"""Independent interventions on attribution and evidence across speech and the learned graph.

The handwritten cases below are used only for evaluation. The graph arm supplies
edges, so as to separate the two readers from the live chat's graph writer.
That writer and floor controller are checked separately in real browsers.
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import torch

from .concept_train import ROOT
from .continual import digest
from .growth_language import Reading
from .growth_memory import Growth
from .growth_session import Acquired
from .place_bridge import ConceptLink
from .place_runtime import Places
from .statement_source_composed_eval import fresh
from .statement_source_eval import _sum
from .statement_source_metrics import measure


@dataclass(frozen=True)
class Event:
    text: str
    want: str = ""
    words: tuple = ()
    exclude: tuple = ()
    sources: tuple = ()
    edge: tuple = ()
    changes: bool = False

    def correct(self, reading):
        return bool(
            reading
            and reading.status == self.want
            and set(reading.sources) == set(self.sources)
            and len(reading.sources) == len(self.sources)
            and all(x in reading.text for x in self.words)
            and not any(x in reading.text for x in self.exclude)
        )


def worlds(seed, n):
    r = random.Random(seed)
    for i in range(n):
        a, b, h, v, k = r.sample(
            "思翎 程闻 秋问 边墨 采宜 晚桦 段晓遇 黎晓玥 岑依 冯英朔 梨杉 乔锦 郁川 张亦橙 仲芷云 梁稚 桥珊 顾影兰 章若渔 童羽珂 林蔓心 陈之遥".split(),
            5,
        )
        obj, other = r.sample(
            "银扣 袖章 画轴 棋谱 线团 丝巾 贝壳画 手机座 玉扳指 证件套 音乐盒 葫芦丝 打气筒 眼镜盒 收据簿 红围脖 闹钟 拼图 头盔".split(),
            2,
        )
        u, x, y, z = r.sample(
            "茶园 雨棚 小剧场 转播室 钟楼 码头边 库房 后厅 售票处 井房 枫树林 靶场 咖啡室 花廊 旅社 选品室 保管室 展台 松林".split(),
            4,
        )
        container = r.choice(("布包", "木匣", "蓝盒", "双层纸箱", "藤筐", "黑袋"))

        def pick(*choices):
            return choices[i % len(choices)]

        for flip in (False, True):
            # Change the observer independently from the proposition, then
            # change the checked location independently of the first report.
            holder = k if flip else h
            actual = z if flip else y
            wrong = y if flip else z
            nested = Event(
                pick(
                    f"{a}讲起「{b}说『{holder}始终以为{obj}在{u}』」。",
                    f"{a}说：“{b}告诉我，{holder}还觉得{obj}放在{u}。”",
                    f"{a}在短信里写道「{b}说『{holder}以为{obj}在{u}』」。",
                    f"{a}说{b}告诉我{holder}一直认为{obj}放在{u}。",
                )
            )
            check = Event(
                pick(
                    f"{v}实地查验后发现，{obj}确实在{y}。",
                    f"{v}确认过了，{obj}在{y}。",
                    f"{v}核实后发现{obj}在{y}。",
                )
            )
            yield (
                "speaker",
                i,
                flip,
                [
                    nested,
                    Event(
                        pick("谁以为东西在那边？", "这到底是谁的看法？", "那是哪个人自己想的？"),
                        "person",
                        (holder,),
                        (a, b, h if flip else k),
                        (1,),
                        changes=True,
                    ),
                    Event(
                        pick("原话经过了哪些人？", "都是谁传的话，能按顺序说吗？", "中间转述的都有谁？"),
                        "relay",
                        (a + "、" + b, holder),
                        (),
                        (1,),
                        changes=True,
                    ),
                    check,
                    Event(
                        pick(
                            "帮我对比他的看法和真实位置。",
                            "实际跟原本想的差在哪儿？",
                            "能分开讲讲猜的和查明的吗？",
                        ),
                        "difference",
                        (holder, obj, u, y),
                        (a, b),
                        (1, 4),
                        changes=True,
                    ),
                    Event(
                        pick("谁实际去查过？", "那负责确认的人是谁来着？", "谁去核对的？"),
                        "verifier",
                        (v,),
                        (holder, a, b),
                        (4,),
                    ),
                ],
            )
            first = Event(
                pick(f"{h}原来以为{obj}还在{u}。", f"{h}误以为{obj}在{u}。", f"{h}认定{obj}在{u}。")
            )
            real = Event(
                pick(
                    f"{v}查实后，{obj}在{actual}。",
                    f"{v}已经确认，{obj}就在{actual}。",
                    f"{v}核实后发现{obj}在{actual}。",
                )
            )
            query = pick(f"要找{obj}实际上得去哪儿？", "这回确定在哪儿了？", f"{obj}真实的地点是哪里？")
            yield (
                "change",
                i,
                flip,
                [
                    first,
                    Event(query, "compare_missing", (h, u), (y, z), (1,)),
                    real,
                    Event(query, "confirmed", (actual, obj), (wrong, u), (3,), changes=True),
                    Event(
                        pick(
                            f"那{h}起初是怎么想的？",
                            f"{h}原来把位置想成哪了？",
                            f"{h}以为{obj}放在哪里？",
                        ),
                        "past",
                        (h, u),
                        (actual,),
                        (1,),
                    ),
                    Event(f"更正一下，{obj}现在在{x}。"),
                    Event(query, "moved", (obj, x), (actual, u), (6,)),
                ],
            )
            relay = Event(
                pick(
                    f"{a}说{obj}在{actual}。",
                    f"{a}告诉我，{obj}在{actual}。",
                    f"{a}跟我讲，{obj}在{actual}。",
                )
            )
            yield (
                "uncertain",
                i,
                flip,
                [
                    relay,
                    relay,
                    Event(query, "rumour", (obj, actual), (wrong,), (1, 2), changes=True),
                    first,
                    Event(
                        pick("原先谁以为东西在那儿？", "是谁自己这么想的？", "持这个看法的是谁？"),
                        "person",
                        (h,),
                        (a,),
                        (4,),
                    ),
                    Event(
                        pick(f"{a}自己以为{obj}在哪里？", f"{a}认为在哪里呢？", f"{a}以为{obj}在哪？"),
                        "no_person",
                        (obj,),
                        (h, u, actual),
                        (),
                    ),
                ],
            )
            yield (
                "parallel",
                i,
                flip,
                [
                    first,
                    Event(f"{k}以为{obj}在{actual}。"),
                    Event(
                        pick("她觉得是在什么地方？", "那他以为在哪儿？", "原本是怎么想的？"),
                        "many",
                        (k, h),
                        (u, actual),
                        (1, 2),
                    ),
                    Event(f"{h}以为{obj}在哪儿？", "past", (h, u), (k, actual), (1,)),
                    Event(f"{k}以为{obj}在哪儿？", "past", (k, actual), (h, u), (2,), changes=True),
                    Event(f"{b}以为{other}搁在{x}。"),
                    Event(f"{h}觉得{obj}在哪里？", "past", (h, u), (k, b, x, actual), (1,)),
                ],
            )
            yield (
                "graph",
                i,
                flip,
                [
                    Event("", edge=("container", obj, container)),
                    Event("", edge=("located", container, x)),
                    first,
                    Event(query, "present", (obj, x), (u, actual), (1, 2)),
                    Event("", edge=("located", container, actual)),
                    Event(query, "present", (obj, actual), (x, u), (1, 5), changes=True),
                    Event(
                        "把两种位置对比一下。",
                        "difference",
                        (h, u, actual),
                        (x,),
                        (1, 3, 5),
                        changes=True,
                    ),
                ],
            )


NEGATIVES = (
    "她觉得我们现在能一起把这件事做好吗？",
    "放在以前我也会这么想。",
    "他明明说要来，你觉得还等吗？",
    "我以为她还在怪我。",
    "没在开玩笑，我现在真的很累。",
    "我原以为你会支持我。",
    "礼物应该放哪好看呢？",
    "有人说这个节日适合见面。",
    "她以为是他打来的电话。",
    "你是说我应该早些出发吗？",
    "他为什么会这么以为？",
    "你能讲一段误会和和解的故事吗？",
    "你觉得我是不是说得太重了？",
    "原来的安排还在吗？",
    "他听说我换了工作。",
    "我说的是颜色，你没听懂吧？",
    "别猜我在哪，我想问你有何感受。",
    "这个东西是什么来头？",
    "你有过同样的感受吗？",
    "他不是那个意思，你先听完。",
    "你好，听得见吗？",
    "你刚才在想什么？",
    "我们聊点别的吧。",
    "谁告诉你我喜欢喝这个了？",
    "明明就在昨天我还很开心。",
    "我以为你能接着讲。",
    "能不能陪我演个小故事？",
    "其实我不认同他的看法。",
    "他放在心上的究竟是谁？",
    "这句是在说我吗？",
    "那你为什么会那样想？",
    "你觉得我该如何解释？",
)


def experiment(net, g, groups, without):
    by = defaultdict(Counter)
    examples = {}
    twins = {}
    no_evidence_false = 0
    for name, i, flip, events in groups:
        trace = None
        acc = Acquired()
        score = by[name]
        perfect = True
        for turn, event in enumerate(events, 1):
            if event.edge:
                acc = replace(
                    acc, memory=g.record(acc.memory, Reading(*event.edge, 0.99, 0.8), 17, turn)
                )
                continue
            link = ConceptLink(g, acc.memory)
            trace, reply = net.step(trace, event.text, turn, 17, variant=i, link=link, without=without)
            if reply:
                acc = link.store(acc, trace, reply, turn, 17)
            if not event.want:
                continue
            ok = event.correct(reply)
            score["total"] += 1
            score["strict"] += int(ok)
            score["missing"] += int(not reply)
            score["wrong_support"] += int(bool(reply and set(reply.sources) != set(event.sources)))
            perfect &= ok
            if event.want in ("rumour", "compare_missing", "many", "no_person"):
                score["uncertain"] += 1
                no_evidence_false += int(bool(reply and reply.known))
            if not ok and name not in examples:
                examples[name] = dict(
                    turn=turn,
                    expected=asdict(event),
                    received=reply.text if reply else "",
                    refs=reply.sources if reply else (),
                )
            if event.changes:
                key = (name, i, turn)
                if not flip:
                    twins[key] = (ok, reply)
                else:
                    other, prior = twins.pop(key)
                    score["pairs"] += 1
                    score["both"] += int(other and ok and prior.text != reply.text)
                    score["same_output"] += int(bool(reply and prior and prior.text == reply.text))
        score["episodes"] += 1
        score["perfect"] += int(perfect)
    if twins:
        raise ValueError("incomplete pairs")
    total = Counter()
    for c in by.values():
        total.update(c)
    return dict(totals=dict(total, false_known=no_evidence_false), by_group=by, first_misses=examples)


def noise(net):
    origin = "桃夏以为唱片放在演奏厅。"
    trace, ans = net.step(None, origin, 1, 17)
    hits = []
    for s in NEGATIVES:
        _, r = net.step(trace, s, 2, 17)
        if r:
            hits.append(dict(prompt=s, status=r.status, write=r.committed))
    return dict(prior_admitted=bool(ans and ans.committed), total=len(NEGATIVES), hits=hits)


@torch.inference_mode()
def run(tag="places", seed=672373, n=20, lens="n1_place_view_transfer"):
    if (
        not tag.replace("_", "").isalnum()
        or n < 1
        or not lens.startswith("n1_place_view")
        or not lens.replace("_", "").isalnum()
    ):
        raise ValueError("invalid experiment")
    out = ROOT / "results" / ("audit_" + tag + ".json")
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    groups = list(worlds(seed, n))
    data = sha256(repr(groups).encode()).hexdigest()
    report = dict(
        seed=seed,
        repeats=n,
        worlds_sha256=data,
        probe=digest(Path(__file__)),
        scope="Paired text interventions. Strict projected roles, answer fragments, exact supports. Graph supplied as edges. Noise after a belief. Historical source-tag diagnostic kept separate. No open-domain metric.",
        models={},
    )
    g = Growth.load(encoder="n1_sprout_clues", branches=True)
    panel = fresh()
    for source in ("statement_source_refined", "statement_source_spans"):
        net = Places.load(source, lens)
        scores = [measure(net.source, s)[0] for s in panel.values()]
        baseline = _sum(scores)
        # Share only the stateless current utterance forward. Neither answers
        # nor summaries, graph routes or previous decisions are cached.
        net.source.parse = lru_cache(maxsize=4096)(net.source.parse)
        read = net.view.read

        @lru_cache(maxsize=4096)
        def one(t, fn=read):
            return fn([t])[0]

        net.view.read = lambda ts: [one(t) for t in ts]
        weights = {
            p: digest(ROOT / "adapters" / (p + ".pt"))
            for p in (
                source,
                lens,
                "n1_evidence_role",
                "n1_commitments",
                "n1_claims_voice_place",
                "n1_conflicts",
            )
        }
        m = dict(weights=weights, historical=baseline, noise=noise(net), arms={})
        report["models"][source] = m
        for arm in ("full", "memory", "status", "intent", "graph"):
            result = experiment(net, g, groups, "" if arm == "full" else arm)
            print(source, arm, result["totals"], flush=True)
            m["arms"][arm] = (
                result if arm == "full" else dict(totals=result["totals"], by_group=result["by_group"])
            )
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--tag", default="places")
    args.add_argument("--seed", type=int, default=672373)
    args.add_argument("--n", type=int, default=20)
    args.add_argument("--lens", default="n1_place_view_transfer")
    run(**vars(args.parse_args()))
