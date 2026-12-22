"""Fresh wording panels for the frozen attribution, multi-view and claim readers.

No text from these cases is sent into any training curriculum. Keep each
repeated frame together when reporting results. This measures controlled
transfer and cannot establish language competence in free conversation.
"""

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from random import Random

import torch

from .citation import Citation, evaluate
from .claims_runtime import Claims
from .concept_train import ROOT
from .continual import digest
from .place_runtime import Places


# A question without an answer specification still runs through the model
# and can change the state. It is not counted as a scored question.
@dataclass(frozen=True)
class Trial:
    text: str
    words: tuple = ()
    refs: tuple = ()
    known: bool | None = None
    avoid: tuple = ()

    def check(self, value):
        return bool(
            value
            and value.known is self.known
            and set(self.refs) == set(value.sources)
            and all(w in value.text for w in self.words)
            and not any(w in value.text for w in self.avoid)
        )


def cases(seed=973361, n=24):
    r = Random(seed)
    for j in range(n):
        a, b, c, d = r.sample(
            "阮安平 金檀 徐则欢 舒杏 杨皎 梁兆 林芊晚 蔡奇 曲岳 何雯 封清野 柏舟 向笑秋 秦乐知 乐尧 羊绒 许经年".split(),
            4,
        )
        x, y, z = r.sample(
            "风筝店 水榭 烘焙坊 车棚 检票口 等候厅 配电间 休息处 侧门 咨询台 阅览室 影院大厅 花房 老球场".split(),
            3,
        )
        o = r.choice("徽章 木簪 茶具 号码牌 发票夹 鸟笼 书签 合同袋 剧本 软尺 加湿器 弓弦".split())
        attr, alt, real = r.sample(
            "二月十八日 九月一号 十一月七号 十月三十日 八月八号 3月27日 2月5日 4月30日 6月16号 10月9日".split(),
            3,
        )

        def choose(*words):
            return words[j % len(words)]

        for sw in range(2):
            p, q = (x, y) if sw == 0 else (y, x)
            u, w = (attr, real) if sw == 0 else (real, attr)
            yield (
                "place",
                "voice",
                [
                    Trial(
                        choose(
                            f"按{a}的转述，{b}原以为{o}就在{p}。",
                            f"{a}回忆说“{c}曾说，{b}当初以为{o}在{p}”。",
                            f"{a}跟我说，{b}以为{o}还留在{p}。",
                            f"{a}说『{c}说“{b}以为{o}在{p}”』。",
                        )
                    ),
                    Trial(
                        choose(
                            "弄错地点的究竟是哪位？",
                            "当初认错位置的人叫什么来着？",
                            "关于位置的这个想法是谁的？",
                        ),
                        (b,),
                        (1,),
                        False,
                        (a, c),
                    ),
                    Trial(
                        choose(
                            f"{d}随后核实，{o}实际在{q}。",
                            f"{d}查过了，{o}真正在{q}。",
                            f"后来{d}实地查看，{o}在{q}。",
                        )
                    ),
                    Trial(
                        choose(
                            f"{b}当时心里觉得{o}在什么位置？",
                            f"{b}想的地方叫什么？",
                            f"在{b}看来，{o}放哪儿来着？",
                        ),
                        (p, b),
                        (1,),
                        False,
                        (q,),
                    ),
                    Trial(
                        choose(
                            f"实际找{o}应当去哪儿？",
                            "先不提他的看法，查出的地点呢？",
                            f"{o}真正在什么地方？",
                        ),
                        (q,),
                        (3,),
                        True,
                        (p,),
                    ),
                    Trial(
                        choose(
                            "这两个地点分别对应什么说法？",
                            "帮我讲清最早的判断跟核实结果的差别。",
                            "把想象中的地点和真正的地点放一起说。",
                        ),
                        (p, b, q),
                        (1, 3),
                        True,
                        (),
                    ),
                ],
            )
            yield (
                "place",
                "unverified",
                [
                    Trial(choose(f"{a}说，{o}在{p}。", f"{a}来信说{o}放在{p}。", f"{a}说过{o}在{p}。")),
                    Trial(choose(f"{a}说，{o}在{p}。", f"{a}来信说{o}放在{p}。", f"{a}说过{o}在{p}。")),
                    Trial(
                        choose(
                            f"{o}所在的地方能确定了么？",
                            f"{o}查证后的位置呢？",
                            "那到底是在什么位置呀？",
                        ),
                        (p,),
                        (1, 2),
                        False,
                        (q,),
                    ),
                    Trial(f"{b}一直觉得{o}在{q}。"),
                    Trial(f"{d}误以为{o}留在{z}。"),
                    Trial(
                        choose(f"{b}原先猜的是哪儿？", f"{b}以为{o}搁在何处？", f"{b}心里的位置呢？"),
                        (q, b),
                        (4,),
                        False,
                        (p, z),
                    ),
                    Trial(
                        choose(
                            f"我问{d}那边，{d}是怎么想的？",
                            f"{d}觉得{o}放哪里了？",
                            f"{d}认定的那个地方是哪里？",
                        ),
                        (d, z),
                        (5,),
                        False,
                        (p, q),
                    ),
                ],
            )
            yield (
                "claim",
                "calendar",
                [
                    Trial(
                        choose(
                            f"假定{a}的生日在{u}，先这么设想。",
                            f"如果{a}在{u}过生日，那我就订花。",
                            f"假如{a}生日是{u}，我们再商量。",
                        )
                    ),
                    Trial(
                        choose(
                            f"你能断定{a}的生日是哪一天吗？",
                            f"{a}究竟是几月几号过生日？",
                            f"你现在知道{a}的生日是几号不？",
                        ),
                        (u,),
                        (1,),
                        False,
                        (w,),
                    ),
                    Trial(f"{b}的生日是{alt}。"),
                    Trial(
                        choose(
                            f"对照了名册，{a}的生日是{w}。",
                            f"{a}本人确认过了，生日就在{w}。",
                            f"已经核实，{a}的生日是{w}。",
                        )
                    ),
                    Trial(
                        choose(
                            f"你记得{a}是哪天过生日么？",
                            f"现在问起{a}的生日，能说出日子了吗？",
                            f"{a}的生日你能定下来了吗？",
                        ),
                        (w,),
                        (4,),
                        True,
                        (u, alt),
                    ),
                    Trial(
                        choose(
                            f"那{b}又是哪天过生日？",
                            f"{b}生日这事，日子是几号？",
                            f"顺便说说{b}的生日是哪一天。",
                        ),
                        (alt,),
                        (3,),
                        True,
                        (w, u),
                    ),
                ],
            )
            meeting = r.choice(
                ("绘本共读会", "穿搭交流会", "小型招聘会", "花市开幕式", "二手书拍卖会", "中学义卖会")
            )
            yield (
                "claim",
                "location",
                [
                    Trial(
                        choose(
                            f"听说{meeting}在{p}举行。",
                            f"有传言说{meeting}的地点在{p}。",
                            f"{a}说{meeting}在{p}举办。",
                        )
                    ),
                    Trial(f"{meeting}的举办地点确定了吗？", (p,), (1,), False, (q,)),
                    Trial(f"核实过了，{meeting}的地点是{q}。"),
                    Trial(
                        choose(
                            f"{meeting}在哪里举行来着？",
                            f"现在{meeting}的场地定在哪？",
                            f"说下{meeting}在哪儿办吧。",
                        ),
                        (q,),
                        (3,),
                        True,
                        (p,),
                    ),
                    Trial(f"更正一下，{meeting}的地点改成了{z}。"),
                    Trial(f"{meeting}的地点现在是哪里？", (z,), (5,), True, (q, p)),
                ],
            )


def cite():
    prefixes = (
        "",
        "你前面给的答案是「可以去温室看看」。",
        "刚才你说‘那本册子应该还在里间’。",
        "我的原话是‘不是在签到处吗’。",
        "你刚才说了「找不到依据」。",
    )
    positives = (
        "怎么从我讲过的话判断出应该去哪儿的？",
        "给我说一下你引用过的那几条提示。",
        "你凭什么能把这几件事放在一起判断？",
        "能说一下从头到尾用过的条件吗？",
        "从我给的哪几段描述判断出来的？",
        "你能解释你是怎么推到那个房间的吗？",
        "你下这个结论中间用了几步，能还原一下吗？",
        "我给的哪些信息能支持你说的地点？",
    )
    negatives = (
        "我想知道你怎么决定要不要聊天的。",
        "我现在问的是那本册子谁拿走了？",
        "不必重复那些根据了，告诉我地方就好。",
        "你还想去别的什么地方？",
        "去签到处走几步就到了吗？",
        "这回只讲个小故事，你自己编。",
        "我其实只是好奇推断跟猜测的差别。",
        "你为什么在这里等我这么久？",
    )
    return [
        (a + b, int(label))
        for a in prefixes
        for label, group in enumerate((negatives, positives))
        for b in group
    ]


def panel(model, kind):
    stats = {}
    misses = {}
    for task, key, events in cases():
        if task != kind:
            continue
        table = stats.setdefault(key, Counter())
        track = None
        complete = True
        for turn, q in enumerate(events, 1):
            track, out = model.step(track, q.text, turn, 573)
            if q.known is None:
                continue
            ok = q.check(out)
            complete &= ok
            table["queries"] += 1
            table["strict"] += int(ok)
            table["unanswered"] += int(not out)
            table["false_confirmation"] += int(bool(out and out.known and not q.known))
            table["uncertain_queries"] += int(not q.known)
            if not ok and key not in misses:
                misses[key] = dict(
                    question=q.text,
                    expected_terms=q.words,
                    expected_sources=q.refs,
                    actual=out.text if out else "",
                    refs=out.sources if out else (),
                )
        table["dialogues"] += 1
        table["complete"] += int(complete)
    return dict(groups=stats, first_misses=misses)


@torch.inference_mode()
def run():
    path = ROOT / "results" / "evidence_shift.json"
    if path.exists():
        raise FileExistsError(path)
    torch.set_num_threads(1)
    report = dict(
        scope="New phrasing families written after training. Frozen reader paths tested separately, not the browser. Strict support IDs, certainty and unopposed text fragments. Repeated frames are correlated.",
        source=digest(Path(__file__)),
        seed=973361,
        readers={},
    )
    for name in (
        "n1_claims_v2",
        "n1_claims_v4",
        "n1_place_view_transfer",
        "n1_place_view_ellipsis",
        "n1_citation",
        "n1_citation_quoted",
    ):
        if name.startswith("n1_place"):
            info = panel(Places.load("statement_source_spans", name), "place")
            info["source"] = digest(ROOT / "adapters" / "statement_source_spans.pt")
        elif name.startswith("n1_claims"):
            info = panel(Claims.load(name), "claim")
        else:
            model = Citation.load(name)
            info = dict(aggregate=evaluate(model, cite()))
        info["sha256"] = digest(ROOT / "adapters" / (name + ".pt"))
        report["readers"][name] = info
        print(name, info.get("groups", info.get("aggregate")), flush=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    run()
