"""Fresh user streams, original regression traces, free speech and interruptions."""

import json
import random
from collections import Counter
from datetime import date

import torch

from .concept_train import ROOT
from .continual import digest
from .dialogue_audit import TRACES
from .dialogue_holdout import CHAINS, HOLDOUT
from .initiative_model import EXTRA
from .initiative_runtime import InitiatedConversation, InitiativeSystem
from .initiative_train import sample
from .neural_dialogue import NeuralDialogue
from .timeline import batch_text

TESTS = {
    "offer": (
        "我还没打字的时候，你有想法也能补充给我。",
        "你有啥就畅所欲言，别等我来问",
        "想好了就多回我几句也没关系",
        "不必都等着我来开头，你也可以提问题啊",
        "别总是等我主动，想到啥你也说说看",
        "发消息的机会也留给你，随时找我",
        "你来找我搭个话呗",
        "你不用等我说第二句啊，自己接着聊",
        "想到别的细节就再给我发一条",
        "你没必要向我请示，自己接着说",
    ),
    "pause": (
        "我得先听一段录音，暂时别发了",
        "请先关闭你的主动聊天",
        "我现在累了，等会再说",
        "让我自己冷静会儿，别追问了",
        "可以先别补充吗",
        "先不要给我继续讲下去了",
        "我要自己想一下，别接话",
        "我想静一会儿再聊这件事",
        "这段就不要接着讲啦",
        "有什么过会儿再说",
    ),
    "stories": (
        "给我编一段小童话",
        "我想听点奇妙的故事，讲一个吧",
        "有没有什么冒险故事，讲来听听",
        "想请你讲个有意思的小故事",
        "来段虚构的短故事",
        "请你讲一篇很短的睡前故事",
    ),
    "thanks": (
        "听我唠叨了这么久，多谢啦",
        "非常感谢你刚才的回答！",
        "谢谢你刚才愿意听我倒苦水。",
        "感激你听我讲这些",
        "今天真是谢谢你了。",
        "谢谢你在这陪我呀",
    ),
    "bye": (
        "我要下了，回头再聊吧",
        "今天就聊到这吧，咱们明天见！",
        "我先回去睡了，你也晚安",
        "准备睡觉，拜拜咯",
        "先走啦下回再聊",
        "那咱俩明儿再聊",
    ),
    "plain": (
        "我没让你回来啊",
        "我跟他说过一句谢谢",
        "他让她继续自己讲",
        "他说他要去睡觉，我可不困",
        "邻居家又有人寄信来了",
        "下雨时我的收音机就会响",
        "你知道灯塔是做什么的吗",
        "他说让我别说了",
        "我刚才在写童话",
        "今天的题目太难了",
        "为什么别人总爱让我闭嘴",
        "不是要你回答我一个字",
    ),
}
FLOWS = [
    ("story", ["请给我讲个故事", None, None, None, None], [1, 1, 0, 1, 0]),
    ("interrupted", ["讲个小故事吧", "先别打扰我", None, None, None], [1, 1, 0, 0, 0]),
    ("switch", ["给我讲个故事", None, "你叫什么名字", None, None], [1, 1, 1, 0, 0]),
    ("offer", ["不用一直等我，你也可以主动说点什么", None, None, None], [1, 0, 1, 0]),
    ("failed", ["上次测试失败了", None, None, None, None], [1, 0, 1, 1, 0]),
    ("memory", ["我今天午餐吃了苔菜饼。", None, None], [1, 1, 0]),
    ("quiet", ["我感到有些难过", "我只希望你听我说", None, None, None], [1, 1, 0, 0, 0]),
    ("persona", ["让我叫你小鹿吧", None, None, "你叫什么名字？"], [1, 0, 1, 1]),
    ("polite", ["我刚才有点难过", "谢谢你呀", None, "晚安，明天见", None], [1, 1, 0, 1, 0]),
]


def run():
    torch.set_num_threads(2)
    system = InitiativeSystem.load(NeuralDialogue.load("n1_attentive", associative=True), devices=True)
    report = dict(
        weights={
            name: digest(ROOT / "adapters" / (name + ".pt"))
            for name in (
                system.version,
                "n1_initiative",
                "n1_initiative_voice",
                "n1_agency",
                "n1_mind",
                "n1_attentive",
                "n1_empathy",
                "n1_focused_link",
                "n1_calendar_route",
            )
        }
    )
    sensors = {}
    for key, examples in TESTS.items():
        rows = []
        for q in examples:
            actual = system.perceive(q)[0]
            rows.append(dict(question=q, actual=actual))
        sensors[key] = dict(n=len(rows), correct=sum(x["actual"] == key for x in rows), cases=rows)
        print(key, sensors[key]["correct"], len(rows), flush=True)
    other = [q for rows in HOLDOUT.values() for q in rows] + [q for seq in CHAINS for q, k in seq]
    pred = system.sensor(*batch_text(other))[0].argmax(-1).tolist()
    report["on_previous_intent_set"] = dict(n=len(other), selected=Counter(EXTRA[i] for i in pred))
    report["sensor"] = sensors
    rng = random.Random(723242)
    counters = Counter()
    for _ in range(16):
        x, y = map(torch.tensor, zip(*(sample(rng, 32, 0.56) for _ in range(32))))
        out = system.controller(x)
        guess = torch.stack([z.argmax(-1) for z in (out.mode, out.pace, out.say)], -1)
        ok = guess == y
        counters["events"] += y.size(0) * y.size(1)
        counters["full"] += int(ok.all(-1).sum())
        counters["exact"] += int(ok.all(-1).all(-1).sum())
        for i, k in enumerate(("mode", "pace", "say")):
            counters[k] += int(ok[:, :, i].sum())
    report["internal"] = counters
    print("synthetic", counters, flush=True)
    day = date(2028, 2, 28)
    report["flows"] = []
    counters = Counter()
    for name, seq, goal in FLOWS:
        c = InitiatedConversation(system)
        outputs = []
        for q, yes in zip(seq, goal, strict=True):
            r = c.step(q, day)
            ok = r["ended"] and bool(r["text"]) == bool(yes)
            if name == "memory" and q is None and yes:
                ok &= "苔菜饼" in r["text"] and r["sources"] == [1]
            if name == "persona" and yes:
                ok &= "小鹿" in r["text"]
            outputs.append(dict(query=q, result=r, ok=ok))
            counters["observations"] += 1
            counters["pass"] += int(ok)
            counters["both"] += int(r["activity"] == "both")
            counters["overlap"] += int(r["overlap_us"] > 0)
            counters["reused"] += int(r["used_preview"])
            counters["new_messages"] += int(r["voluntary"])
            if not ok:
                print("miss", name, q, r["text"], r["intention"], flush=True)
        report["flows"].append(dict(name=name, observations=outputs))
    report["timing"] = counters
    print("flow", counters, flush=True)
    # Preserve the unmodified content, act and provenance assertions. New kinds of
    # voluntary speech are deliberately counted as legacy failures.
    mismatch = []
    total = 0
    for series in TRACES:
        c = InitiatedConversation(system)
        for text, target, contains, source in series:
            total += 1
            r = c.step(text, day)
            actual = r["text"]
            ok = r["ended"] and r["style"] == target and (source is None or source == r["source"])
            if target == "quiet":
                ok &= not actual
            elif target in ("yes", "no"):
                ok &= actual == contains[0]
            else:
                ok &= bool(actual) and (not contains or any(s in actual for s in contains))
            if not ok:
                mismatch.append(
                    dict(
                        user=text,
                        target=target,
                        answer=actual,
                        style=r["style"],
                        actual_source=r["source"],
                        source=source,
                    )
                )
    report["original_checks"] = dict(total=total, passed=total - len(mismatch), failures=mismatch)
    print("prior", report["original_checks"], flush=True)
    (ROOT / "results" / "initiative_dialogue.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    with torch.inference_mode():
        run()
