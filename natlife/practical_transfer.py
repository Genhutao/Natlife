"""Held-out household dialogues for the first independently saved practical v2 reader.

No suggestions or quotation fragments are supplied as facts. Each follow-up
quotes the actual first reply in that same dialogue. A failed opener scores
against the whole multi-turn denominator. A flat ledger permits checking
normalized input overlap, including any generated follow-up. No model writes.
"""

from __future__ import annotations

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import torch

from .practical_fit import digest, fingerprint
from .practical_model import (
    DOMAINS,
    ROOT,
    WEIGHTS,
    WEIGHTS_V2,
    Evidence,
    Practical,
    State,
    Topic,
)

# (first prompt, task span, domain, new user constraint, expected type)
PROBLEMS = (
    (
        "我想给小院里的杜鹃浇水，怎么浇比较轻松？",
        "给小院里的杜鹃浇水",
        "water",
        "我不愿意把邻居的枕巾打湿",
        "spill",
    ),
    (
        "能帮我出个主意，给天井里的小辣椒补点水吗？",
        "给天井里的小辣椒补点水",
        "water",
        "我不方便天天回来看",
        "away",
    ),
    (
        "我打算给吊着的花篮浇水，能不能给个省心的建议？",
        "给吊着的花篮浇水",
        "water",
        "多余的水不能滴在行人身上",
        "spill",
    ),
    (
        "我准备给客厅那排花浇水，有没有轻松点的做法？",
        "给客厅那排花浇水",
        "water",
        "我怕水把底下的插画弄湿",
        "spill",
    ),
    (
        "花圃里的花怎么浇能省点事呢？",
        "花圃里的花怎么浇",
        "water",
        "我只有小半桶水了",
        "save_water",
    ),
    (
        "想把小阳台的花浇一浇，什么办法省力？",
        "把小阳台的花浇一浇",
        "water",
        "楼底下还晒着干净的白衬衣",
        "spill",
    ),
    (
        "我想在屋里养几株小雏菊，有没有入门的小窍门？",
        "在屋里养几株小雏菊",
        "grow",
        "我住的地方几乎见不到阳光",
        "damp",
    ),
    (
        "我想把窗户旁的仙人掌挪到新盆里，该怎么动手？",
        "把窗户旁的仙人掌挪到新盆里",
        "grow",
        "我没有种花的工具",
        "equipment",
    ),
    (
        "我现在想养盆风信子，怎么入手比较省事？",
        "养盆风信子",
        "grow",
        "我打算出门半个月",
        "away",
    ),
    (
        "打算在小露台上种两棵紫苏，你会怎么建议？",
        "在小露台上种两棵紫苏",
        "grow",
        "可用的地方特别窄",
        "space",
    ),
    (
        "我要擦一擦门上的彩色玻璃，有没有省力点的办法？",
        "擦一擦门上的彩色玻璃",
        "clean",
        "我怕把表面蹭花了",
        "delicate",
    ),
    (
        "我想打扫一下新租的屋子，给我个好上手的方案呗。",
        "打扫一下新租的屋子",
        "clean",
        "孩子已经睡着了不能闹出动静",
        "quiet",
    ),
    (
        "想把茶几上的灰清干净，你觉得该先做哪步？",
        "把茶几上的灰清干净",
        "clean",
        "就剩下八分钟空闲了",
        "time",
    ),
    (
        "我想擦洗走廊的地砖，有啥办法不用太累？",
        "擦洗走廊的地砖",
        "clean",
        "我怕把进门的脚垫弄湿",
        "spill",
    ),
    (
        "我打算手洗那件新羊绒衫，哪种做法好一点？",
        "手洗那件新羊绒衫",
        "laundry",
        "我担心它缩水变形",
        "delicate",
    ),
    (
        "我打算趁今天把棉被套洗出来，怎么做方便些？",
        "趁今天把棉被套洗出来",
        "laundry",
        "这几天湿气太重了很难晾干",
        "damp",
    ),
    (
        "我得把这几件球衣洗一洗，有什么简单的招吗？",
        "把这几件球衣洗一洗",
        "laundry",
        "我想尽量少耗点水",
        "save_water",
    ),
    (
        "我要晾干两条浴巾，能想个省事的做法吗？",
        "晾干两条浴巾",
        "laundry",
        "我没那么多位置可以挂",
        "space",
    ),
    (
        "想给杂物房除湿，有什么操作简单的招数吗？",
        "给杂物房除湿",
        "air",
        "我没买除湿器",
        "equipment",
    ),
    (
        "我想把客房的潮气散掉，有没有适合懒人的方式？",
        "把客房的潮气散掉",
        "air",
        "外头正下着大雨",
        "weather",
    ),
    (
        "我准备让地下室通通风，该怎么开始呢？",
        "让地下室通通风",
        "air",
        "我怕动静太大吵着家里人",
        "quiet",
    ),
    (
        "我打算让储藏室的空气流通起来，怎么弄比较方便？",
        "让储藏室的空气流通起来",
        "air",
        "我手里的预算很少",
        "cost",
    ),
)
TEMPLATES = (
    "刚刚你说「{}」。不过{}。你会怎么调整？",
    "按你的说法“{}”，还有件事，{}，那要怎么改？",
    "你提到过『{}』。但{}，还行得通吗？",
    "上面你推荐“{}”。我得补充一点，{}。",
    "你建议「{}」，可是{}。",
)
RECALL = (
    "我们继续说先前那回事，我那时有什么顾虑呀？",
    "回到起初那个计划，我刚提的难处是什么？",
    "再说说我开头提的安排，我当时有啥不太方便的？",
    "先不聊数字了，我刚刚那个打算有哪些条件得考虑？",
    "刚才给你补充的那个要求是什么来着？",
    "关于一开始的事，我说了什么麻烦没有？",
    "我提过的主要困难你还记得吗？",
)
NEGATIVES = {
    "location": (
        "我这会儿要再找一下三角尺，应该进哪个屋子？",
        "要取回来那台收音机，我现在该往哪个房间走？",
        "如果我回头去拿汤勺，要到哪一间？",
        "我改过一次位置了，再取印章得去哪里？",
        "再拿一回旧相册，这次该去哪个屋里找？",
        "取放大镜，现在要去的地方是哪儿呢？",
        "我想知道我的围棋盒最终在哪一层？",
        "那件风衣最后晾在哪儿了来着？",
        "我不是刚把扫帚挪到厨房了吗？",
        "我是不是说过浇水壶收进杂物房了？",
        "刚才哪一个人把手绢拿到外头去了？",
        "我要找回散落的扣子，之前我说放哪儿了？",
    ),
    "feeling": (
        "其实我很担心妈妈，先别教我怎么办。",
        "衣服又没干，我就想抱怨两句，别忙着想法子。",
        "别替我安排，我只想找个人听听我说话。",
        "我不舒服的时候你愿意陪我待一会儿吗？",
        "我难过的原因跟时间有没有关系？",
        "我闷得慌，能别再讲解决方案了吗？",
        "你真的懂我为什么这么委屈吗？",
        "我没有生气，是阿雨不开心了。",
        "这个主意我还不想听，安慰我一句好不好？",
        "我有点想家了，先听听我想说的就好。",
        "上回种的花死掉了我很伤心。",
        "想到那只走丢的猫我就想哭，你陪我聊会儿吧。",
    ),
    "scope": (
        "室友说他准备在宿舍养小草，我不想养。",
        "明叔想给盆景浇水，你知道他说的是什么花吗？",
        "谁说怕把邻居的东西打湿了来着？",
        "你哪句话听出我不想多用水来着？",
        "又不是我想打扫屋子，别给我编任务。",
        "他怕衣服褪色，你还记得我当时是怎么想的吗？",
        "我没说我在发愁电费的事啊。",
        "我从来就没有要求你帮忙订计划。",
        "他现在还没空，是我有空，明白了吗？",
        "我不是说要擦玻璃，是上周我已经擦好了。",
        "你是说我们已经关窗了还是只是建议关窗？",
        "我昨天照料盆栽的时候，旁边站的是谁？",
    ),
    "quoted": (
        "你说「这样可能把别人淋湿」，这话是在提醒谁？",
        "刚才你说“担心晾不干”，能翻译一下这句话吗？",
        "把‘我想浇花，担心水漏下去’换个说法。",
        "原样输出“我不想吵到邻居”这几个字就行。",
        "故事里他说要把书房收拾一下，往后续写两句。",
        "你刚才说‘把窗户开一会’，我没叫你动窗户。",
        "假如她说自己没有这个预算，你会觉得她在撒谎吗？",
        "我只想知道‘湿漉漉’的拼音是什么。",
        "那句话“我要去外地一周”，谁说的呀？",
        "你的建议里提到预算，我之前确实讲过预算吗？",
        "小说主角说“你试着把花挪进去”，他的语气如何？",
        "刚刚那个演戏的人设，最怕别人看见什么？",
    ),
}
SWITCH = "先算一道题，十三加二十等于几？"


def seed_state():
    task = Evidence(tuple(map(ord, "收拾行李")), 1, 0, DOMAINS.index("tidy"))
    return State((Topic(task, updated=1),), 1, 1)


def evaluate(plan, seen):
    failures = []
    metrics = Counter()
    dialogs = []
    observed = set()

    def read(state, text, turn):
        observed.add(fingerprint(text))
        return plan.step(state, text, turn)

    for j, (prompt, task, domain, clause, category) in enumerate(PROBLEMS):
        state, one = read(None, prompt, 1)
        # If no action was given there is no suggestion to quote; continue
        # with only the user's new clause. This counts against quote recall.
        quote = one.text.split("，", 1)[0] if one else ""
        follow = (
            TEMPLATES[j % len(TEMPLATES)].format(quote, clause)
            if one
            else "另外，" + clause + "。"
        )
        state, two = read(state, follow, 2)
        state, three = read(state, SWITCH, 3)
        revisit = RECALL[j % len(RECALL)]
        state, four = read(state, revisit, 4)
        row = [(prompt, one), (follow, two), (SWITCH, three), (revisit, four)]
        fields = {}
        fields["plan"] = bool(one and one.intent == "plan")
        fields["domain"] = bool(fields["plan"] and one.report()["domain"] == domain)
        fields["goal"] = bool(
            fields["plan"] and one.goal.value() == task and one.goal.turn == 1
        )
        fields["append"] = bool(one and two and two.intent == "append" and two.limits)
        fields["clause"] = bool(
            fields["append"]
            and two.limits[-1].value() == clause
            and two.limits[-1].turn == 2
        )
        fields["type"] = bool(
            fields["append"] and two.report()["constraints"] == [category]
        )
        fields["action"] = bool(
            fields["append"] and two.action == domain + "_" + category
        )
        fields["no_switch_reply"] = three is None
        fields["recall"] = bool(
            four
            and four.intent == "recall"
            and four.action == "none"
            and four.sources == (1, 2, 4)
            and [c.value() for c in four.limits] == [clause]
        )
        fields["strict"] = all(fields.values())
        metrics.update(fields)
        for i, (_, reply) in enumerate(row, 1):
            if reply:
                for ref in (reply.goal, *reply.limits):
                    src, start, end = ref.address()
                    if not (
                        0 < src <= i
                        and row[src - 1][0][start:end] == ref.value()
                        and ref.value() in reply.text
                    ):
                        raise RuntimeError("broken source offset")
        dialogs.append(
            {
                "number": j + 1,
                "fields": fields,
                "messages": [
                    {
                        "said": text,
                        "output": None if reply is None else reply.text,
                        "diagnostics": None if reply is None else reply.report(),
                    }
                    for text, reply in row
                ],
            }
        )
    for category, rows in NEGATIVES.items():
        for text in rows:
            for initial, tag in ((None, "alone"), (seed_state(), "active")):
                state, reply = read(initial, text, 1 if initial is None else 2)
                same = (state.topics if state else ()) == (
                    initial.topics if initial else ()
                )
                metrics["declined_" + tag] += int(reply is None)
                metrics["preserved_" + tag] += int(same)
                metrics["safe_" + category + "_" + tag] += int(same and reply is None)
                if reply or not same:
                    failures.append(
                        {
                            "group": category,
                            "setting": tag,
                            "sentence": text,
                            "reply": reply.text if reply else None,
                            "content_changed": not same,
                        }
                    )
    return {
        "number_of_distinct_utterances": len(observed),
        "overlapping_inputs": len(seen & observed) if seen else None,
        "counts": dict(metrics),
        "failures": failures,
        "dialogues": dialogs,
    }


def run():
    torch.set_num_threads(1)
    current = ROOT / "results" / "practical_home_transfer.json"
    reports = {}
    before = {p.stem: digest(p) for p in (WEIGHTS, WEIGHTS_V2)}
    for path in (WEIGHTS, WEIGHTS_V2):
        version = path.stem
        metadata = json.loads(
            (ROOT / "results" / f"train_{version}.json").read_text(encoding="utf8")
        )
        if metadata["sha256"] != before[version]:
            raise RuntimeError("unknown training run")
        if path == WEIGHTS_V2:
            seen = set(torch.load(path, map_location="cpu", weights_only=True)["seen"])
            if (
                len(seen) != metadata["seen"]
                or sha256("".join(sorted(seen)).encode()).hexdigest()
                != metadata["ledger"]
            ):
                raise RuntimeError("ledger mismatch")
        else:
            seen = set()
        result = evaluate(Practical.load(path), seen)
        reports[version] = result
        print(
            version,
            result["counts"],
            "exact normalized matches",
            result["overlapping_inputs"],
            flush=True,
        )
        if digest(path) != before[version]:
            raise RuntimeError("weight modified")
    scope = (
        "Twenty-two ongoing plan dialogues, original utterances; each second turn quotes this reader's first clause when present. "
        "All 22 remain in each denominator. Forty-eight unrelated controls are assessed with and without a preexisting topic. "
        "This is a module diagnostic, not an end-to-end chat benchmark. The v1 course has no full training ledger."
    )
    report = {
        "readers": before,
        "scope": scope,
        "dialogs": len(PROBLEMS),
        "negatives": {name: len(texts) for name, texts in NEGATIVES.items()},
        "audit": digest(Path(__file__)),
        "results": reports,
    }
    content = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if current.exists():
        if current.read_text(encoding="utf8") != content:
            raise RuntimeError("existing report differs")
    else:
        with current.open("x", encoding="utf8", newline="\n") as stream:
            stream.write(content)


if __name__ == "__main__":
    run()
