"""Separate unseen-language diagnostic. Never imported by the lesson generator."""

import argparse
import json
from collections import Counter
from random import Random

import torch

from .claims_runtime import Claims
from .concept_train import ROOT
from .continual import digest


def scenes(seed, n):
    r = Random(seed)
    for index in range(n):
        pick = lambda s: r.choice(s.split("|"))
        a, b, c = r.sample(
            "洛珩 星澜 阿淇 小栩 夏潇 纪白 少宇 晏宁 俞枫 星茉 严舒 司空云 云晞 陈沐浠 曾小路 柏家明 余墨 许洛 顾茗 任清 姚佳".split(),
            3,
        )
        d, e, f = r.sample(
            [
                "8月14日",
                "4月21号",
                "一月十六号",
                "五月初三",
                "十月九日",
                "下月五号",
                "11月2日",
                "二月八日",
                "5月12号",
                "7月7号",
                "十二月四号",
                "四月二十日",
            ],
            3,
        )
        t = pick("小提琴专场|郊区的庙会|新春茶会|陶艺沙龙|校友联欢晚会|社团招新|周末露营|诗词大会")
        x, y = r.sample(
            "老街南口 月影园 桂花巷 青羽剧院 公园北门 滨江会馆 三层露台 北楼大厅 江边草坪".split(), 2
        )
        home = pick(
            "你还没听我说过A的生日吧，知道是哪天不？|我没介绍过A的出生日期，你知道他哪天过生日吗？|关于A的生日我一直没交代，你说得出来吗？|我没透露过A的生日，那你能猜出是哪天吗？"
        )
        why = pick(
            "为什么目前还说不准呢？|你说「不太清楚」。能讲讲差的是什么吗？|能把这件事里有根据的跟猜出来的分开讲吗？|你还缺哪一条信息才能作判断？"
        )
        condition = pick(
            "姑且算A是D过生日，先想想要怎么庆祝。|倘若A的生日刚好在D，可以去看灯，这里是在举例。|假定A生日是D好了，暂时的。|不妨把A的生日想成D，先当作一种可能。"
        )
        verify = pick(
            "我翻了登记表才发现，A的生日确实是F。|看过证件了，A的生日是F。|我确认了，A生日就在F那天。|这次跟本人核对过，A的生日在F。"
        )
        ask = pick(
            "这会儿你知道A生日哪一天了吗？|那你记得A是什么时候过生日来着？|A的生日你能确定不？|到现在能肯定A的生日没有？"
        )
        rumor = pick(
            "C在电话里说，A的生日在E。|C跟我念叨过A的生日是E。|我是听C说A在E过生日的。|据C讲，A的生日是E。"
        )
        if index % 4 == 0:
            steps = [
                (home, "unknown", "", ""),
                (why, "basis", "", ""),
                (condition, "if", "D", ""),
                (ask, "if", "D", ""),
                (verify, "fact", "F", ""),
                (ask, "fact", "F", ""),
                ("最初举例说的是哪个日子？", "history", "D", ""),
            ]
        elif index % 4 == 1:
            steps = [
                (rumor, "rumor", "E", "C"),
                (rumor, "rumor", "E", "C"),
                ("消息最早是从谁那里听来的？", "speaker", "C", ""),
                (ask, "rumor", "E", "C"),
                (verify, "fact", "F", ""),
                ("我之前听谁讲过A的生日？", "speaker", "C", ""),
            ]
        elif index % 4 == 2:
            steps = [
                ("A的生日是D。", "fact", "D", ""),
                ("B的生日是E。", "fact", "E", ""),
                ("A的生日是F。", "conflict", "F", "D"),
                ("我把A的日子搞混了，更正一下，A的生日是E。", "fact", "E", ""),
                ("那B的生日是哪天呀？", "fact", "E", ""),
                ("撤回我之前关于A生日的消息。", "withdraw", "", ""),
                (ask, "unknown", "", ""),
            ]
        else:
            steps = [
                ("T举办的地方定在X。", "fact", "X", ""),
                ("我们先假定T会在Y开。", "other", "X", "Y"),
                ("那T是在什么地方办来着？", "fact", "X", ""),
                ("T的日期定在D。", "fact", "D", ""),
                ("T最后定的地址是什么？", "fact", "X", ""),
                ("T改在Y举行了。", "fact", "Y", ""),
                ("T是哪一天？", "fact", "D", ""),
            ]
        sub = {"A": a, "B": b, "C": c, "D": d, "E": e, "F": f, "T": t, "X": x, "Y": y}
        for_dialogue = [
            (q.translate(str.maketrans(sub)), label, sub.get(v, v), sub.get(k, k))
            for q, label, v, k in steps
        ]
        yield for_dialogue


def accepts(row, kind, v, k):
    if row is None or (v and v not in row.text) or (k and k not in row.text):
        return False
    possible = {
        "unknown": ("missing", "not_enough", "missing_reason"),
        "basis": ("missing_reason",),
        "if": ("hypothesis",),
        "fact": (
            "known",
            "put",
            "checked",
            "basis_user",
            "basis_checked",
            "supported",
            "change",
            "change_from",
        ),
        "history": ("previous_hypothesis",),
        "rumor": ("named_rumor",),
        "speaker": ("who",),
        "conflict": ("conflict",),
        "withdraw": ("removed",),
        "other": ("different",),
    }
    return row.status in possible[kind] and (
        kind not in ("fact", "unknown", "if", "rumor", "other")
        or row.known == (kind in ("fact", "other"))
    )


def run(name, seed, n):
    torch.set_num_threads(1)
    model = Claims.load(name)
    counts = Counter()
    hits = Counter()
    whole = 0
    false = 0
    examples = []
    for turns in scenes(seed, n):
        ok = True
        state = None
        for i, (q, kind, v, k) in enumerate(turns, 1):
            state, row = model.step(state, q, i, 1, variant=i)
            passed = accepts(row, kind, v, k)
            counts[kind] += 1
            hits[kind] += int(passed)
            false += int(bool(row and row.known and kind in ("if", "rumor", "unknown", "basis")))
            if not passed and len(examples) < 15:
                examples.append((q, kind, row.text if row else None))
            ok &= passed
        whole += int(ok)
    neg = "你作为朋友会买什么礼物|我想在小区开个小卖部|今晚能早些睡吗|车票放在我桌上|帮我想个适合我的名字|如果是我该怎么开口|你能帮我把他的话带到吗|你是我的守门人|什么时候才能不这么难受|你也想跟我过生日吗|你每年的生日都吃什么|我喜欢蓝色的钢笔|我不想搬去上海|她说她很后悔|人一生有多少时间在睡觉|你还认识我不|你说「不知道」。现在几月几号了|小明的妹妹怎么称呼你|稿子我三天前就交出去了|他不知道自己是谁|昨天中午吃的什么|我画的星星好看吗|过生日的时候我们全家人都哭了|你刚才猜我烦。我没有。|今天是我生日，给我唱个歌吧|帮我把这句话里的名字找出来|时间不早了一起回去吧|如果你记不得，那就算了|我最喜欢的是青色|我并没说我不高兴|今天真是个好日子|我是说你拿着我刚送的东西|快递到底放在谁那里了|我跟你聊过相声吗|猫猫该吃什么|你会一直陪我吗|我在等一班车|你从哪里来的|一周七天我都在加班|第一次听你说这个".split(
        "|"
    )
    triggers = [q for q in neg if model.step(None, q, 1, 1)[1]]
    report = dict(
        name=name,
        seed=seed,
        dialogues=n,
        turns=sum(counts.values()),
        correct=sum(hits.values()),
        perfect=whole,
        false_known=false,
        negative=len(neg),
        false_triggers=triggers,
        per_type={k: [hits[k], counts[k]] for k in counts},
        illustrations=examples,
        sha256=digest(ROOT / "adapters" / (name + ".pt")),
        scope="Deliberately different synthetic phrasing. End-to-end reader, time model and status with slot containment. No open-world or human quality verdict.",
    )
    print({k: v for k, v in report.items() if k != "illustrations"}, flush=True)
    path = ROOT / "results" / f"claims_audit_{name}_{seed}.json"
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="n1_claims_v3")
    p.add_argument("--seed", type=int, default=988821)
    p.add_argument("--n", type=int, default=120)
    run(**vars(p.parse_args()))
