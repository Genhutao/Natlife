"""A second, independent transfer check after development on the first blind suite.

The first suite is retained as a development measure. No dialogue or instruction
strings here are passed to training. Overlap is checked before the first inference.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

import torch

from .concept_train import ROOT
from .continual import digest
from .situational import Situational
from .situational_audit import inventory, signature
from .situational_eval import BLOCKS, VIEWS, WORLDS, Target, check, evaluate, panels

# New activities, concepts, constraints, and idle turns. The readings accept only
# learner-derived spans found at their original dialogue coordinates.
PROJECTS = (
    ("修订一篇社论", "社论"),
    ("清洁铜制烛台", "烛台"),
    ("给亲戚定月饼", "月饼"),
    ("布置中庭的盆景", "盆景"),
    ("购买一副雪镜", "雪镜"),
    ("准备成人高考", "成人高考"),
    ("学跳探戈", "探戈"),
    ("改编舞台剧", "舞台剧"),
    ("试做果酱", "果酱"),
    ("修理电动门锁", "门锁"),
    ("搬运那箱瓷碗", "瓷碗"),
    ("去乡下采蘑菇", "蘑菇"),
    ("重整社团名册", "名册"),
    ("练习皮划艇", "皮划艇"),
    ("做一条格子裙", "格子裙"),
    ("替亲戚选茶叶", "茶叶"),
    ("设计展柜", "展柜"),
    ("收拾一批旧磁带", "磁带"),
    ("整理旅行明信片", "明信片"),
    ("学做酱牛肉", "牛肉"),
    ("清洗一件西装", "西装"),
    ("给姥爷修怀表", "怀表"),
    ("更新简历", "简历"),
    ("给新家挑地毯", "地毯"),
    ("参加短跑比赛", "短跑"),
    ("搭建一个温室", "温室"),
    ("装裱一幅国画", "国画"),
    ("带侄子去天文馆", "天文馆"),
    ("接待外国访客", "访客"),
    ("去郊外放风筝", "风筝"),
)
OBSTACLES = (
    "我明天下午不在本地",
    "那边没有停车位",
    "台阶太陡了",
    "我只能请两个小时的假",
    "我不会讲当地话",
    "我手腕扭到了",
    "材料下月才到",
    "小区里不允许开车进出",
    "我膝盖还在痛",
    "房间里不能留下污点",
    "我没法接电话",
    "我只能自费",
    "回程的末班车五点开",
    "手头只剩一张公交卡",
    "院子没有遮雨的地方",
    "我出门得拄拐杖",
    "我没有合适的鞋",
    "老人只能坐着等",
    "门票已经卖完了",
    "我需要带上两只猫",
    "我找不到充电器",
    "材料不能沾水",
    "我不方便背很重的包",
    "我只有九十块钱",
    "我不会游泳",
    "对方要求现场付款",
    "下周得去外地出差",
    "我只能用方言交流",
    "时间不能排在晚上",
    "我最多能待半天",
    "车子开不进去",
    "天黑后看不清路",
)
IDLE = (
    "插一句，为什么打雷会跟在闪电后面呢？",
    "你最喜欢哪一类电影？",
    "要是说中文，电脑鼠标的英文怎么念？",
    "对了，草地里有十只羊，其中两只走了，剩多少？",
    "给我一句描写黄昏的小诗。",
    "我们先聊会儿别的，海豚和鱼是同一类吗？",
    "等一下，我把椅子搬开。",
    "白色加蓝色会变成什么色？",
    "你觉得哪里能看到极光？",
    "我刚接了个电话，没听清。",
    "随意聊几句吧，今天心情怎么样？",
    "打个岔，18 除以 3 的结果是多少？",
)
REPORTED = (
    "舅舅告诉我，他也想买辆车，但还在犹豫。",
    "儿子说他准备参加竞赛，担心没时间复习。",
    "姑姑说她家暖气坏了。",
    "我的邻居打算改造房子，可他上班忙得很。",
    "小安问我她的计划怎么安排，听说她没订到车票。",
    "我同桌在群里发了句‘我得去医院，可没有空’。",
    "假设我得改变原来的打算，你会怎么开导我？",
    "有人问过你‘我想创业但是没钱’这类问题吗？",
)
NEGATIVE = (
    "我没来得及说完，先等一会儿。",
    "说得太严肃了，能轻松点吗？",
    "我没这么说，别给我安排新目标。",
    "我说的是他喜欢你，听清了吗？",
    "不可以省略最后一句。",
    "给我表演一下刚学会飞的小鸟。",
    "你还记得我说过什么笑话吗？",
    "能不能就说三个字？",
    "我现在只想安静一会儿。",
    "我希望你多说点真实的想法。",
    "我说他之前没给我打过电话。",
    "为什么说不同意也能做朋友呢？",
)


def episodes(r, n):
    for _ in range(n):
        (a, k), (b, h), (z, _) = r.sample(PROJECTS, 3)
        x, y, u, w = r.sample(OBSTACLES, 4)
        away, away2 = r.sample(IDLE, 2)
        comment = r.choice(REPORTED)
        deny = r.choice(NEGATIVE)
        start = r.choice(("我准备", "我打算", "我计划", "我想")) + a + "。"
        note = r.choice(("可", "但", "不过", "有个问题，")) + x + "。"
        q = r.choice(
            (
                "我的困难具体是什么呢？",
                "我刚才提到了什么限制？",
                "当时我有什么不方便的地方？",
                "我面临哪些限制？",
            )
        )
        ordinary = Target("after_diversion", "ask_limit", a, x, (1, 2))
        yield [start, note, away, away2, q], {5: ordinary}
        yield [start, note, comment, q], {4: Target("reported", "ask_limit", a, x, (1, 2))}
        yield [start, note, deny, q], {4: Target("side_chat", "ask_limit", a, x, (1, 2))}
        yield (
            [start, note, "改一下，真正的限制是" + y + "。", q],
            {4: Target("replaced", "ask_limit", a, y, (1, 3))},
        )
        yield (
            [start, note, "再补充一个限制，" + u + "。", q],
            {4: Target("additional", "ask_limit", a, x + "、" + u, (1, 2, 3))},
        )
        yield (
            [start, note, "那个限制现在已经没了。", q],
            {4: Target("no_longer_applies", "ask_limit", a, "", (1, 3), True)},
        )
        yield (
            [start, note, "这个计划已经取消了。", "刚提到的目标是什么？"],
            {4: Target("withdrawn", "ask_goal", missing=True)},
        )
        yield (
            [start, note, "我换个计划，现在准备" + z + "。", q, "现在我的目标是什么？"],
            {
                4: Target("no_stale_limit", "ask_limit", z, "", (3,), True),
                5: Target("replacement_goal", "ask_goal", z, "", (3,)),
            },
        )
        yield (
            [
                start,
                note,
                "另外，我还想" + b + "。",
                "但是" + y + "。",
                away,
                "第一件事情，我有什么不便？",
                "第二个计划，我想干什么来着？",
                "我的目标和限制都是什么？",
            ],
            {
                6: Target("first", "ask_limit", a, x, (1, 2)),
                7: Target("second", "ask_goal", b, "", (3,)),
                8: Target("goal_and_limit", "ask_both", b, y, (3, 4)),
            },
        )
        yield (
            [
                start,
                note,
                "我打算" + b + "。",
                "但" + y + "。",
                away,
                "关于" + k + "，我提到了什么困难？",
                "另一个目标，我面临什么麻烦？",
                "说到" + h + "，我原先打算做什么？",
            ],
            {
                6: Target("by_cue", "ask_limit", a, x, (1, 2)),
                7: Target("other", "ask_limit", b, y, (3, 4)),
                8: Target("by_cue_goal", "ask_goal", b, "", (3,)),
            },
        )
        yield (
            [start, note, away, "关于" + h + "，我之前提到了什么限制？"],
            {4: Target("unrelated", "ask_limit", missing=True)},
        )
        quote = r.choice(
            ("你刚刚问「准备得如何了」。", "你提到过“可以慢一点试”。", "你建议‘先熟悉环境’，")
        )
        yield (
            [start, quote + "但是" + x + "。还有别的办法没？", q],
            {3: Target("with_quote", "ask_limit", a, x, (1, 2))},
        )
        opener = r.choice(
            (
                "我有个新打算，想去",
                "最近我决定",
                "我这阵子在盘算",
                "我的下一个计划就是",
                "过些天想要",
                "我正打算抽空",
            )
        )
        marker = r.choice(
            (
                "眼下麻烦的是",
                "但是有个地方有点棘手，",
                "不过有个现实情况，",
                "困难主要在于",
                "麻烦的一点就是",
                "可现在问题来了，",
            )
        )
        question = r.choice(
            (
                "重新聊聊最早那件事，我当初难在哪儿了？",
                "回过头来说，我那个打算有啥难办的地方？",
                "头一件事，你记得我哪里犯难吗？",
                "我最初那个计划，遇到了啥限制呀？",
                "回到开头那个目标，有什么事情让我为难？",
                "开头的事，我那时候具体碰到什么难处了？",
            )
        )
        yield (
            [opener + a + "，你有啥经验分享吗？", marker + x + "。这该咋调整啊？", away, question],
            {4: Target("free_form", "ask_limit", a, x, (1, 2))},
        )
        yield (
            [start, note, *[r.choice(IDLE) for _ in range(9)], q],
            {12: Target("near_expiry", "ask_limit", a, x, (1, 2))},
        )
        yield (
            [start, note, *[r.choice(IDLE) for _ in range(13)], q],
            {16: Target("expired", "ask_limit", missing=True)},
        )
        yield [start, note, away, away2, q], {5: Target("pair_a", "ask_limit", a, x, (1, 2))}
        yield (
            [start, note.replace(x, w), away, away2, q],
            {5: Target("pair_b", "ask_limit", a, w, (1, 2))},
        )


def run(reader, data):
    bank = list(dict.fromkeys(x for episode, _ in data for x in episode))
    parsed = {}
    for i in range(0, len(bank), 32):
        part = bank[i : i + 32]
        parsed.update(zip(part, reader.parse(part), strict=True))
    distractors = set(IDLE + REPORTED + NEGATIVE)
    result = {}
    for view in VIEWS:
        groups = defaultdict(Counter)
        stats = Counter()
        total = Counter()
        pair = []
        for episode, truth in data:
            state = None
            for step, x in enumerate(episode, 1):
                test = truth.get(step)
                without = view.removeprefix("without_") if test and view != "full" else ""
                state, read = reader.apply(state, parsed[x], step, 505, without=without)
                if x in distractors:
                    stats["distractor_turns"] += 1
                    stats["false_writes"] += int(bool(read and read.committed))
                    stats["false_answers"] += int(bool(read and read.text))
                if test:
                    score = check(read, test)
                    groups[test.group].update(score)
                    if test.group.startswith("pair_"):
                        pair.append(score["strict"])
                    else:
                        total.update(score)
        result[view] = dict(
            total=dict(total),
            groups=dict(groups),
            interference=dict(stats),
            paired=dict(
                count=len(pair) // 2,
                both_right=sum(a and b for a, b in zip(pair[::2], pair[1::2], strict=True)),
            ),
        )
    return result


def main(seed, n, tag):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if n < 1 or not tag.replace("_", "").isalnum():
        raise ValueError("invalid setup")
    destination = ROOT / "results" / f"situational_{tag}.json"
    if destination.exists():
        raise FileExistsError(destination)
    from .situational_contrast import flexible

    trained = set(
        (ROOT / "adapters" / "n1_situational_audit.txt").read_text(encoding="ascii").splitlines()
    )
    trained.update(inventory("n1_situational_contrast", flexible))
    data = list(episodes(Random(seed), n))
    utterances = {x for episode, _ in data for x in episode}
    values = {*OBSTACLES, *(part for pair in PROJECTS for part in pair)}
    dev = {
        *BLOCKS,
        *(part for pair in WORLDS for part in pair),
        *(x for episode, _ in panels(Random(710231), 48) for x in episode),
    }
    forbidden = trained | {signature(x) for x in dev}
    collisions = [x for x in utterances | values if signature(x) in forbidden]
    if collisions:
        raise ValueError(f"transfer/train or transfer/dev overlap {collisions!r}")
    result = dict(
        seed=seed,
        repetitions=n,
        training_signatures=len(trained),
        unique_utterances=len(utterances),
        unique_values=len(values),
        overlap=0,
        source={
            x: digest(ROOT / x)
            for x in (
                "situational.py",
                "situational_eval.py",
                "situational_net.py",
                "situational_audit.py",
                Path(__file__).name,
            )
        },
        scope="Fresh episodes. Development suite seen only during diagnosis, excluded from transfer totals. No generated answers or private logs. Pairs excluded from main totals.",
        models={},
    )
    print("isolated", len(utterances), len(values), flush=True)
    for name in ("n1_situational_varied", "n1_situational_contrast"):
        net = Situational.load(name)
        path = ROOT / "adapters" / f"{name}.pt"
        sha = digest(path)
        score = run(net, data)
        dev_run = evaluate(net, 710231, 48)["full"]
        if sha != digest(path):
            raise RuntimeError("model changed")
        result["models"][name] = dict(sha256=sha, transfer=score, development=dev_run)
        print(
            name,
            score["full"]["total"],
            score["full"]["interference"],
            score["full"]["paired"],
            "dev",
            dev_run["queries"],
            dev_run["interference"],
            flush=True,
        )
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=987276)
    p.add_argument("--n", type=int, default=48)
    p.add_argument("--tag", default="transfer")
    main(**vars(p.parse_args()))
