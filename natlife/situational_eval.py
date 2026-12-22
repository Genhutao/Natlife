"""Closed-loop, source-strict evaluation. No import of the training generators.

Each episode starts with a new Situation. Each exposed turn goes through the
actual reader, then that state is fed to the next; expected fields are consulted
only in the scoring code. The contrast partner replaces just one constraint.
"""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from random import Random

import torch

from .concept_train import ROOT
from .continual import digest
from .situational import Situation, Situational
from .situational_audit import signature

# Keep all activity nouns and full restriction values out of training.
WORLDS = (
    ("给合唱团编曲", "编曲"),
    ("举办一场读诗会", "读诗会"),
    ("保养单反镜头", "镜头"),
    ("涂装一艘模型艇", "模型艇"),
    ("参加越野赛", "越野赛"),
    ("复原馆里的雕塑", "雕塑"),
    ("清点排练室的乐器", "乐器"),
    ("给社区画导览图", "导览图"),
    ("种几株水仙", "水仙"),
    ("给老人挑助听器", "助听器"),
    ("参加一场辩论赛", "辩论赛"),
    ("买台投影仪", "投影仪"),
    ("缝补旧帐篷", "帐篷"),
    ("为幼儿园做风车", "风车"),
    ("做一期播客", "播客"),
    ("检查旧风琴", "风琴"),
    ("修复一套古籍", "古籍"),
    ("自学手语", "手语"),
    ("做一个纸灯笼", "灯笼"),
    ("去现场听相声", "相声"),
    ("给书店做橱窗", "橱窗"),
    ("准备一场义卖", "义卖"),
    ("安排一次夜观", "夜观"),
    ("学滑雪", "滑雪"),
)
BLOCKS = (
    "这周末要值班",
    "拇指伸不直",
    "回去的班车特别少",
    "我只剩八十块",
    "周围连插座都找不到",
    "手机里的电不够用",
    "家里不通暖气",
    "主办人说不能开窗",
    "当地不提供热水",
    "我用不了右臂",
    "场馆没有电梯",
    "平日八点才下班",
    "尺寸不能超过五厘米",
    "地下室有点漏水",
    "我得赶下午的航班",
    "下午可能有雷雨",
    "我没带身份证",
    "不方便临时去取钱",
    "单独一个人扛不起来",
    "我得把音量压低",
    "借不到脚手架",
    "电池快没电了",
    "不得占用公共区域",
    "我对花粉过敏",
    "我只能在早上六点之前出发",
    "不准拍摄",
    "我只有二十五分钟",
    "新鞋实在磨脚",
    "我得带着婴儿坐公交",
    "空位最多只剩三个",
)
DIVERSIONS = (
    "顺便问一下，海水怎么会发蓝呢？",
    "能把月亮翻译成英语吗？",
    "如果今天周三，那么后天周几？",
    "她说自己有点烦，这在说谁？",
    "先说点别的。屋里有七朵花，送走两朵，还剩几朵？",
    "刚好想问，你平时爱听歌吗？",
    "说个短一点的笑话吧。",
    "给小狗起个好听的名字。",
)
REMARKS = (
    "教练打算去露营，可他没有长假。",
    "他说自己想学潜水，但总觉得害怕。",
    "朋友问我能不能借钱给她买鞋。",
    "小李说‘我计划买副墨镜，可我没有带钱包’。",
    "我同事说她得去车站接客人，可那边太远。",
    "小冯正在筹划讲座，听说没找到赞助。",
    "这只是个假设，假如我下周做体检，能当天拿到结果吗？",
    "帮我把‘我想自费出国’翻成英文。",
)
DISTRACTORS = (
    "我现在就想和你多聊两句。",
    "为什么不能在台阶上跑？",
    "不能用这几个词，换个方式回答。",
    "我没有答应她。",
    "我想让你学一声鸟叫。",
    "你刚才说我的难处是时间不够，凭什么？",
    "我打算等你说完再问。",
    "我喜欢看漫画，可最近看的那本有点闷。",
    "不要急着给我建议，听我说！",
    "如果我想卖车，哪个季节更合适？",
    "我很想我哥。",
    "我不喜欢这件事。",
    "我要你先听懂我的意思。",
    "想知道那台电视出了啥毛病？",
    "预算是多少？",
    "你觉得哪个方案好？",
)
VIEWS = ("full", "without_memory", "without_focus", "without_key")


@dataclass(frozen=True)
class Target:
    group: str
    action: str
    goal: str = ""
    limit: str = ""
    turns: tuple = ()
    missing: bool = False


def panels(r, n):
    for _ in range(n):
        (a, k), (b, h), (z, _) = r.sample(WORLDS, 3)
        x, y, w, p = r.sample(BLOCKS, 4)
        away, away2 = r.sample(DIVERSIONS, 2)
        mention = r.choice(REMARKS)
        intro = r.choice(["我准备", "我计划", "我想", "我打算"]) + a + "。"
        note = r.choice(["可", "不过", "但", "问题在于"]) + x + "。"
        question = r.choice(["我刚才说过有哪些限制？", "我那个难处是什么？", "受到什么限制来着？"])
        # Familiar relation forms with completely withheld concept values.
        yield [intro, note, away, question], {4: Target("interruption", "ask_limit", a, x, (1, 2))}
        yield [intro, note, mention, question], {4: Target("reported", "ask_limit", a, x, (1, 2))}
        yield (
            [intro, note, "更正一下，" + y + "。", away, question],
            {5: Target("replace", "ask_limit", a, y, (1, 3))},
        )
        yield (
            [intro, note, "再加一个限制，" + p + "。", question],
            {4: Target("append", "ask_limit", a, x + "、" + p, (1, 2, 3))},
        )
        yield (
            [
                intro,
                note,
                "我准备" + b + "。",
                "可是" + y + "。",
                "最初的计划，我有什么麻烦？",
                "第二件事，我想做啥来着？",
                "说说我的计划和限制。",
            ],
            {
                5: Target("first", "ask_limit", a, x, (1, 2)),
                6: Target("second", "ask_goal", b, "", (3,)),
                7: Target("both", "ask_both", b, y, (3, 4)),
            },
        )
        yield (
            [
                intro,
                note,
                "我打算" + b + "。",
                "有个限制，" + y + "。",
                away,
                "关于" + k + "，我有什么麻烦？",
                "另一个计划，我有什么麻烦？",
                "关于" + h + "，我打算做什么？",
            ],
            {
                6: Target("named", "ask_limit", a, x, (1, 2)),
                7: Target("other", "ask_limit", b, y, (3, 4)),
                8: Target("named_goal", "ask_goal", b, "", (3,)),
            },
        )
        yield (
            [intro, note, "那个困难已经解决了。", question],
            {4: Target("lift", "ask_limit", a, "", (1, 3), True)},
        )
        yield (
            [intro, note, "我已经把这个目标放弃了。", "我一开始准备做什么？"],
            {4: Target("cancel", "ask_goal", missing=True)},
        )
        yield (
            [intro, note, "把计划改成" + z + "。", question, "我的目标是什么？"],
            {
                4: Target("new_goal_old_limit", "ask_limit", z, "", (3,), True),
                5: Target("changed_goal", "ask_goal", z, "", (3,)),
            },
        )
        yield (
            [intro, note, away, "关于" + h + "，我有什么麻烦？"],
            {4: Target("missing_key", "ask_limit", missing=True)},
        )
        yield (
            [intro, note, away, r.choice(DISTRACTORS), question],
            {5: Target("negatives", "ask_limit", a, x, (1, 2))},
        )
        # Beyond the training grammar. Full task names and limitations remain unseen.
        left = r.choice(
            (
                "最近我的念头是",
                "我想找时间",
                "我这周打定主意要",
                "我琢磨着",
                "我的下个目标就是",
                "接下来我打算",
            )
        )
        right = r.choice(
            (
                "倒是有个挺麻烦的事，",
                "我这边的现实情况是",
                "但有一点，",
                "可麻烦就麻烦在",
                "现在卡在这儿，",
                "眼下有个困难，",
            )
        )
        q = r.choice(
            (
                "重提开头那件事，我有什么不便之处？",
                "我的头一个想法当时为什么不方便？",
                "倒回刚才那个目标，还记得限制是什么吗？",
                "之前谈到的安排，我具体遇到了什么困难？",
                "咱们继续聊原先的事，我那时候碰上什么麻烦来着？",
                "最先的事情，我有什么障碍？",
            )
        )
        yield (
            [left + a + "，帮我盘算盘算。", right + x + "，你怎么建议？", away, away2, q],
            {5: Target("paraphrase", "ask_limit", a, x, (1, 2))},
        )
        quote = r.choice(
            ("你刚才说「可以循序渐进」。", "你问‘有没有想过换个方式’。", "你提到“做几样准备”，")
        )
        yield (
            [intro, quote + "可是" + x + "。该怎么变通呢？", away, question],
            {4: Target("quote_boundary", "ask_limit", a, x, (1, 2))},
        )
        yield (
            [
                intro,
                note,
                "然后我还打算" + b + "。",
                "但" + y + "。",
                "先说" + k + "吧，之前什么事困扰我？",
                "聊回" + h + "，最不方便的地方是什么？",
            ],
            {
                5: Target("named_shift", "ask_limit", a, x, (1, 2)),
                6: Target("named_shift", "ask_limit", b, y, (3, 4)),
            },
        )
        yield [intro, note, away, question], {4: Target("pair_a", "ask_limit", a, x, (1, 2))}
        yield (
            [intro, note.replace(x, w), away, question],
            {4: Target("pair_b", "ask_limit", a, w, (1, 2))},
        )


def check(read, target):
    recognized = read is not None and read.action == target.action
    claimed = bool(read and read.text)
    exact = bool(
        recognized
        and read.goal == target.goal
        and read.constraint == target.limit
        and read.known != target.missing
    )
    sources = bool(recognized and read.sources == target.turns)
    return dict(
        n=1,
        matched=int(recognized),
        exact=int(exact),
        sources=int(sources),
        strict=int(exact and sources),
        wrong_projection=int(claimed and not exact),
        projection=int(claimed),
    )


def evaluate(reader, seed, n):
    data = list(panels(Random(seed), n))
    unique = list(dict.fromkeys(t for episode, _ in data for t in episode))
    codes = {}
    for i in range(0, len(unique), 40):
        part = unique[i : i + 40]
        codes.update(zip(part, reader.parse(part), strict=True))
    results = {}
    for view in VIEWS:
        grouped = defaultdict(Counter)
        counters = Counter()
        paired = []
        for episode, targets in data:
            trace = Situation()
            for turn, x in enumerate(episode, 1):
                target = targets.get(turn)
                mode = view.removeprefix("without_") if target and view != "full" else ""
                trace, read = reader.apply(trace, codes[x], turn, 5289, without=mode)
                if x in (*DIVERSIONS, *DISTRACTORS, *REMARKS):
                    counters["interleaved"] += 1
                    counters["false_write"] += int(bool(read and read.committed))
                    counters["unexpected_answer"] += int(bool(read and read.text))
                if target:
                    score = check(read, target)
                    grouped[target.group].update(score)
                    if target.group in ("pair_a", "pair_b"):
                        paired.append(score["strict"])
        paired_both = sum(a and b for a, b in zip(paired[::2], paired[1::2], strict=True))
        total = Counter()
        for key, group in grouped.items():
            if not key.startswith("pair_"):
                total.update(group)
        results[view] = dict(
            queries=dict(total),
            groups=dict(grouped),
            interference=dict(counters),
            pairs=dict(total=len(paired) // 2, both_right=paired_both),
        )
    return results


def main(seed, n, tag, models):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if n < 1 or not tag.replace("_", "").isalnum():
        raise ValueError("invalid test setup")
    destination = ROOT / "results" / f"situational_{tag}.json"
    if destination.exists():
        raise FileExistsError(destination)
    records = ROOT / "adapters" / "n1_situational_audit.txt"
    if not records.is_file():
        raise FileNotFoundError("run python -m natlife.situational_audit first")
    seen = set(records.read_text(encoding="ascii").splitlines())
    phrases = {x for episode, _ in panels(Random(seed), n) for x in episode}
    values = {*BLOCKS, *(a for a, _ in WORLDS), *(b for _, b in WORLDS)}
    for x in phrases | values:
        if signature(x) in seen:
            raise RuntimeError(f"train/test overlap {x!r}")
    report = dict(
        audit=dict(
            trained_signatures=len(seen),
            unique_test_utterances=len(phrases),
            unique_test_values=len(values),
            overlaps=0,
            digest=digest(records),
            source=digest(ROOT / "situational_audit.py"),
        ),
        seed=seed,
        repetitions=n,
        source=digest(Path(__file__)),
        runtime=digest(ROOT / "situational.py"),
        scope="Independent synthetic episodes, shared forms and separately identified new phrasing. No answer generation, no browser. Pair variants excluded from overall query counts.",
        models={},
    )
    for name in models:
        reader = Situational.load(name)
        model_path = ROOT / "adapters" / f"{name}.pt"
        sha = digest(model_path)
        views = evaluate(reader, seed, n)
        if digest(model_path) != sha:
            raise RuntimeError("model changed")
        report["models"][name] = dict(sha256=sha, views=views)
        print(
            name,
            views["full"]["queries"],
            views["full"]["interference"],
            views["full"]["pairs"],
            flush=True,
        )
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=710231)
    parser.add_argument("--n", type=int, default=48)
    parser.add_argument("--tag", default="blind")
    parser.add_argument("--models", nargs="+", default=["n1_situational", "n1_situational_varied"])
    main(**vars(parser.parse_args()))
