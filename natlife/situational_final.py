"""Last held-out set. Older transfer suites are diagnostics only."""

import argparse
import json
from random import Random

import torch

from .concept_train import ROOT
from .continual import digest
from .situational import Situational
from .situational_audit import inventory, signature
from .situational_eval import BLOCKS, WORLDS, Target, panels
from .situational_transfer import (
    OBSTACLES,
    PROJECTS,
    episodes,
    run,
)

TASKS = (
    ("给侄女画肖像", "肖像"),
    ("排练一个小品", "小品"),
    ("搭乘热气球", "热气球"),
    ("为朋友找失物", "失物"),
    ("开垦一小块菜地", "菜地"),
    ("拍摄一部微电影", "微电影"),
    ("去郊区摘草莓", "草莓"),
    ("报考驾校", "驾校"),
    ("试做豆腐脑", "豆腐脑"),
    ("维修收音机", "收音机"),
    ("更换卫生间瓷砖", "瓷砖"),
    ("搭个猫爬架", "猫爬架"),
    ("制作一本画册", "画册"),
    ("种几棵樱桃树", "樱桃树"),
    ("学吹萨克斯", "萨克斯"),
    ("为亲戚选轮椅", "轮椅"),
    ("筹备一场时装秀", "时装秀"),
    ("剪辑一档访谈", "访谈"),
    ("布置一个直播间", "直播间"),
    ("约朋友滑冰", "滑冰"),
)
ISSUES = (
    "不能碰到水",
    "我只能请一天假",
    "有个零件没到货",
    "我没有多余的零钱",
    "我只能坐慢车",
    "风太大了",
    "我最近不能弯腰",
    "小朋友怕黑",
    "地址一直没确定",
    "对方不允许录像",
    "我没法带上大件行李",
    "我晚上需要照顾爷爷",
    "当地交通不方便",
    "现场只允许一个人进去",
    "我没带充电宝",
    "家里不能有太大动静",
    "不方便长时间站立",
    "我不能单独出门",
    "我剩下的钱不够买票",
    "我只有三天时间",
    "车站离我太远了",
    "我搬不动大件物品",
    "我明早要上班",
    "桌面不能被划伤",
)
INTERRUPT = (
    "跟你聊个别的，蜗牛靠什么移动？",
    "你觉得我的猫该叫什么名字？",
    "先放一放，我收到四个包裹，寄走一个，还有几个？",
    "我想随便聊两句，听个笑话。",
    "有没有哪首诗写过春风？",
    "能帮我把‘绿叶’译成英文吗？",
    "我不想让你发表意见，先听我说完。",
    "你替我想一句问候语吧。",
    "顺便算一下，24减去17等于几？",
    "等一下，回答我之前的问题。",
)
SPEECH = (
    "外公说他没带钥匙出门。",
    "朋友说她打算去看球，然而座位全订完了。",
    "室友告诉我他也有个计划，但他没钱。",
    "她原话是‘我准备养猫，可我家没地方’。",
    "假如有人问你‘我打算搬到北方’，你会怎么回答？",
    "有个朋友去度假，他跟我抱怨说当地没信号。",
)


def rows(r, n):
    for _ in range(n):
        (a, k), (b, h), (new, _) = r.sample(TASKS, 3)
        x, y, w, u = r.sample(ISSUES, 4)
        d = r.choice(INTERRUPT)
        report = r.choice(SPEECH)
        intro = r.choice(("我准备", "我想", "我计划", "我打算")) + a + "。"
        note = r.choice(("但是", "可", "不过", "问题在于")) + x + "。"
        ask = r.choice(
            (
                "还记得我的难处在哪儿吗？",
                "我先前有什么麻烦？",
                "那件事情，当时有什么条件限制着我？",
                "我曾提过哪些困难？",
            )
        )
        both = r.choice(
            (
                "讲讲我的目标和遇到的困难。",
                "我提到的打算和限制各是什么呢？",
                "能同时说下我的计划与麻烦吗？",
                "我的计划和困难分别是什么来着呢？",
            )
        )
        goal = r.choice(
            ("你记得我的打算是什么吗？", "刚刚那个目标是什么来着呢？", "我准备去做哪件事来着？")
        )
        yield [intro, note, d, ask], {4: Target("distractor", "ask_limit", a, x, (1, 2))}
        yield [intro, note, report, ask], {4: Target("report", "ask_limit", a, x, (1, 2))}
        yield [intro, note, d, both], {4: Target("joint", "ask_both", a, x, (1, 2))}
        yield (
            [intro, note, "之前那个计划我决定取消了。", goal],
            {4: Target("cancel", "ask_goal", missing=True)},
        )
        yield (
            [intro, note, "我之前那个限制已经解除了。", ask],
            {4: Target("lift", "ask_limit", a, "", (1, 3), True)},
        )
        yield (
            [intro, note, "更正一下，实际是" + y + "。", ask],
            {4: Target("replace", "ask_limit", a, y, (1, 3))},
        )
        yield (
            [intro, note, "而且" + u + "。", ask],
            {4: Target("append", "ask_limit", a, x + "、" + u, (1, 2, 3))},
        )
        yield (
            [intro, note, "把计划改成" + new + "。", ask, goal],
            {
                4: Target("old_limit_gone", "ask_limit", new, "", (3,), True),
                5: Target("changed", "ask_goal", new, "", (3,)),
            },
        )
        yield (
            [
                intro,
                note,
                "我还准备" + b + "。",
                "但" + y + "。",
                "头一个计划，我有什么难处来着？",
                "第二件事，我本来打算干什么？",
                "提到" + k + "这件事，我遇到了什么困难？",
                "剩下那件事，遇到了哪些困难？",
            ],
            {
                5: Target("first", "ask_limit", a, x, (1, 2)),
                6: Target("second", "ask_goal", b, "", (3,)),
                7: Target("named", "ask_limit", a, x, (1, 2)),
                8: Target("other", "ask_limit", b, y, (3, 4)),
            },
        )
        yield (
            [intro, note, "关于" + h + "，我的限制是什么来着？"],
            {3: Target("absent", "ask_limit", missing=True)},
        )
        yield (
            [intro, "你问我‘能详细讲一讲吗’。但" + x + "，这种情况怎么处理？", d, ask],
            {4: Target("quote", "ask_limit", a, x, (1, 2))},
        )
        soft = r.choice(("最近有这么个打算，我想", "这几日我准备", "我盘算着要", "我有个安排，准备"))
        hard = r.choice(("有个不小的麻烦，", "但是问题就在于", "眼下有一点，", "可有个地方不太好办，"))
        original = r.choice(
            (
                "说起开头的安排，我当时哪里不方便来着？",
                "最早的那个任务，我遇到的现实困难是什么呢？",
                "再聊最初那个目标，有什么麻烦来着？",
                "起初我提到的那个打算，困难具体在哪儿呢？",
            )
        )
        yield (
            [soft + a + "，帮忙考虑考虑呗。", hard + x + "。这事咋解决呢？", d, original],
            {4: Target("novel_phrasing", "ask_limit", a, x, (1, 2))},
        )
        yield [intro, note, d, ask], {4: Target("pair_a", "ask_limit", a, x, (1, 2))}
        yield [intro, note.replace(x, w), d, ask], {4: Target("pair_b", "ask_limit", a, w, (1, 2))}


def isolated_run(net, cases):
    # The transfer runner scores the same field protocol. Its incidental-turn
    # vocabulary belongs to the old set; count the fresh distractors separately.
    scores = run(net, cases)
    bank = list(dict.fromkeys(t for sc, _ in cases for t in sc))
    codes = {}
    for idx in range(0, len(bank), 32):
        part = bank[idx : idx + 32]
        codes.update(zip(part, net.parse(part), strict=True))
    incidental = set(INTERRUPT + SPEECH)
    for view, result in scores.items():
        counts = dict(distractor_turns=0, false_writes=0, false_answers=0)
        for sc, targets in cases:
            state = None
            for i, text in enumerate(sc, 1):
                if i >= min(targets):
                    break
                state, read = net.apply(state, codes[text], i, 505)
                if text in incidental:
                    counts["distractor_turns"] += 1
                    counts["false_writes"] += int(bool(read and read.committed))
                    counts["false_answers"] += int(bool(read and read.text))
        result["interference"] = counts
    return scores


def main(tag):
    from .situational_contrast import flexible
    from .situational_joint import BASE, NAME, joint

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not tag.replace("_", "").isalnum():
        raise ValueError(tag)
    path = ROOT / "results" / f"situational_{tag}.json"
    if path.exists():
        raise FileExistsError(path)
    trained = set(
        (ROOT / "adapters" / "n1_situational_audit.txt").read_text(encoding="ascii").splitlines()
    )
    trained.update(inventory(BASE, flexible))
    trained.update(inventory(NAME, joint))
    previous = list(episodes(Random(987276), 48))
    old = {
        *BLOCKS,
        *OBSTACLES,
        *(a for pair in WORLDS + PROJECTS for a in pair),
        *(t for sc, _ in list(panels(Random(710231), 48)) + previous for t in sc),
    }
    forbidden = trained | {signature(x) for x in old}
    seed = 418625
    cases = list(rows(Random(seed), 48))
    phrases = {x for sc, _ in cases for x in sc}
    values = {*ISSUES, *(a for pair in TASKS for a in pair)}
    bad = [x for x in phrases | values if signature(x) in forbidden]
    if bad:
        raise ValueError(f"holdout overlap {bad!r}")
    result = dict(
        seed=seed,
        repetitions=48,
        training_signatures=len(trained),
        unique_utterances=len(phrases),
        unique_values=len(values),
        overlap=0,
        source={
            x: digest(ROOT / x)
            for x in (
                "situational.py",
                "situational_eval.py",
                "situational_transfer.py",
                "situational_net.py",
                "situational_audit.py",
                "situational_final.py",
            )
        },
        scope="Fourth-stage isolated synthetic check. Prior transfer is now a regression check. Pair variants excluded. No browser, no private data, no answer generation.",
        models={},
    )
    print("isolated", len(phrases), len(values), flush=True)
    for name in (BASE, NAME):
        net = Situational.load(name)
        model = ROOT / "adapters" / f"{name}.pt"
        sha = digest(model)
        score = isolated_run(net, cases)
        before = run(net, previous)["full"] if name == NAME else None
        if digest(model) != sha:
            raise ValueError(name)
        result["models"][name] = dict(sha256=sha, holdout=score, regression=before)
        print(
            name,
            score["full"]["total"],
            score["full"]["interference"],
            score["full"]["paired"],
            flush=True,
        )
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="final")
    main(**vars(p.parse_args()))
