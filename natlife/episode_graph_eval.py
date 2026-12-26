"""Evaluate after training. No evaluation strings enter the trainer or reader."""

import hashlib
import json
from collections import Counter
from random import Random

import torch

from .episode_graph import EpisodeGraph, GraphState
from .episode_graph_course import extra_sample, sample
from .episode_graph_reader import MODEL, ROOT

# Each query specifies a value and exact live turn ids. Episode fixtures
# score complete inference, including every event leading up to the query.
HELD_OUT = {
    "correction": (
        ("胡绫将陶哨藏进了青瓷罐",),
        ("青瓷罐被挪到了花圃",),
        ("陶哨现在放在哪里呢", "where", "花圃", (1, 2)),
        ("纠正一下，青瓷罐其实在琴房",),
        ("那陶哨在哪里呀", "where", "琴房", (1, 4)),
    ),
    "four_hops": (
        ("季鸿把铜铃装进了锦缎囊",),
        ("锦缎囊在藤筐里面",),
        ("岑佳手里拿着藤筐",),
        ("她去了观星台",),
        ("现在铜铃在什么地方呀", "where", "观星台", (1, 2, 3, 4)),
        ("那么铜铃归谁保管呢", "holder", "岑佳", (1, 2, 3)),
    ),
    "relay": (
        ("展璐把孔雀翎递给了冯悦",),
        ("她转手把它交给了彭越",),
        ("现在孔雀翎在谁手里呀", "holder", "彭越", (2,)),
        ("那孔雀翎是谁给的呢", "actor", "冯悦", (2,)),
        ("他又转给了黎妍",),
        ("最后孔雀翎在谁那儿", "holder", "黎妍", (5,)),
    ),
    "inverse": (
        ("申屿把水晶砚收进了丝绒袋里",),
        ("丝绒袋里都放了什么东西", "content", "水晶砚", (1,)),
        ("最开始是谁放的水晶砚", "actor", "申屿", (1,)),
        ("水晶砚放进了什么里面呢", "container", "丝绒袋", (1,)),
    ),
    "independent_objects": (
        ("祁双把月牙梳放进了檀木奁",),
        ("麦祯把银簪放进了漆木匣",),
        ("檀木奁搬去了钟楼",),
        ("漆木匣移到了东厢房",),
        ("你记得银簪现在在哪儿吗", "where", "东厢房", (2, 4)),
        ("那么月牙梳如今在哪儿", "where", "钟楼", (1, 3)),
        ("更正一下，檀木奁在戏台",),
        ("请问银簪最终在哪", "where", "东厢房", (2, 4)),
        ("现在月牙梳呢", "where", "戏台", (1, 7)),
    ),
    "short_mentions": (
        ("沈涟把陶碟放入藤编篓",),
        ("藤编篓现在在客栈",),
        ("那只碟子放在哪儿了", "where", "客栈", (1, 2)),
    ),
    "transfer_supersedes_place": (
        ("珐琅胸针装在樟木柜里",),
        ("樟木柜搬到了花店",),
        ("罗夏把珐琅胸针转交给了贺芃",),
        ("贺芃去了博物馆",),
        ("所以珐琅胸针现在在哪里啊", "where", "博物馆", (3, 4)),
        ("那谁把珐琅胸针交给贺芃的", "actor", "罗夏", (3,)),
    ),
}
NOVEL_OBJECTS = "陶哨 铜铃 孔雀翎 水晶砚 月牙梳 银簪 陶碟 珐琅胸针".split()
DISTRACTORS = {
    "indirect": (
        "没准水晶砚已经在戏台了",
        "邻居告诉我，水晶砚在天台",
        "据说水晶砚在东厢房",
        "假如丝绒袋在天台的话",
        "谁能保证水晶砚在书斋",
        "他说，水晶砚挪到了浴室",
        "我可没说水晶砚在阁楼",
        "据传贺芃把水晶砚交给了冯悦",
        "我不清楚丝绒袋是不是在天台",
    ),
    "non_assertion": (
        "能把水晶砚交给胡绫吗",
        "求你把水晶砚藏进木柜里",
        "不许把水晶砚交给贺芃",
        "水晶砚在天台吗",
        "那水晶砚是在浴室还是在戏台",
        "把‘水晶砚在阁楼’译成日语",
        "重复一遍‘水晶砚在学堂’",
        "水晶砚在哪可以买得到",
        "水晶砚为什么这么贵啊",
        "讲一篇水晶砚在学堂的故事",
        "我打算把丝绒袋拿到阳光房去",
        "别再提水晶砚在哪了",
    ),
    "topic_change": (
        "换个话题吧，周末去哪玩",
        "朋友闹矛盾了怎么办",
        "你觉得下周会不会下雪",
        "咱们聊一下旅行预算",
        "我最近压力有点大",
        "给我解释一下量子纠缠",
        "大家好呀",
        "你知道我想聊什么吗",
        "声音怎么这么小",
        "你最喜欢什么游戏呀",
        "这句话能不能再说一遍",
        "给我推荐一本短篇小说",
        "你还记不记得我养的宠物",
        "在想一个老朋友",
        "故事的主角最后去了哪里",
        "你愿意当小熊吗",
        "可以帮我改个名字吗",
    ),
}


# Authored after both courses were frozen. None of these examples are
# tuning fixtures. The earlier suite remains separately marked development.
FRESH = {
    "move": (
        ("石岚将折扇放进了雕花匣里",),
        ("雕花匣被搬到了裁缝铺",),
        ("那把折扇现在在哪里呢", "where", "裁缝铺", (1, 2)),
        ("我弄错了，雕花匣其实在杂货铺",),
        ("你知道折扇到哪儿了吗", "where", "杂货铺", (1, 4)),
        ("折扇是装在哪儿的呀", "container", "雕花匣", (1,)),
    ),
    "nested": (
        ("蒋璇把白玉玦藏进了荷包",),
        ("荷包装在漆皮挎包里",),
        ("顾诚带着漆皮挎包",),
        ("他去了水族馆",),
        ("现在白玉玦在什么位置呀", "where", "水族馆", (1, 2, 3, 4)),
        ("那块白玉玦在谁手上", "holder", "顾诚", (1, 2, 3)),
    ),
    "roles": (
        ("武敏把班徽交给了吴楚",),
        ("他接着把它交给了苏茜",),
        ("所以班徽现在谁拿着", "holder", "苏茜", (2,)),
        ("那班徽是谁转交的呢", "actor", "吴楚", (2,)),
        ("她又递给了古杉",),
        ("那枚班徽给了谁呀", "holder", "古杉", (5,)),
    ),
    "inverse": (
        ("顾菲将花名册装入防水袋",),
        ("现在防水袋里面装的是什么", "content", "花名册", (1,)),
        ("谁把花名册放进了防水袋呀", "actor", "顾菲", (1,)),
        ("花名册是装在什么里面的呀", "container", "防水袋", (1,)),
    ),
    "parallel": (
        ("陶笛就在花梨柜里面",),
        ("花梨柜搬到了排练厅",),
        ("徐景把海螺放进了蓝绒包",),
        ("蓝绒包给了刘易",),
        ("刘易去了温室",),
        ("那枚海螺在哪儿呢", "where", "温室", (3, 4, 5)),
        ("你还记得陶笛放在哪儿了吗", "where", "排练厅", (1, 2)),
    ),
    "abbreviated": (
        ("于秋把白瓷碗放在了灶台",),
        ("这只碗放在哪儿来着", "where", "灶台", (1,)),
    ),
}
FRESH_OBJECTS = "折扇 白玉玦 班徽 花名册 陶笛 海螺 白瓷碗".split()
FRESH_NEGATIVES = {
    "indirect": (
        "听说陶笛已经搬到了花园",
        "听人讲陶笛去了水族馆",
        "我猜陶笛在公寓",
        "假如陶笛被放进了手提包会怎样",
        "真有人说陶笛在画室吗",
        "传闻徐景把陶笛递给了于秋",
        "我并不确定花梨柜在餐厅",
        "要是陶笛还在温室呢",
    ),
    "non_assertion": (
        "拜托把陶笛送到客栈",
        "能不能把陶笛还给于秋",
        "请帮忙把陶笛放进绒包",
        "不要把花梨柜搬去南门",
        "陶笛在花园里吗",
        "陶笛是哪儿生产的",
        "说一下‘陶笛在店铺’这句话的意思",
        "你认为陶笛放哪里更好",
    ),
    "topic_change": (
        "那换个话题聊音乐吧",
        "你认为写作有意思吗",
        "我的耳机突然没声音了",
        "你平常会写日记吗",
        "你心情好不好",
        "帮我挑一份小礼物",
        "说个有意思的谜语",
        "最近怎么总失眠",
        "我在等一个老同学",
        "我刚才是不是提过花梨柜",
        "给我讲一讲陶笛的历史",
        "陶笛适合初学者吗",
    ),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def corpus_audit(record):
    examples = {row[0] for rows in FRESH.values() for row in rows}
    examples.update(sentence for rows in FRESH_NEGATIVES.values() for sentence in rows)
    seen, noun_hits = set(), set()
    params = record["training"]
    for draw, prefix, key in ((sample, "", "corpus_sha256"), (extra_sample, "extra_", "extra_sha256")):
        digest = hashlib.sha256()
        rng = Random(params[prefix + "seed"])
        for _ in range(params[prefix + "examples"]):
            ex = draw(rng)
            digest.update((repr(ex) + "\n").encode("utf-8"))
            if ex.text in examples:
                seen.add(ex.text)
            noun_hits.update(noun for noun in FRESH_OBJECTS if noun in ex.text)
        if digest.hexdigest() != record[key]:
            raise ValueError("training generator and checkpoint corpus do not agree")
    return dict(
        corpus_sha256=record["corpus_sha256"],
        extra_sha256=record["extra_sha256"],
        held_out_distinct_inputs=len(examples),
        exact_training_overlap=sorted(seen),
        object_count=len(FRESH_OBJECTS),
        object_training_overlap=sorted(noun_hits),
    )


def suite(graph, episodes, distractors, seed_rows):
    passed, total, errors = Counter(), Counter(), []

    def score(category, ok, **details):
        total[category] += 1
        if ok:
            passed[category] += 1
        else:
            errors.append(dict(category=category, **details))

    for group, rows in episodes.items():
        state = GraphState()
        for turn, row in enumerate(rows, 1):
            state, answer = graph.step(state, row[0], source="fixture", turn_id=turn)
            if len(row) == 1:
                written = state.episode("fixture").live
                ok = bool(written and written[-1].turn_id == turn and answer is None)
                score("write_accepted", ok, group=group, text=row[0])
                continue
            actual = None
            if answer:
                actual = (answer.relation, answer.value, tuple(e.turn_id for e in answer.evidence))
            scoped = answer and all(e.source == "fixture" for e in answer.evidence)
            score(
                "query_" + row[1],
                scoped and row[1:] == actual,
                group=group,
                text=row[0],
                expected=row[1:],
                actual=actual,
            )

    seed = GraphState()
    setup_misses = []
    for text in seed_rows[:2]:
        state, _ = graph.step(seed, text)
        if state.episode().live == seed.episode().live:
            setup_misses.append(text)
            state, _ = graph.step(seed, text + "。")
        seed = state
    proof = graph.step(seed, seed_rows[2])[1]
    if proof is None or proof.value != "琴房":
        raise AssertionError("distractors require an established two-hop fact")
    for group, rows in distractors.items():
        for text in rows:
            state, answer = graph.step(seed, text)
            changed = (
                state.episode().live != seed.episode().live
                or state.episode().history != seed.episode().history
            )
            score(
                "negative_" + group,
                answer is None and not changed,
                text=text,
                unexpected_write=changed,
                unexpected_answer=answer.value if answer else None,
            )

    return {
        "metrics": {k: {"pass": passed[k], "fail": n - passed[k], "total": n} for k, n in total.items()},
        "failures": errors,
        "setup_retried_with_punctuation": setup_misses,
        "pass": sum(passed.values()),
        "total": sum(total.values()),
    }


def evaluate():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    graph = EpisodeGraph.load()
    record = torch.load(MODEL, map_location="cpu", weights_only=True)
    files = sorted(ROOT.glob("episode_graph*.py")) + [
        ROOT.parent / "tests" / "test_episode_graph.py",
        ROOT / "quantity_net.py",
    ]
    report = {
        "checkpoint": str(MODEL.relative_to(ROOT.parent).as_posix()),
        "checkpoint_sha256": sha(MODEL),
        "checkpoint_bytes": MODEL.stat().st_size,
        "code_sha256": {p.relative_to(ROOT.parent).as_posix(): sha(p) for p in files},
        "training": record["training"],
        "audit": corpus_audit(record),
        "threshold": graph.threshold,
        "development": suite(
            graph, HELD_OUT, DISTRACTORS, ("季鸿把水晶砚放进丝绒袋", "丝绒袋在琴房", "水晶砚在哪")
        ),
        "independent": suite(
            graph, FRESH, FRESH_NEGATIVES, ("石岚把陶笛放进花梨柜", "花梨柜在琴房", "陶笛在哪")
        ),
        "protocol": "Synthetic utterances. Query success requires exact value, relation, ordered evidence ids and source. A negative requires both no reply and unchanged live and archived edges.",
    }
    destination = ROOT / "results" / "episode_graph_eval.json"
    content = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if destination.exists():
        existing = json.loads(destination.read_text("utf-8"))
        if existing != report:
            raise ValueError("Existing evidence differs. Use a separate report for a new experiment.")
    else:
        with destination.open("x", encoding="utf8", newline="\n") as out:
            out.write(content)
    print(report["audit"])
    for group in ("development", "independent"):
        scores = report[group]
        print(group, scores["pass"], scores["total"], scores["failures"])


if __name__ == "__main__":
    evaluate()
