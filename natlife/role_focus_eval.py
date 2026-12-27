"""Human-authored probes. This module is never used for inference or supervision."""

from collections import Counter

from .role_description_eval import evaluate as legacy
from .role_entry import RoleEntry

# Same nouns, different semantic arguments. Object denotes a dependent (it
# can also be the agent of a passive construction), never a second identity.
PAIRS = (
    (
        ("陪我演一段，你是一只守着早餐的猫。", "cat", "猫", "早餐"),
        ("陪我演一段，你是一份被猫守着的早餐。", "cast", "早餐", "猫"),
    ),
    (
        ("一起排场戏，你是守在面包旁边的橘猫。", "cat", "橘猫", "面包"),
        ("一起排场戏，你是守在橘猫旁边的面包。", "cast", "面包", "橘猫"),
    ),
    (
        ("这幕你来演在河堤上牵着黑猫的骑士", "knight", "骑士", "黑猫"),
        ("这幕你来演在河堤上牵着骑士的黑猫", "cat", "黑猫", "骑士"),
    ),
    (
        ("要不你扮成替小猫撑伞的坏蛋吧", "villain", "坏蛋", "小猫"),
        ("要不你扮成替坏蛋撑伞的小猫吧", "cat", "小猫", "坏蛋"),
    ),
    (
        ("跟我对场戏，你是个抱着猫咪的调香师。", "cast", "调香师", "猫咪"),
        ("跟我对场戏，你是只抱着调香师的猫咪。", "cat", "猫咪", "调香师"),
    ),
    (
        ("这一回你扮邮差，在桥洞下等那只猫。", "cast", "邮差", "猫"),
        ("这一回你扮猫，在桥洞下等那位邮差。", "cat", "猫", "邮差"),
    ),
    (
        ("我想请你演一个被反派追着的探险家", "cast", "探险家", "反派"),
        ("我想请你演一个被探险家追着的反派", "villain", "反派", "探险家"),
    ),
    (
        ("你来扮演提着灯笼的旅客吧。", "cast", "旅客", "灯笼"),
        ("你来扮演提着旅客的灯笼吧。", "cast", "灯笼", "旅客"),
    ),
)
REFORMULATIONS = (
    ("来即兴一下，你是一只蹲在炉边看着粥的小狸花猫。", "cat", "小狸花猫", "粥"),
    ("我们来演戏吧，你是窝在被子里的小猫咪。", "cat", "小猫咪", ""),
    ("咱俩玩角色扮演，你是个在码头拎行李的水手。", "cast", "水手", "行李"),
    ("设想你是藏在草丛中伺机偷走饼干的反派。", "villain", "反派", "饼干"),
    ("请扮演趴在桌上护住牛奶的小花猫。", "cat", "小花猫", "牛奶"),
    ("劳驾你演一位在车站看管行李箱的列车长。", "cast", "列车长", "行李箱"),
    ("跟我搭个戏吧！你是一只小猫，负责看好餐盘。", "cat", "小猫", "餐盘"),
    ("换你来演那位守在旧城门口的白马骑士吧", "knight", "白马骑士", ""),
    ("跟我演一幕，你是只趴在茶壶旁的猫咪", "cat", "猫咪", ""),
    ("你来演守着信物等我归来的修钟匠吧", "cast", "修钟匠", "信物"),
)
# Avoid inferring a stage entry from an action, quotation, alias or question.
BOUNDARIES = (
    ("陪我坐一会儿，帮忙看着那份早餐。", "noncast"),
    ("请你把早餐端给猫。", "noncast"),
    ("让那只守着鱼干的猫先走吧。", "noncast"),
    ("给门口抱着猫的骑士递一杯水。", "noncast"),
    ("麻烦你给窗台上的猫梳毛。", "noncast"),
    ("请像刚才那只猫一样守好门口。", "noncast"),
    ("你能学小猫叫一声吗？", "noncast"),
    ("猫咪，能把面包叼过来吗？", "noncast"),
    ("我想看看守在餐厅门口的猫。", "noncast"),
    ("演出开始前，帮我照看一下猫。", "noncast"),
    ("不要演那只盯着鱼汤的猫。", "block"),
    ("我没叫你扮站在门口的骑士。", "block"),
    ("我来演一只抱着奶瓶的小猫。", "block"),
    ("她说让你扮演守着帽子的猫。", "block"),
    ("请逐字复述“你是一只抱着花盆的小猫”", "block"),
    ("我不是说过你要扮演一只小猫吗？", "noncast"),
    ("我家的猫叫煎饼。", "noncast"),
    ("以后请叫我米团。", "pass"),
    ("你以后就叫小杏啦。", "pass"),
    ("你演顾星遥吧", "pass"),
    ("好啦，不演了，回到正常聊天吧。", "exit"),
    ("我没让你离开角色啊。", "stay"),
)
STORIES = (
    (
        ("来排练吧，你演一个捧着药箱的兽医，我当店主。", "cast", "兽医", "店主"),
        ("现在你演谁呀", "who", "兽医", "店主"),
        ("换一下角色吧", "swap", "店主", "兽医"),
        ("那我呢", "partner", "店主", "兽医"),
        ("不用演了", "exit", "", ""),
    ),
    (
        ("我演旅人，你扮演一个在屋檐下抱着皮箱的画家", "cast", "画家", "旅人"),
        ("先别出戏", "stay", "画家", "旅人"),
        ("你接下来改演一位捧着雨衣的渔夫。", "cast", "渔夫", ""),
        ("换回之前的角色吧", "previous", "画家", ""),
        ("停止扮演", "exit", "", ""),
    ),
)


def holdout():
    return (
        [row[0] for pair in PAIRS for row in pair]
        + [row[0] for row in REFORMULATIONS + BOUNDARIES]
        + [row[0] for story in STORIES for row in story]
    )


def evaluate(model):
    counts = Counter()
    rows = []

    def add(group, text, ok, expected, observed, fields, line=""):
        counts[group + "_total"] += 1
        counts[group + "_correct"] += int(ok)
        rows.append(
            {
                "group": group,
                "text": text,
                "ok": ok,
                "expected": expected,
                "observed": observed,
                "fields": fields,
                "output": line,
            }
        )

    def probe(row, group):
        text, kind, role, obj = row
        entry, fields = model.parse(text)
        ok = entry.kind == kind and fields.get("role") == role
        if obj:
            counts["dependent_total"] += 1
            counts["dependent_correct"] += int(fields.get("object") == obj)
        add(group, text, ok, [kind, role, obj], entry.kind, fields)
        return ok

    for pair in PAIRS:
        results = [probe(row, "contrast") for row in pair]
        counts["pairs_total"] += 1
        counts["pairs_correct"] += int(all(results))
    for row in REFORMULATIONS:
        probe(row, "paraphrase")
    for text, expected in BOUNDARIES:
        entry, fields = model.parse(text)
        ok = entry.kind in ("pass", "block") if expected == "noncast" else entry.kind == expected
        add("boundary", text, ok, expected, entry.kind, fields)
    for group in STORIES:
        state = None
        complete = True
        for turn, (text, event, actor, peer) in enumerate(group, 1):
            entry, direction = model.scene(text, state, 1, turn, turn % 3)
            if direction:
                state = direction.state
            actual = direction.event if direction else entry.kind
            current = state.actor.role if state else ""
            partner = state.peer.role if state and state.peer else ""
            ok = bool(direction and (actual, current, partner) == (event, actor, peer))
            complete &= ok
            add(
                "turn",
                text,
                ok,
                [event, actor, peer],
                actual,
                {"role": current, "peer": partner},
                direction.text if direction else "",
            )
        counts["stories_total"] += 1
        counts["stories_correct"] += int(complete)
    return {"counts": dict(counts), "rows": rows}


def regression(model):
    return legacy(model, RoleEntry.load("n1_role_entry_intent"))
