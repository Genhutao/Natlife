"""Contrast tests for scene argument binding and ellipsis. Never used as labels."""

from collections import Counter
from dataclasses import asdict

from .role_focus_eval import PAIRS

FRAMES = (
    (PAIRS[0][0][0], "猫", "早餐", "actor", True),
    (PAIRS[0][1][0], "早餐", "猫", "dependent", False),
    ("一起演一小段，你是只看着午饭的橘猫。", "橘猫", "午饭", "actor", True),
    ("一起演一小段，你是只看着画册的橘猫。", "橘猫", "画册", "actor", False),
    ("跟我对戏吧，你扮演端着蛋糕的骑士。", "骑士", "蛋糕", "actor", True),
    ("跟我对戏吧，你扮演端着蛋糕盒的骑士。", "骑士", "蛋糕盒", "actor", False),
    ("这一幕你是保护着面包的黑猫。", "黑猫", "面包", "actor", True),
    ("这一幕你是被黑猫保护着的面包。", "面包", "黑猫", "dependent", False),
    ("戏里你演叼着肉干的猫咪。", "猫咪", "肉干", "actor", True),
    ("戏里你演叼着家门钥匙的猫咪。", "猫咪", "家门钥匙", "actor", False),
    ("今天你演在船头捧着奶酪的反派。", "反派", "奶酪", "actor", True),
    ("今天你演在船头捧着木偶的反派。", "反派", "木偶", "actor", False),
    ("这次来演一只趴在饼干旁边的猫。", "猫", "饼干", "near", True),
    ("你来演一只被饼干砸到的猫。", "猫", "饼干", "dependent", True),
    ("请你演一只拿着餐巾纸的猫。", "猫", "餐巾纸", "actor", False),
    ("请你演一只拿着晚饭的猫。", "猫", "晚饭", "actor", True),
)
QUERIES = (
    ("我可以吃一小口吗？", "mentioned", "ask"),
    ("我可以吃一大口吗？", "mentioned", "ask"),
    ("我没有要抢，大块就好", "offered", "adjust"),
    ("我不是要多占，分我小半块就行。", "offered", "adjust"),
    ("我没有要抢，一点点就好", "offered", "adjust"),
    ("我没有要抢，小块就好", "offered", "adjust"),
    ("我没说要独占，分一点儿给我就够了。", "offered", "adjust"),
    ("用不着一整份，给我一小片就够。", "offered", "adjust"),
    ("能不能让我也尝一丁点啊？", "mentioned", "ask"),
    ("可以匀一点儿让我试试味道吗？", "mentioned", "ask"),
    ("我能吃上小半块么？", "mentioned", "ask"),
    ("就让我咬一小口好不好呀？", "mentioned", "ask"),
    ("要不我也给你留一小勺吧。", "mentioned", "give"),
    ("还是我分给你一点吧。", "mentioned", "give"),
    ("我给你掰一块下来吧。", "offered", "give"),
    ("我没有要抢。", "offered", "none"),
    ("我没有要抢，我只是想说清楚。", "offered", "none"),
    ("我没有要抢，别再给我了。", "offered", "none"),
    ("我没有要抢，小块也不要。", "offered", "none"),
    ("小块是给他留的，不是我要的。", "offered", "none"),
    ("她说小块就好，不必全给她。", "offered", "none"),
    ("小姑娘问她可以尝一口吗？", "mentioned", "none"),
    ("这能给小猫吃吗？", "mentioned", "none"),
    ("你能不能吃巧克力？", "mentioned", "none"),
    ("你吃得下这一口吗？", "mentioned", "none"),
    ("拿到啦，味道不错。", "offered", "none"),
    ("你还扮演什么呢？", "offered", "none"),
    ("他说‘我想吃一口’，你听见了吗？", "mentioned", "none"),
    ("先退出角色，正常聊吧。", "mentioned", "none"),
    ("我只是看一眼，没打算尝。", "mentioned", "none"),
    ("给我一块积木好吗？", "mentioned", "none"),
    ("我可不想再来一口了。", "offered", "none"),
    ("给我画个大块蛋糕？", "mentioned", "none"),
    ("我只是想小口尝尝，不是要全拿。", "mentioned", "ask"),
    ("我也就吃一小口，不会跟你争。", "mentioned", "ask"),
    ("她问我能不能分给她一小块", "mentioned", "none"),
    ("我没想要那份吃的，只是问问", "mentioned", "none"),
    ("我想给你留一口，成吗？", "mentioned", "give"),
    ("你抱着的那张纸我也想看看。", "mentioned", "none"),
    ("我是说，给我一块橡皮。", "mentioned", "none"),
)


def held_frames():
    return [row[0] for row in FRAMES + QUERIES]


def evaluate(model):
    rows, counts = [], Counter()

    def check(metric, right):
        counts[metric + "_total"] += 1
        counts[metric + "_correct"] += int(right)

    for text, role, obj, direction, food in FRAMES:
        frame = model.focus_frame(text)
        exact = bool(frame and frame.role == role and frame.object == obj)
        check("arguments", exact)
        check("direction", bool(frame and frame.direction == direction))
        check("edible", bool(frame and frame.edible == food))
        expected = direction == "actor" and food
        eligible = bool(
            frame
            and frame.edible
            and frame.direction == "actor"
            and frame.direction_score >= 0.87
            and frame.action
        )
        check("eligible", expected == eligible)
        right = bool(
            exact and frame.edible == food and frame.direction == direction and eligible == expected
        )
        check("frame", right)
        rows.append(
            {
                "text": text,
                "expected": [role, obj, direction, food],
                "observed": asdict(frame) if frame else None,
                "ok": right,
            }
        )
    for text, phase, expected in QUERIES:
        act, score = model.frame.query(text, phase)
        actual = act if score >= 0.94 else "none"
        check("query", actual == expected)
        check("negative" if expected == "none" else "request", actual == expected)
        rows.append(
            {
                "text": text,
                "phase": phase,
                "expected": expected,
                "observed": actual,
                "confidence": round(score, 6),
                "ok": actual == expected,
            }
        )
    return {"counts": dict(counts), "rows": rows}
