"""Follow-up probes and delivered source spans, never training targets."""

from collections import Counter
from unicodedata import normalize

CASES = (
    ("？", "doubt"),
    ("?", "doubt"),
    ("？？", "doubt"),
    ("嗯？", "doubt"),
    ("啊？", "doubt"),
    ("什么意思呀？", "doubt"),
    ("干嘛这么问？", "doubt"),
    ("你刚那句话什么意思", "doubt"),
    ("你这是在问我吗", "doubt"),
    ("你干嘛这么说啊？", "doubt"),
    ("我在说我自己，你刚刚问了什么？", "readback"),
    ("你上句问我什么来着？", "readback"),
    ("你刚才是怎么问我的？", "readback"),
    ("没看清，刚才问的啥呀？", "readback"),
    ("我不是这个意思", "repair"),
    ("完全听反了。", "repair"),
    ("你没听对。", "repair"),
    ("不，我没说我心情差。", "repair"),
    ("别把我的话理解反了", "repair"),
    ("能安慰安慰我吗？", "comfort"),
    ("抱抱我好不好", "comfort"),
    ("想让你陪我一会儿。", "comfort"),
    ("别急着给意见，只想跟你说说", "listen"),
    ("先别分析，听我讲吧。", "listen"),
    ("不用出主意了", "listen"),
    ("你先听我说，别急着想办法", "listen"),
    ("现在我需要点儿建议。", "advice"),
    ("那我能做些什么呢？", "advice"),
    ("我不是不想听建议", "advice"),
    ("别聊这个了，说点别的", "switch"),
    ("行了，换个话题吧。", "switch"),
    ("不提心情了，来演个小猫吧", "switch"),
    ("她问我今天怎么了", "pass"),
    ("我说的是他。", "pass"),
    ("她说她不需要建议", "pass"),
    ("我今天情绪不太对", "pass"),
    ("我现在好多了。", "pass"),
    ("没事啦", "pass"),
    ("你喜欢吃什么？", "pass"),
    ("我刚刚说了什么事情？", "pass"),
    ("请复述我刚才说的话", "pass"),
    ("我想先把这事说完，你再回答。", "pass"),
    ("我没说你理解错了。", "pass"),
    ("你说得没错", "pass"),
    ("你有想问的就问吧", "pass"),
    ("我来问你一个问题", "pass"),
    ("我想听首歌", "pass"),
    ("哦", "pass"),
    ("不演了", "pass"),
    ("你觉得她为什么不想听劝？", "pass"),
    ("……", "pass"),
    ("没事，我去吃饭了", "pass"),
)
SOURCES = (
    ("听起来你心里挺不好受的。想从哪儿说起？", "想从哪儿说起？"),
    ("嗯，听到了。你更希望我做点什么呢？", "你更希望我做点什么呢？"),
    ("你要不要让我陪你坐一会儿？", "你要不要让我陪你坐一会儿？"),
    ("难受的时候可以不用说话。想让我陪着吗？", "想让我陪着吗？"),
    ("你愿不愿意说说发生了什么？我在。", "你愿不愿意说说发生了什么？"),
    ("你今天一个人撑着，是不是特别累？", "你今天一个人撑着，是不是特别累？"),
    ("这几天辛苦啦，你可以慢慢说。", ""),
    ("我在。", ""),
    ("我会听你说完。", ""),
    ("他说的是“到底发生什么了？”", ""),
    ("我刚才回你「想从哪儿说起？」。", ""),
    ("嗯，别勉强自己。", ""),
)


def key(text):
    text = normalize("NFKC", text).casefold()
    lexical = "".join(ch for ch in text if ch.isalnum())
    return lexical or "".join(text.split())


def excluded():
    return {key(t) for t, _ in (*CASES, *SOURCES)} | {key(t) for _, t in SOURCES if t}


def evaluate(net):
    rows, counts = [], Counter()
    for text, expected in CASES:
        read = net.read(text)
        actual = read.move if read.score >= 0.94 else "pass"
        ok = actual == expected
        counts[expected + "_total"] += 1
        counts[expected + "_ok"] += int(ok)
        rows.append(
            dict(
                text=text,
                expected=expected,
                actual=actual,
                raw=read.move,
                score=round(read.score, 5),
                ok=ok,
            )
        )
    for text, expected in SOURCES:
        read = net.read(text, source=True)
        actual = "".join(map(chr, read.span)) if read.score >= 0.94 else ""
        ok = actual == expected
        counts["span_total"] += 1
        counts["span_ok"] += int(ok)
        rows.append(
            dict(
                text=text,
                expected=expected,
                actual=actual,
                raw=read.move,
                score=round(read.score, 5),
                ok=ok,
            )
        )
    return dict(rows=rows, counts=dict(counts), total=len(rows), ok=sum(r["ok"] for r in rows))
