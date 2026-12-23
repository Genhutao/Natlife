"""Independent planning checks. These utterances are not a training source.

Run this file with pytest for the state invariants. To also see exact transfer
counts, use python -B -m pytest -q -s -p no:cacheprovider tests/test_practical.py
on a machine with the optional local checkpoint.
"""

import unittest
from dataclasses import astuple, replace
from types import SimpleNamespace

import torch

from natlife.practical_model import (
    DOMAINS,
    LIMITS,
    MAX_AGE,
    WEIGHTS,
    Evidence,
    Practical,
    Reading,
    State,
    Topic,
)

# Gold spans are substrings in the original turn, including pronouns and modal
# verbs. No normalization, fuzzy score, or runtime-generated expected answers.
PLANS = (
    (
        "我想在门口拍一组照片，可惜这几天天气特别糟糕。",
        "在门口拍一组照片",
        "这几天天气特别糟糕",
        "weather",
    ),
    ("我打算自学口琴，但是怕吵到同屋的人。", "自学口琴", "怕吵到同屋的人", "quiet"),
    (
        "我想给弟弟买双球鞋，可我最多只能出八十块钱。",
        "给弟弟买双球鞋",
        "我最多只能出八十块钱",
        "cost",
    ),
    (
        "我最近想整理一下旧杂志，可是我实在没什么体力。",
        "整理一下旧杂志",
        "我实在没什么体力",
        "energy",
    ),
    (
        "我要赶个演讲稿，但我一会儿就要去开会。",
        "赶个演讲稿",
        "我一会儿就要去开会",
        "time",
    ),
    (
        "想学两道家常菜，不过家里连炒锅都没有。",
        "学两道家常菜",
        "家里连炒锅都没有",
        "equipment",
    ),
    (
        "我准备把箱子运回宿舍，就是我一个人扛不动。",
        "把箱子运回宿舍",
        "我一个人扛不动",
        "weight",
    ),
    (
        "我想趁假期去古镇逛一趟，但我不喜欢人多的场合。",
        "趁假期去古镇逛一趟",
        "我不喜欢人多的场合",
        "privacy",
    ),
    ("这周末打算在屋里练舞，麻烦的是家里太窄了。", "在屋里练舞", "家里太窄了", "space"),
    (
        "我想买个新书架，可是预算只有一百二十元。",
        "买个新书架",
        "预算只有一百二十元",
        "cost",
    ),
    (
        "我想去市里逛书店，问题是我现在没法出门。",
        "去市里逛书店",
        "我现在没法出门",
        "access",
    ),
    ("我想做点面食，但是不想忙活得太复杂。", "做点面食", "不想忙活得太复杂", "ease"),
    (
        "我准备参加朗诵比赛，但是以前完全没上过台。",
        "参加朗诵比赛",
        "以前完全没上过台",
        "anxiety",
    ),
    ("我想复习一遍错题，可是我很容易分神。", "复习一遍错题", "我很容易分神", "focus"),
    ("我打算做个水果派，但不能放太多糖。", "做个水果派", "不能放太多糖", "food"),
    (
        "我准备约老同学见面，麻烦的是我的工作时间老在变。",
        "约老同学见面",
        "我的工作时间老在变",
        "schedule",
    ),
)
ADDITIONS = (
    ("还有个现实问题，我只剩下八分钟。", "我只剩下八分钟", "time"),
    ("不过不能让隔壁听到太大的声音。", "不能让隔壁听到太大的声音", "quiet"),
    ("我还担心明儿会有雨。", "明儿会有雨", "weather"),
    ("对了，我这儿连张空桌子都没有。", "我这儿连张空桌子都没有", "space"),
    ("另外我这次不能花超过六十块。", "我这次不能花超过六十块", "cost"),
    ("还有，我最近实在提不起精神。", "我最近实在提不起精神", "energy"),
    ("我暂时用不了电脑。", "我暂时用不了电脑", "equipment"),
    ("忘了讲了，我没法走那么远。", "我没法走那么远", "access"),
    ("还有就是我不敢在陌生人前面露脸。", "我不敢在陌生人前面露脸", "privacy"),
    ("可是我手上还拎着两个大包。", "我手上还拎着两个大包", "weight"),
)
QUESTION = (
    "我提过哪些地方不方便呀？",
    "你还记不记得我当时在顾虑些什么？",
    "刚刚说的难办之处指什么？",
    "刚才让我犯愁的点是哪个？",
    "还记得我有什么现实限制不？",
    "我前边说的那个麻烦是啥来着？",
    "你记不记得我说哪儿不方便了？",
    "之前有啥条件需要顾及？",
    "刚才说这事最难的是哪一点？",
    "我刚才说我有什么不便来着？",
)
CHANGE = (
    ("我更正一下，只有九分钟。", "replace"),
    ("不是没时间，我是怕太吵。", "replace"),
    ("上面的时间限制取消吧。", "drop"),
    ("时间那一项不用管了。", "drop"),
    ("现在时间绰绰有余了。", "drop"),
    ("前面讲的条件统统取消吧。", "clear"),
    ("这个打算我决定放弃了。", "cancel"),
    ("我最初遇到什么难处了？", "original"),
    ("那你看怎么安排才好？", "advise"),
    ("这种情况下应该先做哪一步？", "advise"),
)
UNRELATED = (
    "我刚才把车票塞哪里来着？",
    "你刚才说的人名是什么呀？",
    "我当时跟你说的第一句话是什么？",
    "她之前提到的难处是啥？",
    "你刚才究竟担心啥呢？",
    "刚才你说谁有困难了？",
    "他根本没担心这个。",
    "我这会不方便回你，等会再说。",
    "暂时不想听解决方案，陪我安静一会儿。",
    "我有些失落，你先听听好吗？",
    "我只是怕她生我的气。",
    "我想念老家的小狗。",
    "又下雨了，心里好闷。",
    "什么是预算管理？",
    "我想知道太阳为什么会发光。",
    "你猜我最爱吃哪种水果？",
    "我把雨伞挂在厨房门口了。",
    "我们先说说月亮吧。",
    "诶能说个谜语给我猜吗？",
    "你叫什么来着？",
    "你上次读的书是哪本？",
    "请扮演一个很爱唱歌的画家。",
    "前天晚上我一个人在家画了几笔。",
    "我真的没有说过怕花钱。",
    "我室友想学吹笛子，但他怕被邻居投诉。",
    "阿林说想买个新包，他没那么多预算。",
    "请把‘预算不够’翻译成西班牙语。",
    "你知不知道怎么算旅行时间？",
    "刚刚我在问你有没有空啊。",
    "我不想别人替我安排生活。",
    "我想聊聊和家人相处的事。",
    "之前我们聊的是谁呀？",
)


def anchor():
    topic = Topic(
        goal=Evidence(tuple(map(ord, "学书法")), 1, 0, DOMAINS.index("study")),
        limits=(Evidence(tuple(map(ord, "时间有限")), 2, 0, LIMITS.index("time")),),
        updated=2,
    )
    return State((replace(topic, first=topic.limits[0]),), 2, 1)


def audit(model):
    """Regression diagnostics. The weights were trained without these examples."""
    group = {}
    misses = {}

    def mark(name, passed, text):
        count = group.setdefault(name, [0, 0])
        count[1] += 1
        count[0] += int(passed)
        if not passed:
            misses.setdefault(name, []).append(text)

    for text, goal, issue, kind in PLANS:
        _, reply = model.step(None, text, 1)
        ok = bool(reply and reply.intent == "plan" and reply.limits)
        mark("plan", ok, text)
        exact = ok and (reply.goal.value(), reply.limits[-1].value()) == (goal, issue)
        mark("both_spans_exact", exact, text)
        mark("plan_type", ok and LIMITS[reply.limits[-1].code] == kind, text)
    for text, issue, kind in ADDITIONS:
        _, reply = model.step(anchor(), text, 3)
        ok = bool(reply and reply.intent == "append" and reply.limits)
        mark("append", ok, text)
        mark("added_span_exact", ok and reply.limits[-1].value() == issue, text)
        mark("added_type", ok and LIMITS[reply.limits[-1].code] == kind, text)
    for text in QUESTION:
        _, reply = model.step(replace(anchor(), active=0), text, 4)
        mark(
            "recall_after_switch",
            bool(
                reply
                and reply.intent == "recall"
                and reply.limits == anchor().topics[0].limits
                and reply.action == "none"
            ),
            text,
        )
    for text, required in CHANGE:
        state, reply = model.step(anchor(), text, 3)
        correct = (
            bool(reply and reply.intent == required)
            if required != "cancel"
            else state is None
        )
        mark("change_or_ask", correct, text)
    for text in UNRELATED:
        state, reply = model.step(anchor(), text, 3)
        mark("active_declined", reply is None, text)
        mark(
            "active_content_preserved",
            bool(state and state.topics == anchor().topics),
            text,
        )
        _, standalone = model.step(None, text, 1)
        mark("standalone_declined", standalone is None, text)
    return group, misses


def event(text, intent, goal="", issue="", domain="none", mode="none", target="none"):
    def locate(value):
        start = text.index(value)
        return start, start + len(value)

    return Reading(
        intent, domain, mode, target, locate(goal), locate(issue), (1.0,) * 6
    )


def transition(previous, turn, text, intent, **kwargs):
    reading = event(text, intent, **kwargs)
    # Stub the perception and articulation layers only. State tests have no
    # dependency on local weights, and never teach the reader these utterances.
    model = Practical(
        SimpleNamespace(parse=lambda _: [reading], supports_append=lambda _: 1.0),
        lambda *_: torch.tensor([[1.0]]),
        SimpleNamespace(spell=lambda _: "@/#"),
        ("noop",),
    )
    return model.step(previous, text, turn)


def numeric(value):
    return (
        value is None
        or type(value) is int
        or (isinstance(value, tuple) and all(numeric(x) for x in value))
    )


class TestPracticalState(unittest.TestCase):
    def test_revision_on_earlier_dimension_and_explicit_removal(self):
        state, _ = transition(
            anchor(), 3, "另有经费约束", "append", issue="经费约束", mode="cost"
        )
        revised, output = transition(
            state, 4, "修订为三分钟", "replace", issue="三分钟", mode="time"
        )
        self.assertTrue(numeric(astuple(revised)))
        self.assertEqual([x.value() for x in output.limits], ["经费约束", "三分钟"])
        self.assertEqual(output.sources, (1, 3, 4))
        self.assertEqual(output.report()["constraint_spans"], [(3, 2, 6), (4, 3, 6)])
        self.assertEqual([x.turn for x in state.topics[0].limits], [2, 3])
        revised, output = transition(revised, 5, "撤回一个条件", "drop", target="cost")
        self.assertEqual(output.sources, (1, 4, 5))
        revised, output = transition(revised, 6, "换题", "pass")
        self.assertIsNone(output)
        revised, output = transition(revised, 7, "记得最早的要求吗", "original")
        self.assertEqual(output.limits, anchor().topics[0].limits)
        self.assertEqual(output.sources, (1, 2, 7))
        _, output = transition(revised, 8, "当前还有哪些要求", "recall")
        self.assertEqual([x.value() for x in output.limits], ["三分钟"])
        self.assertEqual(output.sources, (1, 4, 5, 8))

    def test_switch_dormancy_and_expiration(self):
        paused, _ = transition(anchor(), 3, "别的问题", "pass")
        self.assertFalse(paused.active)
        paused, output = transition(
            paused, 4, "说一件无关的事", "append", issue="无关的事", mode="other"
        )
        self.assertIsNone(output)
        self.assertEqual(paused.topics, anchor().topics)
        state, output = transition(paused, 5, "上次的限制", "recall")
        self.assertEqual(output.sources, (1, 2, 5))
        self.assertTrue(state.active)
        expired, output = transition(state, 6 + MAX_AGE, "继续", "recall")
        self.assertIsNone(expired)
        self.assertIsNone(output)

    def test_exact_copy_and_no_recursive_expansion(self):
        text = "准备搭个🌵展示架，缺@#胶布"
        state, reply = transition(
            None,
            1,
            text,
            "plan",
            goal="搭个🌵展示架",
            domain="make",
            mode="equipment",
            issue="缺@#胶布",
        )
        self.assertEqual(reply.text, "搭个🌵展示架/缺@#胶布")
        self.assertEqual(reply.sources, (1,))
        self.assertEqual(reply.goal.address(), (1, 2, 8))
        self.assertEqual(reply.limits[0].address(), (1, 9, 14))
        ignored, _ = transition(state, 2, "问别的", "pass")
        self.assertEqual(ignored.topics, state.topics)
        self.assertTrue(numeric(astuple(ignored)))

    def test_two_goals_recall_cancellation_and_clear(self):
        state, reply = transition(
            anchor(), 3, "准备看舞台剧", "mention", goal="看舞台剧", domain="travel"
        )
        self.assertIsNone(reply)
        state, reply = transition(
            state, 4, "没买到票", "append", issue="没买到票", mode="other"
        )
        self.assertEqual(reply.sources, (3, 4))
        state, reply = transition(
            state, 5, "书法的事呢", "recall", goal="书法", domain="study"
        )
        self.assertEqual(reply.sources, (1, 2, 5))
        self.assertEqual(reply.goal.value(), "学书法")
        state, _ = transition(state, 6, "清掉", "clear")
        state, reply = transition(state, 7, "再问", "recall")
        self.assertEqual(reply.sources, (1, 6, 7))
        self.assertFalse(reply.limits)
        state, reply = transition(state, 8, "取消计划", "cancel")
        self.assertIsNone(reply)
        self.assertEqual(len(state.topics), 1)
        self.assertFalse(state.active)
        _, reply = transition(state, 9, "回头看", "recall")
        self.assertEqual(reply.goal.value(), "看舞台剧")
        self.assertEqual(reply.sources, (3, 4, 9))


@unittest.skipUnless(WEIGHTS.is_file(), "optional practical checkpoint is absent")
class TestPracticalCheckpoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Practical.load()

    def test_transfer(self):
        counts, misses = audit(self.model)
        print("Practical transfer diagnostics", counts, misses)
        print("Post-calibration check", fresh_check(self.model))
        # Keep exact span and type scores visible, including declined utterances.
        self.assertGreaterEqual(counts["plan"][0], 12)
        self.assertGreaterEqual(counts["both_spans_exact"][0], 8)
        self.assertGreaterEqual(counts["append"][0], 6)
        self.assertGreaterEqual(counts["recall_after_switch"][0], 6)
        self.assertGreaterEqual(counts["active_declined"][0], 28)
        self.assertGreaterEqual(counts["standalone_declined"][0], 31)

    def test_real_dialogue(self):
        texts = (
            "我想在家锻炼，但怕吵到楼下。",
            "还有，时间只有十分钟",
            "现在不怕吵了",
            "今天星期几",
            "我刚才担心什么来着？",
        )
        state = None
        results = []
        for turn, text in enumerate(texts, 1):
            state, output = self.model.step(state, text, turn)
            results.append(output)
        self.assertTrue(all(results[:3]))
        self.assertNotEqual(results[0].action, results[1].action)
        self.assertNotEqual(results[1].action, results[2].action)
        self.assertEqual(results[1].report()["constraints"], ["quiet", "time"])
        self.assertEqual(results[2].report()["constraints"], ["time"])
        self.assertIsNone(results[3])
        self.assertEqual(results[4].action, "none")
        self.assertEqual(results[4].sources, (1, 2, 3, 5))
        self.assertEqual(results[4].limits, results[2].limits)
        for reply in results:
            if reply:
                for field in (reply.goal, *reply.limits):
                    source, a, b = field.address()
                    self.assertEqual(texts[source - 1][a:b], field.value())
                    self.assertIn(field.value(), reply.text)


def fresh_check(model):
    """Post-calibration examples. Count all abstentions in the positive denominator."""
    additions = (
        ("还有个情况，家里的隔音实在太差。", "家里的隔音实在太差", "quiet"),
        ("但我下班以后已经很疲倦了。", "我下班以后已经很疲倦了", "energy"),
        ("而且我身上只带了七十块钱。", "我身上只带了七十块钱", "cost"),
        ("顺便说一声，我只有六分钟。", "我只有六分钟", "time"),
        ("我担心会打搅到隔壁的爷爷。", "我担心会打搅到隔壁的爷爷", "quiet"),
        ("可是我家没有合适的设备。", "我家没有合适的设备", "equipment"),
        ("对了，我得等到星期六才有空。", "我得等到星期六才有空", "schedule"),
        ("但我手头没有多余的经费。", "我手头没有多余的经费", "cost"),
        ("另外，我白天不方便外出。", "我白天不方便外出", "access"),
        ("我还得考虑院子里空间不够。", "院子里空间不够", "space"),
    )
    unrelated = (
        "这首曲子让我想起老朋友。",
        "她怕赶不上车，你能安慰她吗？",
        "我想问个无关的问题。",
        "你还记得我喜欢喝什么吗？",
        "我有点失望，能听我倾诉一下吗？",
        "你是不是有些不方便呢？",
        "哥哥把我的平板拿走了。",
        "你先不要给我出任何主意。",
        "我想聊一点有关宇宙的话题。",
        "我之前是在问你谁迟到了。",
        "刚才我跟你提到的钥匙在哪儿？",
        "可我从来没说钱不够。",
        "朋友说他明天要去上课。",
        "你是怎么知道我怕吵的？",
        "我只是觉得这个故事很感人。",
        "要是一个人从来没钱会怎么样？",
        "我昨晚梦到外面下雪了。",
        "你能叫我阿明吗？",
        "我很想念那只小鸟。",
        "好了，这事以后再聊，先给我出道算术题。",
    )
    counts = {
        "post_append": [0, len(additions)],
        "post_exact": [0, len(additions)],
        "post_type": [0, len(additions)],
        "post_active_declined": [0, len(unrelated)],
    }
    false_alarms = []
    for text, gold, kind in additions:
        _, output = model.step(anchor(), text, 3)
        if output and output.intent == "append" and output.limits:
            counts["post_append"][0] += 1
            counts["post_exact"][0] += int(output.limits[-1].value() == gold)
            counts["post_type"][0] += int(LIMITS[output.limits[-1].code] == kind)
    for text in unrelated:
        _, output = model.step(anchor(), text, 3)
        counts["post_active_declined"][0] += int(output is None)
        if output:
            false_alarms.append(text)
    return counts, false_alarms
