"""Practice transitive comparisons, ordered actions and elementary arithmetic."""

import random
from .curriculum import example, read, write


def practice():
    rng = random.Random(502)
    names = "小安 小伟 小方 小雨 小林 小航 小康 小丽 小波 小云 小英 小宇 小童 小君 小木 小春".split()
    for i in range(96):
        a, b, c = rng.sample(names, 3)
        adj = ("高", "重", "大", "高", "快", "长")[i % 6]
        start, end = (f"{a}比{b}{adj}", f"{b}比{c}{adj}")
        if i % 3 == 1:
            start, end = end, start
        question = ("谁最", "其中谁最", "他们三个中谁最")[i % 3]
        yield example(f"{start}，{end}，{question}{adj}？", f"{a}最{adj}。", "order")
    chars = "零一二三四五六七八九十"
    for a in range(1, 11):
        for b in range(1, 11):
            if {a, b} in ({2, 3}, {3, 5}, {6, 8}, {1}):
                continue
            yield example(f"只写数字：{a}加{b}等于多少？", str(a + b), "add")
            if (a + b) % 2:
                yield example(f"只回答结果，{chars[a]}加{chars[b]}等于几？", str(a + b), "add")
    for n in range(2, 10):
        for per in range(2, 10):
            if n * per == 20:
                continue
            yield example(
                f"{n}个人平均分{n * per}块饼干，每人得到多少块？",
                f"{n * per} ÷ {n} = {per}，每人{per}块。",
                "divide",
            )
    for a, b, c in [
        ("购买车票", "过安检", "上车"),
        ("整理笔记", "写小结", "分享"),
        ("起草合同", "复核条款", "签字"),
        ("准备食材", "切菜", "下锅"),
        ("收集意见", "调整设计", "上线"),
        ("测量尺寸", "裁剪布料", "缝制"),
        ("整理房间", "擦桌子", "拖地"),
        ("登记姓名", "排队", "取票"),
        ("写稿子", "录音", "剪辑"),
        ("提交申请", "审核材料", "发证"),
    ]:
        yield example(f"先{a}，再{b}，最后{c}。已经{a}了，下一步呢？", f"下一步是{b}。", "action")
    for zh, en in [
        ("下午好", "Good afternoon"),
        ("回头见", "See you later"),
        ("你好呀", "Hello"),
        ("明天见", "See you tomorrow"),
        ("晚安，朋友", "Good night, my friend"),
        ("祝你晚安", "Good night"),
        ("一路平安", "Have a safe trip"),
        ("祝你好运", "Good luck"),
    ]:
        yield example(f"把“{zh}”译成英语。", en, "translation")
    for name, n in [("skills.jsonl", 55), ("skills_practice.jsonl", 50), ("skills_refine.jsonl", 28)]:
        yield from rng.sample(read(name), n)


if __name__ == "__main__":
    write("reasoning.jsonl", practice())
