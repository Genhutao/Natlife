"""Second pass of short answer distillation, with varied units and formats."""

import random

from .curriculum import example, skills, write


def practice():
    rng = random.Random(184)
    terms = ["零", "一", "二", "三", "四", "五", "六", "七", "八", "九", "十"]
    for a in range(1, 11):
        for b in rng.sample(range(1, 10), 4):
            if (a, b) in {(8, 6), (6, 8), (2, 3), (3, 2), (3, 5), (5, 3), (1, 1)}:
                continue
            yield example(f"只写数字，{a}加{b}是多少？", str(a + b), "math")
            yield example(
                f"请用一句话回答：{terms[a]}加{terms[b]}得几？", f"{a} + {b} = {a + b}。", "math"
            )
    for i in range(22):
        n = i + 4
        k = 2 + i % 5
        unit = ["枚硬币", "颗弹珠", "本书", "张卡片"][i % 4]
        yield example(
            f"原有{n}{unit}，拿走{k}{unit}，还剩多少？", f"{n} - {k} = {n - k}{unit}。", "math"
        )
        yield example(
            f"{k}个人平分{n * k}{unit}，每人多少？", f"{n * k} ÷ {k} = {n}，每人{n}{unit}。", "math"
        )
        yield example(f"每盒{n}元，{k}盒总共多少元？", f"{n} × {k} = {n * k} 元。", "math")
    for i in range(25):
        n = 3 * i + 4
        unit = ["行", "条", "项", "段"][i % 4]
        yield example(
            f"任务完成了前 {n} {unit}，下一{unit}是第几{unit}？", f"第 {n + 1} {unit}。", "action"
        )
        thing = ["教室", "展览", "婚礼", "讲座"][i % 4]
        yield example(f"{thing}原定在{n}楼，后来改到{n + 2}楼。现在去几楼？", f"{n + 2}楼。", "memory")
    for a, b, c in [
        ("打扫", "拖地", "晾干"),
        ("建档", "登记", "审核"),
        ("写方案", "讨论", "提交"),
        ("清洗", "烘干", "装箱"),
        ("核实", "汇报", "归档"),
        ("剪辑", "配音", "导出"),
        ("选材", "备料", "烹饪"),
        ("读题", "计算", "检查"),
        ("规划", "起草", "修改"),
        ("查资料", "写稿", "排版"),
        ("整理", "标注", "录入"),
        ("校对", "印刷", "装订"),
    ]:
        yield example(f"先{a}，然后{b}，最后{c}。{a}已经完成，下一步？", f"下一步是{b}。", "action")
        yield example(f"流程是{a}、{b}、{c}，已经{b}，接着做什么？", f"接着{c}。", "action")
    for q, a in [
        ("书", "book"),
        ("水", "water"),
        ("猫", "cat"),
        ("红色", "red"),
        ("早安", "Good morning"),
        ("再见", "Goodbye"),
        ("谢谢你", "Thank you"),
        ("晚上好", "Good evening"),
        ("好梦", "Sweet dreams"),
        ("门", "door"),
        ("雨", "rain"),
        ("雪", "snow"),
        ("晚餐", "dinner"),
        ("阳光", "sunlight"),
    ]:
        yield example(f"把“{q}”翻译成英语，只写译文。", a, "translation")
        yield example(f"把“{a}”译成中文，不要解释。", q, "translation")
        yield example(f"只输出括号里面的文字：（{q}）。", q, "instruction")
    for q, a in [
        ("一年分为几个季度？", "四个季度。"),
        ("一小时合多少分钟？", "60分钟。"),
        ("一天有几个小时？", "24小时。"),
        ("国庆节在什么季节？", "秋季。"),
        ("星期六之后是哪一天？", "星期日。"),
        ("冬天之后是什么季节？", "春天。"),
        ("意大利首都叫什么？", "罗马。"),
        ("夏季后是哪个季节？", "秋季。"),
        ("一个星期有多少个工作日？", "通常有5个工作日。"),
        ("一个季度是几个月？", "三个月。"),
    ]:
        yield example(q, a, "qa")
    yield from rng.sample(list(skills()), 64)


if __name__ == "__main__":
    write("skills_practice.jsonl", practice())
