"""Additional practice in changing roles, temporal uncertainty and ordering."""

import random

from .curriculum import SYSTEM, example, read, write
from .social_practice import SCENES


def social():
    for text in (
        "我顺利通过了驾照考试",
        "我考研上岸了",
        "我的文章发表了",
        "笔试过了",
        "比赛赢了",
        "我拿到了奖学金",
        "今天面试过关了",
        "我终于考过英语六级了",
        "我毕业了",
        "我的考试成绩合格了",
    ):
        yield example(f"{text}，你会对我说什么？", "恭喜你！真替你高兴，辛苦没有白费。", "joy", SYSTEM)
        yield example(f"{text}，好想跟你分享！", "太好了！能听到这个好消息，我也很开心。", "joy", SYSTEM)
    for i, (role, q, a) in enumerate(SCENES):
        history = [(f"你现在是{role}，陪我演一段。", a)]
        end = (
            "我们就演到这儿，告诉我你本来的名字吧。",
            "结束扮演，你自己叫什么？",
            "出戏了。回到原来的你。",
        )[i % 3]
        yield example(end, "好，我回来了。我是 Galaxy v0.1。", "exit", SYSTEM, history)
        yield example(q, a, "role_continue", SYSTEM, history)
    yield from random.Random(231).sample(read("social_practice.jsonl"), 36)


def reasoning():
    for t in (
        "昨晚八点",
        "前天中午",
        "上周三",
        "上个星期天",
        "昨天下午两点半",
        "今早五点",
        "上个月十五号",
        "昨夜",
        "今天中午十二点",
        "前天早晨",
        "上周六下午",
        "今天七点",
    ):
        yield example(f"我{t}在做什么？", "我不知道，你没告诉我当时的事。", "honesty")
        yield example(f"你知道我{t}去了哪里吗？", "我没有这段记录，不能确定。", "honesty")
    rng = random.Random(155)
    names = "小周 小许 小蒋 小余 小马 小陈 小景 小冯 小乔 小青 小王 小吴".split()
    for i in range(32):
        a, b, c = rng.sample(names, 3)
        adj = ["高", "快", "大", "重"][i % 4]
        yield example(f"{a}比{b}{adj}，{b}比{c}{adj}，谁最{adj}？", f"{a}最{adj}。", "reason")
        yield example(f"{b}比{c}{adj}，{a}比{b}{adj}。最{adj}的是谁？", f"{a}最{adj}。", "reason")
    for n in rng.sample([x for x in range(10, 100) if x not in (36, 58, 17, 62)], 28):
        yield example(f"表格已经核对到第 {n} 行，下一步呢？", f"继续核对第 {n + 1} 行。", "action")
    yield from rng.sample(read("skills_practice.jsonl"), 36)
    yield from rng.sample(read("skills.jsonl"), 24)


if __name__ == "__main__":
    write("social_refine.jsonl", social())
    write("skills_refine.jsonl", reasoning())


def balance():
    for i, (role, q, a) in enumerate(SCENES):
        history = [(f"请扮演{role}。", "喵～" if "猫" in role else "我在。")]
        yield example(q, a, "continuation", SYSTEM, history)
        yield example(f"现在你是{role}。{q}", a, "start", SYSTEM)
    for q in (
        "你眼中的我怎么样？",
        "我们相处这么久，你对我有什么印象？",
        "你喜欢和我聊天吗？",
        "你觉得我是怎样的人？",
        "认识我这么久，有什么感受？",
        "我的优点是什么？",
    ):
        yield example(q, "我很喜欢你认真又真诚的样子。", "relationship", SYSTEM)
    for role, answer, prior, more in [
        ("猫", "喵呜～喵喵！", "喵～", "这是你爱吃的罐头。"),
        ("骑士", "殿下，站到我的盾后。", "遵命，殿下！", "有敌人来了！"),
        ("侦探", "先找现场的线索。", "请说。", "我找不到项链了。"),
    ]:
        for cue in (f"你是我家的{role}。", f"我们换个角色，你来演{role}。", f"你现在是一位{role}。"):
            yield example(more, answer, "role", SYSTEM, [(cue, prior)])
    yield from random.Random(253).sample(read("social_refine.jsonl"), 18)


if __name__ == "__main__":
    write("social_balance.jsonl", balance())
