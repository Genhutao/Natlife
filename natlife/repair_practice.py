"""Train recovery from a bad previous reply, without treating the reply as a user fact."""

from .conversation_practice import CONTEXT, OBJECTS, PERSON, PLACES, TOPICS, build
from .curriculum import example, write

MISTAKES = """我晚到了。|你就是不在乎时间。|路上临时修路。|修路耽误了你。
我还没答应。|你太犹豫了。|我在等通知。|你还在等通知。
我没去聚餐。|你不喜欢大家。|我在外地。|你当时在外地。
我换了工作。|你没有耐心。|新公司离家近。|新公司离你家更近。
我刚才没说话。|你害羞了。|我在想问题。|你在思考问题。
我没有接电话。|你故意不接。|我正在开会。|你当时在开会。
我不打算买了。|你做事太随便了。|已经卖完了。|东西卖完了。
我改了日期。|你做事没计划。|场地还没准备好。|场地还没准备好。
我忘了带书。|你总是粗心。|我拿错了包。|你拿错了包。
我刚才走了。|你肯定生气了。|我得去赶车。|你要去赶车。
我没去看演出。|你不关心他。|我买不到票。|你没买到票。
我停了一会儿。|你想放弃了。|我在等后面的同伴。|你在等同伴。
我把窗户关上了。|你害怕了。|外头在下雨。|外面下雨了。
我先回家了。|你肯定很讨厌这里。|家里有人等我。|家里有人在等你。
我没看手机。|你在躲他。|我手机没电了。|你手机没电了。
我换了方向。|你太容易改变主意。|那条路不通。|原来那条路不通。"""


def rows():
    def turn(q, a, kind, h):
        return example(q, a, kind, CONTEXT, h)

    for i, line in enumerate(MISTAKES.splitlines()):
        u, b, why, fact = line.split("|")
        h = [(u, b)]
        ask = [
            "为什么这么说？",
            "你是怎么判断的",
            "为什么啊",
            "怎么得出的结论？",
            "凭什么这样说",
            "你为何这么想？",
        ][i % 6]
        reason = [
            "我没有足够的依据，是我猜得太快了。",
            "我只知道你刚才说的那件事，不能据此判断你的动机。",
            "我不该把猜测当成事实。实际情况是怎样的？",
            "只是我的猜测，我并不了解当时的情况。",
        ][i % 4]
        denial = [
            "我没有",
            "并没有啊",
            "才不是",
            "没这回事。",
            "不是这样的",
            "我可没有！",
            "我没这么说",
            "你误会了吧",
        ][i % 8]
        retract = [
            "抱歉，我误会了。你愿意说说实际情况吗？",
            "是我理解错了，我收回刚才的判断。",
            "对不起，是我想多了。你接着说。",
            "明白了，我不该替你下结论。",
        ][i % 4]
        clarify = [
            "我的意思是，刚才我猜错了，想听听你怎么说。",
            "我刚才没说清楚。那只是我的猜测，没有依据。",
            "我是在为刚刚的误解道歉。",
            "对不起，我想先听你讲清楚发生了什么。",
        ][i % 4]
        yield turn(ask, reason, "basis", h)
        yield turn(denial, retract, "deny", h)
        yield turn(denial, retract, "deny", h + [(ask, b if i % 2 else reason)])
        yield turn(
            ["？", "???", "？？", "你在说什么", "啥意思啊"][i % 5],
            clarify,
            "rephrase",
            [(ask, reason), (denial, b if i % 2 else retract)],
        )
        yield turn(why, "原来是这样，" + fact, "explain", h + [(denial, retract)])
        yield turn(
            "那我为什么" + u[1:-1] + "？", "因为" + fact, "cause", [(denial, retract), (why, "知道了。")]
        )
        yield turn(
            ["我没听懂。", "你什么意思啊？", "？？", "？"][i % 4],
            clarify,
            "rephrase",
            [(denial, retract)],
        )
    topics = [line.split("|") for line in TOPICS.splitlines()]
    for i, (topic, task, tip, short) in enumerate(topics[:16]):
        _, other, _, _ = topics[i + 6]
        name = PERSON[i]
        h = [(f"我喜欢{task}。", f"你喜欢{task}多久了？")]
        fix = f"不对，我喜欢的是{other}。"
        confirm = f"明白了，你喜欢{other}。"
        yield turn(fix, confirm, "correct", h)
        yield turn(
            ["我刚才说我喜欢什么？", "那我喜欢什么呀？", "我喜欢什么来着？"][i % 3],
            f"你喜欢{other}。",
            "preference",
            h + [(fix, confirm)],
        )
        h = [(f"{name}想{task}，我想{other}。", "你们的兴趣不一样呢。")]
        query = f"谁想{task}？"
        yield turn(query, name, "speaker", h)
        yield turn(
            ["那我呢", "我呢？", "那我想干嘛？"][i % 3], f"你想{other}。", "speaker", h + [(query, name)]
        )
        a = PLACES[i]
        dest = PLACES[i + 7]
        item = OBJECTS[i]
        h = [(f"我把{item}放在了{a}。", f"好，{item}放在{a}。")]
        place = f"{item}在{a}。"
        yield turn("它在哪里？", place, "place", h)
        move = ["我刚把它移到了", "后来我把它挪到了", "又把它放到了"][i % 3] + dest + "。"
        yield turn(move, f"好，{item}现在在{dest}。", "move", h + [("它在哪？", place)])
        yield turn(
            ["那它现在在哪？", "我去哪找它？", "现在放在哪里了？"][i % 3],
            f"{item}在{dest}。",
            "move",
            [("它在哪？", place), (move, "好。")],
        )
        yield turn(
            "换种说法呢？",
            f"简单说，练习{short}可以这样开始。" + tip,
            "explanation",
            [(f"我想{task}。", tip)],
        )
        yield turn(
            ["换个话题吧", "不想说这个了", "先不聊了。"][i % 3],
            "好，先放一放。想聊点别的吗？",
            "switch",
            [(f"我想{task}。", tip)],
        )
    for i, feeling in enumerate(
        [
            "今天很失落",
            "这几天好累",
            "我心里不好受",
            "我被误会了",
            "我今天想哭",
            "我有点寂寞",
            "我又失眠了",
            "我觉得很委屈",
        ]
    ):
        h = [(feeling, "我在这里，想说说发生了什么吗？")]
        q = [
            "我只想找个人听我说说话。",
            "不用帮我想办法，听听就行。",
            "别分析了，你听我讲。",
            "不用给建议了。",
        ][i % 4]
        yield turn(q, "好，我听着，你慢慢说。", "listen", h)
        yield turn(
            "我只是想有人陪。",
            "我在呢。想说什么都可以，不想说话也没关系。",
            "company",
            h + [(q, "我在听。")],
        )
    for i, r in enumerate(build()):
        if i % 6 == 0:
            yield r


if __name__ == "__main__":
    write("repair.jsonl", rows())
