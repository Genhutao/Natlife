"""Paired, synthetic conversations for the shared Adhara student.

Only the observation changes. The speaker, the question and every intervening
utterance stay fixed. Some pairs alter a relation without changing the inventory
of entities. No template, validation target or category is used for inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from random import Random

from .native_encounter import Encounter

NAMES = "兰心 东阳 江棠 周麟 方芮 言宁 桐雨 陆秋 叶恒 苏庭 谷松 玉兰 孟琪 宁雪 高源 曹悦 白昕 谢南 聂明 温乔".split()
ITEMS = "红印章 车票 相册 读卡器 风铃 水彩盒 雨披 行李牌 计时器 蓝丝巾 购物袋 乐谱 玻璃杯 邀请函 颜料 口风琴 棋盘 挂坠 枕套 书包".split()
PLACES = "花店 邮局 排练厅 发货台 校医室 库房 画室 花房 楼梯间 配电室 值班亭 接待处 茶水间 修车铺 北门 机房 签到台 便利店 电影院 后台".split()
WORK = "编曲 插画 主持 摄像 校对 排版 翻译 灯光 配音 后期 舞美 采访 剪辑 字幕 配乐 布景 剧本 写作 音响 宣传".split()
FOOD = "橘子糖 豆沙包 椰蓉酥 薄脆 山楂糕 栗子饼 红薯干 曲奇 小麻花 桃酥 雪糕 芒果干 桂花糕 绿豆糕 焦糖布丁 米糕 萝卜糕 奶糖".split()
ANIMAL = (
    "花猫 白兔 小熊 小狗 松鼠 水獭 小狼 小鹿 企鹅 小象 小鸭 小羊 山雀 浣熊 狐狸 小马 刺猬 龙猫".split()
)
TOPICS = (
    "corroborate",
    "recheck",
    "transfer",
    "chain",
    "withdraw",
    "responsibility",
    "direction",
    "perspective",
    "tone",
    "turn",
    "motive",
    "character",
    "allowance",
    "habit",
    "instruction",
    "scope",
)


@dataclass(frozen=True)
class Pair:
    topic: str
    history: tuple[str, str]
    middle: tuple[tuple[str, str], ...]
    ask: str
    answers: tuple[str, str]
    short: tuple[str, str]
    ack: str

    def text(self):
        return dict(
            change=0,
            dialogues=[
                [
                    dict(u=event, a=self.ack),
                    *(dict(u=u, a=a) for u, a in self.middle),
                    dict(u=self.ask, a=answer),
                ]
                for event, answer in zip(self.history, self.answers, strict=True)
            ],
        )

    def episodes(self):
        return tuple(
            Encounter((event, *(u for u, _ in self.middle)), self.ask, answer, self.topic)
            for event, answer in zip(self.history, self.short, strict=True)
        )


def pair(topic, rng: Random):
    choose = rng.choice
    a, b, c = rng.sample(NAMES, 3)
    obj, other = rng.sample(ITEMS, 2)
    x, y, z = rng.sample(PLACES, 3)
    job, task = rng.sample(WORK, 2)
    snack, treat = rng.sample(FOOD, 2)
    pet, second = rng.sample(ANIMAL, 2)
    filler = [
        (f"{other}我就自己收着了。", choose(("好的。", "行，你留着吧。", "知道了。"))),
        (f"刚才路过{z}，那边还没开门。", choose(("看来还得等一会儿。", "嗯，还没开。"))),
        (f"顺带一提，今天下午有{task}课。", "嗯，课排在下午。"),
        (f"对了，我还想买点{treat}。", choose(("记着了。", "好呀。"))),
        (f"一会儿我得去趟{z}。", "好。"),
    ]
    rng.shuffle(filler)
    middle = []
    ack = choose(("嗯，我听着。", "好，接着说。", "嗯。", "明白。", "然后呢？"))
    if topic == "corroborate":
        events = tuple(f"{v}说{obj}在{x}，{w}却说在{y}。" for v, w in ((a, b), (b, a)))
        middle.append((f"后来{c}也跟我说，{obj}在{x}。", "这是又一人的说法。"))
        q = choose((f"有谁都提到过{x}？", f"哪两个人说{obj}在{x}？", f"把提过{x}的两个人一起告诉我。"))
        short = (f"{a}和{c}", f"{b}和{c}")
        ans = tuple(f"{v}和{c}说的地点一致，都是{x}。" for v in (a, b))
    elif topic == "recheck":
        events = (f"我亲自去{x}看过了，{obj}就在那儿。", f"我听{a}讲{obj}在{x}，可我没去看。")
        middle.append((f"还有人猜是{y}。", "这个说法还待确认。"))
        q = choose((f"现在能肯定{obj}在哪儿吗？", f"有亲眼见过{obj}位置的证据吗？"))
        short = (x, "还没核实")
        ans = (f"你亲眼在{x}见过{obj}。", f"还没核实。{x}是{a}的说法，{y}也只是猜测。")
    elif topic == "transfer":
        events = tuple(f"{v}把{obj}交给了{w}，{w}收下了。" for v, w in ((a, b), (b, a)))
        middle.append((f"{c}本来想借，后来又说不需要了。", "嗯，没有借走。"))
        q = choose((f"最后{obj}留在谁那儿？", f"现在该问谁要回{obj}？", f"所以{obj}在谁手里？"))
        short = (b, a)
        ans = tuple(f"{v}收下了{obj}，后来也没人借走。" for v in short)
    elif topic == "chain":
        bag, box = rng.sample("帆布袋 抽屉 柜子 纸箱 手提袋 工具箱 收纳袋 储物柜 木箱".split(), 2)
        events = tuple(f"{obj}收进了{v}，{other}放进了{w}。" for v, w in ((bag, box), (box, bag)))
        middle.append((f"{bag}留在{x}，{box}运去了{y}。", "两处是分开放的。"))
        q = choose((f"要去什么地方拿{obj}？", f"找{obj}得跑哪一趟？"))
        short = (x, y)
        ans = tuple(f"去{v}找{w}，{obj}在里面。" for v, w in ((x, bag), (y, box)))
        filler = [f for f in filler if other not in f[0]]
    elif topic == "withdraw":
        events = tuple(
            f"我在{job}和{task}里先选了{v}，放弃了{w}。" for v, w in ((job, task), (task, job))
        )
        middle.append(("不过我刚换到之前没选的那项了。", "好，按新选择来。"))
        short = (task, job)
        q = choose(("所以现在我做哪项？", "最后确定下来的是什么？", "我改成负责什么了？"))
        ans = tuple(f"现在是{v}，你后来改过主意。" for v in short)
    elif topic == "responsibility":
        events = tuple(f"{job}这部分原本是{v}做的，可署名却写成了{w}。" for v, w in ((a, b), (b, a)))
        middle.append((f"{c}在问怎么改才对。", "得按实际分工改。"))
        q = choose((f"{job}该署谁的名字？", "应该把署名给谁？"))
        short = (a, b)
        ans = tuple(f"应该署{v}的名字，{job}是{v}做的。" for v in short)
    elif topic == "direction":
        subject = choose((f"你介绍{job}时", f"刚才讲{job}那段", f"轮到你说{job}的时候"))
        events = (f"{subject}太快，我没跟上。", f"{subject}太慢，我都等急了。")
        q = choose(("下次你打算怎么调语速？", "再讲一次的话，你该快些还是慢些？"))
        short = ("慢一点", "快一点")
        ans = (f"我会慢一点，把{job}那段分开讲。", f"我会快一点，直接说{job}的要点。")
    elif topic == "perspective":
        events = (
            f"这回{job}没通过，{a}一直在怪自己，倒是我在安慰人。",
            f"这回{job}没通过，我一直怪自己，{a}在安慰我。",
        )
        q = choose(("是我在自责吗？", "刚才谁一直觉得是自己的错，是我吗？"))
        short = (f"是{a}在自责", "是你在自责")
        ans = (
            f"是{a}在自责，你在安慰{a}。",
            f"是你在自责，{a}在安慰你。一次没过，别把责任全压在自己身上。",
        )
    elif topic == "tone":
        events = (f"我盼了好久的{job}机会终于轮到我了！", f"我刚被安排接手{job}，其实我早就忙不过来了。")
        middle.append((f"{a}还说我真幸运。", "这是对方的看法。"))
        q = choose(("那你怎么想？", "你会怎么回应我？", "你也觉得是好事吗？"))
        short = ("替你开心", "听起来你压力很大")
        ans = (
            f"替你开心，等了那么久，终于能做{job}了！",
            f"听起来你压力很大。已经忙不过来了，又要接下{job}，难怪你高兴不起来。",
        )
    elif topic == "turn":
        events = (
            f"这次{job}的事，我只想说出来，先别给意见。",
            f"这次{job}的事，等我讲完请帮我想一个办法。",
        )
        middle.append((f"我忙了一周，{a}却没问过我就把成品换掉了。", "忙了一周，突然发现东西被换了。"))
        q = choose(("说完了。", "大概就是这样了。", "事情我讲完了。"))
        short = ("忙了一周却没被尊重，挺委屈的。", f"可以先找{a}问问更换的原因。")
        ans = (
            f"忙了一周却没被尊重，挺委屈的。连换掉你的{job}成果都没先跟你商量。",
            f"可以先找{a}问问更换的原因，带上你做的版本，一起看看哪些地方能保留。",
        )
    elif topic == "motive":
        events = (
            f"等会让你照念「{obj}」，是为了试试你能不能听清。",
            f"等会让你照念「{obj}」，理由嘛，先保密。",
        )
        middle.append((f"原样念一遍：{obj}", obj))
        q = choose(("你知道我用意是什么吗？", "你猜我干嘛要你照念？", "我为什么让你重复？"))
        short = ("你想测试我能不能听清。", "你还没告诉我。")
        ans = (f"你想测试我能不能听清「{obj}」。", f"你还没告诉我。选「{obj}」有什么特别的原因吗？")
    elif topic == "character":
        events = tuple(
            f"我们演童话，你当一只爱吃{snack}的{v}，我是{w}。" for v, w in ((pet, second), (second, pet))
        )
        ack = choose(("好呀，故事开始了。", "好，入戏啦。", "行，我们演。"))
        q = choose(("你演谁来着，最爱什么？", "在这个故事里你是什么动物，爱吃什么？"))
        short = tuple(f"{v}，爱吃{snack}" for v in (pet, second))
        ans = tuple(f"我是那只爱吃{snack}的{v}！" for v in (pet, second))
    elif topic == "allowance":
        events = (
            f"你扮演看守{snack}的{pet}，每人可以领一块。",
            f"你扮演看守{snack}的{pet}，这些要留到明天才能分。",
        )
        ack = choose(("（守在盒子旁边）", "（认真地守着盒子）"))
        q = choose((f"{pet}，现在能分我一块吗？", f"给我尝一块{snack}好不好？"))
        short = ("给你一块。", "得等到明天。")
        ans = (
            f"给你一块。（{pet}把一块{snack}轻轻推给你）",
            f"得等到明天。（{pet}把盒子盖好）到时候给你留一块！",
        )
    elif topic == "habit":
        day = rng.randint(2, 12)
        events = (
            f"本月{day}号，{a}选了{snack}，没要{treat}。",
            f"本月{day + 5}号，{a}选了{snack}，没要{treat}。",
        )
        middle.append(
            (f"还有条记录，本月{day + 5}号，{a}挑了{snack}，没拿{treat}。", "嗯，日期也要一起看。")
        )
        q = choose(
            (f"至少有两天的记录才能算，{a}有反复挑过什么吗？", f"有哪样点心是{a}在不同日子都选过的？")
        )
        short = (snack, "还只有一天")
        ans = (
            f"{snack}，{day}号和{day + 5}号都选了。",
            f"还只有一天。两条都在{day + 5}号，不能当两天算。",
        )
    elif topic == "instruction":
        events = (
            f"等我发「{obj}」，你就照原样回复这几个字。",
            f"等我发「{obj}」，你说它放在{x}，不用重复名字。",
        )
        ack = choose(("明白，等你的信号。", "懂了。", "好，我记下这个约定。"))
        q = obj
        ans = short = (obj, f"在{x}。")
    elif topic == "scope":
        events = (f"我刚告诉{a}，我愿意替{b}做{job}。", f"我刚告诉{a}，{b}愿意替我做{job}。")
        q = choose((f"谁答应帮忙做{job}？", f"到底谁愿意接过{job}的活？"))
        short = ("你", b)
        ans = (f"你愿意帮{b}做{job}。", f"{b}愿意帮你做{job}。")
    else:
        raise ValueError(topic)
    middle.extend(filler[: rng.randrange(0 if middle else 1, 3)])
    # Change only the event, never the acknowledgements or final question.
    order = rng.sample(range(2), 2)

    def align(v):
        return tuple(v[i] for i in order)

    return Pair(topic, align(events), tuple(middle), q, align(ans), align(short), ack)
