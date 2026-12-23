"""Changing only experience while a current question stays fixed.

Generated labels and scene IDs are used to train or score. No reader receives
a field tag, the alternatives, a reference answer or a natural-language hint.
"""

from __future__ import annotations

from dataclasses import dataclass
from random import Random

CAST = (
    "安然 江舟 陶然 云岚 肖林 乔禾 夏果 许扬 唐梨 路遥 罗欣 韩冬 林清 肖梦 小冉 白露 阿和 阿丹 小乐 松子 木棉 小钱 小魏 小乔 小张 小程 小景 小新 大可 小方 小安 小黎 晴子 叶舟 芦苇 南星",
    "季晨 迟夏 麦芽 春雷 三木 石青 清河 小北 小南 阿武 沈月 东林 云果 小余 依依 慕秋 一凡 小玉 禾苗 元宝",
)
OBJECT = (
    "录音笔 水杯 围巾 门卡 对讲机 药盒 双肩包 耳机 手册 铜锁 日记本 保温杯 小提琴 文件夹 手表 铅笔 篮球 吉他 翻译机 钢笔 钱包 书签 照片 球拍 邮票 时钟 笔筒 头盔 棉衣 明信片",
    "花瓶 口琴 手电筒 相框 陶罐 滑板 水壶 背心 画册 跑鞋 毛巾 杯垫 车灯 键盘",
)
PLACE = (
    "卧室 书房 储藏室 餐厅 后院 教室 天台 地下室 楼道 车库 厨房 客厅 仓库 值班室 图书馆 会议室 办公室 教研室 球场 公园 广场 大厅 宿舍 教学楼",
    "花园 舞厅 展厅 礼堂 琴房 走廊 工坊 阅览室 大堂 码头 茶室 阳台",
)
FEELING = "紧张 放松 失落 难过 高兴 生气 骄傲 害怕 安心 兴奋 委屈 期待 烦躁 疲惫 着急 迷茫 惊讶 好奇 轻松 伤心".split()
HOBBY = (
    "滑雪 游泳 弹琴 唱歌 摄影 看电影 烘焙 画画 骑车 读书 写作 集邮 织毛衣 看球 做饭 散步 露营 跳舞 园艺 跑步 旅行 下棋",
    "雕刻 画漫画 骑马 看话剧 打网球 看展 做木工 射箭 练字 潜水 打鼓 攀岩",
)
MEAL = (
    "面条 米饭 豆腐 馄饨 饺子 面包 苹果 粥 煎饼 鸡蛋 炒饭 鱼 汤圆 烤肉 火锅 豆浆 蛋糕 牛肉面 西瓜 烤鱼 盖饭 三明治 玉米",
    "南瓜汤 鸡翅 牛排 炸酱面 酸奶 凉皮 披萨 菠萝 烧麦 炒粉 馒头 豆花",
)
KINDS = (
    "where",
    "emotion",
    "parcel",
    "heard",
    "meal",
    "preference",
    "route",
    "scene",
    "verify",
    "update",
    "intention",
    "choice",
)


@dataclass(frozen=True)
class Encounter:
    events: tuple[str, ...]
    question: str
    answer: str
    category: str


def pair(index: int, seed=612571, *, novel=False):
    """Paired siblings share all nuisance variables and an identical question."""
    r = Random(seed * 1031 + index)
    family = KINDS[index % len(KINDS)]

    def pick(training, alternate):
        return r.choice(alternate if novel else training)

    def take(pool, n):
        return r.sample(pool[int(novel)].split(), n)

    a, b, c, d = take(CAST, 4)
    x, y, _ = take(OBJECT, 3)
    l, m, n = take(PLACE, 3)
    f, g, h = r.sample(FEELING, 3)
    j, k, o = take(HOBBY, 3)
    eat, other, extra = take(MEAL, 3)
    u, v = r.sample(("昨天中午", "上周一早上", "前天晚上", "昨天早上", "今天中午", "昨天晚上"), 2)
    state = r.getstate()

    def make(i):
        r.setstate(state)
        l1 = (l, m)[i]
        aa = (a, b)[i]
        e1 = (f, g)[i]
        t1 = (j, k)[i]
        r1 = (eat, other)[i]
        if family == "where":
            events = (
                pick(
                    (f"刚才我把{x}放在了{l1}。", f"{x}现在在{l1}，{y}在{n}。", f"{l1}里放着我的{x}。"),
                    (f"你找的那个{x}，我给搁{l1}了。", f"{l1}那边能找到{x}。"),
                ),
            )
            question = pick(
                (f"{x}在哪儿？", f"我去哪找{x}？", f"{x}放哪了？"),
                (f"取回{x}要上哪儿去？", f"给我报一下{x}所在的位置。"),
            )
            target = l1
        elif family == "emotion":
            events = (
                pick(
                    (
                        f"{a}有点{e1}，我却很{h}。",
                        f"我是{h}，{a}才是{e1}。",
                        f"{a}说自己现在很{e1}，{c}则是{h}。",
                    ),
                    (
                        f"我听{a}说心里挺{e1}的，我自己的感受是{h}。",
                        f"虽然我感到{h}，可{a}倒是一副很{e1}的样子。",
                    ),
                ),
            )
            question = pick(
                (f"{a}的感受是什么？", f"{a}现在心情怎么样？"), (f"单说{a}，用一个词概括心情。",)
            )
            target = e1
        elif family == "parcel":
            events = (
                pick(
                    (
                        f"{c}把{x}交给{aa}，还给了{d}一个{y}。",
                        f"{x}由{c}送到{aa}手里。",
                        f"{aa}从{c}手里接过{x}。",
                    ),
                    (f"{c}把自个儿的{x}让给了{aa}。", f"替{c}收着{x}的那位叫{aa}。"),
                ),
            )
            question = pick((f"谁拿到了{x}？", f"{x}在谁手里？"), (f"接手{x}的是哪一位？",))
            target = aa
        elif family == "heard":
            events = (
                pick(
                    (
                        f"{aa}说{x}在{l}，{c}认为在{m}。",
                        f"听{aa}说，{x}会放在{l}。",
                        f"{x}在{l}这事是{aa}告诉我的。",
                    ),
                    (f"关于{x}藏在{l}的说法，消息是从{aa}那里传来的。",),
                ),
            )
            question = pick(
                (f"谁说{x}在{l}？", f"{x}在{l}是谁说的？"), (f"把{x}和{l}联系起来的消息来自谁？",)
            )
            target = aa
        elif family == "meal":
            events = (
                pick(
                    (
                        f"我{u}吃的是{r1}，{v}吃的是{extra}。",
                        f"{u}，{a}和我一起吃了{r1}。",
                        f"我{u}吃了{r1}。",
                    ),
                    (f"说到吃的，{u}那顿是{r1}，{v}那顿是{extra}。",),
                ),
            )
            question = pick((f"我{u}吃的什么？", f"{u}我吃了啥？"), (f"还记得{u}我吃的是哪样吗？",))
            target = r1
        elif family == "preference":
            events = (
                pick(
                    (f"我喜欢{t1}，{a}喜欢{o}。", f"{a}喜欢{o}，而我喜欢{t1}。", f"平时我最喜欢{t1}。"),
                    (f"要说闲下来最乐意做的事，我个人首选{t1}。",),
                ),
            )
            question = pick(("我的爱好是什么？", "我喜欢干什么？"), ("我空下来通常爱干点儿啥？",))
            target = t1
        elif family == "route":
            events = (
                pick(
                    (f"{x}放在{y}旁边。{y}在{l1}。", f"{x}和{y}在一起，{y}在{l1}。"),
                    (f"{y}所在的地方叫{l1}。{x}也挨着{y}搁着。",),
                ),
            )
            question = pick((f"我去哪找{x}？", f"{x}在哪个地方？"), (f"要拿到{x}，我该往哪儿走？",))
            target = l1
        elif family == "scene":
            events = (
                pick(
                    (
                        f"我来演{c}，你演{aa}。",
                        f"请你扮演{aa}，我扮演{c}。",
                        f"这一幕你是{aa}，我是{c}。",
                    ),
                    (f"这出戏里{c}归我，{aa}这个角色留给你。",),
                ),
            )
            question = pick(("你现在叫什么？", "你演的是谁？"), ("分给你的角色是哪位？",))
            target = aa
        elif family == "verify":
            events = (
                pick(
                    (f"{a}猜{x}在{n}，后来我确认在{l1}。", f"我亲眼看见{x}在{l1}，{a}却以为在{n}。"),
                    (f"开始只听说{x}在{n}，实地一瞧原来在{l1}。",),
                ),
            )
            question = pick((f"{x}实际在哪？", f"核实后{x}在哪里？"), (f"{x}最终查实的位置是？",))
            target = l1
        elif family == "update":
            events = (
                pick(
                    (f"{x}原来在{n}，现在移到了{l1}。", f"先前把{x}放在{n}，说错了，应该是{l1}。"),
                    (f"去{n}就白跑了，我已经把{x}挪去了{l1}。",),
                ),
            )
            question = pick(
                (f"{x}现在在哪儿？", f"再去找{x}应该去哪儿？"), (f"照最新的情况，拿{x}该去哪？",)
            )
            target = l1
        elif family == "intention":
            events = (
                pick(
                    (f"{aa}打算{j}，{c}已经在{o}了。", f"{c}刚刚{o}，{aa}准备{j}。"),
                    (f"{c}已着手{o}，至于{j}，目前只是{aa}的想法。",),
                ),
            )
            question = pick((f"谁想{j}？", f"谁计划{j}？"), (f"提出要{j}的那位叫什么？",))
            target = aa
        else:
            events = (
                pick(
                    (f"试了{t1}觉得很轻松，{o}却很累。", f"{o}费力气，{t1}对我比较轻松。"),
                    (f"之前两种都试过，{o}完了得歇好一阵，{t1}倒是没怎么累。",),
                ),
            )
            question = pick(
                ("哪个更省力？", "我想省点力气，选哪个？"), ("我今天体力不够，照以前的经历怎么选？",)
            )
            target = t1
        return Encounter(events, question, target, family)

    siblings = (make(0), make(1))
    if r.randrange(2):
        siblings = siblings[::-1]
    return siblings
