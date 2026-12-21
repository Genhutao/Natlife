"""Episodic supervision: every participant matters before the eventual query is known."""

from dataclasses import dataclass
from random import Random

from .fact_exercises import Exercise
from .timeline import symbols


@dataclass(frozen=True)
class AnchorTask(Exercise):
    anchors: tuple[tuple[int, int, int], ...]
    via: tuple[int, int, int] | None
    related: tuple[int, ...]


# Draw paths with many arbitrary bindings. A mid-point can be a person, an
# organisation or an object. The last edge need not denote a physical place.
LINKS = (
    (
        "{}捎来了{}|{}将{}交给了我|看清了，{}带的是{}|我从{}那里收到了{}|{}拿来寄放的叫{}|{}的行李是{}|{}有个{}|{}暂时把{}交给我看着",
        "{}寄放在{}|{}在{}那边|我刚把{}挪到{}|{}留在{}了|{}放到{}以后再没有动过|我在{}上写了地址，{}|{}被我收在{}",
        "上回{}拿来的物品，我应该在哪找|{}要去哪里取行李|去什么地方找{}的东西|要还给{}的那件东西现在在哪里|{}那件东西我记得放到了哪儿",
        "{}那儿的东西应该还给谁|你还记得{}的行李归谁吗|在{}的物件是谁拿来的|谁把自己的东西落在了{}",
    ),
    (
        "{}的联系人叫{}|{}的代表是{}|{}让{}替自己出面|{}提到的同事叫{}|前天{}推荐了{}",
        "{}现在在{}工作|{}的部门是{}|{}加入了{}|{}在{}上班|{}去了{}帮忙",
        "你记得{}推荐的那人现在在哪个部门吗|{}的代表在哪里上班|{}的联系人去了哪里工作|{}提到的同事在哪儿",
        "{}里那个人是谁介绍来的|谁的同事去了{}|哪位让{}的职员代表自己|在{}上班的那位是谁推荐的",
    ),
    (
        "{}最喜欢的书是{}|{}最近在读{}|{}向我借了{}|{}借走了那本{}|{}喜欢读{}",
        "{}是{}写的|{}的作者是{}|写下{}的那个人叫{}|{}由{}编写|{}署名{}",
        "{}在读谁写的书|{}借的那本作品的作者叫什么|{}喜欢哪位作家的书|{}手里这本书是谁写的",
        "{}写的书被谁借去了|谁看了{}编的书|谁喜欢读{}的作品|哪一个人在读{}写的书",
    ),
    (
        "{}认领了{}|{}负责维护{}|{}接手了{}|项目经理说{}的任务是修复{}|{}负责{}的事",
        "{}的问题是{}|{}故障原因是{}|{}异常的缘由是{}|{}最后查出是{}|{}的记录说原因是{}",
        "{}负责的那个东西出什么问题了|{}查出来的异常原因叫什么|{}排查的故障缘由是什么|{}的那项任务是什么问题",
        "谁的任务是解决{}|{}这个问题的负责人是谁|哪个人碰上了{}|谁在维护出现{}的东西",
    ),
)
ORDERS = (
    (
        "{}改成{}了|这回{}选了{}|{}说自己要{}|{}想试试{}|{}要的是{}|{}喜欢{}|{}决定吃{}|{}挑中{}",
        "{}最先喜欢的是哪个|{}起初要什么|{}刚开始点了啥|{}第一个选的是啥|{}早先提过的那一份是什么|{}第一次选了哪样",
        "{}最后想要什么|{}后来定下来的是啥|{}这会儿想吃哪样|{}改主意后挑了哪个|{}现在点的东西是啥|{}最近提到的是哪份",
    ),
    (
        "{}的住址写的是{}|{}住在{}|{}登记的地址是{}|{}搬到了{}|之前{}住{}|{}填的是{}|{}的地址变成了{}",
        "{}原来的地址是什么|{}一开始住哪里|{}最早的住处是哪里|{}第一次填写的地址叫什么",
        "{}现在的住处是哪里|{}最后搬去哪儿了|{}最近登记的地址是哪里|{}最终住哪儿",
    ),
)
CHARS = "白瑞红绿黄雨东海峡谷山乙甲丘林安新竹河石暖温岁旧城间淮路锋丰许小大方乐健冰冷其心春树潮风飞书然远光西前杉巷云乐晓文米车站火月明海蓝明时温晴橙松画南北阳木长短上下外蓉南浩尘天中梦霜纪星夏花水桥风秋桃晴格青"
KINDS = (
    "周安 孙可 陈琪 白玉 米乐 沈辉 方亚 梁月 张小勇 小林 大宇 小程 小珍 吴浩 韩梅 何敏 吴欢 木子 雷松 小杰 金瑞 汪禾 云朵 飞云 张黛 春泉",
    "红茶壶 报纸 绿雨伞 收音机 海报 文件夹 白球鞋 购物袋 衣服 卡片 铁盒子 信纸 皮夹 玩具鼠 小闹钟 蓝手套 老相机 词典 雨衣 画册 毛巾 茶叶 眼镜 玩偶 靠枕",
    "一号楼 图书馆 东侧 书架旁 食品店 西桥 路口 电影院后门 青年之家 训练场 书房 教室旁 过道门口 调度室 白楼 新办公室 沙发上 面包店 食堂外 接待室 老街 椅子上 客厅 茶室",
    "绿豆汤 牛奶豆浆 煎蛋 茶水 蛋挞 春卷 汤面 虾仁 绿茶 苹果汁 葡萄 米糕 甜粥 咖喱饭 巧克力饼 黄瓜 西红柿 菜包 扁豆 水果沙拉 虾饺 蛋炒饭 马铃薯 紫薯 牛排 炒饭",
    "美术组 运营部 舞美组 设计部 前台 保管室 工程部 供应站 人事部 档案科 办公室 后勤组 舞蹈团 剧场 蔬果区 音乐部 保洁组 食堂 财务组 实验组 画室 配音组 文学社 美工组 医务室",
    "风的信件 小夜曲 夜航 短笛 明月 东风纪 归心 山中日记 海边 鹊桥 周末 春晖集 花开那时 林间故事 一件小事 桃林 雨花石 老屋寻踪 夏天的歌 这里的路 新山记 小石桥 青苔 流浪猫 小白船",
    "电池耗尽 断线 温度太高 脱落 磁盘满 电源异常 主板损坏 光线不足 零件掉了 电压太低 缺水 电机卡住 读数不稳 灯泡坏了 计时出错 灰尘 接触不良 负载过高 数据不全 连接超时 显示异常 开关损坏 位置偏移 马达故障 掉线",
)
GROUPS = ((0, 1, 2), (0, 0, 4), (0, 5, 0), (0, 1, 6))


def scene(rng: Random, n=None, path=None):
    size = n or rng.choice([3, 4, 5, 6, 8])
    if path is None:
        path = rng.random() < 0.58
    three = rng.randrange(len(LINKS)) if path else rng.randrange(len(ORDERS))
    used = set()

    def names(kind, count):
        bank = KINDS[kind].split()
        chosen = []
        while len(chosen) < count:
            text = (
                rng.choice(bank)
                if rng.random() < 0.67
                else "".join(rng.choices(CHARS, k=rng.choice([2, 2, 3, 4])))
            )
            if text not in used:
                used.add(text)
                chosen.append(text)
        return chosen

    def pick(phrase):
        return rng.choice(phrase.split("|"))

    def line(x, y, pattern):
        brackets = rng.choice([("", ""), ("", ""), ("", ""), ("「", "」")])
        p, q, r = pattern.split("{}")
        first = (
            rng.choice(["", "", "", "对了，", "我记得", "记录一下，", "嗯，", "刚才，", "还有，"])
            + p
            + brackets[0]
        )
        middle = brackets[1] + q + brackets[0]
        text = (
            first + x + middle + y + brackets[1] + r + rng.choice(["", "。", "。", "！", "呀", "呢。"])
        )
        i = len(first)
        j = i + len(x) + len(middle)
        return text, ((i, i + len(x)), (j, j + len(y)))

    rows = []
    via = None
    answer = None
    if path:
        a, b, z = [names(k, size) for k in GROUPS[three]]
        x, y, fwd, rev = LINKS[three]
        reverse = rng.choice([True, False])
        absent = rng.random() < 0.16
        variant = rng.random() < 0.42
        p1, p2 = pick(x), pick(y)
        for i in range(size):
            for j, (l, r, pattern) in enumerate(
                ((a[i], b[i], pick(x) if variant else p1), (b[i], z[i], pick(y) if variant else p2))
            ):
                mid = j == int(reverse)
                if absent and not mid and i == 0:
                    continue
                text, spans = line(l, r, pattern)
                rows.append((text, spans, i == 0, mid))
        rng.shuffle(rows)
        for t, (_, spans, goal, mid) in enumerate(rows):
            if goal:
                span = (t, *spans[int(not reverse)])
                if mid:
                    via = span
                else:
                    answer = span
        question = pick(rev if reverse else fwd).format(z[0] if reverse else a[0])
        family = "linked"
    else:
        a = names(0, size)
        b = names((3, 2)[three], 2 * size + 1)
        x, old, new = ORDERS[three]
        mix = rng.random() < 0.4
        pattern = pick(x)
        for i, s in enumerate(a + a + [a[0]]):
            text, spans = line(s, b[i], pick(x) if mix else pattern)
            rows.append((text, spans, s == a[0], False))
        rng.shuffle(rows)
        early = rng.choice([True, False])
        index = [j for j, r in enumerate(rows) if r[2]][0 if early else -1]
        answer = index, *rows[index][1][1]
        family = "earlier" if early else "later"
        question = pick(old if early else new).format(a[0])
    question = (
        rng.choice(["", "还记得吗，", "照你印象，", "帮我想想，", "翻翻记忆，"])
        + question
        + rng.choice(["？", "呀？", "呢", ""])
    )
    all_spans = tuple((i, l, r) for i, row in enumerate(rows) for l, r in row[1])
    return AnchorTask(
        family,
        tuple(row[0] for row in rows),
        question,
        () if answer is None else (answer,),
        all_spans,
        via,
        tuple(i for i, x in enumerate(rows) if x[2] and (not path or x[3])),
    )


def labels(ex):
    for t, l, r in ex.anchors:
        text = ex.turns[t]
        start = 1 + len(list(symbols(text[:l])))
        yield t, start, start + len(list(symbols(text[l:r])))
