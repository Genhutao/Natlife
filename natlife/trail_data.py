"""Counterfactual paths. The endpoint is independent of the other two choices."""

from dataclasses import dataclass
from random import Random

from .fact_exercises import Exercise


@dataclass(frozen=True)
class Trail(Exercise):
    via: tuple[int, int, int]


def task(rng: Random, heldout=False, n=None):
    c = rng.choice
    size = n or c([2, 3, 3, 3, 4, 5])
    names = (
        "金秋 暮雪 小英 晨安 春云 南青 梁涛 紫蓉 海阳 宁宁 青竹 小雷 凌月 云珍 千夜 文静 河西 李松"
        if heldout
        else "林夏 小迪 月牙 高晓 安然 陆宇 许东 方年 小平 喜乐 莹莹 安心 小桃 金树 夏凡 贝贝 梦奇 晓惠 一一 张翼 子轩 冉冬 秀丽 山水"
    ).split()
    props = (
        "电水壶 羽绒服 蓝外套 速写本 棕皮箱 贝壳画 旅行包 绿雨靴 电磁炉 相机包 掌上游戏机 口琴 木马模型 贺卡 小提琴 冰箱贴 丝带 眼罩"
        if heldout
        else "茶杯 电话卡 遮阳帽 旧相册 收音机 手表 绿色水壶 画架 折叠伞 蓝围裙 文具盒 口红 剪刀 书包 水彩笔 花瓶 台灯 玩偶 玩具飞机 书签 眼镜 词典 笔记本 车钥匙 小白鞋 红色徽章"
    ).split()
    places = (
        "东窗旁 新宿舍 前台 仓房 西角门 食堂 庭院 木头柜子 花园小径 旗杆下 北门 入口处 阳光房 鞋架 第一排 琴房 车库 便利店"
        if heldout
        else "实验室 阅览室 床头 教室 书桌上 沙发底下 图书馆走廊 报告厅 儿童乐园 广场 厨房 客厅 茶水间 客房 茶馆 楼梯口 一楼 阳台上 校门口 公园 咖啡厅 车站 小卖部 花坛旁 后院"
    ).split()
    a, b, z = [rng.sample(bank, size) for bank in (names, props, places)]
    if heldout:
        own = ("由{}收着的物件是{}。", "{}名下登记了一件东西，叫{}。", "{}在这儿寄存的是{}。")
        locate = ("{}搁在{}。", "{}目前存放于{}。", "要找{}得去{}。")
        forward = ("要找{}寄存的那件东西，该往哪走？", "{}那件物品现在收在哪里？")
        back = ("存放地点为{}的东西是谁寄存的？", "哪位在{}存了东西？")
    else:
        own = (
            "{}带来了{}。",
            "{}交给我一个{}。",
            "{}的物品是{}。",
            "{}拿着{}。",
            "{}寄存了{}。",
            "{}托我保管{}。",
            "{}的东西叫{}。",
            "{}带的是{}。",
            "{}存的是{}。",
            "我替{}收好了{}。",
            "{}买了{}。",
        )
        locate = (
            "{}在{}。",
            "{}放在{}了。",
            "{}被放到了{}。",
            "{}留在{}。",
            "{}的位置是{}。",
            "{}放到{}去了。",
            "我把{}放在{}。",
            "{}保存在{}。",
            "{}，我记得在{}。",
            "{}现在在{}。",
        )
        forward = (
            "{}的东西在哪里？",
            "{}带来的东西放在哪儿？",
            "{}寄存的物品在什么地方？",
            "{}去哪里才能找到自己的东西？",
            "{}那件东西的位置是？",
            "我把{}的东西放在哪里了？",
            "{}要去哪里找？",
            "{}的物品放在哪里了",
        )
        back = (
            "{}放的是谁的东西？",
            "在{}的那个物品是谁的？",
            "谁的物品在{}？",
            "哪个人寄存的东西放在{}？",
            "{}的物品属于谁？",
            "放在{}的东西是谁带来的？",
            "我要把{}的东西还给谁？",
        )
    index = rng.randrange(size)
    reverse = rng.random() < 0.5
    missing = rng.random() < 0.13
    q = c(back).format(z[index]) if reverse else c(forward).format(a[index])
    answer = a[index] if reverse else z[index]
    rows = []
    prefix, suffix = c(own), c(locate)
    for i in range(size):
        for j, (word, phrase) in enumerate(
            ((a[i], prefix.format(a[i], b[i])), (z[i], suffix.format(b[i], z[i])))
        ):
            is_link = j == int(reverse)
            if missing and i == index and not is_link:
                continue
            rows.append((i == index, is_link, phrase))
    rng.shuffle(rows)
    result = ()
    for i, (match, link, text) in enumerate(rows):
        if not match:
            continue
        if link:
            l = text.index(b[index])
            via = i, l, l + len(b[index])
        else:
            l = text.index(answer)
            result = ((i, l, l + len(answer)),)
    return Trail("owner" if reverse else "location", tuple(s for _, _, s in rows), q, result, via)
