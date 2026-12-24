"""New minimal pairs. The three locations in a row are unrelated to either object.

Evaluation material only. Freeze this file before fitting the address metric.
"""

from random import Random

PAIRS = {
    "short": (("锤子", "锤子套"), ("汤匙", "汤匙架"), ("镜片", "镜片盒"), ("风铃", "风铃绳")),
    "medium": (
        ("冰蓝耳坠", "冰蓝耳坠盒"),
        ("银杏瓷盘", "银杏瓷盘架"),
        ("彩绘竹笛", "彩绘竹笛袋"),
        ("复古胶卷", "复古胶卷筒"),
    ),
    "long": (
        ("枫木桌面日历", "枫木桌面日历架"),
        ("红檀木雕花梳子", "红檀木雕花梳子套"),
        ("天蓝色旅行水壶", "天蓝色旅行水壶盖"),
        ("奶白色绒布靠垫", "奶白色绒布靠垫芯"),
    ),
    "sibling": (
        ("演出纪念邮票册", "演出纪念邮票框"),
        ("折叠露营椅垫", "折叠露营椅套"),
        ("梨花图案茶杯垫", "梨花图案茶杯盖"),
        ("防雨帆布挎包带", "防雨帆布挎包扣"),
    ),
    "internal": (
        ("宝石蓝手提箱", "宝石绿手提箱"),
        ("牛皮单肩背包", "牛皮双肩背包"),
        ("黄铜长柄剪刀", "黄铜短柄剪刀"),
        ("木雕小鸟胸饰", "木雕小鹿胸饰"),
    ),
    "order": (
        ("熊猫磁贴", "猫熊磁贴"),
        ("白云雪山画卷", "雪山白云画卷"),
        ("星月刺绣挂毯", "月星刺绣挂毯"),
        ("竹兰手绘纸扇", "兰竹手绘纸扇"),
    ),
}


def cases():
    r = Random(994172)
    locations = "东仓库 南门旁 宴会厅 候车室 小舞台 后门口 石桌上 展台旁 北窗边 西客厅 西走廊 美术室 练功房 车棚内 水房里 值班室 工具间 花坛边 木柜里 接待室 课桌下 礼堂里 讲台旁 储物间".split()
    r.shuffle(locations)
    for i, (group, x, y) in enumerate((group, *p) for group, pairs in PAIRS.items() for p in pairs):
        a, b, z = [locations[(i + offset) % len(locations)] for offset in (0, 7, 17)]
        yield dict(
            family=group,
            x=x,
            y=y,
            a=a,
            b=b,
            z=z,
            put=f"我把{x}放在{a}了。",
            second=f"我把{y}放在{b}了。",
            fix=f"我记错了，{x}其实在{z}。",
            check=f"{x}还在{a}，我刚确认过一回。",
            other=f"{y}还在{b}，我刚确认过一回。",
            ask=f"我去哪里拿{x}？",
            contrast=f"我去哪里拿{y}？",
            changed=f"我的{x}得上哪儿去拿呀？",
            alternate=f"去什么地方能把{y}取回来？",
        )


def inputs():
    for row in cases():
        for kind in (
            "put",
            "second",
            "fix",
            "check",
            "other",
            "ask",
            "contrast",
            "changed",
            "alternate",
        ):
            yield row[kind]
