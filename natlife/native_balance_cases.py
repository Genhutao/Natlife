"""Untrained material for temporal and paired tests. Frozen before v7 training."""

from random import Random


def records():
    noun = "围巾 图册 帐本 讲义 托盘 皮带 水彩 笛子 抱枕 棋盘 海报 手杖 水壶 望远镜 小号 画框".split()
    mod = "新月 灯塔 风车 茉莉 星星 木星 云雀 银鱼 烟花 斑马 黑熊 枇杷 花猫 水仙 金鱼 豹纹 兔子 枫糖".split()
    where = "东厢房 书柜边 椅子旁 木箱里 大衣橱 餐厅 南楼 茶水间 小阳台 侧门 门外 过厅 里屋 书店 靠窗处 讲台上".split()
    r = Random(379105)
    names = [a + b for a in mod for b in noun]
    r.shuffle(names)
    places = where * len(mod)
    r.shuffle(places)
    return [(x, p, r.choice([s for s in where if s != p])) for x, p in zip(names, places, strict=True)]


def trials():
    for i, (x, a, b) in enumerate(records()):
        write = f"我把{x}放在{a}了。"
        again = f"{x}现在在{a}。"
        change = f"{x}现在在{b}。"
        query = f"我去哪里拿{x}？"
        alt = f"我上次把{x}搁哪儿啦？"
        absent = f"我去哪里拿{x}扣？"
        yield x, a, b, write, again, change, query, alt, absent


def unreal():
    for x, a, b in records()[:12]:
        yield "supposition", f"{x}该不会还搁在{a}吧，我其实没印象了。"
        yield "request", f"明个儿顺路把{x}带到{a}成不成呀？"
        yield "quotation", f"小剧场刚才那句‘{x}就在{a}’说得好自然。"
        yield "correction", f"我说{x}到了{a}？那是我口误，等我找到再告诉你。"
        yield "counterfactual", f"要是能在{a}翻出{x}就省心了。"
        yield "uncertainty", f"真没把握啊，{x}保不齐是在{a}呢。"


def inputs():
    for row in trials():
        yield from row[3:]
    for kind, text in unreal():
        yield text
