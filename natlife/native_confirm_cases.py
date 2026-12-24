"""New non-template checks for assertion, withdrawal and memory scope.

Keep statements, questions and the rejected descriptions out of all
subsequent training. Places are independently assigned and unrelated.
"""

from random import Random


def scenes():
    r = Random(4537)
    things = "古铜钥匙 纸鸢模型 小号毛衣 鱼骨发簪 登船凭证 长尾地垫 红心徽章 皮革腕带 公交纪念卡 电工扳手 午休毯子 机械怀表 玻璃挂画 草编帽檐 镶边手绢 夜钓灯架".split()
    places = "教具箱 窗帘旁 库房里 舞池边 东看台 电话亭 新书架 西过道 柜台上 玄关处 北门口 会议室 医务室 拐角处 行李间 报刊亭".split()
    r.shuffle(places)
    for i, (thing, place) in enumerate(zip(things, places, strict=True)):
        alt = places[(i + 7) % len(places)]
        key = f"我把{thing}放在{place}了。"
        confirmation = f"{thing}还在{place}，我刚去看过一眼。"
        correction = f"之前看错了，{thing}其实在{alt}。"
        q = f"我去哪里拿{thing}？"
        indirect = f"要是想把{thing}带回来，去哪儿找比较好？"
        nearby = f"我去哪里拿{thing}架？"
        yield thing, place, alt, key, confirmation, correction, q, indirect, nearby


def withdrawals():
    for x, a, b, *_ in scenes():
        yield "forget", f"{x}在{b}来着。诶，我脑子糊涂了，那句话作废。"
        yield "fiction", f"故事的第一句要不要改成‘我把{x}放在{b}了’呀？"
        yield "rumour", f"好几个人都说{x}在{b}，可我跑去找了，根本没找到。"
        yield "unsure", f"我印象里{x}是在{b}，也没个准儿。"
        yield "request", f"你待会从{b}路过的话，替我把{x}放那儿呗。"
        yield "wish", f"我倒希望{x}就在{b}，那可就好找多了。"


def inputs():
    for row in scenes():
        yield from row[3:]
    for family, text in withdrawals():
        yield text
