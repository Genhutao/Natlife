"""Additional scene-level evaluation inputs only, frozen before training."""

from random import Random


def visits():
    r = Random(2445501)
    places = "洗衣间 水池旁 西门口 玻璃橱 教学馆 西厢房 西窗边 书桌上 棋室里 大棚内 铁架上 北站厅 门内侧 南仓库 操场边 西楼下".split()
    objects = "油纸伞 雕刻刀 毛呢大衣 乒乓球拍 麦穗干花 丝绒围脖 铜制摆钟 都市地图 虎皮布偶 干草花环 石榴手串 巧克力盒 茶道笔记 水手外套 黄铜哨子 田园画册".split()
    r.shuffle(places)
    for i, (thing, p) in enumerate(zip(objects, places, strict=True)):
        alt = places[(i + 5) % len(places)]
        yield dict(
            thing=thing,
            location=p,
            changed=alt,
            put=f"我把{thing}放在{p}了。",
            verify=f"{thing}还在{p}，刚才经过时又检查了一遍。",
            revision=f"先前倒是在{p}，现在{thing}搬去{alt}了，我亲手搬的。",
            question=f"我去哪里拿{thing}？",
            neighbour=f"我去哪里拿{thing}的包装袋？",
            alternate=f"要找回我的{thing}，往哪儿去呀？",
        )


def inputs():
    for row in visits():
        for key in ("put", "verify", "revision", "question", "neighbour", "alternate"):
            yield row[key]
