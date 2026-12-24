"""Additional revision tests written before fitting the paired learner."""


def pairs():
    for obj, loc, who, food in [
        ("折扇", "钢琴边", "白晨", "山药粥"),
        ("线轴", "纸篓里", "关禾", "水果沙拉"),
        ("调色盘", "南窗台", "杜杨", "春卷"),
        ("图钉", "小抽屉", "程涛", "火烧"),
        ("胶片", "收纳箱", "惠霞", "煎饼"),
        ("皮套", "灶台上", "金立", "花卷"),
    ]:
        fact = f"{obj}放在{loc}"
        meal = f"周四中午我吃了{food}"
        parent = f"{who}有点难过"
        yield (
            "latest",
            f"刚才脑子短路，现在记起来了，{fact}。",
            f"我才说{fact}，马上就想起我拿错东西了。",
        )
        yield "certainty", f"回头去瞧了一眼，{fact}，这才对。", f"{fact}？我哪记得住，估摸着是。"
        yield "edit", f"我改一下之前的答案，{meal}。", f"{meal}，等等，记串了，那天我压根没吃午饭。"
        yield "mention", f"我知道{parent}，本人刚跟我讲的。", f"你能不能给“{parent}”换个说法？"
        yield (
            "contrast",
            f"上回是我弄混了。这次查过了，{fact}。",
            f"上回是我弄混了。{fact}是我改口前的答案。",
        )
        yield "scoped", f"{fact}，我划掉的是上个月的记录。", f"{fact}，这条刚写完就发现不能用。"
        yield "report", f"当时我在场，{parent}。", f"{parent}，我只是推测他的心情。"
        yield "late", f"{meal}，至于晚餐我就没印象了。", f"{meal}，其实想来想去也只记得晚餐。"
