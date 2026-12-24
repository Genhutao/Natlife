"""New transfer check for attention to one asserted clause among alternatives."""


def trials():
    for a, b, c in [
        ("笔筒", "教室里", "读书角"),
        ("刮刀", "木架上", "洗手池"),
        ("台历", "书桌上", "楼梯边"),
        ("手电筒", "储物柜", "窗台上"),
        ("相框", "工作室", "客厅里"),
        ("耳塞", "小包里", "宿舍里"),
    ]:
        x = f"{a}在{b}"
        y = f"{a}在{c}"
        q = f"{a}放在哪儿"
        yield "revision", f"{y}？说颠倒了。{x}。", x, b, q
        yield "restate", f"{y}是你听错的，原话其实是{x}。", x, b, q
        yield "at_end", f"你就记住{x}。说{y}的那条短信是误发的。", x, b, q
        yield "both_wrong", f"我说过{y}，也说过{x}，刚查了两个说法都不对。", "", "", q
        yield "asked", f"要是让我猜{x}还是{y}，我只能扔硬币。", "", "", q
        yield "fiction", f"剧本让她先说{x}再说{y}。", "", "", q
        yield "external", f"传言说{x}，有谁能核实这件事？", "", "", q
        yield "independent", f"我重复一遍。{x}。其他的我没有把握。", x, b, q
