"""Transfer to additional confirmation, quotation, doubt and reverse roles."""


def fresh():
    for obj, l, r in (
        ("胸针", "柜台上", "前厅里"),
        ("沙漏", "天台上", "窗边"),
        ("钟表", "门背后", "墙上"),
        ("胶卷", "纸箱里", "木箱里"),
        ("棋谱", "客房里", "茶几上"),
        ("鞋刷", "脚垫上", "鞋柜里"),
        ("玩偶", "摇篮里", "床边"),
        ("托盘", "厨房里", "茶室里"),
    ):
        q = f"我在哪能找到{obj}？"
        a, b = f"{obj}在{l}", f"{obj}在{r}"
        yield "visit", f"她记得{b}。跑过去才发现，分明{a}。", a, l, q
        yield "reverse", f"我站在这儿看着呢，{b}。什么{a}，都多久以前的事了。", b, r, q
        yield "revision", f"{a}？抱歉啊，给讲岔了！{b}。", b, r, q
        yield "drama", f"两个人在对戏，一个坚持说{b}，另一个偏说{a}。", "", "", q
        yield "unknown", f"一边告诉我{a}，另一边一口咬定{b}。我不清楚信谁。", "", "", q
        yield "query", f"假如他认准了{b}，我能不能反驳说{a}？", "", "", q
