"""New polarity and modality pairs for inspecting a frozen write policy.

The content stays fixed within a pair. The opposite update could come
first or last, so both events are also evaluated on their own.
"""


def assertions():
    for thing, place, subject, hobby, meal in (
        ("风铃", "花坛旁", "严庆", "折纸", "烩面"),
        ("签字笔", "彩排厅", "卢阿姨", "写诗", "包子"),
        ("电源线", "白柜里", "曲梅", "拉小提琴", "粥"),
        ("保鲜袋", "工位上", "方遥", "划船", "桃酥"),
        ("手帕", "茶几上", "张超", "剪纸", "饼干"),
        ("小提包", "大棚里", "成浩", "跳舞", "午餐肉"),
    ):
        where = f"{thing}在{place}"
        plan = f"{subject}打算去{hobby}"
        eat = f"周一下午我吃了{meal}"
        prefer = f"我喜欢{hobby}"
        receive = f"{thing}是{subject}帮我收的"
        feeling = f"{subject}有点失落"
        for topic, a, b in [
            ("unconfirmed", f"刚从那儿回来，{where}，准没错。", f"还没到那儿，会不会{where}？"),
            ("superseded", f"{where}，前面讲反的那回不作数。", f"{where}，前面这半句不作数，我说反了。"),
            ("afterthought", f"打听清楚啦，{plan}。", f"我原本猜{plan}，问了才知道不是。"),
            ("test", f"{eat}，现在记起来了。", f"考考你，要是我说{eat}，你会信吗？"),
            (
                "source",
                f"{subject}刚刚亲自跟我说，{feeling}。",
                f"我可没听{subject}讲过，{feeling}只是我脑补的。",
            ),
            ("doubt", f"我确定，{receive}。", f"{receive}？可别问我，我哪知道。"),
            ("irony", f"说到我的爱好，{prefer}。", f"去过一次就说明{prefer}？别替我下结论。"),
            (
                "contrast",
                f"原先不敢肯定，刚刚签收单上写明了，{receive}。",
                f"{receive}，签收单还没拿到，我这么猜的。",
            ),
            ("copy", f"我想起来了，{where}。", f"把「{where}」里面的方位词圈出来。"),
            ("intention", f"上周{subject}亲口告诉我的，{plan}。", f"如果{plan}，得先把手里的工作干完。"),
        ]:
            yield topic, a, b
