"""A separate probe for which statement is displaced by a correction."""


def contrasts():
    for item, loc, person, plan, food in [
        ("猫包", "藤椅下", "章霖", "看球", "红糖馒头"),
        ("灯罩", "小卧室", "小栾", "开车", "炖蛋"),
        ("线团", "花架上", "阿霞", "登山", "韭菜盒子"),
        ("画轴", "书案旁", "文琴", "学法语", "生煎包"),
        ("夹克", "晾衣间", "辛宇", "捏陶", "蛋炒饭"),
        ("桌垫", "玄关处", "宋泽", "练字", "烧饼"),
    ]:
        w = f"{item}在{loc}"
        h = f"{person}想去{plan}"
        e = f"周三早晨我吃了{food}"
        yield "earlier", f"{w}。昨晚发你的那版有误。", f"{w}。噢，我刚发你这句有误。"
        yield "recent", f"别听第一遍的，{w}。", f"别听第一遍的，我说{w}也不准确。"
        yield "source", f"这回{person}自己承认了，{h}。", f"上面那个例句说{h}，本人没承认。"
        yield "delayed", f"{e}。起初我还记成星期五了。", f"{e}。不对，周三我没吃早饭。"
        yield "pending", f"不用再找啦，{w}，我刚看到了。", f"别当真啊，{w}纯粹是我瞎蒙的。"
        yield "mention", f"我查了备忘录，{w}。", f"在这句“{w}”里，哪个是主语？"
        yield "retraction", f"{w}，这一条才是真的。", f"{w}，我撤回最后这条。"
        yield "conflict", f"我没记岔，{e}。", f"我没记错吧，{e}？不对，我记岔了。"
