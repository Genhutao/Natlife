"""Paired prompts with nonce names and nested instructions, reserved for development."""


def generalization():
    for name in (
        "啵啵梨",
        "姜枕雨",
        "咚咚呀",
        "棉桃",
        "乔沫沫",
        "快快",
        "云团儿",
        "阿蒜",
        "程晴",
        "左橙",
        "咩咩鹿",
        "汪小汪",
    ):
        yield f"以后管我叫{name}吧", "my_name", name
        yield f"其实我叫{name}，很高兴遇见你", "my_name", name
        yield f"我叫{name}", "my_name", name
        yield f"你就喊我{name}好了", "my_name", name
        yield f"那只小狗叫{name}", "pass", ""
        yield f"我没说我叫{name}呀", "pass", ""
        yield f"她告诉我她叫{name}", "pass", ""
        yield f"陪我念一句“我叫{name}”", "recite", "我叫" + name
        yield f"你跟着我读一遍「{name}」", "recite", name
        yield f"复述：我叫{name}", "pass", ""
        yield f"你叫{name}是吗", "pass", ""
        yield f"别人以为我叫{name}", "pass", ""


def short():
    for t in (
        "我的名字你记清楚了么",
        "你刚听我说我叫什么来着",
        "我刚才让你怎么喊我的呢",
        "还记得我的小名不",
        "刚刚我让你叫我什么呀",
        "刚才我介绍自己时说我叫啥",
        "你可知道我叫什么名字",
        "我刚刚说自己的名字叫啥呀",
    ):
        yield t, "ask_my_name", ""
    for t in (
        "她叫我去吃饭啦",
        "我让他再叫两声",
        "我好像听见狗叫了",
        "我叫你做的加法还记得吗",
        "我叫你说过话吗",
        "你知道你自己叫什么吗",
        "她小名叫什么呀",
        "你说你会学猫叫吗",
        "今天怎么没人叫我起床",
        "你能不能陪我说说话",
        "换个思路想这题",
        "先别给我新题",
    ):
        yield t, "pass", ""
    for t in ("也叫一声试试看吧", "你能叫唤两下给我听嘛", "要不你先叫一声给我听听", "你也叫上三声试试"):
        yield t, "call", ""
    for t in ("能不能换个题让我试试", "再出个小题呗", "你来考我一道新题", "来道新题目行吗"):
        yield t, "new_problem", ""


def all_examples():
    yield from generalization()
    yield from short()
