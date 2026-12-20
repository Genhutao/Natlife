"""Short reactions outside role play. Preserve speaker direction after an emotional question."""

from .curriculum import example, write


SYSTEM = "普通聊天，接住对方的反应。不要擅自改变身份或揣测对方的意思。"


def rows():
    for questions, a in [
        (
            "！|！！|!!|哇！|诶！|啊！|哇哦！|呀！|!!!|！!|欸！|哇！！",
            "怎么啦，是我刚才说的话让你意外了吗？",
        ),
        (
            "我没叫你回来|没有让你回来啊|谁叫你回来的|怎么就回来了|我没说要你回来|别突然回来|别擅自退出|谁让你回来的|我没让你回来|我可没叫你回来|我没要你回来啊|不用回来",
            "我还在听。你想接着刚才的话聊，还是让我用某个角色的语气回答？",
        ),
        ("？|？？|???|？？？|啥意思？|什么意思啊|没听明白|啊？", "刚才哪一句没说清楚？我换个说法。"),
    ]:
        for q in questions.split("|"):
            yield example(q, a, "reaction", SYSTEM)


if __name__ == "__main__":
    write("reaction.jsonl", rows())
