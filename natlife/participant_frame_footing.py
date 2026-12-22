"""Train the participant reader to separate quoted reminders from a current request.

The cue body may name a different person. Only the live clause supplies
bindings. All names, messages and role annotations are generated locally.
"""

from dataclasses import replace

from .participant_frame_compose import sample as replay
from .participant_frame_lessons import (
    Example,
    choose,
    name,
    people,
    quote,
    sentence,
    utterance,
)
from .participant_frame_vary import vary


def reminder(r, cast):
    a, b, c = cast
    extra = name(r)
    about = r.choice((a, b, c, b, b, extra))
    body = r.choice(
        (
            f"{about}是中间人",
            f"{about}替人捎口信",
            f"消息给了{about}",
            f"{a}先请{b}帮忙",
            f"{c}后来才听说",
            f"是{about}告诉我的",
            f"由{b}代传",
            f"{a}说的那件事",
            f"最后问问{c}",
            f"那得由{b}去一趟",
            utterance(r),
        )
    )
    mark = choose(
        r,
        "你说过|你前面讲|我听见你说|你上句讲的|你方才说|刚聊到|说到|你曾说|还记得|引用上句|你问|之前提起了|你前面说了",
    )
    after = choose(r, "。|，|对吧。|这几个字。|这事先放一放。|。对了，|。再问一句，|啊。")
    return mark + quote(r, body) + after


def sample(r):
    p = r.random()
    if p < 0.52:
        return replay(r)
    cast = people(r, "relay")
    if p < 0.74:
        cast[1] = name(r)
        if len(set(cast)) != 3:
            return replay(r)
    intro = reminder(r, cast) if r.random() < 0.81 else ""
    if p < 0.63:
        return Example(
            intro
            + choose(
                r,
                "你给我唱首歌行吗|帮我翻译一下|请扮演一位旅行者|我能请教点别的问题不|算了不提这件事|这次不用转告了|我还在等他回信|你能理解那句话吗|那就这样吧|我可以先问点事吗|你来扮演这里面的主人公|这只是你的说法|你是不是不想理我|想听我说说吗|我有点心烦|帮我换一种说话方式|当时的语气好像有点冲|我是说我本人|留个座位给我|接着演|我不想再传话了|能不能学他的语气说晚安|我会告诉她的",
            )
        )
    body = utterance(r)
    family, edit, act = "relay", "read", "forward"
    if p < 0.83:
        where = choose(r, "立场|身份|视角|口吻|人称|角度|语气|位置")
        how = choose(
            r,
            "转达|传过去|把那段话捎过去|传话|向对方转述|带个口信|把这话告诉对方|帮忙带话|转告|替人捎信|把原话说给人家听",
        )
        prep = choose(
            r,
            "若是B|现在你就是B|假设让B来说|设想你作为B|请你代入B|让B自己开口|设身处地当作B|这次由B开口|站在B的@|用B的@|现在请以B的@|改用B的@|假定你是B|从B的@出发",
        )
        start = choose(
            r, "|好，|轮到你了，|刚聊到这个人，|我换个问题，|示范一下，|那就|接着说，|先别解释，"
        )
        if r.random() < 0.18:
            prep = choose(
                r,
                "用传信人的@|咱们从带话那人的@出发|想象你是那个传话的|请直接代入中间人|当你是邮差|假如你是跑腿的人|让负责传达的人来讲",
            )
        else:
            if r.random() < 0.25:
                intro += r.choice(("我知道了，", "刚才你也说到了", "你提过")) + cast[1] + "。"
        final = choose(
            r,
            "该如何#|你打算怎么#|要怎样#呢|请#一次|请你#给我看看|你会咋#|怎么开口#|会如何跟对方说|现在#试试|你会怎么说给对方听|请把口信完整地传一遍|再#一遍行吗|你来#一回",
        )
        pattern = (
            (start + prep + choose(r, "，|。|，那么|的话，|，接下来") + final)
            .replace("@", where)
            .replace("#", how)
        )
    elif p < 0.91:
        act, pattern = r.choice(
            (
                ("via", "中途是谁帮着带的话"),
                ("source", "这个请求是谁最早提出来的"),
                ("target", "准备转给哪一个人"),
                ("chain", "按委托、传达、接收的顺序讲一下"),
                ("speaker", "原话里那个我指哪一位"),
                ("listener", "留言里的你在说谁"),
                ("quote", "把原话再念给我一次"),
                ("quote", "口信的原文怎么说"),
                ("via", "从A那里带话的人是哪个"),
                ("target", "B要捎给的那个人是谁"),
            )
        )
    elif p < 0.96:
        edit = "new"
        act = choose(r, "none|none|none|chain")
        pattern = (
            choose(
                r, "A交代B给C递一句口信|A让B把这事捎给C|B替A给C传话|A托B把话说给C听|A拜托B替自己告诉C"
            )
            + choose(r, "，内容是|，那句话是|。留言如下|：|。说的是")
            + quote(r, "O")
        )
    else:
        family = "teach"
        act, pattern = r.choice(
            (
                ("teacher", "现在由谁负责教"),
                ("student", "那该由谁来学呢"),
                ("pair", "你和我谁来教谁来学"),
                ("ask", "你当徒弟，先问师父该怎么开始"),
                ("show", "那师父先给我做一次示范吧"),
            )
        )
    row = sentence(pattern + choose(r, "。|？|！|吧|呀|呢？|"), cast, body, family, edit, act)
    if r.random() < 0.34:
        row = vary(r, row)
    if len(intro) + len(row.text) > 94:
        intro = ""
    return replace(
        row, text=intro + row.text, bounds=tuple(v + len(intro) if v else 0 for v in row.bounds)
    )
