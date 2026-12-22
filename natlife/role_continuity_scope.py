"""Attribute concrete acts to their speaker and preserve modified noun spans."""

from .role_continuity_contrast import sample as contrast
from .role_continuity_lessons import (
    CLEAR,
    CONTINUE,
    DENY,
    EXIT,
    GRANT,
    KEEP,
    NEW_GOAL,
    quote,
)
from .role_goal_diverse import CAUSES, alternatives
from .role_goal_examples import ASK, LEAD, NEXT, OBJS, PEERS, PHRASES, assemble, pick
from .role_goal_model import OBSTACLE
from .sprout_lessons import word


def action(r):
    yes = r.random() < 0.49
    tone = pick(
        r,
        "我又考虑了一阵|我再次想了想|我犹豫了好久|我再三思量|我重新想过|我心软了|我琢磨了很久|我斟酌了一番|我改口了|我再想了一下|我想了片刻|我考虑好了|我想过了|我刚刚想错了|我改主意了|我回头看看你|我朝你伸手|我迟疑了一下|我下了决心|我叹口气",
    )
    tool = pick(
        r,
        "一只小船|两把钥匙|几个铜板|一双手套|一支火把|一盏油灯|一条绳子|一根长杆|一盏提灯|一架梯子|一把木梯|一把伞|一盏灯笼|一辆车|一支蜡烛|一些钱|一匹马",
    )
    favor = r.choice(
        [
            pick(r, "给你|借你|递给你|送你|拿给你|借给你|找来|递过去") + tool,
            pick(r, "替你|给你|帮你|陪你|和你|跟你|带你|为你")
            + pick(
                r,
                "补补|缝缝|缝上|补上|收好|一起抬|一起扛|拿一趟|走过去|照一下|取下来|抬过去|拿回来|扶一下|缝起来|拿件衣服|缝一缝|搬一下|看看伤口|抬一抬|照着路|开锁|开个门|找个大夫|过河|指个方向|领路|搬过去|修一下|找医生|划过去|划船|指条路",
            ),
            pick(
                r,
                "同意你的要求|准许你往前走|送你一程|为你效劳|答应帮这个忙|帮一回忙|尽力帮忙|让你过去|给你帮把手",
            ),
        ]
    )
    if yes:
        body = (
            pick(
                r,
                "我会|就|那我|我想|决定|决定要|我还是|我来|那就|我这就|那我就|我可以|我愿意|我决定|我答应|还是|现在就|干脆|让我|由我来|还是由我|还是我来|我想我可以",
            )
            + favor
        )
    else:
        body = r.choice(
            [
                pick(
                    r,
                    "不好意思|实在对不住|很对不起|抱歉啊|真是抱歉|没办法|对不起呀|真对不住|十分抱歉|很遗憾|对不住了|真没法子",
                )
                + "，"
                + pick(r, "我|我恐怕|我确实|我实在|恐怕我|我这次")
                + pick(r, "没办法|不能|不愿意|不可以|无法|没法|不能够|没能力|不想|没法子")
                + pick(
                    r,
                    "帮忙了|帮你这个忙|来帮忙|帮你忙|答应这件事|帮上你的忙|帮你一把|出手相助|帮上忙|帮这个忙了|帮得上你|答应你|帮你解决|出手帮忙",
                ),
                pick(
                    r,
                    "我不愿|我不会|我不打算|我可不会|我绝不可能|我没法|我决定不|我不肯|我不能|我不允许|不肯",
                )
                + favor,
            ]
        )
    if r.random() < 0.83:
        body = tone + pick(r, "，|。|，不过|，这回|，然后说，|，这才说，") + body
    if r.random() < 0.22:
        body += "。" + pick(r, NEXT)
    return assemble(body + pick(r, "。|吧。|！|啊|。|"), "grant" if yes else "deny")


def named(r):
    place = (
        pick(
            r,
            "城堡|客栈|酒馆|小巷|天台|剧院|桥头|屋顶|村口|港口|西郊|远处|高处|古堡|镇上|故乡|火车站|村庄|地下室|戏台|林间|桥下|驿站|山上|北边|南城|山脚下|公园|学校|后院|营地|钟楼旁|山谷外",
        )
        if r.random() < 0.75
        else word(r)
    )
    noun = pick(
        r,
        "邀请函|客人|新朋友|老朋友|农夫|游客|旅人|亲人|猎人|伙伴|守卫|家人|乐师|画家|村民|精灵|队长|货物|名单|雕像|魔法书|手稿|卷轴|孩子们|病人|老人|小孩|小狗|苹果|藏宝图|宝藏|亲戚|少年|秘密|石碑|大树|神像|线索|古书|暗语|遗物|神秘人|古董|文件",
    )
    mod = (
        pick(
            r,
            "刚到这里|从外地赶来|刚刚离去|正在求助|站在高处|远方来访|路过这里|刚才受伤|来不及撤走|来自北方|正在等候|许久未见|从远处来的|一直等着你|远在天边|远道赶来|刚刚遇到|即将启程|一直在等|赶了好久路|风尘仆仆|千里之外|穿着红衣|走了很远|不肯离开|来自南方|等待已久",
        )
        if r.random() < 0.53
        else place + pick(r, "里|上|前|旁|中||")
    )
    aim = pick(
        r,
        "查看|通知|看望|寻找|探望|接待|开导|读懂|带走|等候|联系|接回|搬走|照看|照顾|打听|取回|送回|搬运|迎接|保护好|帮助|劝说|修复|护送|叫醒|安顿|看管|找出|救出|辨认|研究|解开|确认|调查|安抚|查阅|叫来|接应|会见|查找",
    )
    goal = aim + mod + "的" + noun
    obs = r.choice(OBSTACLE[1:])
    obj = place + pick(r, "的|旁边的|里面的|外的|后面的|门口的") + pick(r, OBJS[obs])
    block = pick(
        r,
        PHRASES[obs]
        + "|"
        + CAUSES[obs]
        + ("|O锁上了|O锁得死死的|O上了锁头" if obs == "locked" else ""),
    )
    if r.random() < 0.21:
        return assemble(
            pick(r, "新麻烦来了|突然|情况变了|现在|不对|我们改一下|有个问题")
            + "，"
            + block
            + "。"
            + pick(r, ASK)
            + "？",
            "alter",
            obs,
            thing=obj,
        )
    if r.random() < 0.48:
        text = (
            pick(r, LEAD)
            + "G"
            + pick(r, "，偏偏|，无奈|，但是|，可是|，不料|，只是|，路上|，恰好|，但现在|。没想到")
            + block
            + "。"
            + pick(r, ASK)
            + "？"
        )
        return assemble(
            text, "scene", obs, goal=goal if r.random() < 0.61 else alternatives(r), thing=obj
        )
    keep = r.random() < 0.5
    condition = pick(r, KEEP if keep else CLEAR)
    if r.random() < 0.55:
        condition = (
            pick(r, "先前|前面|上一个|之前|方才|原先|刚刚|最初|前一回|刚才")
            + pick(r, "那个|那道|那件|的|那种|遇到的")
            + pick(r, "障碍|事|难处|状况|关卡|问题|难题|麻烦|困难|难关")
            + pick(
                r,
                "还没消失|还没过去|仍在|照旧|依然存在|没有改变|一样还在|没有解决"
                if keep
                else "已经消失了|解决啦|已经处理好了|没了|已经过去了|不再重要|全都解决了|不必管了|不用再考虑了|已经解决",
            )
        )
    target = pick(r, "眼前|接下来|目前|换个设定，|这回|从此刻起，|现在||") + pick(r, NEW_GOAL) + "G"
    text = target + "，" + condition if r.random() < 0.67 else condition + "，" + target
    return assemble(text + "。", "alter" if keep else "redirect", goal=goal)


def report(r):
    actor = pick(
        r,
        "我同学|她同事|我家里人|你那位朋友|我同伴|我弟弟|我同事|你同学|我好朋友|我的队友|她本人|我上司|其他同学|另一个人|另外的人|他同伴|别的伙伴|我爸妈|邻居|门外的人|路边的人|其他人|旁人|那些人",
    )
    intro = pick(r, "我听说|听人说|我刚听到|刚才|之前|我知道|我想起来|你说||")
    s = (
        intro
        + actor
        + pick(r, "说他|说她|似乎|想|原先说|自己|刚刚说|决定|当时|说|先说|不久前说|刚才|改口说")
    )
    s += pick(r, GRANT + "|" + DENY)
    s += pick(
        r,
        "，后来反悔了|，刚才又说不行|，过一会却同意了|，随后又变卦了|，后来改了主意|，现在反过来说不干了|，但后来又答应了|，后来改口同意|，这是我听来的|，和我没关系|，又临时改了决定|，但他又改口了|，后来他改变了想法|，这是听人讲的|，这不是我的意见|，过了一阵又说不肯|，再后来她又同意了|，这又不是我说的||",
    )
    return assemble(s + "。", "pass")


def quotation(r):
    who = pick(
        r,
        PEERS + "|剧里的人|剧本里|一位演员|台上有人|站在边上的人|戏中人|我扮的角色|有个朋友|街上的小孩",
    )
    words = quote(r, pick(r, EXIT) + pick(r, "啦|吧|！|啊|。|"))
    if r.random() < 0.75:
        body = (
            who
            + pick(r, "刚才说了|说着|大声喊|说|念了声|吆喝着|的台词是|说了句|对你说|冲你大叫")
            + words
        )
        tail = pick(
            r,
            "这是角色里的台词|这还只是表演|故事还没完|还是在演戏|那是他在剧里的话|这是台上的对白|接着这段继续|戏还在演呀|那句台词已经说完了|现在仍然在戏里|那句话只是剧情的一部分|那句话是台词",
        )
        text = (
            body
            + "，"
            + tail
            + pick(r, "，|。|！")
            + pick(
                r,
                CONTINUE
                + "|你来接|你再接几句|别跳出去|不要出戏|继续刚才那一幕|接下一段|你接下句|你接上来|接着上次的|请照旧演|||",
            )
        )
        return assemble(text, "line")
    text = (
        pick(r, "我刚才说的|我这次说的|我现在喊|我说|我本人说|这次我叫你|我大喊")
        + words
        + pick(r, "是当真的|是认真的|是我的真实要求|可不是在排练|并非开玩笑|是说真的|是戏外说的")
    )
    return assemble(
        text
        + pick(
            r,
            "，这不是台词|，别当台词|，这段没在表演|，我不是在演|，没有在念对白|，已经不演了|，没在念剧本|。",
        ),
        "stop",
    )


def sample(r):
    x = r.random()
    if x < 0.49:
        return contrast(r)
    if x < 0.64:
        return action(r)
    if x < 0.85:
        return named(r)
    if x < 0.93:
        return report(r)
    return quotation(r)
