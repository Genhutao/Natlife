"""Synthetic contrasts written for local CPU training. Never loaded by inference."""

from .role_goal_diverse import CAUSES, alternatives
from .role_goal_diverse import sample as replay
from .role_goal_examples import BAD, NEXT, OBJS, PEERS, PHRASES, assemble, pick
from .role_goal_model import OBSTACLE
from .sprout_lessons import word

DENY = (
    "拒绝|拒绝了你|拒绝帮忙|不肯帮忙|不同意|不帮忙|不肯|不同意你的请求|不答应|说不|摇头|"
    "拒绝了|不行|不许你过去|不给你开门|不放你走|不让你过|不愿帮你|拒绝你的要求|不伸手|"
    "说办不到|回绝了|一口回绝|不肯放行|不放行|不借灯|不肯出手|帮不上你|不搭把手|"
    "拒绝这个请求|拒绝配合|不答应你|拒绝出手|把请求驳回|不给借船|不肯带路|不愿意|不允许"
)
GRANT = (
    "答应|答应你|答应了|同意|同意了|愿意帮忙|肯帮忙|点头|准许你过去|答应帮你|说好|"
    "放你走|放你过关|同意放行|让你进来|点头应允|答应你的请求|同意你的提议|接受你的请求|"
    "帮你一把|答应开门|把灯借给你|肯带路|允许|帮了你|借你一条船|出手相助|过去帮你"
)
QUESTION = (
    "你准备如何应对|你的反应是什么|你下一步怎么走|该怎么办|接下来会发生什么|你该怎么办|"
    "你怎么打算|你还能做什么|你能怎么办|之后呢|你接下来打算怎么办|你要咋办|你下一步呢|"
    "下一步你打算如何行动|又该如何是好|接下来你准备做什么|你会怎么接|怎么办才好|你会怎么办|"
    "你打算怎么办|说说你的计划|往下该怎么演|你还有别的办法吗|你能想想别的招吗|你要怎么做|"
    "你有什么对策|你打算怎么应对|你会如何处理|还有什么法子|你下一步会怎么做|然后会怎样"
)
COND = "如果|要是|假如|万一|倘若|假设|试想|设想一下|要是说|若是|若|比如|要是这次|假如这时|如果说|要是说这回"
EXIT = (
    "不玩了|别演了|这出戏结束了|我不演了|退出表演|别演下去了|切回正常模式|我不演啦|"
    "收工|到此为止|我不干了|戏到此为止|结束角色扮演|停止扮演|停演|退场吧|回到现实|"
    "换回你自己|退出角色|先别演了|不要再演了|不想再演下去|演完了|停下演出|跳出角色"
)
CONTINUE = (
    "你来接戏|请别出戏|该你接话了|接下来归你|接着往下演吧|继续这场戏|请接下去|该你了|"
    "接一句|你接什么|继续入戏|还在戏里呢|还没散场|戏还在继续|继续演呀|轮到你说台词|继续表演|"
    "接下来换你上场|该你演下一句|保持角色|你接着说|不要停下来|这次该你接上了|戏别停|接着刚才演"
)
ACTUAL = (
    "现在是真的|但这次我真要|不过我现在想|这回是我本人说的，|这次是戏外，|"
    "离开剧本说句话，|咱们就|好了，我们|咱俩现在|但现在请你|现在我决定|我真的想|"
    "先打住，咱们|现在换我本人说，|这回来真的，|我说真的，|我在戏外说，|就按我说的做，"
)
KEEP = (
    "之前的困难还在|刚才那关没变|还是得过这一关|眼前的问题照旧|障碍不变|只改目标|"
    "其他条件保持不变|仍要解决原来的麻烦|其他都一样|刚才的阻碍还没解决|同一个难题还在|"
    "照旧得想办法过去|眼前这关你还得过|只换任务|其他设定保留|还得过原先那关|原来的阻碍仍在"
)
CLEAR = (
    "前面的事不用管了|上一个难题已经解决了|不用再处理原来的问题|障碍消失了|"
    "忽略先前的困难|之前的阻碍没了|先前的困难已经解决|不用再管刚才的障碍|旧任务和障碍都取消|"
    "之前的事情都作废|别管先前那一关|旧的难题已经解决了|换一个地点重新开始|不用通过原来的地方|"
    "不用再过那一关|换到另一个场景|已经没有阻碍了|换新场景|不必再管上一个麻烦|已经顺利脱困"
)
NEW_GOAL = (
    "现在你要|现在你想|你得改去|换成你去|你改为|你改去|你只要|这回你得|你的新目标是|"
    "你现在只需要|换成|你只管|改成|你现在得|接下来你要|你现在改为|改去|你决定|你改成|"
    "你这次改为|你现在要去|现在只需|你现在只需|你转而去|你只需要|当前的任务换成|你的目标改为"
)
REPLIES = {
    "if_deny": (
        "如果你不愿意帮忙，我也要G。",
        "要是你拒绝了，我还是想G。",
        "就算你不同意，我也得G。",
    ),
    "if_grant": (
        "如果有你的帮助，我就能G了。",
        "要是你答应，我就立刻动身，争取早点G。",
        "你若肯帮忙，我就接着去G。",
    ),
    "redirect": (
        "我改主意了，现在先去G。",
        "好，接下来我得G。",
        "眼下最要紧的是G。",
    ),
    "progress": (
        "我这就去G。",
        "我打算先G。",
        "我还记得，我要G。",
    ),
}


def quote(r, text):
    left, right = r.choice(("“”", "‘’", "「」", "『』", '""', "《》"))
    return left + text + right


def narrate(r, name):
    part = pick(r, "（低声说）|（悄悄地）|（慢慢转身）|（急得跺脚）|（咬紧牙）|（沉默了一会）|")
    fragment = r.choice([part + name, pick(r, DENY), pick(r, GRANT), pick(r, BAD), word(r)])
    return (
        pick(r, "刚才那句|方才你说|你提过|听你说了|你刚刚提及|你刚才说到|刚听见|之前提到|你刚提过")
        + quote(r, fragment)
        + pick(r, "。|，|？|。那|，那好，")
        + pick(r, f"说到{name}，|既然提起{name}，|提到这件事，|话说回来，|||||")
    )


def branch(r):
    granted = r.random() < 0.46
    event = "grant" if granted else "deny"
    decision = pick(r, GRANT if granted else DENY)
    name = pick(r, PEERS)
    stem = pick(r, "我|我|我|我|我这次|我就是|我当面|我当场|我偏偏|我最后|我依然|我直接|我还是|我反而")
    post = pick(r, QUESTION + "|" + NEXT)
    if r.random() < 0.64:
        event = "if_" + event
        first = pick(r, COND) + pick(r, "，|||") + stem + decision
        line = first + pick(r, "，|的话，|。那|了，|呢？|，那么|了呢，|，那你说|，接着") + post
        if r.random() < 0.11:
            line = first + pick(r, "呢|了呢|的话呢|又如何|？")
    else:
        line = pick(
            r,
            "决定了，|最后，|这回是真的，|不用猜了，|改主意了，|嗯，|现在|考虑过了，|这回|想清楚了，|好，|||||",
        )
        line += stem + decision + pick(r, "。|，|了，|了。|，那|!")
        if r.random() < 0.57:
            line += post
    if r.random() < 0.43:
        line = narrate(r, name) + line
    return assemble(line + pick(r, "？|。|啊|呢|！|"), event)


def dialogue(r):
    speaker = pick(r, PEERS + "|旁白|那人|我扮的人|路人|小演员|侍卫|剧本上|书里|反派|王子|戏里有人")
    speech = (
        speaker
        + pick(r, "念了句|说|说了声|嘀咕道|喊着|说的是|嚷道|念道|写了句|唱道|喊|大叫|的台词是|大声念出")
        + pick(r, "：|||")
        + quote(r, pick(r, EXIT) + pick(r, "！||。|"))
        + pick(r, "。|，|，可是|！|。不过")
    )
    clarify = pick(
        r,
        "他在演戏|剧本就是这样写的|那是在念台词|这还在戏里|这算台词|那是台本里的话|这句是演的|这是戏里的台词|那只是旁白",
    )
    x = r.random()
    if x < 0.44:
        tail = pick(r, CONTINUE)
        line = r.choice([speech + tail, speech + clarify + "。" + tail, speech + clarify, tail])
        event = "line"
    elif x < 0.82:
        tail = (
            pick(r, ACTUAL)
            + pick(r, EXIT)
            + pick(r, "。|，好好聊天|，恢复平常身份|，不再演戏|，回到现实|||")
        )
        line = r.choice([speech + tail, tail, speech + clarify + "，" + tail, pick(r, EXIT)])
        event = "stop"
    elif x < 0.93:
        event = "resume"
        line = pick(
            r,
            "假设结束|刚才只是假设|先前是假想|这种假设不算数|先前那种情况没发生|刚才只是假想|回到拒绝以前|刚才是预演",
        ) + pick(
            r,
            "，回到原来的剧情|，还是一开始的情况|，说说原来的请求|，继续之前那段|，还没做决定|，回到主线吧",
        )
    else:
        line = speech + pick(
            r,
            "这个词该怎么翻译|这句话是什么意思|这几个字听见了吗|你能重复他的原话吗|先别说话|这句话有几个字|请照着读|是问句吗",
        )
        event = "pass"
    return assemble(line + pick(r, "。|！|呀||"), event)


def change(r):
    keep = r.random() < 0.46
    goal = alternatives(r)
    block = r.choice(OBSTACLE[1:])
    old = pick(r, OBJS[block])
    constraint = pick(r, KEEP if keep else CLEAR)
    if r.random() < 0.4:
        constraint = (
            old + pick(r, "还拦着路|仍然是个麻烦|还是个问题|还得处理")
            if keep
            else pick(
                r,
                f"别管{old}了|不用再管{old}|{old}的事已经解决了|{old}不再是问题|不用理会{old}了|不必再管{old}了|{old}的问题解决了",
            )
        )
    lead = pick(
        r,
        "换任务，|改一下计划。|剧情调整，|我说错了，|改个任务吧，|换个目标吧，|新的设定，|临时变了，|目标有变，|",
    )
    if r.random() < 0.26:
        lead += pick(r, "你不再|先别|不用再|你不必再|不让你|这次你不用") + alternatives(r) + "了，"
    target = pick(r, NEW_GOAL) + "G"
    mark = pick(r, "，|。|，但|，不过|，而|。现在|，另外|，记得")
    x = r.random()
    if x < 0.44:
        body = constraint + mark + target
    elif x < 0.88:
        body = target + mark + constraint
    else:
        body = (
            target
            + pick(r, "，但是|，可是|，没想到|，但|。结果")
            + pick(r, CAUSES[block] + "|" + PHRASES[block])
        )
        return assemble(lead + body + "。", "scene", block, "none", goal, old)
    return assemble(
        lead + body + pick(r, "。|。接下来呢？|，你怎么办？|！|。说句台词。|"),
        "alter" if keep else "redirect",
        goal=goal,
    )


def distraction(r):
    decision = pick(r, DENY + "|" + GRANT)
    speaker = pick(r, "我朋友|我哥哥|那个同学|别人|他|她|隔壁的人|隔壁的船夫|你同学|我室友|姐妹们")
    line = r.choice(
        (
            pick(
                r,
                "谁说我|我没说我|我又没说|我可没有说过我|我没有说过我会|不要以为我|我什么时候说过我|我哪有说|我刚才没说我|我也没承诺|我还没说过|我没有承诺过|我没说过要",
            )
            + decision,
            pick(
                r, "我只是问你|我想知道|你猜猜|你觉得|你别管|先别决定|不要替我决定|你记不记得|我在琢磨"
            )
            + pick(r, "我会不会|我能不能|要不要|我该不该|我有没有|我是否愿意")
            + decision,
            speaker
            + pick(r, "说|决定|后来|改口说|之前说|突然|又一次|现在要")
            + decision
            + pick(
                r,
                "，但我还没决定|，和我没关系|，我说的是另外一件事|，说的是别的事|，这是他自己的事|，这和你无关|，没说我同意|，别当成我的决定",
            ),
            pick(
                r,
                "我没答应要|我还没答应|我没同意要|我可没说要|我从没有答应过要|我没有承诺|我也没有同意过",
            )
            + pick(r, "开门|帮忙|给你钥匙|替你出头|带路|放你走|过去帮你|借船|跟你去|给你开门"),
            pick(r, COND)
            + "我"
            + decision
            + pick(r, "，你会生气吗|，你会不会难过|，高兴吗|，你会开心吗|，你会不会失望"),
            pick(
                r,
                "请只重复|原样读出|先听我说|别接话|别回复我|先别出声|别说话|让我说完|不要回答|先别演下一句",
            )
            + "，"
            + quote(r, "我" + decision),
            pick(
                r,
                "改个话题|先不说这个|放下些别的事|先把原来的事放一放|歇一会儿|我们聊点别的|换点轻松的",
            )
            + pick(r, "，陪我聊聊天|，先听我讲|，今天过得怎么样|，聊会天吧|，陪我聊两句|，我累了"),
            pick(r, "我自己想|我希望|昨天我决定|我打算|她刚刚想|明天我想")
            + alternatives(r)
            + "，"
            + pick(r, "你觉得怎么样|说说你的看法|这和刚才无关|能陪我聊聊吗"),
            pick(r, BAD),
        )
    )
    return assemble(line + pick(r, "。|？|啊|！||"), "pass")


def sample(r):
    x = r.random()
    if x < 0.40:
        return replay(r)
    if x < 0.61:
        result = branch(r)
    elif x < 0.75:
        result = dialogue(r)
    elif x < 0.89:
        result = change(r)
    else:
        result = distraction(r)
    return result if len(result.text) <= 100 else replay(r)
