"""Extra compositional supervision for a correction, an attribution or a stage cue."""

from .role_continuity_lessons import (
    ACTUAL,
    COND,
    CONTINUE,
    DENY,
    EXIT,
    GRANT,
    QUESTION,
    REPLIES,
    narrate,
    quote,
)
from .role_continuity_lessons import sample as mixed
from .role_goal_diverse import alternatives
from .role_goal_examples import NEXT, PEERS, ROLES, assemble, pick
from .sprout_lessons import word

VOICE = {
    **REPLIES,
    "if_grant": ("你若愿意，我就抓紧时间G。", "只要你点头，我就能G。", "要是你答应，我就可以G了。"),
    "redirect": ("我换个打算，这回要G。", "好，接下来我得G。", "现在最要紧的是G。"),
    "progress": ("我打算先G。", "我这就动身，争取早点G。", "我还记得，我要G。"),
}
AGREE = (
    "帮你|帮你一趟|给你拿灯|给你借船|带你过河|带你过去|抬一把|拉你起来|帮你个忙|开门放你走|帮你一下|"
    "搭把手|送你去|帮你想办法|借你火把|答应你一回|替你办|给你指路|帮你吧|替你开门|借你一艘船|陪你走|放行"
)
REFUSE = (
    "帮不成|不想帮你|不可能同意|给不了你|绝不答应|不同意帮忙|爱莫能助|办不了|帮不上这个忙|"
    "做不到啊|不想管|不帮你了|不许过去|不愿意帮|没法帮到你|不会借船|办不到啊|不会给你灯|不借|不行的|不放你过"
)
START = "我改口了，|我又想了想，|看你这么急，|这次不一样，|我想通了。|我再三考虑，|我改变主意了，|哎，|哎呀，|好吧，|算了，|这样好了，|慢着，|最后呢，|想了半天，|转念一想，|||||"
ACCEPT = "就让我|我决定要|还是让我来|我这就来|干脆我来|那我来|就由我来|由我|索性我|让我来|我来|还是我来|这回换我来|那这次我就|我可以|我同意|这次我愿意"
DECLINE = "我摇摇头，|我摆手说，|我连忙摇头，|我摇了下头，|我摇头告诉你，|我摇摇头说|我摇头答道，|我无奈地摊手，|我说抱歉，|我摇头，|我叹气说|我直摇头，|我就明说了，|我跟你说了，|我回答说，"
STILL = "我还没决定|我暂时不表态|我再想想|我还在犹豫|先等一等|我先考虑一下|先别催|让我考虑下|我考虑一下再说|我没表态|那是对方的意思|你误会我了|这只是例子|你听错了|我还在想"
QUIET = "先不要发言|等我说完|别抢话|别回我|不许开口|安静一下|暂时不要出声|请不要回复|暂时别说了|听我说|先听我说完|你先别说|先别接话|请你安静|先别回答我|等我把这一段说完|不用回应|不要演下一句|让我先说"
PERSON = "别人|我的朋友|远处的看客|陌生人|她|我家人|他们|她的同伴|他|隔壁的那个人|另一个演员|我提到的那个孩子|我的伙伴|人家"


def actual(r):
    yes = r.random() < 0.5
    if yes:
        decision = pick(r, ACCEPT) + pick(r, AGREE) + pick(r, "好啦|好了|吧|嘛|啊|一次|呀|了|")
    else:
        decision = (
            pick(r, DECLINE)
            + pick(r, "还是我|说我|说|我|这次我|这件事我|我也|我可|我还是|我真的|我现在|我就是|")
            + pick(r, REFUSE)
        )
    before = pick(r, DENY if yes else GRANT)
    first = pick(r, START)
    x = r.random()
    if x < 0.2:
        first = (
            pick(r, "之前我|刚才说|虽然我本来|刚刚明明说|方才我说|上回我|刚刚我|之前说了")
            + before
            + pick(r, "，现在|，不过现在|，可我改口了，|，这会儿|。我改主意了，|，但这回")
        )
    elif x < 0.38:
        first += pick(r, "我演的|我扮的|戏里的我，也就是|我饰演的|我，作为") + pick(r, PEERS)
        first += pick(
            r, "说|答道|大声回答|开口说|小声说|摇头说" if not yes else "说|答道|点头说|高声喊"
        )
        decision = quote(r, decision)
    elif x < 0.52:
        first += pick(r, "我对你说|我说|我看着你说|我说了|我高声喊道|我压低声音说") + pick(r, "：||")
        decision = quote(r, pick(r, GRANT + "|" + AGREE if yes else DENY + "|" + REFUSE))
    tail = pick(r, QUESTION + "|" + NEXT + "||||||||") if r.random() < 0.28 else ""
    if not yes and r.random() < 0.24:
        tail = pick(
            r,
            "自己找别人吧|自己找路吧|你自己解决吧|你另请高明吧|你自己想辙去|你换个办法吧|想个别的主意|找别的路吧",
        )
    line = first + decision + ("，" + tail if tail else "")
    return assemble(line + pick(r, "。|？|。|啊|！|"), "grant" if yes else "deny")


def oppose(r):
    yes = r.random() < 0.5
    choice = pick(r, GRANT + "|" + AGREE if yes else DENY + "|" + REFUSE)
    first = pick(r, "我|我这次|我万一也|假使我|如果换了我|倘使我|一旦我|我到时候|我这里|要是到时候我")
    if first in ("我", "我这次", "我到时候", "我这里"):
        first += pick(r, "如果|若是|假使|要是|若|假如|倘若|万一|假如真的")
    if r.random() < 0.32:
        first = pick(r, COND) + pick(r, "我说|我回答你|我对你说|我直接说|我开口就说|我告诉你")
        choice = quote(r, choice)
    if r.random() < 0.45:
        first = narrate(r, pick(r, PEERS)) + first
    line = first + choice + pick(r, "会怎样|又怎样|又如何|了呢|呢|的话呢||")
    if r.random() < 0.7:
        line += pick(r, "，|？|，接着|，那么") + pick(r, QUESTION + "|" + NEXT)
    return assemble(line + "？", "if_grant" if yes else "if_deny")


def restraint(r):
    yes = r.random() < 0.5
    decision = pick(r, GRANT + "|" + AGREE if yes else DENY + "|" + REFUSE)
    who = pick(r, PERSON)
    line = r.choice(
        (
            who
            + pick(r, "现在|也|之前|当时|决定|改口说|回答说|后来|这回|突然")
            + decision
            + pick(
                r,
                "，这只是他的话|，跟我无关|，这不是我的意思|，我可没这么说|，你别搞错了|，我只是转达|，那不是我|，和我无关|，我可还没有答复",
            ),
            pick(r, QUIET) + "，" + pick(r, STILL),
            pick(r, STILL) + "，" + pick(r, QUIET),
            pick(r, QUIET)
            + "，"
            + pick(
                r,
                "让我想清楚|我在看剧本|轮我发言|这次轮我说|我还没讲完呢|等我解释|现在由我说|这句话不用你接|我要说下一段",
            ),
            "我"
            + decision
            + pick(
                r,
                "？怎么说起这事|？怎么会这样说|？你怎么突然提这个|？我什么时候说过|？是谁说的|？别开玩笑了|？你确定听清了|？没说过吧|？我还没答应啊|？我有这样说过吗",
            ),
            pick(r, STILL),
            pick(r, "你说我|你怎么说我|怎么都说我|你觉得我|他以为我|她听成了我|你以为我")
            + decision
            + "，"
            + pick(r, STILL),
            pick(r, "我非常|我还|我好|真的好|我很|我一直|我依然|我真的|我")
            + pick(
                r,
                "爱你|在乎你|喜欢你|担心他|想你|想抱抱你|心疼你|觉得难过|不想上班|烦恼|担心你|好奇|困了",
            )
            + pick(r, "啊|呀|哦|呢|啦|了|"),
            pick(r, "我想演|我想当|我想扮一回|下一幕我演|你喜欢演|我喜欢当|我们下场演|我想换成")
            + pick(r, ROLES)
            + pick(r, "怎么样|行不行|你觉得好吗|你说呢|可以吗|好不好"),
            pick(r, "你记不记得|还记得吗，|想问你|再跟我说说")
            + pick(r, "你是谁|我叫什么|前面那句话|我上一句|演戏这件事|谁是主角")
            + "？",
            pick(
                r,
                "我没有说过要|我又没有答应|没说我要|哪有说我会|何时说过要|哪里说过要|我没说好要|别以为我要",
            )
            + decision,
            pick(r, "我打算|我也想|他们在讨论|朋友说他想|你觉得谁可以")
            + alternatives(r)
            + "，"
            + pick(r, STILL),
        )
    )
    return assemble(line + pick(r, "。|？|。|呀|呢|"), "pass")


def scene_boundary(r):
    exit_line = quote(r, pick(r, EXIT))
    person = pick(r, PEERS + "|" + PERSON + "|台词|剧本|剧里人|某人|我演的店长|剧中人物")
    fragment = person + pick(r, "说了句|写着|的台词是|说的|喊道|说|低声说|说了一声|提到") + exit_line
    stage = pick(
        r,
        "这是舞台上的话|这不是我的命令|这只是一句对白|这是戏里的事|这是角色说的话|不要当真|这是假装的|我在演戏|这是剧本里的|字面意思别当真|只是句台词|那是旁白说的",
    )
    outside = pick(
        r,
        "我是认真的|这次是本人的要求|我说真的|这是戏外说的|我本人要停|这是我本人的意见|这次真不是台词|这回不是扮演|这次不算台词|这是我在戏外说的",
    )
    x = r.random()
    if x < 0.42:
        line = r.choice(
            [
                fragment + "，" + stage + "，" + pick(r, CONTINUE),
                pick(r, CONTINUE) + "，" + fragment + "，" + stage,
                pick(r, "我说的|刚刚的|前面那句|刚才喊的|我念的|演员说的") + exit_line + "，" + stage,
                pick(r, "先不退出，|别跳出角色，|不要停，|继续演，") + fragment + "，" + stage,
            ]
        )
        event = "line"
    elif x < 0.75:
        request = pick(r, ACTUAL) + pick(r, EXIT)
        line = r.choice(
            [
                "我说" + exit_line + "，" + outside,
                request
                + "。"
                + quote(r, pick(r, CONTINUE))
                + pick(r, "只是句台词|才是台词|是剧本里的对白|是别人说的"),
                fragment + "，" + stage + "。但" + request,
                request + "，" + outside,
            ]
        )
        event = "stop"
    elif x < 0.90:
        line = pick(
            r,
            "刚刚只是假定|预演过了|上句是设想|刚才是演练|我说的是假设|我说了只是假如|先别假设了|不是真的|如果那段结束了|回到实际情况",
        )
        line += "，" + pick(
            r,
            "我还没有拒绝|我还没有答应|还没提条件|重说一下刚才的请求|还是最初那个情况|回到以前的剧情|接回原先那场|按原来的情况来|我并未真的说不|回到原先的问题",
        )
        event = "resume"
    else:
        line = fragment + "，" + pick(r, QUIET)
        event = "pass"
    return assemble(line + pick(r, "。|！|。||"), event)


def sample(r):
    x = r.random()
    if x < 0.54:
        return mixed(r)
    if x < 0.72:
        row = actual(r)
    elif x < 0.80:
        row = oppose(r)
    elif x < 0.93:
        row = restraint(r)
    elif x < 0.99:
        row = scene_boundary(r)
    else:
        name = word(r)
        row = assemble(
            pick(r, "我现在改成P|我改演P|这回我来当P|我换个身份演P|我换成P|我改扮P|我换成演P") + "。",
            "cast",
            peer=name,
        )
    return row if len(row.text) <= 100 else mixed(r)
