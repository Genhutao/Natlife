"""Passive and attributed decisions under real, conditional and corrected readings."""

from .role_continuity_lessons import COND, CONTINUE, DENY, GRANT, QUESTION
from .role_continuity_travel import sample as replay
from .role_goal_diverse import alternatives
from .role_goal_examples import ASK, LEAD, NEXT, assemble, pick
from .sprout_lessons import word


def passive(r):
    yes = r.random() < 0.45
    decision = pick(
        r,
        "接受|批准|同意|应允|允许|认可|准许|采纳"
        if yes
        else "拒绝|回绝|否决|驳回|拒绝|拒之门外|挡回去|婉拒|拒绝帮助|拒绝放行|一口回绝|拒绝了请求",
    )
    who = pick(r, "你|你|你|你这回|你的要求|你的请求|刚刚的请求|你刚提的要求|你的求助|你那番话")
    how = pick(
        r, "真|已经|现在|的确|确实|刚刚|事实上|终于|正式|当真|这次|当场|真的|现在已经|最后|又|||"
    )
    adverb = pick(r, "当面|正面|直接|正式|明确|明确地|亲口|又一次|当场|亲自|||")
    statement = (
        who
        + how
        + pick(r, "被我|让我|被我|被我|遭到我")
        + adverb
        + decision
        + pick(r, "了|啦|了啊|了|了|")
    )
    if r.random() < 0.25:
        statement = (
            pick(r, "这回是|这算是|现在是|这是我|这次是|现在就是|这下是")
            + pick(r, "实实在在的|真正的|明确的|现实中的|当面的|确实的|真实的|直接的|正式的")
            + decision
        )
    x = r.random()
    if x < 0.19:
        return assemble(
            pick(r, COND) + statement + "，" + pick(r, QUESTION) + "？",
            "if_grant" if yes else "if_deny",
        )
    if x < 0.32:
        return assemble(
            pick(r, "谁说|又不是|我没说过|我只是在想|别乱说|你以为|我还没说过|没说|我不记得说过")
            + statement
            + "。",
            "pass",
        )
    return assemble(
        statement
        + pick(r, "，|。|！")
        + pick(
            r,
            CONTINUE
            + "|"
            + NEXT
            + "|往后演|接着演下去|然后呢|继续这幕戏|接着刚才演|再说下去|你接下去|该你演了|往下演|再来一句|||",
        )
        + pick(r, "。|呀|。|吧|！|？|"),
        "grant" if yes else "deny",
    )


def correction(r):
    yes = r.random() < 0.5
    why = pick(
        r,
        "我刚刚讲错了|我之前弄错了|我想错了|上一句我说反了|前面那句不对|刚说错话了|我表达反了|我前面说反了|我想清楚了|我弄错了|不对|我改个主意|我说反了|我原来没搞清楚|我刚才口误了|我讲反了|刚才说得不对|我现在想法变了|原先那话不算|我收回刚才的话|刚才我的表达有误|上句有误|我先前说错话了",
    )
    choice = pick(r, GRANT if yes else DENY)
    first = pick(r, "等一下，|等等，|好，|哦，|嗯，|抱歉，|慢着，|其实|我看|好吧，|||")
    if r.random() < 0.22:
        line = (
            first
            + why
            + "，"
            + pick(
                r,
                "我没说要|刚刚不是我说|那是别人说|他才是那个|是我朋友说|是他决定|我可没说我|我还没决定是否|我同事才说|我没说过我会",
            )
            + choice
        )
        return assemble(line + "。", "pass")
    line = (
        first
        + why
        + pick(r, "，|。|，我说的是|。所以|，其实|，这次")
        + pick(r, "我|我|我现在|我还是|我是|我会|我真的|我就|我其实|我这回|我明确|我确定|我现在就")
        + choice
    )
    return assemble(line + pick(r, "了。|！|。|呀。|。|了|啊|"), "grant" if yes else "deny")


def crossing(r):
    group = r.randrange(3)
    noun = pick(
        r,
        (
            "桥|浮桥|拱桥|石桥|木桥|便桥|铁桥|古桥|大桥",
            "渡船|渡轮|渔船|小舟|小船|帆船|舢板|小艇",
            "江|河|河流|溪|湖|涧|河面|江面",
        )[group],
    )
    obj = (
        pick(r, "旧|东边的|山脚下的|北边的|海边的|码头的|原来的|村边的|那座|老|前面的|小|") + noun
        if r.random() < 0.45
        else word(r) + noun
    )
    body = pick(
        r,
        (
            "O让洪水冲走了|O被河水冲垮了|O被大水冲坏了|O叫大水冲断了|O让人拆了|O让水冲塌了|O被洪水冲断了|O让人毁了",
            "O撞上石头沉了|O触礁了|O搁浅停运了|O翻了|O被风浪打翻了|O触礁损坏了|O撞坏了|O进水沉没了|O撞上暗礁沉没了",
            "O上连一艘船也没有|O上没一条船|O上连船都找不到|O上连条船也看不见|O没有任何渡船|O上连个船影都没有|O连渡口都找不到|O上一艘船都找不到|O上连可以过去的船都没了",
        )[group],
    )
    text = (
        pick(r, LEAD)
        + "G"
        + pick(r, "，不巧|，偏偏|，却发现|，无奈|，可是|。这时|，但|，不料")
        + body
        + "。"
        + pick(r, ASK)
        + "？"
    )
    return assemble(text, "scene", "water", goal=alternatives(r), thing=obj)


def sample(r):
    x = r.random()
    if x < 0.60:
        return replay(r)
    if x < 0.77:
        return passive(r)
    if x < 0.91:
        return correction(r)
    return crossing(r)
