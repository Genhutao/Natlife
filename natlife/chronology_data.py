"""Paired time, scope, politeness and interruptions. All supervision is synthetic."""

from .echo_train import CLOCK, PREFIX
from .everyday_lessons import sample as everyday
from .exchange_lessons import sample as exchange
from .fact_variation import varied
from .felt_lessons import sample as emotion
from .participant_lessons import sample as parties
from .reading_data import revisions
from .report_train import sample as original
from .stance_training import AFFECT, KIN, ROLE, choose
from .timeline import symbols
from .trail_data import task

PADDING = "回去的路上|散步那会儿|因为这件事|没什么人陪我|一个人在外面|有点睡不着|一想到那句话|等着消息|我在整理屋子|到家以后|躺在床上|跟人说起这事|我把活干完了|刚跟另一个人聊完|准备出门时|你来之前|那边下雨|想到我的计划|一想到工作|我坐在窗边|刷到一条视频"
CURRENT = "今天|刚才|早上|一开始|最近|刚刚|此刻|眼下|目前|今晚上|刚刚那阵儿|之前|上次|刚才那会儿|我现在|现在|前些天|||"
SCENE = "小猫|大侠|骑士|小熊|冒险家|松栗|小丑|店主|店员|演员|剑客|海盗|反派|咸鱼|说书人|狐狸|山神|云朵|飞行员"
SPEAK = "告诉你|提到|说过|亲口说|跟你讲|承认|说|讲过|觉得|表示|说自己是|说当时|说了|跟你说过"
PEOPLE = (
    "我|我自己|自己|本人|我当时|我今天|我那时|我的心情|我的情绪|我那会儿|自己现在|我真的|我在|当时我||"
)
NEGATION = "何时|哪里|什么时候|哪儿|根本没|并没有|也没|不是没|没|可没|明明没|才没有|又没|何曾|啥时候|几时|从没|好像没|根本就没|没跟你|也没跟人|可没有|没有|压根儿没|没这么"


def make(rng):
    pick = lambda s: choose(rng, s)
    u = rng.random()
    if u < 0.31:
        return original(rng)
    if u < 0.385:
        item = emotion(rng)
        return item.text, "plain"
    if u < 0.54:
        item = rng.choice((parties, exchange, everyday, everyday, varied, revisions, task))(rng)
        if item.family == "ordinary":
            return item.question, "plain"
        if rng.random() < 0.66:
            return item.question, "lookup"
        return item.turns[0], "statement"
    a = rng.choice(tuple(AFFECT))
    prefix = pick(PREFIX) if rng.random() < 0.28 else ""
    final = pick("吧|呀|啊|嘛|了|呢|来着|啦|呵|哦|。|啊喂|哎|？|！|哇||||||")
    f = pick(AFFECT[a])
    g = pick(AFFECT[a])
    degree = pick(
        "非常|真的|有一点|特别|有些|这么|感觉很|感到|有点|挺|比较|那么|真|很|有点儿|蛮|非常的|||"
    )
    feeling = degree + f
    if u < 0.655:
        say = pick(SPEAK)
        deny = pick(NEGATION.replace("不是没|", ""))
        person = pick(PEOPLE)
        text = rng.choice(
            [
                f"我{deny}{say}{person}{feeling}",
                f"我{deny}说过{person}{feeling}",
                f"我{deny}{say}过{person}{f}",
                f"我可没说过{person}会{f}",
                f"{person}没有{feeling}",
                f"其实我一点都不{f}",
                f"你看错了，我没有{f}",
                f"我有说我{feeling}过吗",
                f"我哪有{feeling}啊",
                f"我从来没有自称{feeling}",
                f"我并没有你说的那种{f}的感觉",
                f"我撤回刚才说的{f}",
                f"刚才我说{f}，我收回这句话",
                f"你不要把我当成{feeling}的样子",
                f"说我{feeling}不太对",
            ]
        )
        label = "retract"
    elif u < 0.745:
        label = "plain"
        people = rng.choice(KIN + ROLE)
        text = rng.choice(
            [
                f"{people}没说自己{feeling}",
                f"昨天是{people}自己说{feeling}",
                f"{people}觉得自己{feeling}",
                "我没说我想去，是她要去",
                "没说过我要取消约定",
                f"我没让你演{pick(SCENE)}",
                f"昨天我和{people}一起去逛街",
                f"昨晚听别人说{people}很{f}",
                f"我没说过{people}{feeling}",
                f"你说过自己{feeling}吗",
                "我没说你要走",
                f"我当时是{feeling}，不是{pick(rng.choice(tuple(AFFECT.values())))}",
                f"{pick(PADDING)}，我{feeling}",
                f"我说我{feeling}的意思你懂吗",
                f"我刚才说我自己{feeling}",
                "别急，等我说完",
            ]
        )
    elif u < 0.805:
        label = "address"
        name = pick(SCENE)
        text = pick(
            f"你是哪位|你是谁|你叫啥|你是个什么人|你叫什么来着|你是干啥的|你喊什么|你叫什么名字|你是人工智能吗|你会扮演{name}吗|能陪我扮演一下吗|不许出戏|退回原来的样子|继续扮演{name}|请你扮演{name}|你会爱我吗|你还喜欢我吗|你觉得我怎么样|你能理解我吗|你有自己的意识吗|你看看我|停一下|不演啦|我问你是谁|请介绍下你自己|你是模型吗|现在你是{name}了"
        )
    else:
        past = rng.random() < 0.53
        when = (
            pick(
                CLOCK["yesterday"]
                + "|昨天下午三点|昨天白天|昨晚上|昨天傍晚|昨儿晚上|昨天夜里|昨天临睡前|昨儿个早晨|昨天半夜"
            )
            if past
            else pick(CURRENT)
        )
        label = "past_report" if past else "plain"
        intro = pick(PADDING)
        body = rng.choice(
            [
                f"我{feeling}，{g}得很",
                f"我{f}，{degree}{g}",
                f"我觉得{feeling}",
                f"{intro}，我{feeling}",
                f"我自己{feeling}",
                f"我其实{feeling}，你知道吗",
                f"{intro}的时候一直都{feeling}",
                f"我{feeling}，说不出来那种感觉",
                f"我整个人都{feeling}",
                f"{feeling}，还有点{g}",
                f"我{feeling}，想找你聊一下",
                f"其实我还是会{f}",
                f"{feeling}",
                f"我那会儿真的{feeling}",
            ]
        )
        text = rng.choice(
            [
                f"{when}{body}",
                f"{when}，{body}",
                f"我{when}{body.removeprefix('我')}",
                f"{intro}，{when}{body}",
                f"我之前没告诉你，{when}{body}",
            ]
        )
    return prefix + text + final, label


def sample(rng):
    while True:
        text, label = make(rng)
        if 0 < len(list(symbols(text))) <= 94:
            return text, label
