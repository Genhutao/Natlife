"""Use the same role name under an order, a prohibition and a handover."""

from .role_entry_data import PERSONAS
from .role_entry_fit import train
from .role_entry_hold import samples


def examples(r):
    if r.random() < 0.895:
        return samples(r)
    p = lambda s: r.choice(s.split("|"))
    role = r.choice(tuple(PERSONAS))
    name = r.choice(PERSONAS[role].split())
    v = p(
        "演|扮演|演|演|扮演|扮|当|扮成|假扮|装成|演个|演一只|演一位|扮一位|去演|扮成一个|假装成|演一下|扮作|扮成|去扮演|演成|演一个"
    )
    q = p("||||||呀|啦|啊|呢|吧|喵|？|。|！")
    x = r.random()
    if x < 0.60:
        return p("|||我说|你|拜托|你就|请你|今天|还是|现在|先|这次|千万|暂时|真的|我希望你") + p(
            "别|别|别|不要|不|不能|不要|不许|不用|不必|暂时别|先别|别再|不要再|不想让你|不让你|没有让你|没让你|别去|不希望你|不可以|请不要|我不要你"
        ) + v + name + q, "block"
    if x < 0.78:
        return p("|||请|可以|你来|你|先|这次你|能|可否|能不能|麻烦你|拜托你") + v + name + q, role
    return p(
        "你|你怎么|昨天还|刚刚|你昨天|之前你|我不知道谁|他|我看过你|我记得你|她说你|我们聊过|他还"
    ) + p(
        "扮演了|演过|扮演过|演了|演过一个|假扮过|扮演过一个|演过一位|演了一位|演过一只|扮成过"
    ) + name + q, "block"


if __name__ == "__main__":
    train(
        "n1_role_entry_intent",
        125895,
        3350,
        48,
        draw=examples,
        excluded=(
            "这次麦克风交给你了，下个话题由你来提。",
            "我记得你昨天扮演了小猫",
            "把扮演小猫吧翻译为英语",
            "换成星期天",
            "换成上午十点",
            "改成周五",
            "我没说让你退出",
            "没让你回来呀",
        ),
    )
