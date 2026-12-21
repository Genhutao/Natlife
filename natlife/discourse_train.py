"""Rehearse minimal pairs and examples without importing evaluation sets or private transcripts."""

from .clue_lessons import sample
from .discourse import INTENTIONS, Discourse, DiscourseForm
from .exchange_form_train import lesson as original
from .form_balance import train as train_form
from .meaning_train import lesson as base
from .redirect_train import train


def lesson(r):
    def pick(s):
        return r.choice(s.split("|"))

    u = r.random()
    if u < 0.59:
        return base(r)
    if u < 0.66:
        text, act, _, _ = sample(r)
        if act == "plain":
            return base(r)
        return text, "pass", "explicit", "plain"
    start = pick(
        "那|可|嗯，|好啦，|那我问你|你说，|所以|诶|我想知道|我其实想问|你先说说|欸|哎|就想问问|我问的是|你告诉我|那你来回答|你可以告诉我|我没问你叫什么，|我没让你改名字，|小猫咪，|骑士，|猫猫|反派大人，|好奇，|真的假的，|那请问|喵，||||||||"
    )
    end = pick(
        "啊|嘛|。|呀|呢|么|喵|喵？|啊？|呀？|呢？|吗？|吗|吧|么|诶|啦|来着|？|?|呢喵|嘛喵|呀喵|！|||||"
    )
    form = "plain"
    if u < 0.74:
        q = "idea_love"
        noun = pick(
            "爱|爱|爱|爱|爱一个人|爱情|真正的爱|喜欢|喜欢别人|爱上一个人|真爱|恋爱|喜欢一个人|喜爱|爱与喜欢|爱这种感情|爱意"
        )
        text = pick(
            "你知道什么是X|你知道什么叫做X|懂什么叫X|你明白X是什么|你晓得X是什么意思么|你听说过X|你觉得X是什么|你怎么理解X|你懂X|你会怎么形容X|你知不知道什么叫X|你理解什么是X|你理解X吗|你说X是什么东西|你看X到底是什么|你能懂得X吗|你能给我讲讲什么叫X|你眼中的X是什么样的|怎么样才算X|X是个啥|X指的是什么|X是什么感觉|X究竟是什么|你认为X是什么|你对X的理解|啥叫X|聊聊X|何为X|什么才叫X|什么叫X|什么是X|你相信X|X的含义|X是什么|X是什么意思|你能解释一下X吗|说说你眼里的X"
        ).replace("X", noun)
    elif u < 0.81:
        q, form = "affinity_why", "why"
        v = pick(
            "喜欢我|喜欢我|对我好|愿意陪我|愿意陪着我|这么喜欢我|喜欢上我|爱我|爱我|想靠近我|愿意理我|想跟着我|想和我聊天|那么在乎我|偏爱我|对我有好感|喜欢跟我聊天|喜欢和我待在一起|对我这么好|对我这么温柔|对我这么有耐心|对我动心|一直跟着我|选择我|对我有兴趣"
        )
        text = pick(
            "你为什么V|你干嘛要V|你又为啥V|为什么要V|为啥你V|你怎么会V|因为什么V|为什么你会V|为什么会V|那你凭什么V|说说你为什么会V|是什么让你V|为啥V|为什么V|怎么就V|你为什么会V|为啥要V|怎么这么V|为什么这么V|你V的原因是什么|你说你V，为什么|V是为什么|V总有个理由吧|V的理由呢|能说说V的理由吗|V是因为什么|你说V，那原因呢|到底是什么原因让你V|我想听你V的理由"
        ).replace("V", v)
        if r.random() < 0.23:
            text = pick(
                "喜欢我哪一点|你看上我哪了|我哪一点让你心动|喜欢我什么|我有什么值得喜欢的|你喜欢我哪儿|你爱我哪一点|你喜欢我哪里|我哪里值得你喜欢|你最欣赏我的哪一点|你觉得我哪里好|喜欢我什么地方|你到底看上我什么了"
            )
    elif u < 0.847:
        q = "turn_page"
        text = pick(
            "换个话题聊|聊点其他的|换话题|先扯点别的|那件事先放一放|咱们聊点其它的|我不想说这个了|换个事情聊|说点别的|聊别的事|暂时不聊这个|咱们换个话题|别说这件事了|跳过这个|别提这个了|聊点别的呗|换个主题|换个话题|不说这个了|换个话题说说|可以换个话题不|换换话题|换个话题好吗|我不想再聊下去了"
        )
    elif u < 0.87:
        q = "concern"
        text = pick(
            "你咋啦|你怎么啦|你还好吗|你没事吧|你怎么回事|你怎么了呀|你咋回事|你是不是生气了|你不开心吗|你是怎么了|你有什么心事|你是不是还难过|你情绪怎么样|你的心情好吗|你在想什么呢|你现在难过吗|你还好么|你心情不好吗|你怎么不说话|你发生什么了|你这是咋了|你心情怎么样"
        )
    elif u < 0.894:
        q = "mutual"
        text = pick(
            "我也喜欢你|我也爱你|我也很喜欢你|我挺喜欢你|我喜欢你啊|我爱你|好想你|喜欢你哦|好可爱我爱了|我超级喜欢你|我特别喜欢跟你说话|我爱死你啦|喜欢你|我喜欢上你了|我很喜欢和你聊天|你真可爱|我觉得你好可爱|小可爱让我摸摸|我喜欢你喵"
        )
    elif u < 0.921:
        form = "demonstrate"
        q = "example"
        text = pick(
            "你能|能不能|可以|要不你|能|你能不能|请你|你来|要不|你可不可以|麻烦你|你可以|可不可以|请|"
        ) + pick(
            "举个例子|举个例|举一个例子|做个示范|给我举例子|举个实际的例子|举个具体例子|举一两个例子|拿个例子|举个例子说明|给我个例子|举点例子|举例说说|举个例子来说明|举例解释一下|打个比方|给个例子|展开举例|举个生活里的例子"
        )
    elif u < 0.957:
        q, form, text = r.choice(
            [
                (
                    "reason",
                    "why",
                    pick(
                        "为什么呢|那是为什么|为什么呀|为啥|为什么|给个理由|说说理由|怎么会这样|你怎么会那么想|什么原因|有啥理由|理由呢|那为什么这么讲"
                    ),
                ),
                (
                    "clarify",
                    "explain",
                    pick(
                        "到底什么意思|具体啥意思|你具体是指什么|听不懂诶|解释一下嘛|你指的是啥|你什么意思嘛"
                    ),
                ),
                (
                    "rephrase",
                    "rewrite",
                    pick(
                        "能不能换个说法|换种表达|换个句子说|换个方式说|换句话呢|换一句话解释|换个句子表示一下|换个说法|重新说一遍"
                    ),
                ),
                (
                    "affection",
                    "plain",
                    pick(
                        "你爱我吗|爱我嘛喵|喜欢我不|你爱不爱我|你会喜欢我吗|你会爱我吗|会喜欢我么|喜不喜欢我|你是真的喜欢我吗|你喜欢我么|你是不是喜欢我|你能爱我吗|喵你喜欢我吗"
                    ),
                ),
            ]
        )
    else:
        q, form, text = r.choice(
            [
                (
                    "pass",
                    "quoted",
                    pick(
                        "有人问她为什么喜欢我|他问我你懂爱吗|她想知道什么是爱|男主对她说我喜欢你|小陈问我为什么喜欢他|他为什么爱我|她怎么会喜欢我|他说他喜欢我|我喜欢她但她不喜欢我|他喜欢我什么"
                    ),
                ),
                (
                    "pass",
                    "casting",
                    pick(
                        "你来扮演例子|请你扮演小爱|你可以扮演晓爱吗|今天你叫可爱|你扮演一个叫喜欢的角色|请叫我小爱|给你取名叫小爱|可以改叫小爱吗|我想让你扮演阿例|演个叫小天的角色"
                    ),
                ),
                (
                    "pass",
                    "plain",
                    pick(
                        "我喜欢下雨天|我不爱喝牛奶|为什么会下雨|什么是爱因斯坦的相对论|你知道什么是爱好嘛|喜欢的爱好|我喜欢的人不是你|不是我喜欢你|我不喜欢你|他说他想我了|我为啥喜欢上她了|你喜欢他哪一点|你觉得她喜欢我吗|我是不是不应该喜欢他"
                    ),
                ),
                (
                    "interests",
                    "plain",
                    pick("你爱好什么|你有什么爱好|你喜欢做啥|你喜欢干嘛|你有哪些爱好|你平时喜欢做什么"),
                ),
                (
                    "food",
                    "plain",
                    pick(
                        "你为什么喜欢吃蛋挞|你喜欢吃什么|你喜欢吃啥|最爱吃什么|你爱吃什么菜|你平时爱吃啥"
                    ),
                ),
            ]
        )
    return start + text + end, q, "explicit", form


def transition(q, form, last, interest, gap, role, concept):
    if concept or form in ("exit", "casting", "quoted"):
        return original(q, form, last, interest, gap, role, concept)
    if gap > 3:
        last = "pass"
    if q in INTENTIONS:
        return (q, "drop" if q == "turn_page" else "replace", "topic" if q == "turn_page" else "other")
    if last in INTENTIONS:
        if q in ("pass", "reason", "example", "rephrase", "repeat", "clarify", "brief") and (
            q != "pass" or form != "plain"
        ):
            if last == "idea_love":
                return (
                    (
                        "example_love"
                        if form in ("demonstrate", "why") or q in ("example", "reason")
                        else "clarify_love"
                    ),
                    "retain",
                    "other",
                )
            if last == "affinity_why":
                return ("because_affection" if form != "short" else "short_affection"), "retain", "other"
            if last == "concern":
                return "respond_concern", "retain", "other"
            if last == "mutual":
                return "mutual", "retain", "other"
        last = "pass"
    return original(q, form, last, interest, gap, role, concept)


if __name__ == "__main__":
    import sys

    if "--policy" in sys.argv:
        train_form(
            15200,
            policy=DiscourseForm,
            rule=transition,
            name="n1_exchange_depth",
            seed=942979,
            source=__file__,
            parent=None,
        )
    else:
        train(
            5200,
            seed=859598,
            sample=lesson,
            parent="n1_meaning",
            name="n1_discourse_depth",
            initial=Discourse.warm,
            source=__file__,
            rate=0.000237,
        )
