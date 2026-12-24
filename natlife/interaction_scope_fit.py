"""Tone, anaphora, indirect word order and neutral first-person contrasts."""

from pathlib import Path
from random import Random

import torch

from .interaction_read import LIMIT, Assessment
from .interaction_read import NAME as PARENT
from .interaction_read_data import (
    AFFIRM,
    COMPLAIN,
    FORM,
    ITEM,
    NEG,
    OTHER,
    POS,
    STYLES,
    TARGETS,
    blocked,
    make,
)
from .interaction_read_fit import train

NAME = "n1_interaction_scope"


def varied(r):
    def p(s):
        return r.choice(s.split("|"))

    a, b = r.sample(("play", "direct"), 2)
    h = p(
        "||||||我嘛，|好吧，|唉|天啊，|在我看来|那我|坦白讲|这么说吧，|可能有点啰嗦，|嗯|其实|话说回来|所以|嗯哼|喵，|不是，|你看，|你知道吗，|说真的，"
    )
    end = p("||||啊|。|哈|呀|欸|啊。|诶|！|吧|耶|~|嘛|呗|喵|呢|啦")
    time = p(
        "刚才|刚刚|上一个回答里|上一回合|前面那回|刚才算那题时|方才|前一题|刚才答题的时候|上道题里|刚才回我的时候|刚才说的"
    )
    past = p(
        "你"
        + time
        + "|"
        + time
        + "你|"
        + time
        + "你给我的|"
        + time
        + "|你"
        + time
        + "的|你"
        + time
        + "那样"
    )
    actor = p(
        "你|你|你|你|你能|你可以|听你|看你|你用|你平时|你这种|你那种|你的|你有时候|你答题时|听到你|小猫你|"
    )
    kind = p("like|dislike")
    intro = p(
        "我|我|我|我|我个人|我真|我比较|我还|我也|我一直|我就是|我可|我就|我特别|我其实|我真的|我还蛮|我还是|我倒是|说来我|我更|"
    )
    feel = intro + (
        p(POS + "|吃|中意|更吃|最吃|爱听|爱看|想听|更愿意听|想看|偏向于|欣赏|喜欢听|挺想看|喜欢看")
        if kind == "like"
        else p(
            NEG
            + "|不乐意听到|讨厌看你|一点也不喜欢|不吃|不爱听|不想听|不想看|讨厌听|不太爱|接受不了|反感|最烦|对付不来"
        )
    )
    positive = p(
        AFFIRM
        + "|太对我胃口了|还挺有趣|很有趣|正是我喜欢的|我吃这套|挺合我意|正合我心意|合我意|让我感觉很有趣|我蛮喜欢的|是我喜欢的风格|我就吃这一套|挺逗的|我很开心|很有意思|令我喜欢|我好喜欢啊"
    )
    admire = (
        positive
        if kind == "like"
        else p(
            COMPLAIN
            + "|让我不太开心|让我生气|我不吃这套|让我很烦|我就不喜欢|我一点也不喜欢|我有点反感|我并不喜欢|我很不喜欢|一点也不好玩|我受不了|不太舒服|我真不爱"
        )
    )
    which = p(STYLES[a])
    word = p(TARGETS[a])
    item = p(ITEM)
    other = p(OTHER)
    _ = p(FORM)  # Keep the original draw order for this curriculum.
    thing = p(
        "回答|做法|说法|风格|答案|感觉|语气|回复|答法|反应|回应|方式|口吻|回话|回答方式|答复|答题风格"
    )
    game = p("玩笑|小玩笑|小调侃|玩笑话|关子|小包袱|那句调侃|小把戏|调皮话")
    link = p(
        "这个|那个|的这个|开的|那个小小的|说的|这样一个|讲的|那句|开的那个|开的这个|卖的那个|故意卖的|那种|卖的|你开的|的那句|那样的|你说的|你卖的"
    )
    about = p(
        "拿这件事|拿这道题|拿答案|算题时|每次|一开口就|一上来就|有时|偶尔|在这种题上|遇到这种问题就|做这种算术题时|每次回复我之前|回答时|有时候|在我问你问题时|在这种时候|拿这种问题|回答前都|做题时|每道题都|接到题目后|"
    )
    suffix = p(
        "||这一套|这种方式|这样的感觉|这种回答|这样的方式|的调调|那一套|这种风格|那样的回应|这招|这样的答法|这一招|这种办法|这一种风格"
    )
    body = p("你|你|你刚好|你可以|你平常|你能|你总是|你先|你回答问题时|") + about + word + suffix
    ex = feel + body
    s2 = feel + actor + which + p("点|一点|一些|些|一点儿|") + p("的|的那种|的这种|式的|风格的") + thing
    s3 = past + link + game + p("，| |") + admire

    def row(s, scope="other", goal="none", tone="none"):
        return h + s + end, (scope, goal, tone)

    yield row(ex, "preference", a, kind)
    yield row(s2, "preference", a, kind)
    yield row(s3, "review", "play", kind)
    yield row(feel + past + link + game, "review", "play", kind)
    yield row(past + about + word + suffix + p("，|，让我觉得|真是|") + admire, "review", a, kind)
    yield row(
        p("我刚才见|我刚才听|我刚刚看到|我听到") + p("你说|你|你那样|你故意") + word + "，" + admire,
        "review",
        a,
        kind,
    )
    yield row(
        p("每次你|有时候你|平时你|你平时|你有时") + about + word + p("，|") + admire,
        "preference",
        a,
        kind,
    )
    yield row(
        p(
            "我今天|我今天才|今天我|我今天就|我暂时|这次我|就这一次我|我现在|这一回我|这道题上我只|只有今天我|这次嘛，我|这一次我|今天就"
        )
        + p("爱听|喜欢|希望|想看|想要看|想听|想让|更偏爱|喜欢听|想要|更想听|希望看")
        + actor
        + about
        + word,
        "temporary",
        a,
        "like",
    )
    yield row(
        p("相对|比起|相比于|和")
        + p(TARGETS[b])
        + p("相比|，|，其实|相比，我觉得|的话，|这类回应我觉得")
        + p(
            "我更喜欢|我爱听|我比较吃|我更希望|我倾向于|我还是喜欢|我更爱|我还是更愿意听|我接受|我喜欢|我更吃|我其实还是喜欢"
        )
        + body,
        "preference",
        a,
        "like",
    )
    yield row(
        p(
            "你印象里|你看平常|你觉得|那平常|你还记得|最近几天|按以往|按印象|凭经验|凭以前的经验|据你观察|根据之前的反馈|你还有印象吗|猜猜看|按以前的反馈|看之前的反馈|根据这阵子的经历|根据你这些天的印象|照以往的情况|按过去|根据这几天的经验|在你看来|一般来说|平时|以前|"
        )
        + p("，||")
        + p("我通常|我最|我更|我平常|我一直|我一般|我会|我比较|我还是|我大概|我以往|我自己|我想|我")
        + p("爱|喜欢|喜欢听|偏向|更偏好|更喜欢|希望|更爱|偏爱|偏好|偏向于|会希望|想听|想看")
        + p(
            "哪种答法|听你怎么回答|哪一类回应方式|你怎样回答问题|你如何答复我|哪种风格的答案|你怎么答题|你怎么答|你怎么回应提问|你用啥语气回复|你"
            + p(STYLES[a])
            + "还是"
            + p(STYLES[b])
            + "|"
            + word
            + "还是"
            + p(TARGETS[b])
        )
        + p("？|吗|来着||呢|吗？|嘛|还记得吗"),
        "query",
    )
    # Statements about an experience not attributable to the current speaker
    sample = r.choice((ex, s2, s3))
    yield row(
        p(
            "并不是说|复述一遍|我才没说过|你又觉得|我就不明白你是怎么得出|我从未说过|我没表示过|你怀疑|我想知道你是否认为|你又猜|不要从这句话推断|你一定以为|我说过这种话吗|谁告诉你的|谁跟你讲的|我没表达过|误以为|你以为|要是你觉得|别只因为|我可没说过|他认为|小林说|你还以为|他讲的是|她重复说|演一下|比如说|替我读|他说的是|如果|就怕你以为|大家都认为|你上次还说|请注意区分"
        )
        + p("||“|：|‘")
        + sample
        + p("？|的|’|”|了吗|呢|的话|是吗|那句话|这种话|，那不是我的意思")
    )
    yield row(other + feel.replace("我", "") + actor + word)
    yield row(feel + other + about + word)
    yield row(feel + other + link + game)
    yield row(
        feel
        + p(
            "今天的|刚才的|刚刚的|上回的|朋友的|前面提到的|你给的|你讲的|我自己的|刚才那个|他刚才的|刚才你说的"
        )
        + item
    )
    yield row(
        sample
        + p(
            "，这句话是我编的|这句话是他说的|是我姐说的|是别人的评价|，这只是个假设|，但这是委婉说法|，是我朋友说的|这句话怎么翻译|这句话是什么意思|，你能复述吗|这句话帮我改写一下|，你怎么会这么想|，这是你自己猜的吧|，这句话不是我说的|，这是假设|其实是在说别人的意见|这句话是我朋友的|，但我说的是别人|这句并非我的意思|那句话我没说过|，这是一个例子|，这不代表我真的喜欢|那是我演的|，开玩笑的|，当我没说|，并不是说我真的这么想|，这句话你记得吗|这句话不是我的原话|，算了，别记|，我收回这句话|，这次别记下来"
        )
    )
    yield row(
        feel
        + p(
            "你想怎么回答就怎么回答|你自己选|你能听懂我说话|你可以自己做主|你能听见我的声音|你这样陪我|你逗我的朋友|你逗猫|你逗小朋友|你逗他玩|你喜欢我|你告诉我喜欢吃什么|你直接回答他的问题|你好好休息|你给我解释一下|你能扮演我的朋友|你扮演反派|你写的程序|看你逗小狗|我朋友讲的笑话|你这个人|你刚才给的数字|你什么都愿意告诉我|认真做事情|你认真听我说话|你刚才说的话|你做的蛋糕|看到小猫跟人玩|听你讲故事|你给别人卖关子|你这个角色的性格|你本来就爱逗别人|我喜欢的人|打游戏|你说的那个地方|听冷笑话|自己作主|开玩笑的电影|那种开玩笑的人"
        )
    )
    yield row(
        p(
            "你能不能|你会不会|如果你|你就不能|怎么不|记得|请|我今天要你|可不可以|先别|我想测试你能不能|我想看看你到底会不会|你怎么|我想看看你是不是|我刚才在测试你能否|你愿不愿意|不如你|我好奇你能否|你刚刚怎么不|有没有可能你|别人想知道你会不会|你为什么不"
        )
        + about
        + word
        + p("了|吧|吗|啊|先|呢|行不行|可以吗|算一下|给我解释一下|再算算|？|给我一个例子|说给我听")
    )
    yield row(
        p(
            "我刚才真是|这段话|这个答案|你的解释|昨天的饭|那天的经历|那个话题|你的分析|这样|上次你算的那道题|你这次的结果|你说的数字|那个故事|你刚才说的结果|你猜的那个理由|这个数|你讲的故事|那件事|这串数字|这个结论"
        )
        + p("，|")
        + admire
    )
    yield row(
        p(
            "你还记得|可不可以告诉我|你能说说|你晓得|你知道|我想知道|你是不是忘记|那他清楚|我不知道|你自己知道"
        )
        + p("我上次|他平时|我平时|我朋友|你自己|他|她|别人|大家")
        + p(
            "最爱吃什么|之前怎么回答的|上次说了什么|爱听什么|平常的喜好|有什么习惯|的意图|在想什么|这次希望你做什么|当时为什么让你算吗|上次你给我的答案吗|是怎么回答这个问题的|我喜欢什么|还需要我补充什么|有没有记住|我先前的目的是什么|喜欢的人|喜欢什么样的猫|喜欢什么风格的画|开不开玩笑|爱不爱打趣你|喜欢听谁开玩笑|开玩笑的原因吗"
        )
    )


def data(seed):
    old = make(937173)
    prior, held = old
    r = Random(seed)
    rows = {}
    exclude = blocked()
    clash = set()
    for _ in range(3940):
        for s, v in varied(r):
            if len(s) > LIMIT or s in prior or s in clash or exclude(s):
                continue
            if s in rows and rows[s] != v:
                rows.pop(s)
                clash.add(s)
            else:
                rows[s] = v
    held = set(r.sample(sorted(rows), 2900))
    return [(old, 0.46), ((rows, held), 0.54)]


def run(seed=523879):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    train(Assessment.load(PARENT), [Path(__file__).name], NAME, PARENT, data(seed), seed, 3360, 0.00065)


if __name__ == "__main__":
    run()
