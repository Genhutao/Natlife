"""Contrast actual reports, denials, scoped corrections and quoted reports.

For explicit retractions the encoder learns to identify the old value as
well as the address. This lets a new dislike leave unrelated tastes intact.
No pattern in this file is imported during conversation.
"""

from dataclasses import replace

from .day_lessons import EVENT, ITEMS, ROOMS, mixed_dialogue
from .native_pattern_data import build
from .native_trace import CAP
from .native_trace_fit import fingerprint

NEGATIVE = (
    "P做了A却一点没放松|P试过A，心情没有好转|A让P更紧张了|P不觉得A解压|P靠A没有缓过来|P做完A反而更累|P觉得A让自己烦透了",
    "P不爱吃A|P不喜欢吃A|P说自己不喜欢吃A|P从不爱吃A|P特别不爱吃A|P不怎么喜欢吃A|P吃了A，不太喜欢|P不想再吃A|P不觉得A合口味|P觉得A一点也不好吃|P讨厌吃A|P很讨厌吃A|P怎么可能爱吃A|别以为P喜欢吃A|P不太爱吃A|A根本不对P的胃口|P最讨厌吃A|P对A没兴趣|P说A难吃|P觉得A不好吃|P没说自己喜欢吃A",
    "P做A真累|P才A就累了|A做完P累趴下了|P觉得A很费劲|P说A其实不省力|P不觉得A轻松",
    "P在A没找着X|P从A回来，还是没找到X|P找遍A也没发现X|P没从A找回X|P把A翻遍了，X也没找着|P希望能在A找到X|P想去A找X|P明天要在A找X|P的X不在A|P没在A找到X",
    "A根本没听我说完|A打断了我的话|A不愿听我说完|A听我说了几句就走了|我没等A把话讲完|A没有听我说到底|听我说完的并不是A",
)
RENOUNCE = (
    "P不再靠A放松了|P说A对自己已经没用了|A已经不能让P心情好转了",
    "P已经不爱吃A了|P现在不喜欢吃A了|P早就不吃A了|P以前爱吃A，现在不爱吃了|P不再喜欢吃A了|P对A的喜欢已经过去了|P现在已经不喜欢A了|P再也不爱吃A了",
    "P不再觉得A省力了|P以前觉得A轻松，现在没这回事了",
    "弄错了，P没有在A找到X|我记混了，P没从A找回X|纠正一下，P的X不是在A找到的",
    "我说错了，A没听完我的话|我记错了，A其实没听我讲完|纠正一下，A并没有听我讲完",
)
REVISION = (
    "P是靠A放松的，不是B|P说让自己平静下来的是A，不是B|P不靠B放松，靠的是A",
    "P爱吃的是A，不是B|P喜欢吃的是A|P最喜欢的其实是A|P不喜欢吃B，P喜欢吃A|P之前爱吃B，现在最爱吃A|P改口了，爱吃的是A|P现在最喜欢吃A了",
    "P觉得省力的是A，不是B|P觉得B累，省力的是A",
    "P是在A找到X的，之前说的B不算|P的X在A找到了，不在B|P不是在B找到X的，是在A",
    "听我说完的人是A，B没听完|认真听完我说话的是A",
)


def quartet(r, k):
    from .native_pattern_learn import fill

    s = fill(r, k)
    if r.random() < 0.61 or k == 4:
        s["P"] = "我"
    if k == 3 and r.random() < 0.75:
        s["A"], s["B"] = r.sample(ROOMS, 2)
        s["X"] = r.choice(ITEMS)
    pick = lambda text: r.choice(text.split("|"))
    base = pick(EVENT[k])
    denial = pick(NEGATIVE[k])
    if r.random() < 0.4:
        denial = (
            pick(
                "假设|要是|要不来演|想象一下，|这是句台词，|转述一下：|复述一遍：|如果|听说但还没确认，|翻译：|我没说过|我想知道是不是|例句是|有没有可能|假装|当作|我不确定|想问问，"
            )
            + r.choice((denial, base))
            + pick("|||吗|呢|？|，纯属假设|，但实际没有|，要怎么回答")
        )
    if r.random() < 0.55:
        retract = (
            pick(
                "撤回之前这条：|把这件事忘了吧，|请忘掉这件事，|撤回我刚才的话，|请你忘掉|别记着|别再记|请忘记|我收回这句话：|撤销这条记录：|收回这句：|请把这个说法撤回：|前面这条作废了，"
            )
            + base
        )
    else:
        retract = pick(RENOUNCE[k])
    correction = pick(
        "我记错了，|纠正一下，|改成|刚才我说反了，|我改主意了，|上次说的不对，|说错了，|改一下，|刚才说错了，|更正一下，|我说错了，应该是|刚才记混了，|前面说的不算，|我更正一下，|之前提到的有误，真实情况是"
    ) + r.choice((base, pick(REVISION[k])))
    lead = pick("|||||其实|刚才|那天|对了，|嗯，|我想说，|跟你说哦，|是这样的，|我发现|今天|听着，")

    def row(mode, text):
        tail = pick("||。|。|！|啦|啊|呢|呀")
        result = build("event" if mode == "withdraw" else mode, k, "M月D日，" + lead + text + tail, s)
        return replace(result, intent=mode)

    return row("event", base), row("skip", denial), row("withdraw", retract), row("replace", correction)


def draw(r, data, protected, width):
    rows, groups = mixed_dialogue(r, data, protected, width)
    end = width - 4 * (width // 8)
    for _ in range(100):
        examples = quartet(r, r.choice((0, 1, 1, 1, 2, 3, 3, 4)))
        if all(len(x.text) < CAP and fingerprint(x.text) not in protected for x in examples):
            # Keep the positive/competitor and sequence rehearsal groups untouched.
            for pos, example in zip(r.sample(range(groups * 4, end), 4), examples, strict=True):
                rows[pos] = example
            return rows, groups
    raise RuntimeError("no suitable correction contrast")


# Temporal context is a modality, not a reason to reinterpret a verb.
# A mix of bare and time-conditioned statements shares one semantic target.
def temporal_pair(r):
    from .day_lessons import NONTARGET
    from .native_pattern_learn import fill, identity

    s = fill(r, 1)
    s["P"] = r.choice(["我", "我", "我", "她", "他", identity(r)])
    s["Z"] = r.choice(
        NONTARGET
        + (
            "上网 下棋 看演出 做手工 看动画 追番 看杂志 看直播 听广播 刷视频 看小说 读绘本 看比赛 研究食谱 养鱼 旅游 打牌 下厨 看星星 摸鱼 绘画 加班 收集邮票 养小动物 买衣服 看音乐剧 看表演 讲故事 玩手机 听你说话 收拾屋子 买零食 吃饭的声音 配音".split()
        )
    )
    pick = lambda t: r.choice(t.split("|"))
    angle = r.randrange(10)
    k = 1
    marker = pick("|||这几天|说实在的，|今天|那个，|那会儿|想起来了，|对了，|其实|现在|有件事，")
    mode = "skip"
    if angle < 3:
        line = (
            "P"
            + pick(
                "喜欢|爱|非常爱|最爱|很喜欢|最喜欢|喜爱|想要|不爱|不喜欢|突然喜欢|爱上了|比较喜欢|特别喜欢|以前喜欢|只喜欢"
            )
            + "Z"
        )
    elif angle == 3:
        verb = pick(
            "看|读|欣赏|画|学|听|学着做|围观|拍|买|研究|做|尝试做|制作|给你买|装扮成|收集|带着|闻|看别人吃"
        )
        line = (
            "P"
            + pick("喜欢|爱|特别喜欢|很想|最喜欢|经常|习惯|热爱|想|很喜欢")
            + verb
            + pick("A|A|A的照片|A的做法|B|Z")
        )
    elif angle == 4:
        line = pick(
            "假装|复述|要是|如果|我没说过|我不知道|有人造谣说|你猜|听说|我想知道|你说|她问|他以为|她希望|有人猜|也许|这是你说的，|那是假话，"
        ) + pick("P爱吃A|P喜欢吃A|P特别喜欢吃A|P喜欢吃什么|P很爱吃B|P不再爱吃A了")
    elif angle == 5:
        line = pick(
            "P不喜欢吃A了|P不爱吃A了|P不再喜欢吃A|P以前喜欢吃A，但现在不喜欢了|P告诉我说已经不喜欢吃A了|P不再爱吃A了|P说不爱吃A了|P现在不喜欢吃A了"
        )
        mode = "withdraw"
    elif angle == 6:
        line = pick(
            "P改口了，现在爱吃A|P改口了，P爱吃A|P改口了，P喜欢吃A|P改主意了，P爱吃A|P现在喜欢吃A，不爱吃B了|P现在改成喜欢吃A了"
        )
        mode = "replace"
    else:
        k = r.randrange(5)
        s = fill(r, k)
        s["P"] = r.choice(("我", "我", "我", identity(r)))
        s["Y"] = r.choice(ROOMS)
        line = pick(EVENT[k])
        mode = "event"
    line = marker + line + pick("|。|。|！|呀|呢|～")

    def form(prefix):
        return replace(build("event" if mode == "withdraw" else mode, k, prefix + line, s), intent=mode)

    return form(""), form("M月D日，")


def temporal_draw(r, data, protected, width):
    rows, groups = draw(r, data, protected, width)
    if r.random() < 0.23:
        return rows, groups
    for _ in range(128):
        a, b = temporal_pair(r)
        if all(len(x.text) < CAP and fingerprint(x.text) not in protected for x in (a, b)):
            i, j = r.sample(range(4 * groups, width - 4 * (width // 8)), 2)
            rows[i] = a
            rows[j] = b
            return rows, groups
    raise RuntimeError("no admissible date pair")
