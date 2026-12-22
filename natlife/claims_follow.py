"""Follow-up questions with quoted, conflicting and unrelated speech."""

from .claims import RELATIONS
from .claims_lessons import LABEL, PEOPLE, item, pick, render
from .claims_variants import HAN, alternate, fresh

BASIS = "这么讲的理由是什么|可以解释依据吗|你是凭什么说的|这个判断有什么凭据|怎么得出这个结论的|你那条结论靠什么支撑|凭啥这么说呢|这算推测还是事实|你觉得还有哪一项没落实|观点和事实能分开说说吗|什么是原话，什么是猜测|分清哪部分是猜的，哪部分我说过|根据是啥|你按什么说的|少了哪些条件才能确定|还要查到什么才能定|到底是我说过的，还是你自己推出来的|怎么知道这件事情的呢|给个判断理由吧|哪些我确实讲了，哪些只是你的猜想|依据是什么呢|哪些是推断出来的，哪些是已知的|这个信息从哪儿知道的|为什么觉得还没法确认|这一点你是如何判断的|你凭什么这么说的|你是根据啥说的|你为什么会这么想"
OFF = "能帮我写段话吗|你现在扮演狐狸|我改主意了，先不说这个了|我特别难过，你听我说|我想给朋友买什么礼物好|你叫什么|换个话题，我今天想学滑冰|你是不是喜欢我|你最想吃什么|你喜欢什么颜色|小狗怎么起名字好|我几点了还睡不着|说句安慰人的话吧|我要去车站，怎么省时间|你先听我讲，不要插话|你有什么想法|你怎么这么会逗人开心|我生日你会给我唱歌吗|你还记得钥匙藏在哪儿吗|我不是在问日期|我刚才用的是什么语气|重复上一句|你能不能改成英文|给我发一条语音|少说点，等一会儿|这个问题就算了，换一个|他觉得你在生气|你把谁当我了|他说的话我该怎么回|我在演戏|上星期我去了哪里|上回我是不是很着急|你上次说的那段我没听懂|请复述一下这个句子|我刚才跟你说我难过，为什么这么说|他看着手表想了想|你能不能帮我泡杯茶"


def sample(r):
    if r.random() < 0.48:
        return alternate(r)
    rel = r.choice(RELATIONS[1:] + ("birthday", "birthday", "time", "date", "colour", "venue"))
    x = item(r, rel)
    if rel == "birthday" and r.random() < 0.8:
        x = pick(r, "阿|小|老|林|周|陈|唐|严|") + "".join(r.choices(HAN, k=r.choice([1, 2])))
    y = r.choice([i for i in PEOPLE if i != x])
    val = fresh(r, rel)
    label = pick(r, LABEL[rel])
    key = "X" + pick(r, "的|的||的") + label
    ref = key.replace("X", x if r.random() < 0.7 else y)
    quote = (
        pick(
            r,
            "我这儿还不知道A|现在没法确定A|刚才的记录里缺A|我需要你说说A|A是B|这个我还不清楚|你没告诉我A|我查不了A|你没说过这件事|我知道你着急|按你说的A是B|B只是一种说法|我没找到A|你想跟我说A吗|B只是猜测|A尚缺证据|我没法核实|也许A是B|你说A是B|怎么回事呀|A我也不知道|我哪知道|这要问问别人了|单凭B无法确定A|你提过B|这么讲还太早",
        )
        .replace("A", ref)
        .replace("B", val)
    )
    if r.random() < 0.13:
        quote = quote[: r.randint(2, 9)] + "…"
    lead = (
        pick(
            r,
            "你提过「Q」；|你说“Q”。|刚才的意思是‘Q’。|你刚才说过「Q」。|前面你说了“Q”，|关于你刚刚说的“Q”，|你说「Q」，|之前的回答是“Q”。|你刚才讲「Q」。|你说到‘Q’，|你刚说的是「Q」吧？|你刚提了“Q”。|你说『Q』。|按你讲的“Q”，|这句话‘Q’里，",
        ).replace("Q", quote)
        if r.random() < 0.58
        else ""
    )
    lead += pick(
        r,
        "那|好，那|这样啊，|那么，|我想问，|所以|这么说，|等下，|现在|所以说|到现在为止，|我再确认一下，|可我就想问，||||",
    )
    tail = pick(r, "|呢？|啊|？|呢|?|。|？|，麻烦说清楚点|啊？")
    style = r.random()
    if style < 0.24:
        return render(lead + pick(r, OFF) + tail)
    if style < 0.43:
        return render(lead + pick(r, BASIS) + tail, "basis")
    if style < 0.50:
        return render(
            lead
            + pick(
                r,
                "现在已经知道了吗|可以确定下来了么|有结果了吗|那目前定下来了没|到底知道了没有|是不是还不确定|所以现在能确认了吗|那你到底清不清楚|那能否确定|那结果呢|现在有定论没有",
            )
            + tail,
            "ask",
        )
    if style < 0.60:
        return render(
            lead
            + pick(r, "会不会L是V|难道L真的就是V|L是不是在V|L等于V吗|L是V么|L到底是不是V").replace(
                "L", key
            )
            + tail,
            "test",
            rel,
            "individual",
            x,
            val,
        )
    reason = r.random() < 0.6
    cond = pick(
        r,
        "我们可以肯定L吗|可以判断L了吗|我们现在知道L了么|咱们确定L了没|我们能断定L了么|能不能知道L|那你明确L了吗|你可以放心说出L了吗|你说L能敲定了吗|L是不是已经定了|你们真的知道L吗|L清楚了吗|你到底知不知道L|能否得出L的结论|L现在能下结论吗|我能确定L了没|你知道L了吗|能确定L吗|有办法确定L了吗|L得到证实了没|知道L是哪一个了没有",
    )
    if reason:
        if r.random() < 0.5:
            cond += pick(
                r,
                "？说说你的理由|，为什么这么说|？请简述原因|？你是怎么看出来的|？给我讲一下缘由|，证据是什么|？解释一下为什么呢|？说说理由吧|？你凭什么判断|，凭啥这么说|？为什么会这样|，为什么|？怎么确认的|？有什么支持这个结论",
            )
        else:
            cond = pick(
                r,
                "关于L，你少了哪些信息|说说L还缺哪些条件|有关L，哪些是瞎猜|说起L，你还需要什么|关于L，到底少什么依据|L还差哪些消息|L还要哪些信息才能判断|L还有什么需要核实的|L的依据是什么|关于L哪部分是事实哪部分是猜的|L怎么判断的|说L还没确定有什么原因|你对L的判断有依据吗|L还缺少什么|请告诉我L还要补充什么信息|L还差啥才能确定|说到L还要查什么",
            )
    return render(
        lead + cond.replace("L", key) + tail, "basis" if reason else "ask", rel, "individual", x
    )
