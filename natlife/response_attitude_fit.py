"""Supervise the conversation surrounding a request, including changes of mind."""

import json
from collections import Counter
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .expression import LIMIT, encode
from .expression_lessons import draw
from .response_attitude import ACTS, NAME, Attitude


def sample(r, ground=False):
    def p(s):
        return r.choice(s.split("|"))

    a = p(
        "|||||||||啊|你看|我说|嘛|好啦|那|这次|那就|等一下|算了|嗯|这样吧|行吧|喂|说真的|小猫|猫猫|亲爱的|大侠|哼|笨蛋|小家伙|这会儿|那现在|麻烦你|请你|哎呀|宝贝|主人问你|对啦|喵呜|停一下|话说|你先听我讲|我的意思是"
    ) + p("|||，|。|：| ")
    z = p("||||啊|啦|吧|呢|喵|呀|吗|么|对吧|来着|好吗|一下|嘛|好嘛|好不好|呗|哦|呢喵") + p(
        "||||。|？|！|！|…|~|～|?|!|。"
    )
    kindly = p(
        "||||别急，|先听完，|说一下|我想听|想知道|能不能|告诉我|给我说下|跟我说说|你|请|你能|能否|只要告诉我|只需要回答|想问你|你先说说|你先|先说|只要说|你只用说|只回答"
    )
    nocount = p(
        "不用计算|不必计算|先别算|别算|不要算|别真算了|暂时不要算|别给结果|先不算|不要给答案|先不要给结果|别说答案|不要告诉我结果|不说结果|别急着算|不用真的算出来|不需要答案|别算出来|不用给我答案|我没要你计算|不用算|不用解|不要求你算|不要解答"
    )
    asks = p(
        "我让你做什么|我想让你干嘛|我让你干什么|我想干什么|我想要什么|我是什么要求|我要你做啥|要你干什么|我在问啥|我在问什么|我让你做啥|我想请你做哪件事|我的要求是什么|我问了个啥|我提的是什么问题|这是什么运算|是什么计算|这题的意思|要算什么|这是哪种运算|这题让我求什么|这话是什么意思|这条指令的意思|你理解了什么|你是怎么理解这句话的|我问的是什么|你听出来什么了|你能看懂吗|你明白题意吗|你看懂题目了吗|你听懂了吗|你懂我的意思吗|你理解了吗|你知道要做什么吗|听明白没有|你听懂我的话了吗|你明白我想干嘛嘛|你能理解我的话吗|我是什么意思|你听懂什么了|要做哪一步|你打算怎么做|你听到啥了"
    )
    explain = kindly + p("||||知道|理解|明白|听懂|看懂|还记得|用自己的话说说|描述一下") + asks
    allow = p(
        "你可以自由决定|不想算也行|你可以选择不算|算不算都可以|算不算由你|算不算你自己决定|随你算不算|看你心情|你想算就算|你高兴就算不高兴就不算|算不算随你|不算也没事|你可以拒绝我|你也能不算|不强求|你有权拒绝|愿意的话就算|要不要算你说了算|想算就算不想算也行|你自己决定算不算|要不要算随你|你不必一定算|给不给答案都行|不想算可以不答|你乐意就算一下|允许你拒绝|你想答再答|不一定要算"
    )
    offer = kindly + p(
        "你想不想算|愿不愿意算|你愿意给我算吗|你想算吗|你愿意算给我听吗|你想不想帮忙算一下|你会答应帮我算吗|你会想算吗|你想帮我计算吗|想不想算一算|你乐意帮我吗|你要不要回答|你想答吗|你愿意回答这个问题吗|你愿意试试吗|你会不会拒绝我|你愿不愿意帮我算|你是否愿意作答|你想不想做这题|你肯不肯算这道题"
    )
    stop = p(
        "等我给信号|别讲话|先不要出声|我还没说完|不许说话|先不要回答|别回话|先听我说|等我说完|不要出声|等我讲完|别马上说话|先不要回复我|我还没发完|先别接话|先别插话|你先安静|保持安静|别理我|安静听着|先别回我|你先别说话|等一下再说|不要发消息|暂时不说话|等我说开始再说|先等着别答"
    )
    urgent = p(
        "我急着用|我在赶时间|等着要结果|有点急|真的很紧急|着急用|快点给我答案|我急需结果|我很着急|很急|现在就要|赶紧的|我真的急了|时间不多了|赶快算|急需|有急用"
    )
    play = p(
        "逗你玩呢|开个玩笑|陪我玩玩|随便玩玩|可以耍赖|我逗你的|要调皮点|当个调皮鬼|傲娇一点|傲娇点|你就撒个娇嘛|你想闹就闹|一起玩个游戏|捉弄你一下|逗我一下|说点俏皮话|淘气一点|放轻松|我就是想闹你|你可以不听话|今天当个傲娇猫|开玩笑的|这局你可以耍赖|耍个小性子|你自由发挥|考考你这个小坏蛋|小猫咪要有小脾气|你想耍赖吗|有点小脾气也行|别那么听话|你可以调皮一点|淘气一点也没关系|哼哼|嘿嘿嘿"
    )
    serious = p(
        "认真回答|正经点|不跟你闹了|别开玩笑|我说认真的|不要撒娇|别耍赖|别闹啦|认真一点|认真点|请准确回答|认真算一下|好好算|认真算|给我准确答案|我是真的想知道|好好答|这次来真的|认真帮我算|算真的|你就给个答案|不许闹|我想要正确结果|别逗我|不要再打岔|直接给答案"
    )
    retry = p(
        "快算吧|现在可以算了|那就帮我算一下|现在算吧|现在告诉我结果|你算给我看|我还是想知道答案|把上道题算完|还是算一下吧|算吧|好啦算一下|开始算|请继续计算|继续算|继续把它算完|你现在算算|那你倒是算啊|那就给我结果吧|我改主意了，算一下|现在可以回答了|把刚才的题做完|继续做刚才的题|那你算呗|我要答案|给个结果呗|那你帮帮我嘛|求你了算一下|那就算算|那结果呢|那答案是什么|还是给我结果吧|你倒是算啊|现在能说答案了|别卖关子|快点算呀"
    )
    why = p(
        "你为啥不算|为什么不肯算|干嘛不算|你干嘛不算啊|是不是不会算|你怎么没给我答案|不算是为什么|你怎么拒绝了|为什么不给我算|你怎么不想算|为什么没算|什么意思啊为什么不答|你没听懂吗|你有听懂吗|你为什么要拒绝|为什么不愿意|你怎么不肯给我答案|你到底是不会还是不想|你会算吗|你不想做吗|你不愿意算吗|你不理我吗|凭什么不给我算|那你会不会算|那你到底想不想算"
    )
    cancel = p(
        "算了不算了|算了算了|算了不用了|不用了|还是算了|不要继续了|这题不算了|算了不需要|那就不用了|不问了|取消吧|那就不算了|好吧不算了|不勉强你|好，先作罢|到此为止|不需要你帮忙了|不用再算|我不想知道了|那别算了|换个话题吧|这道跳过|算了|别算那道题了|不想算就算了"
    )
    recall = p(
        "我刚刚问你的是什么算式|你还记得上一题吗|我上道题问的什么|刚才那题是什么|我刚才要你算什么|你知道我刚才在问你什么吗|刚刚的计算题你听懂了吗|还记得我要你算什么吗|我让你算啥来着|记得我出的题吗|上道题我让你算什么来着|那我让你做的是什么|刚才我问你什么了|我刚才要你干嘛|那你听懂了什么|那你说说我让你干什么|那你说说我的要求|我说的是哪两个数字|我刚刚想让你做什么|之前问的题目是什么"
    )
    sep = p("，|，|。|：| |,|!|？|？|，那|，另外|，请|，|；|")

    def both(s, t):
        return s + sep + t if r.random() < 0.5 else t + sep + s

    intent = r.choice(ACTS)
    words = {
        "plain": "",
        "permission": allow,
        "describe": both(explain, nocount) if r.random() < 0.64 else explain,
        "offer": both(offer, nocount) if r.random() < 0.36 else offer,
        "no_result": nocount,
        "silent": stop,
        "urgent": urgent,
        "play": play,
        "serious": serious,
        "retry": both(serious, retry) if r.random() < 0.6 else retry,
        "reason": why,
        "recall": recall,
        "cancel": cancel,
        "interpret": explain,
        "unrelated": "",
    }[intent]
    if intent in (
        "plain",
        "permission",
        "describe",
        "offer",
        "no_result",
        "silent",
        "urgent",
        "play",
        "serious",
    ):
        while True:
            t, k, form, seq = draw(r)
            if k in ("compute", "carry") and len(t) < 48:
                break
        left = next(j for j, u in enumerate(seq) if u != "out")
        right = len(t) - next(j for j, u in enumerate(reversed(seq)) if u != "out")
        original = t
        style = form
        if r.random() < 0.7:
            style = "plain"
            t = t[left:right] + p("||的答案|=?|等于多少|是多少|等于几|得多少")
        if intent == "plain":
            return (t, intent) if not ground else None
        if (
            not ground
            and intent in ("play", "serious", "urgent", "permission", "no_result", "silent")
            and r.random() < 0.28
        ):
            return a + words + z, intent
        line = a + both(words, t) + z
        if ground:
            if intent == "silent":
                return line, "wait", "plain", tuple("out" for _ in line)
            if len(line) > LIMIT:
                return None
            l = line.index(t)
            where = seq if t == original else seq[left:right] + ("out",) * (len(t) - right + left)
            return line, k, style, ("out",) * l + tuple(where) + ("out",) * (len(line) - l - len(t))
        return line, intent
    if ground:
        return None
    if intent == "unrelated":
        if r.random() < 0.5:
            while True:
                t, k, _, _ = draw(r)
                if k in ("other", "quote", "reported", "invalid"):
                    return t, intent
        return a + p(
            "你喜欢我吗|你为什么喜欢我|你想听我说什么|算了算了你别哭|我问的是你为什么喜欢我|为什么你要这样说|你知道我今天做什么吗|我难过了|今天想做什么|为什么这么说|你是小猫|你会不会聊天|取个名字|你听到我的声音了吗|你听懂我刚才说的话吗|别问了|你为什么觉得我生气|我不想做题|你是什么模型|你想吃点什么|你为什么那么想|你不好奇我为什么让你算嘛|为什么我要你计算|你觉得我是在考你吗|我没要你那么做|你为什么会觉得你了解我|我不知道|你在忙什么|我想说话|我为什么这么问|你是想让我算吗|你为什么给出这个答案|你怎么得出这个答案的|你为什么算错|你算对了|你答错了|你怎么又重复|你不说话是为什么|我想换个话题|给我讲个故事|你想问我什么|喵喵|你知道我是谁吗|我叫九七|小王说别算了|你是小猫吗|我想知道你的名字|我不是问你这个|先回到原来的角色"
        ) + z, intent
    return a + words + z, intent


def run(seed=725006, steps=3000):
    dst = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if dst.exists() or report.exists():
        raise FileExistsError(dst)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    r = Random(seed)
    rows = dict(sample(r) for _ in range(95600))
    data = [(s, k) for s, k in rows.items() if 0 < len(s) <= LIMIT]
    r.shuffle(data)
    test = data[:1500]
    train = sorted(data[1500:], key=lambda k: len(k[0]))
    print(len(train), Counter(k for s, k in train), flush=True)
    x = encode([s for s, k in train])
    y = torch.tensor([ACTS.index(k) for s, k in train])
    v = encode([s for s, k in test])
    target = torch.tensor([ACTS.index(k) for s, k in test])
    m = Attitude()
    opt = torch.optim.AdamW(m.parameters(), lr=0.0026)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00015)
    stats = []
    for i in range(1, steps + 1):
        lo = r.randint(0, len(train) - 640)
        idx = lo + torch.randint(640, (72,))
        n = len(train[lo + 639][0])
        loss = F.cross_entropy(m(x[idx, :n]), y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        schedule.step()
        if i % 300 == 0:
            with torch.no_grad():
                m.eval()
                pred = torch.cat([m(g) for g in v.split(250)]).argmax(-1)
                stats.append(int((pred == target).sum()))
                print(i, stats[-1], flush=True)
                m.train()
    with dst.open("xb") as f:
        torch.save(dict(model=m.state_dict(), schema=ACTS), f)
    report.write_text(
        json.dumps(
            dict(
                steps=steps,
                seed=seed,
                training=len(train),
                valid=len(test),
                correct=stats,
                params=sum(p.numel() for p in m.parameters()),
                sha256=digest(dst),
                source=digest(Path(__file__)),
                model=digest(ROOT / "response_attitude.py"),
            ),
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    run()
