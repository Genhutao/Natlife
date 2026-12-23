"""Rehearse capability, silence, role inversion, corrections and ambiguous affect."""

import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .contact import ACTIONS, NAME, Contact
from .continual import digest
from .invitation_fit import draw
from .invitation_roles import group
from .invitation_turn import NAME as PARENT
from .invitation_turn import Speakers
from .invitation_turn_fit import extra
from .reverie import encode


def contact(r):
    def p(s):
        return r.choice(s.split("|"))

    pre = p(
        "||那|嗯嗯，|然后|欸，|我问一下，|话说|其实呢|对了，|哎呀|就想问问|那么|现在|说起来|我很好奇，|顺便问问，|请问|所以|哎|唉，|我发现"
    )
    tail = p("|。|？|！|呀|呐|欸|哈|呢|啊|啦|了|喵|嘛|唔|哦|吧|哎|？|呢？|...|啊。")
    name = p("你|你自己|你们|你这个模型|你平时|你到底|你真的|你现在|你会自己|你有没有可能|你是不是")
    can = p("能|可以|能不能|会|有没有能力|有没有办法|能做到|可不可以|会不会|是否可以|能否")
    end = p("|吗|不|嘛|么|是不是|啊|吗")
    verb = p(
        "说话|聊几句|回消息|开口|先说|找我聊天|找话题|接着说|发消息|发言|说两句|说点什么|发第二条消息|继续聊天|补一句|主动找我"
    )
    skill = p(
        "自己|主动|自主|自己主动|自发|自己决定什么时候|不等我问就|在没人问的时候|在我不说话时|不等我回就|不需要我提问就|自己决定要不要|不等人叫你就|在我安静时|隔一会儿就|不靠别人提醒自己"
    )
    ability = name + can + skill + verb + end
    thought = (
        name
        + can
        + p(
            "一直思考|闲下来自己想事情|持续思考|一边想一边说|一边思考一边做事|自己胡思乱想|静静想事情|不说话也一直想|在没人说话时继续思考|自己在后台思考|停止说话继续想|安静的时候自己思考|边想边做|不发言也在思考|自己想事情吗|自主思考"
        )
        + end
    )
    deny = p(
        "你不用|不需要你|没必要|你先别|不用|你不用再|不必|你不要|麻烦别|不用再|别再|你也不需要|暂时不用|你没有必要|你可以先不|你不用特地|别主动|不需要再|别老是"
    )
    phrase = p(
        "跟我说话|和我聊|给我发消息|找我聊天|接我的话|主动接话|对我说什么|给我讲什么|跟我说什么|回应我|跟我聊什么|回答我|陪我聊天|给我说什么|说什么|多讲|开口|出声|讲话|跟我讲|跟我讲这些|说了|发言|插嘴|找话题|主动说话|发消息|继续聊"
    )
    quiet = r.choice(
        (
            deny + phrase,
            p(
                "先不要接话|让我自己待着|现在先别打扰|不想再听你说话了|我不需要你回答|我想单独安静一会|我希望你能先不说话|这回我不想听你讲话|不用主动来找我|先安静地想，别发消息|你可以接着想但是别回答"
            ),
        )
    )
    subject = p("我|我刚才|我刚刚|我之前|我方才|我这会儿|我到底|我现在|我有|我还有")
    check = (
        subject
        + p("有什么话|有没有话|是不是有话|有话|是不是有什么|有什么东西|有啥话|有什么事|说过什么话")
        + p("想|要||要我|想要")
        + p("跟你说|告诉你|讲给你听|对你说|同你说|跟你讲|要说|跟你聊|向你说|和你说")
        + p("吗|没|嘛|么|来着|吗？|么？")
    )
    qualify = p(
        "有点|挺|真|很|好|非常|太|突然有点|又有点|稍微有些|感觉很|总觉得|格外|特别|十分|超级|有一点|好像有点|实在太|莫名地|不知怎么就有点"
    )
    who = p(
        "我|我最近|今天|这两天|今天我|我这会|我这几天|今天心里|这回|我这次|我感觉|我心里|最近|我这阵子||"
    )
    unsure = (
        who
        + qualify
        + p(
            "闷|闷闷的|心里堵|胸口发闷|心里闷得慌|闷得很|心里怪怪的|闷得慌|不得劲|不对劲|有点说不上来的滋味|感觉很奇怪|心里有点闷|没意思|发闷|不太对劲|不在状态|五味杂陈"
        )
    )
    lonely = who + qualify + p("孤独|孤单|孤零零的|寂寞|孤单了|孤独了|寂寞了|孤单|孤独")
    hard = p(
        "学钢琴|养鱼|养猫|种花|做作业|游泳|跑步|开车|修手机|背单词|学数学|背书|做饭|编程|玩游戏|刷题|学英语|爬山|写歌|练吉他|这个活儿|这份作业|养狗|跑长跑|把事情做完|画画|剪辑|学车|养植物|爬楼|写报告|种菜|给树浇水"
    ) + p(
        "好难|太难了|真费劲|好麻烦|怎么这么难|实在太复杂了|太不容易了|真难|也太难了|好难啊|有难度|特别难|有点难|很难"
    )
    withdraw = p(
        "我没让你|我没有叫你|我不是让你|我从没说要你|谁叫你|我没说让你|我没要你|谁说我让你|我什么时候让你|谁让你|我可没让你"
    ) + p(
        "自己开口|主动讲话|说这些|主动找话题|发这么多|回答我|说话|主动说|抢话|提问|接着说|主动说话|先说话|插嘴"
    )
    bad = p(
        "她觉得|对方|他现在|你看起来|她说她|我不|我没觉得|我以前|她有些|我不是|他说|我并不|我不太|我也没有|朋友说自己|他今天好|你是不是"
    ) + p("孤单|孤独|寂寞|闷|觉得闷|感觉失落|孤零零的|有点孤独")
    norm = p(
        "你刚才说什么|你不用解释原因|可以只听我讲吗|你为什么这么说|为什么不说话|别告诉我答案，给我提示|你说说我该怎么做|我该跟你说些什么|我有话想对你说|可以陪我吗|你爱我吗|你是不是很难过|给我讲个故事|心情突然好了|你能想起昨天吃了什么吗|你是猫，主动跟我说话|你有想告诉我的吗|你在想什么|我难过得说不出话|不要不理我|我说过这话吗|没让你回来|今天闷热得厉害|房间很闷|门关着有点闷|我一直在思考|你刚刚想到什么|你知道自己在干嘛吗|我听明白了|你不是说你会主动吗|你会写代码吗|我说你在想什么|你还会什么|你能自己写一个程序吗"
    )
    fake = (
        p(
            "复述|解释这句话|我朋友说|她说|小美问|请翻译|帮我改写|原样输出|你刚才说|他问我|假如有人问|如果对方说|扮演一只猫说"
        )
        + "「"
        + r.choice((ability, thought, quiet, lonely, check))
        + "」"
    )
    return [
        (pre + s + tail, k)
        for s, k in (
            (ability, "ability"),
            (thought, "thinking"),
            (quiet, "withhold"),
            (unsure, "unsure"),
            (check, "check"),
            (lonely, "solitude"),
            (hard, "difficulty"),
            (withdraw, "withdraw"),
            (fake, "reported"),
            (bad, "pass"),
            (norm, "pass"),
        )
        if len(pre + s + tail) <= 48
    ]


def run(seed=684728, steps=3500):
    dst = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if dst.exists() or report.exists():
        raise FileExistsError(dst)
    rng = random.Random(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    source = Speakers.load()
    m = Contact()
    with torch.no_grad():
        for n, p in m.named_parameters():
            w = source.state_dict()[n]
            p[: len(w)].copy_(w)
    rows = dict(draw(rng) for _ in range(20500))
    for _ in range(2500):
        for text, k in group(rng):
            if k != "ask_other" or rng.random() < 0.33:
                rows[text] = k
        rows.update(extra(rng))
    for _ in range(4800):
        rows.update(contact(rng))
    pairs = list(rows.items())
    rng.shuffle(pairs)
    x = encode([t for t, _ in pairs])
    y = torch.tensor([ACTIONS.index(a) for _, a in pairs])
    opt = torch.optim.AdamW(m.parameters(), lr=0.0015)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00006)
    stats = []
    for it in range(1, steps + 1):
        idx = torch.randint(2048, len(rows), (96,))
        logits = m(x[idx])
        loss = F.cross_entropy(logits, y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if it % 350 == 0:
            with torch.inference_mode():
                pred = m.eval()(x[:2048]).argmax(1)
                m.train()
            stats.append(int((pred == y[:2048]).sum()))
            print(it, len(rows), stats[-1], flush=True)
    with dst.open("xb") as f:
        torch.save(dict(acts=ACTIONS, model=m.state_dict()), f)
    report.write_text(
        json.dumps(
            dict(
                steps=steps,
                seed=seed,
                train=len(rows) - 2048,
                validation=2048,
                progress=stats,
                sha256=digest(dst),
                source=digest(Path(__file__)),
                model=digest(ROOT / "contact.py"),
                parent=digest(ROOT / "adapters" / (PARENT + ".pt")),
                parameters=sum(p.numel() for p in m.parameters()),
            ),
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    run()
