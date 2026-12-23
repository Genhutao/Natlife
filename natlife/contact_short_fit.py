"""Stress a learned handoff on short replies and truncated discourse."""

import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .contact import ACTIONS, NAME, Contact
from .contact_fit import contact
from .continual import digest
from .invitation_fit import draw
from .invitation_roles import group
from .invitation_turn_fit import extra
from .reverie import encode

VERSION = NAME + "_balanced"


def contrasts(r):
    def p(s):
        return r.choice(s.split("|"))

    a = p("||||哦|那|嗯|你看，|这几天|哎，|唉|真的是|有时候|刚才|最近|怎么说呢，|其实|我说|说起来，")
    b = p("|||。|，嗯|啊|唔|喵|呀|了|呢|嘛|~|！|？|吧|诶|吗")
    d = p("好|真|挺|很|特别|有点|实在是|超级|好像很|怪|好像有点")
    f = p("孤独|寂寞|孤单|孤零零的")
    v = p("跟你说|对你讲|和你说|说|和你讲|跟你聊|告诉你|分享给你")
    q = p("你会|你能|你是不是会|你可不可以|你可以|你会不会|你能不能|你也能|你有没有办法|你究竟能不能")
    what = p("一点事|些什么|几句|点什么|几句话|句话|一件事|件事情|点事|一些话|点心事")
    words = p("分享|讲|说|聊|谈|说说|讲讲")
    letter = p("人家|他|小王|我同学|他们|我朋友|那个人|她|你|我哥|同事")
    for s, k in [
        (p("|我|今天|感觉") + d + f, "solitude"),
        (letter + d + f, "pass"),
        (p("没那么|我不是|并不|才不|我没有|我之前|我好像不") + f, "pass"),
        ("我" + p("有话想|有事要|有话要|有点事想|有件事想|还想|也想|想|要|正想") + v + what, "take"),
        ("我" + p("有几句话|有点事|有话|有件事|有些话") + p("想|想要|要|打算") + v, "take"),
        (
            "我"
            + p("有话想|有事要|有话要|想|要")
            + v
            + "，"
            + p("我肚子疼|我不快乐|我想哭了|我喜欢你|他生气了|我很开心|我不喜欢你"),
            "pass",
        ),
        ("你" + p("是想让我|想听我|让我|为什么让我|能让我|想让我给你") + words + what, "ask_other"),
        (
            q
            + p(
                "边想边说|自己想事情|自己思考|不停地想|一直在想|一边想一边回答|边想边做|自己联想|空闲的时候继续想|思考和发言同时做|在后台一直想|不说话的时候也想|自己决定要不要思考|思考吗|安静思考|一边聊天一边思考|边思考边回答|主动想事情"
            )
            + p("|吗|么|不"),
            "thinking",
        ),
        (
            q
            + p("自己决定|凭自己的意愿|自己选择|在安静的时候|自主|主动|自己|一会自己|没问的时候自己")
            + p(
                "发消息|跟我聊天|和我讲话|什么时候说话|接话|什么时候回我|主动开口|发第二条|决定要不要说话|自己说话|开口吗|说话吗|跟我说话吗|找我说话吗"
            ),
            "ability",
        ),
        (
            p("我没叫你|我没让你|我并没有让你|又没有叫你|我又没让你|我没要求你|我没说要你|我没说让你")
            + p("开口|主动接话|自己说|聊天|加一句|插嘴|马上发消息|说什么|先讲|一直问"),
            "withdraw",
        ),
        (
            p("来，|你|你先|你自己|请你|那你|可以请你|能不能请你|你不如")
            + p(
                "先说一句|讲几句|起个头|先开口说点什么|随便聊点什么|发个话题|主动提个话题|自己定个话题|先来讲点什么"
            ),
            "new_topic",
        ),
        (
            p("不必|不需要|先别|暂时别|你不用|你别|用不着|你不必|请你不用|你没必要")
            + p("告诉我什么|和我讲话|多说话|跟我讲什么|急着说|和我聊天|急着回我|开口打扰我"),
            "withhold",
        ),
        (
            p("请解释|重复一下|这句话怎么翻译|鸽子说|老王问我|转述一遍")
            + q
            + p("和我说话|开口|不说话|继续想|不打扰我|主动发消息|说点什么"),
            "reported",
        ),
    ]:
        yield a + s + b, k


def ownership(r):
    def p(s):
        return r.choice(s.split("|"))

    a = p(
        "|||||诶|咦，|不过|我说，|对啦|等等，|哦。|你好啊。|至于现在，|嗯哼。|嗯？|嗯。|还有呀|对了|哦那|那么|那|这次|然后|你说，"
    )
    b = p("|||。|？|啊|呀|啊喂|吧|好么|吗|唔|一下|呢|！|好不好|呀？")
    subject = p(
        "||我|我今天|我这几天|今天|今天心里|昨晚|这两天|最近|一直|突然|我现在|此刻|现在|我有时候|我偶尔|我之前|我总觉得|心里|我心里"
    )
    verb = p("对你说|同你说|向你说|告诉你|和你说|说给你听|跟你说|和你聊|跟你讲|同你聊|对你讲")
    target = p("点啥|点儿什么|几句话|点什么|一个事|一点事|点事情|几件事|话|几句|点东西|些话|一点事情")
    adjective = p(
        "挺|很|特别|非常|太|不怎么|好|有点|有一点|感觉好|又|总觉得|十分|真的好|实在|不太|好像很|莫名|蛮"
    )
    direct = p(
        "我想|我想|我还想|我打算|我要|我想先|其实我想|我准备|我想要|让我|我有话想|我有话要|我有个事想"
    )
    recall = (
        p("我|我还有|我之前|我曾经|我刚才|那我|我到底|我现在")
        + p(
            "有啥想|有什么话|有话想|有没有什么|有别的话|有啥话|有什么东西|还有什么话要|有事情|有话|有啥要|有什么话想"
        )
        + verb
        + p("么|吗|嘛|吗？|吗。|嘛？|吗呀|？|没")
    )
    bad = p(
        "你想听我说点什么|你想听我说什么|你想让我讲啥|你想让我说点什么|我想说的是|你打算听我讲什么|你猜我想说什么|我想问你一个问题|我想要你给我说说|不用给我提建议|我准备好说了|你有点难过|你是不是不想说话|你是啥意思|你不想和我聊了吗|你想我了吗|你有话不说是为什么"
    )
    cause = p(
        "难过|难受|心痛|伤心|心酸|不好受|开心|低落|有些心累|失落|不开心|难熬|烦躁|开心了|生气|惆怅|伤心了|不高兴|紧张|没力气|不太高兴|无聊|沮丧"
    )
    content = direct + verb + target
    for text, label in (
        (subject + adjective + cause, "pass"),
        (content, "take"),
        (recall, "check"),
        (bad, "pass"),
        (
            content + "，" + p("我不开心|我很高兴|别走|你可以别说了|我想你了|我今天出门了|我不爱你"),
            "pass",
        ),
        (
            p("我刚才是说|我想说的是|你跟我说过|她说|如果我说|小王现在|我不觉得自己")
            + adjective
            + p("孤单|孤独|寂寞|闷|累|难"),
            "pass",
        ),
        (p("她|哥哥|我朋友|小刚|师傅|你自己|你昨天|他") + p("想|要|打算|准备") + verb + target, "pass"),
        (p("我|我今天|最近|今天|") + adjective + p("孤单|寂寞|孤独|孤苦伶仃"), "solitude"),
        (
            p(
                "别着急说|请别开口|不需要你说话|不用跟我说什么|不用多说|先不要打扰我|先不许说话|别急着回复|别再主动接话|暂时不用跟我说什么|暂时先不要讲话|你可以安静一会儿|你不需要回应我"
            ),
            "withhold",
        ),
    ):
        yield a + text + b, label


def run(steps=2960, seed=812369):
    dst = ROOT / "adapters" / (VERSION + ".pt")
    report = ROOT / "results" / ("train_" + VERSION + ".json")
    if dst.exists() or report.exists():
        raise FileExistsError(dst)
    r = random.Random(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    rows = dict(draw(r) for _ in range(15000))
    for i in range(1550):
        rows.update(group(r))
        rows.update(extra(r))
    for i in range(2850):
        rows.update(contact(r))
    for i in range(2370):
        rows.update(contrasts(r))
    from . import affective_data, stance_lessons

    for i in range(5200):
        rows[affective_data.sample(r)[0]] = "pass"
        rows[stance_lessons.sample(r).text] = "pass"
    for i in range(2810):
        rows.update(ownership(r))
    pairs = list(rows.items())
    r.shuffle(pairs)
    x = encode([s for s, _ in pairs])
    y = torch.tensor([ACTIONS.index(a) for _, a in pairs])
    m = Contact.load().train()
    opt = torch.optim.AdamW(m.parameters(), lr=0.0012)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00008)
    stats = []
    for it in range(1, steps + 1):
        idx = torch.randint(2048, len(x), (96,))
        loss = F.cross_entropy(m(x[idx]), y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if it % 185 == 0:
            with torch.no_grad():
                stats.append(int((m.eval()(x[:2048]).argmax(-1) == y[:2048]).sum()))
                m.train()
                print(it, len(x), stats[-1], flush=True)
    with dst.open("xb") as f:
        torch.save(dict(acts=ACTIONS, model=m.state_dict()), f)
    report.write_text(
        json.dumps(
            dict(
                seed=seed,
                steps=steps,
                valid=2048,
                training=len(pairs) - 2048,
                stats=stats,
                sha256=digest(dst),
                source=digest(Path(__file__)),
                parent=digest(ROOT / "adapters" / (NAME + ".pt")),
                parameters=sum(p.numel() for p in m.parameters()),
            ),
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    run()
