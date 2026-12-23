"""Contrastive rehearsal of agency, modality and indirect requests. Public synthetic data only."""

import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .invitation import ACTS, NAME, Invitation
from .invitation_fit import draw
from .reverie import LIMIT, encode

VERSION = NAME + "_roles"


def group(r):
    def p(s):
        return r.choice(s.split("|"))

    a = p(
        "嗯，|嗯？||咳咳，|行，|好啊，|有点好奇。|然后|我刚才在想，|来吧，|现在|嗯哼，|今天|下一句，|这会儿|接下来，|那就|下面|不说我的事了，|还有，|终于轮到你了，"
    )
    b = p("||？|！|嘛|吧|喵~|哦|啦|呀？|呢|呀|吗|吗？|不|可以吗|呗|好不好|。。。")
    pre = p("和|跟|向|对|同")
    v = p("说|说说|分享|讲|讲讲|聊|谈谈|聊聊|讲几句|说两句")
    obj = p("什么|啥|一些什么|点什么|什么话|一些事情|点心事|点啥|什么事儿|点东西|什么有趣的事")
    first = p(
        "想|还有话想|想不想|有没有想过|有没有想|有点想|有话要|要|准备|打算|还有什么话想|最想|有没有什么话要|有什么想"
    )
    tail = p("的话|的吗|的事吗|的事情|的东西|的心里话|的|点啥|几句|什么|点什么|的话要说")
    lhs, rhs = r.choice(
        [
            ("你" + first + pre + "我" + v + tail, "我" + first + pre + "你" + v + tail),
            ("你" + first + pre + "我" + v + obj, "她" + first + pre + "我" + v + obj),
            ("你" + p("还|是|现在|") + first + v + obj, "你想让我" + v + obj),
            ("你" + first + "告诉我" + obj, "我" + first + "告诉你" + obj),
            ("我想听你" + v + obj, "你想听我" + v + obj),
            ("你有" + obj + "想要" + pre + "我" + v, "我有" + obj + "想要" + pre + "你" + v),
            ("你有" + obj + "想告诉我", "你有" + obj + "想告诉他"),
            ("你有" + obj + "要" + pre + "我" + v, "你有" + obj + "要" + pre + "小王" + v),
            ("想听你自己" + v + "几句", "想听你解释一下" + obj),
        ]
    )
    talk = p("今天|这次|一会儿|下面|之后|这回|这会|接着|聊什么|下一个话题|开场白|说点啥|讲什么")
    action = p("决定|说了算|来挑|随便选|做决定|作主|来提|拿主意|来开头|掌舵|选吧")
    intro = p("换|轮到|该|现在由|这回由|请|不如换|还是让|现在换")
    indirect = p(
        "话筒递给你|这回麦给你|把话筒交给你|麦克风属于你|下面有请你发言|我讲够了，你也讲讲|我说了半天，听听你的|轮到你啦，你想聊啥|给你个机会自由发言|讲点你想分享的呗|我先闭嘴，你说|这回你随便讲|你来发起聊天|你先主动说一句|别光听我说，你也讲讲|你来开场|今天由你定话题|你挑个喜欢的话题"
    )
    add = p(
        "，随意发挥|，来两句|，说几句吧|，聊什么都好|，你选|，说点自己想说的|，不用拘束|，你也来分享一下|，你来讲点啥|，聊点啥都行|，话题随意|，想聊啥都可以||"
    )
    ask = r.choice(
        (
            talk + "你" + action,
            intro + "你" + p("说话|自己提个话题|挑话题|来说|来讲|发言|来聊点什么|起个头|开个头"),
            indirect + add,
        )
    )
    speaker = p("姐姐|我同学|他|哥哥|我妈|我|小徐|对方|他们")
    quote = r.choice(
        (
            p(
                "我听说|听到有人说|刚才他说|你记得这句话吗|我刚才说过|她问|假如我问你|用中文讲|请重复|帮我改写|扮演小猫说|他说了一句|这句话是什么意思，"
            )
            + lhs,
            p("「|“|‘|")
            + lhs
            + p("」|”|’|")
            + p(
                "这句话是什么意思|怎么翻译|这句话怎么说|帮我翻成英语|是他说的|该怎么回复|你听说过吗|这句话是谁说的|用英文怎么讲|用日语怎么说|这是什么意思"
            ),
        )
    )
    stay = r.choice((lhs, ask)) + p(
        "，不用真说|，先别说|，先别回答我|，但现在先听着|，现在不要说话|，算了还是安静点|，别开口|，等等，我先讲完"
    )
    ability = p("你真的能|你会不会|你能做到|我想知道你能否|你可不可以|你有没有能力|你可以一直|你会") + p(
        "主动给我发消息|一直主动聊天|一边思考一边说话|自己跟我说话|自己开口|主动两次发言|不等我说话就发消息|按自己的想法说话|自己思考|自己决定什么时候聊天|听懂我的意思"
    )
    other = p("你有什么|你还有什么|你有什么想|你有没有|你有没有什么|你还有啥") + p(
        "想吃的|要买的|建议|想法|方案|见解|问题没解决|偏好|话想让我转告他|对我的看法|想要我说的|说不出口的烦恼|爱好|意见|想听的|想看的|打算|想做的事情|想试试的办法"
    )
    return [
        (a + s + b, y)
        for s, y in (
            (lhs, "invite"),
            (rhs, "ask_other"),
            (ask, "new_topic"),
            (quote, "reported"),
            (stay, "quiet"),
            (ability, "ask_other"),
            (other, "ask_other"),
            (intro + speaker + p("说话|定话题|自由发言|讲几句|发言|说两句"), "reported"),
        )
        if len(a + s + b) <= LIMIT
    ]


def train(seed=843119, steps=2450):
    dest = ROOT / "adapters" / (VERSION + ".pt")
    report = ROOT / "results" / ("train_" + VERSION + ".json")
    if dest.exists() or report.exists():
        raise FileExistsError(dest)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    rng = random.Random(seed)
    rows = dict(draw(rng) for _ in range(28000))
    for i in range(5200):
        for s, a in group(rng):
            rows[s] = a
    pairs = list(rows.items())
    rng.shuffle(pairs)
    x = encode([k for k, _ in pairs])
    y = torch.tensor([ACTS.index(v) for _, v in pairs])
    m = Invitation.load().train()
    opt = torch.optim.AdamW(m.parameters(), lr=0.00165)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000085)
    stats = []
    for it in range(1, steps + 1):
        idx = torch.randint(2048, len(rows), (96,))
        scores = m(x[idx])
        loss = F.cross_entropy(scores, y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if it % 245 == 0:
            with torch.inference_mode():
                p = m.eval()(x[:2048]).softmax(-1)
                yes = (y[:2048] == 1) | (y[:2048] == 2)
                pred = p[:, 1:3].sum(-1) >= 0.95
                row = dict(
                    step=it,
                    valid=int((y[:2048] == p.argmax(-1)).sum()),
                    missed=int((yes & ~pred).sum()),
                    wrong=int((pred & ~yes).sum()),
                )
                stats.append(row)
                print(row, flush=True)
                m.train()
    with dest.open("xb") as f:
        torch.save(dict(acts=ACTS, model=m.state_dict()), f)
    h = digest(dest)
    data = dict(
        seed=seed,
        training=len(rows) - 2048,
        validation=2048,
        statistics=stats,
        source=digest(Path(__file__)),
        parent=digest(ROOT / "adapters" / (NAME + ".pt")),
        sha256=h,
        parameters=sum(p.numel() for p in m.parameters()),
    )
    report.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    train()
