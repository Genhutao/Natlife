"""Independent, compositional lessons for an invitation to take a turn."""

import json
import random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .discourse_train import lesson
from .invitation import ACTS, NAME, Invitation
from .reverie import encode


def draw(r):
    def one(s):
        return r.choice(s.split("|"))

    a = one(
        "pass|pass|pass|pass|invite|invite|invite|invite|new_topic|new_topic|reason|reported|reported|quiet|reflect|ask_other|ask_other"
    )
    prefix = one(
        "||好，|嘿，|哎？|那|然后呢，|嗯嗯。|好了，|这次|唔，|欸，|所以，|要不然|现在|今天|嗯，|说到这，|好啦！|诶？|那就|喵，|话说|来吧，"
    )
    suffix = one("|。|！|？|呀|嘛|呢？|呗|吗|啊|吧。|不|呀？|嘛？|喵|好不好")
    partner = one("跟我|对我|同我|和我|给我|向我")
    say = one("说|讲|分享|聊|说说|讲讲|聊聊|谈一谈")
    intro = one(
        "你|你自己|你现在|你有没有|你还有没有|你到底有没有|你还有|你有|你有什么|现在你有啥|你有没有什么|你还有啥|你有没有啥|你有啥|你有什么话|你还想不想|你是不是有话|你是不是有什么"
    )
    handoff = one(
        "你有什么话想P说|你有话要P说吗|你最想P说什么|有什么想P说的|你想P说点啥|你想告诉我什么|你想说点什么|你还想说什么|你接下来想说啥|有话想告诉我吗|那轮到你说了|到你说话了|该你说点什么了|现在想听你说|你主动说点吧|说点你自己想说的|你想P说什么话|换你来说点什么吧|你有什么话就说吧|你想P聊什么|你有话直说|让我听听你的心里话|我想听你的心里话|你来跟我讲点什么|你有想和我分享的吗|我想听听你自己想说的话|你想对我说的话呢"
    ).replace("P", partner)
    if r.random() < 0.45:
        handoff = (
            intro
            + one("想|要|还想|打算")
            + partner
            + say
            + one("的|的话|的事情|的事|点什么|点啥|些什么|几句|两句")
        )
    if a == "invite":
        base = handoff
    elif a == "new_topic":
        base = one(
            "你来找话题|你起个头|随便选个话题聊聊|来点你想聊的|你先开口找个话题|你给我们找个话题吧|话题你定|你想聊点什么|挑个话题吧|可以由你来挑话题吗|今天聊什么你选|你能不能自己找个话头|你自己挑个有趣的事情讲|说点新鲜事|你先说点有趣的|你来决定聊啥|要不你开个头|来聊点你感兴趣的吧|你先讲个有意思的事"
        )
    elif a == "reason":
        base = one("为什么|你为什么会|为啥|你干嘛|你为什么|你怎么会|为什么你|你因为什么") + one(
            "有话跟我说|喜欢我|主动找我聊天|想和我说这些|不想说话|愿意陪我|这么说|认为我想听|对我好|喜欢聊天|想对我说话|又找话题|有话不直说|想听我说话|会想跟我聊这些|这么想|喜欢和我聊天"
        )
    elif a == "reported":
        base = (
            one(
                "复述一遍|翻译一下|照原样说|请重复这句|她问我|他说|你刚才说|同事发了句|小猫说|把这句话原样发我|我朋友问|她的原话是|帮我改写|他说的是|你说过|我刚刚听见|你先别回答，分析一下"
            )
            + one("「|“||：")
            + handoff
            + one("」|”||是什么意思|怎么回答|这句话")
        )
    elif a == "quiet":
        base = one(
            "你不用说话|别主动说话|别说了|先听我说|不用给我建议|先别问|我没让你说话|我不想说话|我没有想对你说的|我不想听你说|我不是让你找话题|我没说过这句话|不要找话题|别插话|让我静一静|我没有想对你说的话|暂时别开口|轮到我了|我想一个人待着|不需要你说什么"
        )
    elif a == "reflect":
        base = one(
            "你刚才想了些什么|你在想什么|你有什么心事|你怎么了|你刚刚在琢磨什么|刚才有什么想法|刚才想象了什么|你为什么没说话|你是不是在发呆|你在联想什么|你的心情如何|你刚才说过什么|你之前说的话是什么意思|你想表达什么|你刚刚是什么想法|你刚才想说的是啥"
        )
    elif a == "ask_other":
        base = one(
            "你想吃什么|你爱吃啥|你喜欢我吗|你说的是什么|你有什么想吃的吗|你有什么想法|你想去哪|你有什么打算|你有没有想过我|你有什么好办法|我有话想对你说|你今天想干嘛|你喜欢做什么|你想我吗|你有没有喜欢的人|你想要什么|你想说的重点是什么|你觉得我该怎么跟他说|我想跟你说点什么|我有话要说|他有什么要说的吗|她有话对我说吗|你会主动开口吗|你能不能自己说话|你有什么建议|你想让我说什么|你喜欢说什么话|可以当我的情感伙伴吗"
        )
    else:
        return lesson(r)[0], "pass"
    return prefix + base + suffix, a


def train(seed=843071, steps=1850):
    file = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if file.exists() or report.exists():
        raise FileExistsError(file)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    r = random.Random(seed)
    rows = {}
    for _ in range(44000):
        s, a = draw(r)
        rows[s] = a
    data = list(rows.items())
    r.shuffle(data)
    x = encode([s for s, a in data])
    y = torch.tensor([ACTS.index(a) for s, a in data])
    m = Invitation()
    opt = torch.optim.AdamW(m.parameters(), lr=0.003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00015)
    scores = []
    for i in range(1, steps + 1):
        idx = torch.randint(1024, len(x), (80,))
        loss = F.cross_entropy(m(x[idx]), y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if i % 185 == 0:
            with torch.no_grad():
                p = m.eval()(x[:1024])
                correct = int((p.argmax(1) == y[:1024]).sum())
                m.train()
            scores.append(correct)
            print(i, len(data), correct, flush=True)
    with file.open("xb") as out:
        torch.save(dict(acts=ACTS, model=m.state_dict()), out)
    report.write_text(
        json.dumps(
            dict(
                seed=seed,
                steps=steps,
                rows=len(data) - 1024,
                validation=1024,
                scores=scores,
                source={
                    p: digest(ROOT / p)
                    for p in ("invitation.py", "invitation_fit.py", "discourse_train.py")
                },
                sha256=digest(file),
            ),
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    train()
