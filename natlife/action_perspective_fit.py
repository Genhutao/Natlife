"""Second pass with parallel perspective swaps, conversational fragments and denial."""

import json
import random
from collections import Counter

import torch
import torch.nn.functional as F

from .action_cue import INTENTS, NAME, STATES, TARGETS, WHY, ActionCue
from .action_cue_fit import lessons
from .concept_train import ROOT
from .continual import digest
from .reverie import encode

VERSION = NAME + "_perspective"


def perspective(r):
    def p(s):
        return r.choice(s.split("|"))

    a = p(
        "||||啊|不对，|刚刚|那|但是|所以|现在|你觉得|先等等，|等一下，|不过|嗯哼|对了|欸，|话说|好了，|你告诉我"
    )
    b = p("|||呢|呀|？|吧|啊|吗|嘛|哦|？|呢？|。|！|么|?|一下|来着|喵|～")
    tmp = p("|||当时|之前|前面|刚才|刚|最开始|刚刚|这次|一开始|在那之前")
    k = r.choice(TARGETS)
    obj = p(
        {
            "copy": "重复|复述|照着读|模仿|重复一次|照念|念一遍|再读一遍|照说|原样说|照抄|重复说|跟读|再说一遍",
            "math": "算|计算|做加法|做算术|算数|算这题|算一下|做计算|算这个数",
            "note": "记录这件事|记住|记下来|记着|记住它|记下|记住这段话",
            "initiative": "补了一句|接着说|主动说话|又发了一句|自己发言|主动开口|多说了一句话|又发了一条|自己发了条消息|主动发消息|主动找我聊天|又说了一句|自己接话",
            "recent": "这样做|这样说|这么干|这样问|说这个|这样子|提这个要求|这么问|做那件事|要这么做|问那个问题",
        }[k]
    )
    why = p(
        "为什么|为啥|为何|干嘛|干吗|为什么要|到底为什么|怎么会|为什么还|怎么就|是为什么|为什么想|到底为啥"
    )
    who = p("我|我|我" + tmp + "|" + tmp + "我")
    call = p("要你|叫你|要求你|让你|让你|请你|叫你去|让你去|想让你")
    if k == "recent":
        call = p("||" + call)
    noun = p("原因|理由|用意|动机|目的|意图|本意|想法|心思")
    arg = call + obj
    if k == "copy" and r.random() < 0.6:
        arg += (
            p("‘|“|「|《|：|那个")
            + p("冒号|字符|你好吗|字母|词|问号|名字|+|。|！|三|@|语气词|…|苹果|一二三|哈喽|表情|空格")
            + p("’|”|」|》|")
        )
    q = p(
        who
        + why
        + arg
        + "|"
        + who
        + arg
        + "的"
        + noun
        + "|"
        + why
        + who
        + arg
        + "|"
        + who
        + arg
        + "是为了什么|"
        + who
        + arg
        + "是为什么|"
        + who
        + arg
        + "是想干嘛"
    )
    known = p(
        "你知道吗|你还记不记得|你知道不|你还记得|你知道|知道吗|你看出来没|你记得吗|还记得么|你现在知道了吧|你还记得吗|你能说说吗"
    )
    curious = p(
        "你咋不问|你怎么没想过|不好奇吗|你就不想知道|不想知道吗|你会不会好奇|你有兴趣听|你没兴趣知道|你想听吗|你会感兴趣吗|不好奇|我还以为你想知道|你不好奇吗|你不想问吗|你一点都不好奇|你就不想问|你好奇不|不想问问我|你不打算问|你怎么不好奇"
    )
    s = r.choice(STATES)

    def row(text, intent="other", target="recent", reason="none", raw=False):
        return ((text if raw else a + text + b, s), (intent, target, reason))

    yield row(q, "known", k)
    yield row(q + p("|，|，你说，|，这事") + known, "known", k)
    yield row(curious + q, "curious", k)
    yield row(q + p("|，|，这事") + curious, "curious", k)
    if k != "recent":
        yield row(p("你|你自己|你怎么|那你|你" + tmp) + tmp + why + obj, "self", k)
    yield row(
        p("我的|我的那个|那我的|刚才我的|我之前的|我刚才的|我真正的|我本来的")
        + noun
        + p(
            "是什么|是啥|你还记得吗|到底是什么|你能想起来吗|还记得不|是什么来着|你明白了吗|你知道了没|你了解多少"
        ),
        "known" if s != "clear" else "other",
    )
    negative = p(
        "并不是|我不是|才不是|我才没|没想过|没有想|不是|不是想|我没想过|我根本没想|哪有|我可没有|没说要|我并没有|没打算|并没有|我没说过要|我不是想"
    ) + p(
        "测试你|考你|考考你|看你反应|测试|开玩笑|测你|测验你|逗你|玩|试你|逗你玩|看你有没有记住|看你能不能记住|在测试你|看你的反应|想看你的反应|看你怎么说|检验你|看看你能不能照着说|让你复述|想测试你"
    )
    yield row(negative, "deny_guess" if s == "offered" else "retract" if s == "told" else "other")
    yield row(
        p("你别猜了|算了算了|没啥|没事啦|不想告诉你|不方便讲|不告诉你哦|我想先不讲|有机会再说吧"),
        "release" if s in ("asking", "offered") else "other",
    )
    yield row(
        p(
            "为什么会这样|你为什么喜欢我|你不想知道我爱不爱你|你为什么总问这个|我想知道你能不能复述|你为什么老是复读|为什么你老重复同样的话|不要重复我的话|你是不是就会复述|你一直在重复|你为什么总是重复|你为什么喜欢复读|我听说你会重复|你会主动找我吗|你还记得刚才的那个问题吗|你还记不记得我让你回答什么|我不知道他为什么这么说|我说了算|复述刚才的话|我想考考你一件事|我说什么来着|不会吧|什么意思|怎么啦|是个问号|你不打算问点什么吗|我现在喜欢吃什么|我不开心为什么|我好奇你是谁|你想知道什么|你知道了吗|我想听你说点什么|复述喵喵|没说要你回来|你看起来很奇怪|你怎么又问了|我改主意了|换个话题吧|我想学猫叫|为什么不问我是谁|我想你了|我喜欢猫|你喜欢我吗|想知道你为什么这么说"
        )
    )
    tiny = p(
        "？|!|！|。|?|…|~|～|.|。|，|嗯|哦|呜|啊|噢|唔|唉|额|诶|欸|咦|哇|呀|好|呃|呐|哼|嗯哼|对|是|真的|抱抱|我|你|他|怎么|好啊|是吗|知道了|原来如此|啥|啥意思|哇哦|有点|嗯嗯|哦哦|懂了|行|然后|那么|怎么了|继续|你好|嗨|喂|不|也是|可以|有吗|来|我知道|行吧|好吧|嗯好|明白了|哎呀|随便|对呀|怎么说|为什么|然后呢|这个|还有吗|我说|嘤|呜呜呜|过来|没了|好啦|怎样|是吧|好耶|那你呢|听我说|所以|你知道|好嘛"
    )
    yield row(tiny * r.randint(1, 5), raw=True)
    yield row(tiny)
    yield row(
        p(
            "请分析|翻译|原文是|他说|他猜|我同学说|转述|把这句复述一遍|原样重复|复述：|他说想知道|你怎么理解|我朋友想知道|他问你|有个人说"
        )
        + p("||：|「|‘")
        + q
    )


def run(seed=451846, steps=2000):
    dst = ROOT / "adapters" / (VERSION + ".pt")
    report = ROOT / "results" / ("train_" + VERSION + ".json")
    if dst.exists() or report.exists():
        raise FileExistsError(dst)
    from . import affective_data, invitation_fit, stance_lessons

    r = random.Random(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    rows = {}
    for _ in range(2600):
        rows.update(lessons(r))
    for _ in range(5100):
        rows.update(perspective(r))
    for _ in range(6800):
        for text in (
            affective_data.sample(r)[0],
            stance_lessons.sample(r).text,
            invitation_fit.draw(r)[0],
        ):
            rows.setdefault((text, r.choice(STATES)), ("other", "recent", "none"))
    held = set(r.sample(sorted(set(x[0] for x in rows)), 3000))
    pairs = sorted(rows.items(), key=lambda v: v[0][0] not in held)
    n = sum(x[0] in held for x in rows)
    x = encode([s for (s, _), _ in pairs])
    z = F.one_hot(torch.tensor([STATES.index(k) for (_, k), _ in pairs]), len(STATES)).float()
    y = torch.tensor([[INTENTS.index(u), TARGETS.index(v), WHY.index(w)] for _, (u, v, w) in pairs])
    m = ActionCue.load().train()
    dims = (len(INTENTS), len(TARGETS), len(WHY))
    opt = torch.optim.AdamW(m.parameters(), lr=0.0013)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00012)
    pools = [(y[n:, 0] == i).nonzero()[:, 0] + n for i in range(dims[0])]
    stats = []
    print(len(rows), n, Counter(v[0] for v in rows.values()), flush=True)
    for i in range(1, steps + 1):
        idx = torch.cat(
            [torch.randint(n, len(pairs), (88,))] + [p[torch.randint(len(p), (3,))] for p in pools]
        )
        logits = m(x[idx], z[idx]).split(dims, dim=-1)
        losses = [F.cross_entropy(p, q) for p, q in zip(logits, y[idx].T)]
        loss = losses[0] + 0.56 * losses[1] + 0.75 * losses[2]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sched.step()
        if i % 400 == 0:
            with torch.no_grad():
                raw = m.eval()(x[:n], z[:n]).split(dims, dim=-1)
                ok = torch.stack([(pred.argmax(-1) == k) for pred, k in zip(raw, y[:n].T)], dim=-1)
                stat = dict(
                    i=i,
                    loss=round(float(loss.detach()), 6),
                    correct=ok.sum(0).tolist(),
                    all=int(ok.all(1).sum()),
                    false_positive=int(((~ok[:, 0]) & (y[:n, 0] == 0)).sum()),
                )
                print(stat, flush=True)
                stats.append(stat)
                m.train()
    with dst.open("xb") as f:
        torch.save(dict(model=m.state_dict(), schema=(INTENTS, TARGETS, WHY, STATES)), f)
    report.write_text(
        json.dumps(
            dict(
                training=len(pairs) - n,
                valid=n,
                valid_strings=len(held),
                steps=steps,
                seed=seed,
                stats=stats,
                parameters=sum(p.numel() for p in m.parameters()),
                sha256=digest(dst),
                parent=digest(ROOT / "adapters" / (NAME + ".pt")),
                source={
                    key: digest(ROOT / (key + ".py"))
                    for key in (
                        "action_cue",
                        "action_cue_fit",
                        "action_perspective_fit",
                        "invitation",
                        "affective_data",
                        "stance_lessons",
                        "invitation_fit",
                        "reverie",
                    )
                },
            ),
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    run()
