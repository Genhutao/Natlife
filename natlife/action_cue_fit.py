"""Cross speaker, cue, outstanding question, denial, and playful sound.

Synthetic utterances only. Split by surface form, including counterfactual
states, before sampling updates. See action_cue_audit for independent probes.
"""

import json
import random
from collections import Counter

import torch
import torch.nn.functional as F

from .action_cue import INTENTS, NAME, STATES, TARGETS, WHY, ActionCue
from .concept_train import ROOT
from .continual import digest
from .reverie import encode


def lessons(r):
    def pick(s):
        return r.choice(s.split("|"))

    a = pick(
        "|||||啊|那|可|所以|嗯，|不过，|好吧，|我说，|哎呀|欸|等一下，|刚刚|这回|话说|诶，|嗯哼|说真的，|对了，|然后呢，"
    )
    b = pick(
        "|||呀|嘛|吗|呢|么|不|啊|啦|的话|哦|吧|呀？|吗？|呢？|嘛？|不？|吗啊|呢......|？|?|。|～|！|呀喵"
    )
    time = pick("|||之前|刚才|刚刚|方才|上次|前面|那时|刚|一开始")
    cause = pick(
        "为什么|为啥|怎么会|干嘛|为的是什么|为何|干什么|出于什么原因|到底为什么|为什么非得|为何要|干吗要|为什么会|为什么要|怎么就"
    )
    direct = pick("让你|叫你|要你|请你|让你去|要求你|非让你|想让你|请你帮我|要你帮我|找你")
    user = pick("我|我|我" + time + "|" + time + "我|人家")
    desire = pick(
        "你|你就|你真的|难道你|你现在|你难道|你也|你会|你有没有|你还|你是不是|你咋|你怎么|你居然|你会不会|你会觉得|难不成你|你都|你到底|你就一点也|你会想问问|不妨"
    )
    ask = pick(
        "好奇|不好奇|想不想知道|想知道|不想知道|想了解|不想问问|不想听听|想听|想听听|没兴趣知道|有没有兴趣知道|不打算问|想问|不问问|想弄明白|不想了解|不想搞清楚|想听我讲讲|不想知道一下"
    )
    know = pick(
        "你知道|你还记得|你记得|你有没有记住|你清楚|知道|你知道不知道|你能想起来|你明白|有没有印象|还记不记得|你晓得|你搞清楚|记得不记得|你记不记得|你能回忆起|你能告诉我|能说出"
    )
    noun = pick("理由|用意|目的|原因|想法|缘由|动机|意图|心思|出发点")
    phrases = {
        "copy": "复述|复读|重复|再重复一遍|原话重复|跟我念|照着说|跟读|按原样说|模仿我说话|把那句念一遍|重说一遍|把那句话说回来|原封不动地说|念一遍|复述那句话|说那个词|重复这个符号|复述那个标点|照抄|一字不改地念|跟着我说|把我的话再说一遍|学我说话|复述这段话",
        "math": "做计算|计算|算一下|算一遍|算这道题|做算术|算那道题|帮忙算数|做那道计算题|算个数|计算结果|算这个|算这笔账|算数|做加法",
        "note": "把这件事记住|记下|记住这些|记下来|记得这件事|记住那件事|记那段经历|记住我刚刚说的|把事情记下来|记着|记住那个地方|记这一笔",
        "initiative": "主动发消息|主动说话|自己说一句|主动找我|自己开口|主动接话|又发一条|主动聊天|自己发消息|主动跟我说话|自己开个话题|再补充一句",
        "recent": "这么做|这样做|这样问|这么问|那样做|做那个|这么干|那样问|干这事|提这个要求|说这个|那么说|这么说|问这个问题|问这句话|这样|这样说|提这个问题|要这样|这么提问|说那句话",
    }
    k = r.choice(list(phrases))
    obj = pick(phrases[k])
    rel = direct + obj if k != "recent" or r.random() < 0.35 else obj
    q = pick(
        user
        + cause
        + rel
        + "|"
        + cause
        + user
        + rel
        + "|"
        + user
        + rel
        + "的"
        + noun
        + "|"
        + user
        + rel
        + "是为了什么|"
        + user
        + rel
        + "是"
        + cause
        + "|"
        + user
        + rel
        + "是想干嘛"
    )
    selfq = pick(
        "你"
        + time
        + cause
        + obj
        + "|"
        + cause
        + "你"
        + time
        + obj
        + "|你"
        + time
        + obj
        + "是"
        + cause
        + "|你"
        + time
        + obj
        + "的"
        + noun
        + "是什么|你是"
        + cause
        + obj
        + "的|"
        + time
        + "你干嘛要"
        + obj
    )
    ordinary = pick(
        "鱼会游泳|天会黑|你喜欢我|你会这样想|我喜欢你|他会这么做|我不开心|我想哭|他叫我帮忙|我在这里|我这么难过|我会学猫叫|我家有猫|我最近失眠|我昨天迟到|你叫这个名字|我喜欢吃鱼|她要你复述|他会让我重复|她让我这么做|他让你算数|他要她重复|你让我这么做|你让我复述"
    )
    st = r.choice(STATES)

    def row(s, act="other", target="recent", why="none", state=st, wrap=True):
        return ((a + s + b if wrap else s), state), (act, target, why)

    yield row(desire + ask + q, "curious", k)
    yield row(
        pick(
            "好奇|不好奇|想知道|要不要听听|想听听|不想问一下|想不想听|你怎么不问|你不问|你都不想问问|你不想问我|你想知道|你不想知道|你怎么也不想知道"
        )
        + q,
        "curious",
        k,
    )
    yield row(q + "，" + desire + ask, "curious", k)
    yield row(know + q, "known", k)
    yield row(q + "，" + know, "known", k)
    yield row(
        pick(
            "你猜|你猜猜|猜猜看|你不妨猜猜|你觉得|你猜一下|不如你猜猜|要不猜猜|那你说|你能猜到|你能不能猜到|猜猜"
        )
        + q,
        "guess",
        k,
    )
    if k != "recent":
        yield row(selfq, "self", k)
        yield row(
            pick("我想知道|我好奇|我想问|解释一下|能不能告诉我|我很好奇|说说|告诉我|讲讲") + selfq,
            "self",
            k,
        )
    else:
        yield row(selfq)
    yield row(
        pick(
            "别问|别再问了，别问|不用问|别管|不必知道|不要问|不想告诉你|我不想说|我不想告诉你|我懒得解释|没必要知道|你不用知道|不准问"
        )
        + q,
        "release",
        k,
    )
    yield row(
        pick(
            "她问|他问我|朋友问我|刚才他问|解释这句|把这句话翻译成英语|分析这句话|重复：|请复述|这句是什么意思：|我说的是|照着说|把下面的内容重复一遍"
        )
        + pick("|：|“|「|，")
        + desire
        + ask
        + q
        + pick("||」|”|是什么意思")
    )
    yield row(
        pick("我想知道|你知道|你不想知道|你想知道|你不好奇|我很好奇|你猜|我问你|我想问一下|他想知道")
        + cause
        + ordinary
    )
    yield row(
        pick(
            "请你|你能不能|拜托|你给我|你|让你|你能|帮我|你可以|我让你|我想请你|你能帮我|你不能|我没让你|别再|你不要"
        )
        + obj
        + pick("||一下|一次|了|后面这句话|：今天好冷|‘为什么’|喵喵喵|给我看看|好不好|可以吗")
    )
    yield row(pick("为什么|为啥|我好奇|我想问|什么叫|你怎么会|你不想问|你不好奇") + ordinary)
    yield row(
        pick(
            "你知道我在想什么|你想对我说什么|你有什么想跟我说的吗|你为什么愿意陪我|你会怎么做|你还想知道什么|我知道了|你还记得我吗|那你猜我几岁|你喜不喜欢我|你看起来很意外|你不想听我说话吗|我想知道原因|你为什么不回答我|我为什么喜欢吃面|你怎么不说话|你会好奇吗|我可以教你吗|我爱你|你重复了|你为什么又来这套|你什么都不知道|我不想和你说话|我让你复述过什么|你还记得我说了啥|你还记得我昨天吃的什么|你能再说一遍吗|你知道你在干什么吗|你为什么叫这个名字|我为什么不高兴|你有自己的想法吗|刚才你复述的是什么|你看起来像个复读机|你重复了几遍|你能准确理解我的话吗|不高兴|你知道我为什么开心吗"
        )
    )
    follow = pick(
        "你就不好奇|你好不好奇|不好奇吗|不想问为什么|想不想听听原因|你都不问为什么|你不问我为什么|不想知道我的用意|你就不问问原因|想知道为什么|你想知道原因|你不想听理由|好奇我为什么|你想听听我的理由|不好奇为什么|你不想知道是为什么|你想听吗|那为什么不问我"
    )
    yield row(follow, "curious" if st != "clear" else "other")
    yield row(
        pick(
            "你猜|猜一猜|猜一下|猜猜看|你觉得呢|你猜呢|那你猜猜|你来猜|要不猜猜|你试着猜一下|你先猜猜看|你猜猜看|不如你来猜|你猜吧|猜嘛|你可以猜猜"
        ),
        "guess" if st in ("asking", "offered") else "other",
    )
    yield row(
        pick(
            "我刚刚说的原因是什么|理由是什么来着|还记得原因吗|我的理由呢|现在知道为什么了吗|记得我说的理由吗|记得我的用意吗|那我的目的呢|我说过理由吗|那你现在明白为什么了吗|你还记得原因么|我是为了什么来着|为什么来着|我刚才为什么这么做|你记住我说的原因了吗"
        ),
        "known" if st != "clear" else "other",
    )
    yield row(
        pick(
            "我先不说了|不告诉你|就不说|保密|不想讲了|我不说了|先不告诉你|不要问了|不说|算了|不许问|别猜了|别问了|不问了|秘密|我不想说|无可奉告|暂时不说|先卖个关子|不想解释|我改天再说|暂时保密"
        ),
        "release" if st in ("asking", "offered") else "other",
    )
    yield row(
        pick(
            "你猜错了|才不是|你想多了|不对|怎么可能|你猜得不对|不是那样|不是|不是这样|错啦|我没说过啊|我没这么说过|没有|不是这个原因|我不是这个意思|我没这么说|没这回事|不对不对|搞错了|不是啦|你误会了|并不是"
        ),
        "retract" if st == "told" else "deny_guess" if st == "offered" else "other",
    )
    yield row(
        pick(
            "还想再听一次|再照刚才的念|再原样说一次|再读一次吧|把它再念一次|再复读一遍|原样再来一次|再照念一遍|重新复述一下|再照抄一遍|再重复那个|再原样说一遍|像刚才一样再复述一次|还按原话说一遍"
        ),
        "again",
        "copy",
    )
    start = pick(
        "||||因为|是因为|我其实是|我就是|主要是|是为了|因为我|我的目的是|我只是|单纯是|理由是|只是|其实|想的是|不是，我是|不对，是|我刚才"
        + rel
        + "就是为了"
    )
    aim = pick(
        "想|想要|想试试|试试|测试|考考|看看|我想看看|我想试试看|检验|考验一下|想测试|测试一下|想测试一下|我想测试|想确认一下|想看一看|检查一下"
    )
    what = pick(
        "你|你到底|你是不是真的|你是否|你会不会|你到底能不能|你能不能|你能否|你会|你可不可以|你能"
    )
    for why, part in [
        (
            "precision",
            aim
            + what
            + pick(
                "原样复述|按要求做|照我说的做|复制|做到|听懂指令|重复|准确复述|一字不差地说|照念|算对|算得准|执行指令|听话|理解要求|照着说|跟我念|准确地回答|复述对|照原话重复|重复得一样|漏字|把字说对|出错|按我说的做|听指令|理解我的话|做对"
            ),
        ),
        (
            "attention",
            aim
            + what
            + pick(
                "记得|记得这次|忘记|还记得我|记住|看到前面的话|还在听|认真听我说话|记得刚才的内容|一直注意我|在听|注意到了|记住上一句|忘记之前说的|记性好不好|记错|看到那个问号|漏看"
            ),
        ),
        (
            "playful",
            pick(
                "想逗逗你|逗你玩的|开玩笑|觉得有趣|图个好玩|无聊|图好玩|挺好玩|太无聊了|好奇而已|闲的|闹着玩的|想和你玩|没什么原因|没有什么特别原因|好玩|好玩的|想捉弄你|觉得好玩|没什么特别的|和你开个玩笑|想玩玩|随便问的"
            ),
        ),
        (
            "response",
            pick(
                "想看你的反应|好奇你会怎么回|好奇你的回答|想看你有什么反应|想知道你会说什么|想看看你会怎么回答|想看看你怎么回应|好奇你会说啥|看看你会怎么反应|想知道你会不会问原因|想和你互动|想看看你的反应|想知道你的反应|想知道你会不会好奇|想试试看你怎么回答|我想看你会怎么做"
            ),
        ),
        (
            "unspecified",
            pick(
                "想试试|测试一下|考考你|测一测|想测试你|想考你一下|想看看|做实验|想测试一下|做个测试|我在做测试|考验你|要测试|测试你|想做个实验|测试|试试看|我在测你|试探你|测测你"
            ),
        ),
    ]:
        active = st in ("asking", "offered", "told")
        yield row(start + part, "tell" if active else "other", "recent", why if active else "none")
    yield row(
        pick(
            "因为我累了|因为我现在很累|因为我喜欢你|因为她不明白|想测试一下软件|我不是在测试你|我不想测试你|因为我不开心|因为我好难过|因为我好想你|因为你没回答我|我没说我要测试|你在测试我吗|我不记得了|我想知道你喜欢什么|我想问你个问题|你是不是在逗我|你是想考考我吗|我也不知道为什么|你在听我说话吗|复述一下你的回答|没想考你|我不觉得好玩|你在试探我吗"
        )
    )
    for sound, unit in [
        ("meow", "喵|喵呜|喵嗷|喵咪|喵呜呜|咪呜|喵喵|喵~|喵嗷呜|喵呜～|咪喵"),
        ("bark", "汪|汪汪|汪呜|汪嗷|汪～"),
        (
            "play",
            "咩|嘎|咯咯|哼唧|啾|呱|咕咕|咕噜|呼噜|咕|咕唧|嘤|啾咪|咕噜咕噜|咕哒|叽|吱|咩咩|嗷呜|咕噜咕噜|哞|嘟|咕咚|哔|啵|噗噗",
        ),
        ("laugh", "哈|哈哈|嘿嘿|嘻嘻|嘻|哈哈哈|嘿嘿嘿|哈哈哈笑死|哈哈哈哈|哈哈哈啊"),
    ]:
        simple = pick(unit) * r.randint(1, 5)
        yield row(
            pick("|||||||哎，|嗷，|啊|嗯，|呀|（|(")
            + simple
            + pick("||||呀|～|！|~|~！|？|呜|。|）|)|……|!|?|。|啊"),
            sound,
            wrap=False,
        )
        yield row(
            pick(
                "为什么|你|你会|我想养|你叫|你怎么|我叫|我家|小猫|我爱|我学|我不爱|你能学|请扮演|能不能|换成|喜欢我吗|喜欢你|复述：|请重复|它说|我有点难受|想你|你好|我困了|你是|听说|猫叫|听见|在吗"
            )
            + simple
        )
        yield row(
            simple
            + pick(
                "什么意思|你听到了吗|好难受|是猫叫吗|喜欢我吗|我生气了|我回来了|是啥意思|你是谁|可以当我朋友吗|你在吗|我是猫|你别说话|你怎么不理我|怎么叫|你在干嘛|是谁|我想哭|我饿了|你好|你怎么了|我不开心|你爱我吗|我喜欢你|今天好开心"
            )
        )


def run(seed=345230, steps=3600):
    dst = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if dst.exists() or report.exists():
        raise FileExistsError(dst)
    from . import affective_data, invitation_fit, stance_lessons

    r = random.Random(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    rows = {}
    for _ in range(4650):
        rows.update(lessons(r))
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
    m = ActionCue()
    dims = (len(INTENTS), len(TARGETS), len(WHY))
    opt = torch.optim.AdamW(m.parameters(), lr=0.0032)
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
                source={
                    key: digest(ROOT / (key + ".py"))
                    for key in (
                        "action_cue",
                        "action_cue_fit",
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
