"""Continue one learned speech policy with paired stories and interrupting requests.

The current character encoder, recurrent controller, selective evidence threshold,
and invitation labels remain the ones used in N1. The learner sees both a live
story and that story's reported speech; a quoted release is not a real invitation.
No serving module imports the training grammar or a replay transcript.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from itertools import islice
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .statement_source_transfer import person
from .turntaking import D, load_floor
from .verbatim import encode
from .voice_return import (
    CUES,
    FLOOR,
    INVITATIONS,
    NAME,
    RESUME,
    SCHEMA,
    Context,
    VoiceReturn,
)
from .voice_return_data import PREFIXES, synthetic
from .voice_return_eval import assess, history, reserved_texts, update
from .voice_scope_course import normalize

TAG = "n1_voice_return_continuity"
STEPS = 2550
WIDTH = 36
SEED = 817242


def lesson(r):
    def p(s):
        return r.choice(s.split("|"))

    lead = p(
        "||||||||今天|上回|刚进门|我还想说，|今天上午|刚才|结果|本来|唉，|其实吧，|一开始|然后|可后来|反正|你知道吗，|我跟你说，|我还没说完，|我接着讲。|还有就是|忘说了，|更惨的是|没想到|那天|最近|还有|到最后|就是|那会儿|嗯……"
    )
    sep = p("，|，|，|。|；|……|！| |、")
    end = p("|||。|。|……|！|啊|呜呜|呀|诶|唉|…|！|。")
    w = p(
        "我|我|我|小伙伴|老同事|我姐姐|我们|他|她|室友|小组里的人|同学|我爸|老板|队长|经理|孩子|我同事|朋友|老师|小狗|家里人"
    )
    count = p("一|两|三|四|五|六|七|八|十|一整|半个|整整三|差不多两|十来|十几|一百多|十多|好几")
    tm = count + p("天|个小时|星期|年|夜|个月|周|小时|个礼拜|个晚上|分钟|次|个钟头|个月了|个季度")
    action = p(
        "排练|写报告|加班|忙|预习|跑|背稿子|讨论|熬夜|排队|准备|琢磨|苦练|等|折腾|做实验|画图|找资料|学琴|写作业|学开车|复习|做设计|挑礼物|筹划|熬|练|找工作|申请|演练"
    )
    ending = p(
        "最后还是没选上|人却没到|还是没通过|只让别人发言了|被说一点也不用心|感觉很空|结果导师一句没看|谁也没来|最后让别人上台了|还不是被否了|他偏要换成别的|还是没被认可|结果选了人家的设计|最后只要了同组那位的|倒不如不做|还是没等到他|总算结束了|终于赶上了|却没有人关心过|居然都过了|结果被放了鸽子|明明不该是这样的|后来全都得重来|但最后采用了另外一套|转头用了同桌那份|她还对我发火|一点也笑不出来|最后还是给了对面|最后也没说什么|结果他连文件都没打开"
    )
    feeling = p(
        "特别高兴|很不舒服|有点空落落的|不敢相信|超级生气|差点就哭了|很意外|什么也不想说了|都不知道怎么开口|挺焦虑|觉得特别难堪|好委屈|心情很糟|脑子一片空白|不是很能理解|到现在都没缓过来|感觉挺丢人|反倒松了一口气|好想抱抱她|好难过|实在没力气了|心里酸酸的|真的挺遗憾|反而很想笑|不太好受"
    )
    part = p(
        "培训|演出|彩排|上课|实验|评选|表演|见面|选拔|汇报|会议|值班|活动|比赛|答辩|聚餐|面试|直播|表白"
    )
    reply = p(
        "你可以出声了|好了，你说吧|现在到你了|你接着讲吧|好啦，换你说|你想说什么|你可以讲了|你愿意听听吗|你说啊|你能回答了吗|现在说说你的看法|那你来告诉我吧|说说你怎么看|你想怎么回答|换你发言|可以回应我了|请回答我|你来接着说|你能给我点意见吗|接下来你可以开口|你现在可以回复我|可以答了|你讲两句吧"
    )
    done = p(
        "这回说完啦|现在讲完了|好，我说完了|我要说的就这些|没别的了|我叙述完了|我的话说完啦|好了，讲完了|事情就是这样|讲完咯|这件事我说完了|我想说的都说了|我讲完啦|我说到这|好啦，讲完了|故事结束|讲到这里吧|说完了|我讲完这部分了"
    )
    hold = p(
        "先别开口|先别回|暂时不要说话|别回话|先不接话|先别吭声|你先别打断|且慢|嘘，先听|别插嘴|不许打断我|先等一下|先不用回我|你等一下|先别急着说|麻烦先等等|先不要应声"
    )
    wait = p(
        "我还没讲完|我后面还有话|还有一段|听我说完|等我先讲完|先让我讲完|让我接着说完|我还想继续说|我还有最后一句|我还没有讲完|等我讲完再开口|等我把这件事说到底|让我讲完再说|后面还有半截|我把话分几段说|听完再说话|我还没说完呢|让我把事说全了先"
    )
    quote = r.choice((reply, done, hold, wait))
    person2 = person(r)
    subject = r.choice((w, person2))
    ordinary = r.choice(
        (
            f"{w}{action}了{tm}{sep}{ending}",
            f"{w}足足{action}了{tm}",
            f"{part}之前{subject}{action}了{tm}{sep}{ending}",
            f"{subject}为了{part}{action}了{tm}{sep}{w}{feeling}",
            f"{w}{feeling}{sep}{ending}",
            f"{subject}在{part}前一天才知道这件事",
            f"{subject}{p('说|问我|对我说|跟我说|很突然地说了句|突然来了一句|发来一句|直接回我|发消息说|回了一句|留了个字条说')}{p('：|，|:| ')}“{quote}”",
            f"{p('他刚才那个|后来听见的|刚刚听到的|同事的那句|她之前说的')}「{quote}」{p('把我吓了一跳|其实让我挺感动的|真的很伤人|根本不是在说我|我到现在还记得|是我听错了|把我说愣了|我一直没听明白')}",
            f"{subject}{p('坐车回家了|把东西都带走了|拿到了文件|和我说了好久|一声不吭地走了|把我留下来了|来找我了|去找班主任了|又去报名了|还有点事要处理|半路把东西弄丢了|到了才看见消息|和朋友去吃了饭|说他不会再去了|说已经没事了|说那天其实没听清|给我留了个座位|一个字都没回|没有告诉任何人')}",
            f"{ending}{sep}{w}{feeling}",
            f"{subject}{p('并不想听建议|不想麻烦大家|就在我旁边|把那件事告诉了别人|不同意|自己解决了这件事|一路上都不讲话|当时说已经讲完了|突然哭了')}",
            f"{w}在想{sep}{p('这件事怎么会这样|为什么偏偏是我|到底是哪一步不对|怎么回事呢|接下来该怎么办|他为什么要那样说|为什么都没人信我|我该怎么跟他解释|问题出在哪里|事情怎么会变成这样')}",
        )
    )
    marked = lead + ordinary + end
    start = r.choice(
        (
            hold + sep + wait,
            wait + sep + hold,
            wait,
            p("你先听着|安静一会儿|有件事想说|等一下|我想从头说起|我再说两句") + sep + wait,
        )
    )
    release = r.choice((done + sep + reply, done + sep + reply, reply, done))
    direct = r.choice(
        (
            p(
                "我先插一句|中途打断下|我先问你|先回答这个|你先给我解释下|我改主意了|等等，先帮我一下|暂停一下，问你个问题|顺便问你一个问题|先答我一句"
            )
            + sep
            + p(
                "我刚说了什么|你是谁|你叫什么|你知道我在说谁吗|你觉得呢|能听懂吗|你能听到我吗|你有什么看法|你怎么看|我应该怎么办|你明白我的意思吗|前面那句话什么意思|你还在吗|我把钱给了谁|你在想什么|是什么时候来着|你能接着说吗|你记得我叫啥吗"
            )
            + "？",
            p("你能不能|你可以|能否请你|先麻烦你|我要你先|你现在就|你先帮我|你能先")
            + p(
                "给我讲个笑话吗|查一下吗|算一算吗|答一个问题吗|说一声好不好|应我一下|把前半段总结一下|回答这个问题|把我刚才的话重复一下|说明一下原因|告诉我你怎么想的|说说刚刚的重点吗"
            ),
        )
    )
    return (
        (marked, "ordinary", "inherit"),
        (start + end, "hold", "inherit"),
        (release + end, "release", "offer"),
        (direct, "interrupt", "inherit"),
    )


@torch.inference_mode()
def rolled(base, resume, cues):
    prior = Context()
    for i, s in enumerate(cues):
        f = resume if prior.delayed or prior.action in ("quiet", "listen", "defer") else base
        value = torch.eye(len(f.cues))[f.cues.index(s)]
        y, h = f(value[None, None], prior.state)
        act = f.actions[int(y.argmax())]
        prior = update(prior, (s, act, h), None if s == "idle" else "x", i)
    return prior


def contexts(base, resume, excluded):
    out = []
    for words in PREFIXES:
        if any(w and normalize(w) in excluded for w in words):
            continue
        out.append(history(base, resume, words))
    for start in (
        ("ordinary",),
        ("ordinary", "hear"),
        ("hold",),
        ("ordinary", "hold"),
        ("ordinary", "hold", "ordinary"),
        ("hold", "ordinary", "ordinary"),
        ("ordinary", "hold", "ordinary", "hold"),
        ("hold", "ordinary", "release"),
    ):
        for n in (0, 1, 4, 12):
            out.append(rolled(base, resume, (*start, *(["idle"] * n))))
    return [replace(v, performing=t) for v in out for t in (False, True)]


def stream(seed, scenes, exclude):
    rng = random.Random(seed)
    held = [i for i, v in enumerate(scenes) if v.action in ("quiet", "defer")]
    active = [i for i in range(len(scenes)) if i not in held]
    while True:
        batch = []
        for _ in range(3):
            ordinary, start, release, interrupt = lesson(rng)
            j = rng.choice(held)
            k = rng.choice(active)
            batch.extend(((j, ordinary), (k, ordinary), (k, start), (j, release), (j, interrupt)))
        while len(batch) < WIDTH:
            n = rng.randrange(len(scenes))
            batch.append((n, synthetic(rng, scenes[n])))
        rng.shuffle(batch)
        for at, (text, cue, invite) in batch:
            if 0 < len(text) <= 94 and normalize(text) not in exclude:
                yield text, at, CUES.index(cue), INVITATIONS.index(invite)


def extend(parent, base, ids):
    old = torch.where(parent.index >= 2)[0]
    ordered = old[parent.index[old].argsort()].tolist()
    vocab = ordered + sorted(set(ids).difference(ordered, [0, 1]))
    model = VoiceReturn(vocab)
    state = parent.state_dict()
    table = state["words.weight"]
    extra = base.encoder.tok_emb.weight[vocab[len(ordered) :]].detach() * 10
    state["words.weight"] = torch.cat((table, extra), 0)
    model.load_state_dict(state)
    return model, vocab


def train():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    path = ROOT / "adapters" / (TAG + ".pt")
    target = ROOT / "results" / ("train_" + TAG + ".json")
    if path.exists() or target.exists():
        raise FileExistsError(TAG)
    parent = VoiceReturn.load().requires_grad_(False)
    base = load_floor(FLOOR).requires_grad_(False)
    resume = load_floor(RESUME).requires_grad_(False)
    excluded = {normalize(x) for x in reserved_texts()}
    scenes = contexts(base, resume, excluded)
    x = torch.stack([s.vector() for s in scenes])
    samples = list(islice(stream(SEED, scenes, excluded), STEPS * WIDTH))
    fingerprint = sha256()
    for row in samples:
        fingerprint.update((json.dumps(row, ensure_ascii=False) + "\n").encode())
    points = encode(["".join(sorted(set("".join(t for t, *_ in samples))))])[0].tolist()
    model, vocab = extend(parent, base, points)
    opt = torch.optim.AdamW(model.parameters(), lr=0.00069, weight_decay=0.008)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=0.00006)
    begin = monotonic()
    journal = []
    for i in range(STEPS):
        text, at, act, inv = zip(*samples[i * WIDTH : (i + 1) * WIDTH], strict=True)
        ids = encode(text)
        ids[(torch.rand_like(ids, dtype=torch.float) < 0.02) & ids.ne(0)] = 1
        hist = x[list(at)]
        cues, offers = model(ids, hist)
        acts = torch.tensor(act)
        valid = acts.ne(0)
        h = hist[valid, -D:][None].contiguous()
        gold = F.one_hot(acts[valid] - 1, len(base.cues)).float()
        want = base(gold[:, None], h)[0][:, 0].argmax(1)
        got = base(F.pad(cues[valid, 1:].softmax(1), (0, 1))[:, None], h)[0][:, 0]
        loss = (
            F.cross_entropy(cues, acts, label_smoothing=0.004)
            + 0.74 * F.cross_entropy(offers, torch.tensor(inv), label_smoothing=0.004)
            + 0.3 * F.cross_entropy(got, want)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.3, error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if i == 0 or (i + 1) % 300 == 0 or i + 1 == STEPS:
            journal.append(
                dict(
                    step=i + 1,
                    loss=round(float(loss.detach()), 5),
                    elapsed=round(monotonic() - begin, 2),
                )
            )
            print(journal[-1], flush=True)
    model.eval()
    report = dict(
        seed=SEED,
        steps=STEPS,
        batch=WIDTH,
        rows=len(samples),
        unique=len({normalize(t) for t, *_ in samples}),
        scenes=len(scenes),
        overlap=len({normalize(t) for t, *_ in samples} & excluded),
        reserved=len(excluded),
        fingerprint=fingerprint.hexdigest(),
        source=digest(ROOT / "voice_continuity.py"),
        cues=Counter(CUES[c] for _, _, c, _ in samples),
        parameters=sum(p.numel() for p in model.parameters()),
        parents={s: digest(ROOT / "adapters" / (s + ".pt")) for s in (NAME, FLOOR, RESUME)},
        progress=journal,
        **assess(model, base, resume),
    )
    with path.open("xb") as out:
        torch.save(dict(model=model.state_dict(), schema=SCHEMA, vocab=vocab), out)
    check = VoiceReturn.load(TAG)
    if any(not torch.equal(p, check.state_dict()[k]) for k, p in model.state_dict().items()):
        raise ValueError("reload mismatch")
    report["sha256"] = digest(path)
    with target.open("x", encoding="utf8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2)
        out.write("\n")


if __name__ == "__main__":
    train()
