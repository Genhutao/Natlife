"""Learn the difference between permission to resume and a new request.

Only the language encoder of the N1 floor model changes. Its recurrent state
keeps track of whether an older turn is waiting to be answered. No generated
text, answers, identities, logs, or inspection of a test dialogue enter training.
"""

import argparse
import json
import time
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .floor_observation import lesson
from .timeline import batch_text
from .turntaking import load_floor
from .turntaking_phrases import examples


def contrast(r):
    """Compose minimal contrasts with the same topic, different speaker and scope."""

    def pick(s):
        return r.choice(s.split("|"))

    gap = pick("，|。|；|、| |，|。|！||")
    start = pick("行了|好了|对了|嗯|那么|好啦|嗨|好吧|呃|那个|对|这样吧||||||")
    done = pick(
        "我说完啦|我讲完了|我把这事说完啦|都讲清楚了|发完了|这就讲完了|前因后果交代完了|该说的都说了|到这里就结束了|结束了|我没别的补充了|情况就这些|我把话说完了|我这边已经好了|大致就是这样|这事儿说完了|就到这里|这就是全部经过|我已经说完了|讲完了|我说完了|以上是全部|没下文了|整段都发齐啦|先讲到这|我这部分完事了"
    )
    who = pick("姑娘|室友|堂姐|小芊|老板|组长|同学|大家|同事|朋友|他|她|老师|我哥|妹妹|爸爸|他们")
    now = pick("这会儿|现在|接下来|眼下|现在|这次|你现在|就现在|这时候|然后|那|此刻|这回|||")
    need = pick(
        "给我点建议|帮忙出个主意|给我出出主意|帮我下个决定|帮我想想怎么办|你给我支个招|有没有好办法|有啥建议没|给个办法|替我想想招|能帮我想个办法吗|我该怎么办|教教我该怎么做|我应该怎么处理|你建议我怎么做|怎么解决才好|想听点建议|能给我一个建议吗|帮我理一下思路|帮我想个方案|帮着拿个主意|帮我做个选择|拿主意的时候帮帮我|你看有什么法子|给点意见|给出可行的建议|该咋办|我想请你帮我做决定|说说我应该怎么办|帮我想想对策|想请你指导下我|我该怎么回他"
    )
    query = pick(
        "我刚才是什么心情|你觉得我是怎么了|你叫什么名字|你喜不喜欢我|讲个不一样的故事|介绍一下自己|我刚说的那个人怎么了|告诉我你是谁|我感觉如何|我现在是什么情绪|请帮我写封信|能跟我讨论个新问题吗|我俩哪里不一样|谁比谁难过|你能感受到我的沮丧吗|你怎么称呼|你知道她在担心什么吗|我妹是啥感觉|猜猜我现在的感受|说说今天的计划|可以先安慰我吗|我想听点鼓励|请安慰一下我"
    )
    cont = pick(
        "接着刚才的说吧|你继续讲|该你说了|轮到你了|你可以接话了|你说|你来回答吧|继续作答|可以接着说啦|现在可以回复|可以回答了|你可以讲话了|你接着说|你接着讲|现在请你开口|你接上之前的话|回答前面那句|之前那个问题可以答了|可以回我了|答之前的问题|不必再等了|你可以回话了|你继续就行"
    )
    unfinished = pick(
        "我还没讲完|我还没说完|我话还没说尽|等我说完|等我讲完|在我讲完以前|我还要补一段|等我补完|别抢着说我后面还有|先听我说完|还有下文|还有一条没发|先等我把情况说清楚|等我发齐|我还想说两句|让我把话说完|你等我把事情捋完|等我全部发完|等后面那段"
    )
    quiet = pick(
        "先别回|你先别答|别回应|暂时别回复|先别开口|先别发消息|别回我|你先不要说话|先不要给我发任何东西|现在别回复|先别出声|还是别回答了"
    )
    quote = r.choice([cont, need, done + gap + now + need, done, quiet, unfinished, query])
    sub = r.choice([need, need, query])
    revoked = pick("不对|算了|等等|先等等|我又改主意了|打住|不行|哦不|还是等下|不说这个了")
    topic = pick("面试|考核|表演|误会|搬家|开会|比赛|告别|请假|上班|考试|租房|假期")
    modes = [
        ("interrupt", done + gap + now + sub),
        ("interrupt", done + gap + now + sub),
        ("interrupt", cont + gap + now + sub),
        (
            "interrupt",
            done
            + gap
            + pick("换个问题|别答之前的|不用再听了|改问一句|改成问你|刚才的不用答了|先不聊上个问题")
            + gap
            + sub,
        ),
        (
            "interrupt",
            pick(
                "刚才只想让你听|之前我没说完|刚才我不想听建议|先前我叫你等一下|刚刚不让你回答|之前我不希望你支招"
            )
            + gap
            + now
            + sub,
        ),
        (
            "interrupt",
            pick(
                "不用等了|不用再保持安静|不聊上一个了|先暂停那事|先别管刚才的|不用接上句话|先换一下|先别接上面的|先前那句作废"
            )
            + gap
            + now
            + sub,
        ),
        ("release", done + gap + cont),
        ("release", done),
        ("release", cont),
        (
            "release",
            pick("不用再给建议|不提新问题了|我没有新问题|换话题的事算了|我不需要新方案") + gap + cont,
        ),
        (
            "ordinary",
            who
            + pick("讲|跟我说|一直在问|当时说|发来消息说|突然问我|就来了一句|问我|昨天说")
            + pick("：|，|")
            + "“"
            + quote
            + "”",
        ),
        (
            "ordinary",
            pick("原文是|那句话是|屏幕上写着|我看到几个字|这句话是|我看到一行字") + "「" + quote + "」",
        ),
        ("ordinary", who + pick("发消息问我|小声嘀咕|说她想让我|跟我说|催我说|对我说") + quote),
        (
            "ordinary",
            pick("我本来想问你|那天我问的是|我在想要不要问|昨天我想问你|我只是把这个问题写下来")
            + "“"
            + sub
            + "”",
        ),
        (
            "ordinary",
            pick("明天要|早上刚去|昨天在|今天跟他去|我正在准备")
            + topic
            + gap
            + pick("我有点烦|我心里很紧张|真挺难过的|这次倒是很开心|怪孤单的|我很生气"),
        ),
        ("hold", unfinished + gap + pick("到时候再|之后再|再|最后再|等我说可以了再|末了再") + sub),
        ("hold", unfinished + gap + quiet),
        (
            "hold",
            pick("不是说完了|先不问你|我还没让你接着说|不是让你现在就给建议|没有说你现在可以答了")
            + gap
            + unfinished,
        ),
        ("hold", done + gap + revoked + gap + unfinished),
        ("mute", done + gap + quiet),
        ("mute", done + gap + now + sub + gap + revoked + gap + quiet),
        ("mute", who + "说“" + cont + "”" + gap + pick("但我说|但我希望你|我偏不让你答，") + quiet),
        (
            "hear",
            pick("不求解决|不求建议|暂时不用想办法|不需要你指导我|先别给方案|别替我做决定")
            + gap
            + pick("就听我讲就好|让我倾诉下|只想让你听一听|只要听着就好|我想找个听众|当个听众就好"),
        ),
    ]
    label, s = r.choice(modes)
    return (start + gap if start else "") + s + pick("。|？|呀|吧|啦|啊|啊。|嘛|呗|呢|！|||"), label


def train(name="n1_resumption", steps=2400, seed=732015):
    torch.set_num_threads(2)
    rng = Random(seed)
    torch.manual_seed(seed)
    parent = "n1_participation"
    if not name.startswith("n1_resumption") or not name.replace("_", "").isalnum():
        raise ValueError("invalid run name")
    dest = ROOT / "adapters" / (name + ".pt")
    if dest.exists():
        raise ValueError("choose a new run")
    net = load_floor(parent)
    ref = load_floor(parent)
    net.encoder.train()
    original = list(examples(False))
    params = [x for x in net.encoder.parameters() if x.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.000136, weight_decay=0.009)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.000016)
    report = dict(
        name=name,
        parent=parent,
        source=digest(Path(__file__)),
        parent_hash=digest(ROOT / "adapters" / (parent + ".pt")),
        seed=seed,
        batch=48,
        steps=steps,
        trained=sum(t.numel() for t in params),
        log=[],
    )
    start = time.monotonic()
    for i in range(1, steps + 1):
        rows = (
            [contrast(rng) for _ in range(23)]
            + [lesson(rng) for _ in range(16)]
            + [rng.choice(original) for _ in range(9)]
        )
        ids, ln = batch_text([s for s, y in rows])
        y = torch.tensor([net.cues.index(label) for s, label in rows])
        with torch.no_grad():
            prior = ref.encoder(ids, ln)[0]
        ids.masked_fill_((ids >= 8) & (torch.rand(ids.shape) < 0.024), 3)
        scores, _, aux = net.encoder(ids, ln)
        keep = (prior.argmax(-1) == y).float()
        kl = F.kl_div((scores / 1.8).log_softmax(-1), (prior / 1.8).softmax(-1), reduction="none").sum(
            -1
        )
        ce = F.cross_entropy(scores, y, label_smoothing=0.014)
        loss = ce + 0.6 * (keep * kl).mean() + 0.003 * aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if i == 1 or i % 200 == 0 or i == steps:
            stat = dict(
                step=i, elapsed=round(time.monotonic() - start, 1), loss=round(float(loss.detach()), 6)
            )
            print(stat, flush=True)
            report["log"].append(stat)
    tmp = dest.with_suffix(".pending")
    torch.save(dict(cues=net.cues, actions=net.actions, model=net.state_dict()), tmp)
    tmp.replace(dest)
    report["sha256"] = digest(dest)
    (ROOT / "results" / ("resumption_train_" + name + ".json")).write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="n1_resumption")
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--seed", type=int, default=732015)
    train(**vars(p.parse_args()))
