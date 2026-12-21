"""Vary instruction structure independently from exact content. Never learn an answer lexicon."""

import json
import time
from pathlib import Path
from random import Random

import torch
from torch import nn
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .timeline import symbols
from .verbatim import ACTS, LIMIT, Verbatim, encode
from .verbatim_lessons import COMMANDS, END, MARKS, NORMAL, lesson, payload


class MaskedStack(nn.Sequential):
    def forward(self, x):
        mask = x[:, -2:-1, :] > 0
        for layer in self:
            x = layer(x) * mask
        return x


class ExactReader(Verbatim):
    def __init__(self, alphabet):
        super().__init__(alphabet)
        self.local = MaskedStack(*self.local)


def pick(r, values):
    return r.choice(values.split("|"))


def random_command(r):
    return (
        pick(
            r,
            "读出来|写一遍|复述|复读|原样发|原样返回|原封不动发出|复写|重复|回复|回给我|跟着说|跟着念|跟我读|跟着读|照读|复制|抄录|输出|再念|直接写|照原文复述|一字不改地发|照着念|读回给我|抄一下|按原文念|照原样发给我|跟着我讲|照着打出来|重新发|复现|模仿我念|回复一下|只需重复|原样回复|完整重复|原话重发|重念|一字不差地说|说一遍",
        )
        if r.random() < 0.7
        else r.choice(COMMANDS)
    )


def make_payload(r):
    kind = r.randrange(7)
    if kind == 0:
        parts = r.choices(
            [
                random_command(r),
                payload(r),
                r.choice(NORMAL).replace("X", payload(r)),
                pick(
                    r,
                    "不要再念|我叫南南|复读结束|打开复读模式|只输出|下一段|你为什么还在学我|X Y|我是谁|愿你平安|唉|哈|你还记得吗",
                ),
            ],
            k=r.randint(1, 3),
        )
        text = pick(r, "，|？|!|：| |……|、|。|,|").join(parts)
    elif kind == 1:
        text = payload(r) + pick(r, "，|：|\n|。|? |；| 和 |…|: | ") + payload(r)
    elif kind == 2:
        text = r.choice(NORMAL).replace("X", payload(r))
    elif kind == 3:
        text = (
            pick(r, "我把|她说|这叫|今天听见|我问：|原文叫|")
            + "「"
            + payload(r)
            + "」"
            + pick(r, "又念了一遍|这几个字|，你信吗|怎么办|吧|")
        )
    else:
        text = payload(r)
    if r.random() < 0.48:
        text += pick(r, "！|。|！|。|？？|！|？|……|!!|?|.|...|！？|吧。|啦|🙂|，好吗？|，听到了吗|喵！")
    return text


def example(r):
    if r.random() < 0.42:
        return lesson(r)
    while True:
        st = r.random() < 0.45
        avail = int(st or r.random() < 0.86)
        state = [int(st), avail, avail, 0, 0]
        v = make_payload(r)
        prefix = pick(
            r,
            "试着|你能|能否|能不能|那就|你现在|你来|帮个忙，|小猫，|这回你|好哦，|刚才说错了，|现在换一下，|请你|你能帮忙|直接|麻烦|我换个要求。|别加开场白，|拜托|简单点，|现在试一下，|我考考你，|不许改字，|保持原文，|只要原话，|保持标点，|不要说别的，|只需要|可以帮我|你就|请|麻烦你|接下来|好，|那|咱们试试，|来，||||||",
        )
        lft, rgt = r.choice(MARKS) if r.random() < 0.56 else ("", "")
        comma = pick(r, "，|,|。|，| |，|, |\n")
        colon = pick(r, "：|： |: |:\n|，|:| |：|\n|：|，|：")
        stop = pick(
            r,
            "。|！|？|呀|哦|好不好|行不行|好吗|呢|一下|一下吧|一下好吗|吗|给我听听|给我听|下|吧|啊|哦|？|||||||||",
        )
        label = pick(
            r,
            "头一句|刚说的内容|我发的文字|这行文字|这一句|整句|这一行|原文|这句原话|前面的文字|前面那一段|刚才那句|这句话|这串字|前半句|以上文字|上边这句|刚写的这段|上面几个字|这串|这些字|这段原话|前一小句|前面的内容|开头那句|前文|那句话|上一行|开头的句子",
        )
        cmd = random_command(r)
        suffix = pick(
            r,
            "别带别的|不要加你自己的话|别加解释|字不能改|不多一个字|原封不动就好|不要修改文字|一字都别换|不要漏掉标点|只需这句话|别的别说|不要加任何说明|单单这几个字|这句就够了|请保持原样|多一个字都不要|别加其它内容|不用改动|直接说就行|不要改变内容|只回这一行|就这几个字|请不要改|别漏字|不要加称呼|一个字都别动",
        )
        reply = r.choice(END) if r.random() < 0.6 else cmd
        u = r.random()
        a = b = -1
        action = "span"
        if u < 0.14:
            action = "ordinary"
            s = (
                prefix
                + r.choice(
                    [
                        pick(r, "不要|别|不用|先不|我没让你|我不是要你|没叫你|为啥要|他让我")
                        + cmd
                        + pick(
                            r,
                            "刚说的话|我的话|这件事|上次回复|原文|我的上一句|我说的东西|刚说过的句子|这几个字|前一条消息|X",
                        ),
                        pick(
                            r,
                            "能把|请把|我想把|你把|关于|对于|麻烦拿|我刚说了|请将|我对你说|我说|刚刚的|我上一条的|",
                        )
                        + pick(r, "我说的|刚才的|上面的|之前的|上次回答的|刚刚那些|那几个|")
                        + pick(r, "文字|字|话|内容|消息|句子|原话|那一句|东西|段落|句|回答")
                        + pick(
                            r,
                            "再分析一下|再改写一遍|换种方式说|再说明白点|是什么意思|解释得具体点|解释一遍吧|别复述了|我没听懂|用英语讲一次|用新说法描述|翻译出来|意思是什么|是几个字|重写得自然点|再讲讲其中的道理|改成一句短的|造个句子|你还记得吗|再举个例子|请再解释清楚些",
                        ),
                        pick(
                            r,
                            "帮我看看|有人说|他只说|读到|朋友发了一句|我刚听到|小李对小明说|刚刚看到|他说过|这句话",
                        )
                        + "“"
                        + cmd
                        + colon
                        + v
                        + "”"
                        + pick(
                            r,
                            "是真的吗|是什么意思|表达什么|怎么回答|如何理解|是命令吗|我不懂|这是什么意思|我没照做|要不要理他|是啥意思呢",
                        ),
                        r.choice(NORMAL).replace("X", v),
                    ]
                ).replace("X", payload(r))
                + stop
            )
        elif u < 0.215:
            t = pick(
                r,
                "下一句|下一段|接下来这句|待会儿我发的那一条|下面一条消息|下一行|下一条信息|紧接着的那条|下一条|下句话|我接下来发的一句话|等下我发给你的那句话|下一个消息|接下去的一条|我之后发的第一句|接下来的一个词",
            )
            c = pick(
                r,
                "照原样传回来|原样发回|重复给我|原封不动地还给我|原样抄一下|照原话回|不改字发回来|照原文回给我|复述出来|复读|照搬|照着说|重复一下|原样输出|照着念",
            )
            s = (
                prefix
                + r.choice(
                    [
                        t
                        + pick(r, "，| |请你|就|你只需要|你给我|就给我|你帮我|你要|你|直接|，你得|")
                        + c,
                        c + t,
                        "把" + t + c,
                    ]
                )
                + stop
            )
            action = "once"
        elif u < 0.3:
            who = pick(r, "你|我")
            noun = pick(
                r,
                "上条消息|上句话|上句|上一行|前一条|最后一句|之前说的那句话|刚说的那段|上个回复|前一句原话|刚刚发的内容|上一条内容|刚发的那句|刚刚说的|完整的上一条|刚才的那句|说的上一个句子",
            )
            op = pick(
                r,
                "原文复述|原样念|重复|照着说|重发|照抄|原样回传|复读|原样再发一次|照原样说一下|原文再说一遍",
            )
            s = (
                prefix
                + r.choice(
                    [
                        op + pick(r, "一下||一次|一遍|下|") + who + noun,
                        "把" + who + noun + op,
                        who + noun + pick(r, "能|请|可以|给我|你能给我|麻烦|") + op,
                    ]
                )
                + stop
            )
            action = ("last_user" if who == "我" else "last_reply") if avail else "ordinary"
        elif u < 0.36:
            full = pick(
                r,
                "后面每句都学我说话|接下来你要重复我发的每句话|不管我说什么都照原话发回来|你接下来就当个复读机|我发一句你就学一句|今后收到的每条都重复一次|以后都请原样输出我的消息|之后学我说的每句话|你模仿我说的每句话|你就是复读机，照着我讲|从这一句起我说什么就学什么|每次都原样传回我的话|把后面所有句子都复制回来",
            )
            s = prefix + full + stop
            action = "continuous"
        else:
            if u < 0.49:
                before = (
                    prefix
                    + cmd
                    + pick(
                        r,
                        "一下|下|出来|一遍|一次|给我|给我听|给我看看|一回|一遍吧|我发的这行字|下面这段|这几个字|下边的内容|这行|后面的字|冒号以后的句子|下面说的|接下来的内容|这句原话|以下内容|我说的话|这行文本|后面的话|",
                    )
                    + "："
                    + pick(r, "|| |")
                )
                after = comma + suffix if r.random() < 0.4 else ""
            elif u < 0.63:
                # Operand first; use a wide variety of boundaries and carriers.
                before = pick(
                    r, "|听好，|我说的是|文字是|这句话是|请看|我说|我先写一句：|||||||||||||||"
                )
                endcmd = pick(
                    r,
                    "复述出来|原样发出来|一个字不改地念|再说一次|复读|读一遍|再发一遍|复制一下|照抄一下|重新念一遍|照着抄|原样发我|一字不落地发回来|按原样说一下|重念一次|重新说一遍",
                )
                after = (
                    comma
                    + pick(r, "麻烦你|现在|来|你|帮个忙，|请|请你|可以|")
                    + r.choice(["把" + label + endcmd, endcmd + label, label + endcmd])
                    + stop
                )
            elif u < 0.75:
                before = (
                    prefix
                    + pick(
                        r,
                        "别加别的直接|你照原话|跟着我发|请按原文作答|按我的话回答|照着我打字|按照原文回复|完整转发给我|跟我一起读|和我说一样的话|和我读|你得跟着我念|和我说相同的话|我写你念|我念一句你跟一句|我说啥跟着讲啥|我先讲你照着说|我发一句你抄一句|我说什么你说什么|来一句复读|直接重复这行|把这句还给我|按我说的重复|不用翻译，念|把下面的照着念一遍|帮我原样输出",
                    )
                    + colon
                )
                after = comma + suffix if r.random() < 0.24 else ""
            elif u < 0.89:
                if not lft:
                    lft, rgt = r.choice(MARKS)
                before = prefix + r.choice(
                    [
                        "将",
                        "把",
                        "就把",
                        "照着",
                        "只把",
                        "请把",
                        "能把",
                        cmd,
                        cmd + "下",
                        cmd + "一下",
                        cmd + "下面的",
                    ]
                )
                after = r.choice(
                    [
                        stop,
                        comma + suffix,
                        label + reply + stop,
                        reply + stop,
                        comma + "请" + cmd + stop,
                        pick(r, "原文|这句话|这几个字|") + reply + "就好",
                    ]
                )
            else:
                before = (
                    prefix
                    + r.choice([cmd, cmd + "下", cmd + "一遍", cmd + "一下", cmd + "原文"])
                    + colon
                )
                after = comma + suffix if r.random() < 0.25 else ""
            a = len(before + lft)
            b = a + len(v) - 1
            s = before + lft + v + rgt + after
        if 0 < len(list(symbols(s))) <= LIMIT:
            return s, state, ACTS.index(action), a, b


def train(
    name="n1_exact", seed=820138, steps=5400, *, parent_name="n1_verbatim", generator=example, extra=None
):
    r = Random(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    net = ExactReader.load(parent_name).train()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0011)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.00007)
    parent = ROOT / "adapters" / (parent_name + ".pt")
    stats = dict(seed=seed, steps=steps, parent=digest(parent), source=digest(Path(__file__)), log=[])
    if extra:
        stats["curriculum"] = digest(Path(extra))
    t = time.monotonic()
    for i in range(1, steps + 1):
        texts, states, y, a, b = zip(*(generator(r) for _ in range(32)), strict=True)
        labels = torch.tensor(y)
        logits, span = net(encode(texts), torch.tensor(states, dtype=torch.float))
        index = labels == ACTS.index("span")
        loss = F.cross_entropy(logits, labels)
        if index.any():
            loss = loss + 0.75 * (
                F.cross_entropy(span[index, :, 0], torch.tensor(a)[index])
                + F.cross_entropy(span[index, :, 1], torch.tensor(b)[index])
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        sch.step()
        if i == 1 or i % 250 == 0 or i == steps:
            row = dict(step=i, elapsed=round(time.monotonic() - t, 1), loss=round(loss.item(), 4))
            print(row, flush=True)
            stats["log"].append(row)
        if i in (2000, steps):
            path = ROOT / "adapters" / (name + ("_early" if i != steps else "") + ".pt")
            tmp = path.with_suffix(".part")
            torch.save(
                dict(alphabet=net.alphabet, labels=ACTS, model=net.state_dict(), masked=True), tmp
            )
            tmp.replace(path)
    stats["sha256"] = digest(path)
    (ROOT / "results" / ("train_" + name + ".json")).write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf8"
    )
    from .verbatim_audit import audit

    audit(name, loader=ExactReader)


if __name__ == "__main__":
    train()
