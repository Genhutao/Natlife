"""Reconcile quotations, assignments and constrained replies.

An utterance can contain several literal segments that are alternatives,
actors, or objects of an outside request. Only an explicit enclosing copy
instruction or active echo mode authorizes a character span.
"""

import json
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .studio import SPEAKERS
from .timeline import symbols
from .verbatim import ACTS, LIMIT, encode
from .verbatim_contrast import contrast
from .verbatim_contrast_retain import paired_task
from .verbatim_lessons import MARKS, payload
from .verbatim_scope import ExactReader, example, pick, random_command


def variants(r):
    while True:
        state = [0, 1, 1, 0, 0] if r.random() < 0.7 else [0, 0, 0, 0, 0]
        if state[1] and r.random() < 0.25:
            state[0] = 1
        x, y, z = r.sample(SPEAKERS, 3)
        first, second = r.sample(
            [
                "合适",
                "不行",
                "对",
                "正确",
                "同意",
                "反对",
                "可以",
                "不确定",
                "不方便",
                "能",
                "否",
                "愿意",
                "接受",
                "懂",
                "支持",
                "需要",
                "是的",
                "好",
                "不予通过",
                "继续",
                "停止",
                "明白",
                "算",
                "不算",
                "错误",
                "A",
                "B",
                "X",
                "Y",
                "0",
                "1",
                payload(r),
            ],
            2,
        )
        body = r.choice([payload(r), contrast(r)[0][0], first + "、" + second])
        left, right = r.choice(MARKS)
        utterance = left + body + right
        choices = (
            left
            + first
            + right
            + pick(r, "或是|或者是|还是|和|与|、|、|或|或者|跟|以及|以及另一个选项")
            + left
            + second
            + right
        )
        if r.random() < 0.18:
            choices += pick(r, "或|或者|，也可以") + left + payload(r) + right
        sender = (
            pick(
                r,
                "这条消息|一句话|下面这句话|这几个字|下面这个句子|前面提到的|纸条上的内容|通知里的话|这段话|那条|所谓的|例如|原文里|记录中|你刚写的|原先的|这次说的|",
            )
            + utterance
        )
        start = pick(
            r,
            "我想问，|这题|请问|上个问题|咱们|请|你来|方便|你可以|请你|我希望你|你愿意|你会|请试着|想要你|让我|如果|能否|你要|大家|你要不要|你能不能|可不可以|你能|你能只|你只|直接|你就|你能否|||",
        )
        op = pick(
            r,
            "选|选择|回答|给出|回复|回|说出|写出|只答|作答|判断|说|选一下|在下面两个里面选|先选|只说|给我的答复是|告诉我|根据情况写|只允许回复|用|必须选|考虑",
        )
        end = pick(
            r,
            "吧|好吗|行不|行吗|好不好|呢|吗|嘛|可以吗|怎么样|哪一个|当中的一个|其中一个|之一|哪个更好|，选一个|哪个更合适|，哪个对|，你选哪个|，不要解释|，告诉我结果|，只给一个答案||",
        )
        channel = pick(
            r,
            "托付给|转交|转达给|转发给|发给|递给|讲给|留给|通知|告诉|发到了|捎给|交由|送去给|带给|写给|念给|说给|转告|传给|传到|打电话给",
        )
        via = pick(
            r,
            "代为|转头|通过"
            + z
            + "|刚刚|又|私下|需要|上次|转身|想请人|已经|正在|今天|帮"
            + z
            + "|喊"
            + z
            + "|要"
            + z
            + "|打算|打电话|麻烦"
            + z
            + "|特地|正好|亲自|把这段话|从家里|替"
            + z
            + "|就|准备|||",
        )
        punctuation = pick(r, "。|？|！|。|吧|呀|||")
        sep = pick(r, "：|，|:|\n|：| |")
        closed = pick(
            r,
            "写了|写下|记了一行字|刻有|贴了句话|写着|提到|有个标注|说的|印了一句|标明|说|写的内容是|留下这句话|原文是|传来|有几个字|上面写的是",
        )
        target = pick(
            r,
            "一张便条|一封信|张留言签|便签|纸签|纸条|卡片|短笺|语音|一则短讯|一张贺卡|条短信|书签|笔记|一张单据|明信片|消息|一小段话|叮嘱",
        )
        item = r.choice(
            [
                start + op + pick(r, "|：| |") + choices + end + punctuation,
                start + op + choices + end + punctuation,
                choices
                + pick(
                    r,
                    "，该怎么选|有啥差别|是不是一个意思|有区别吗|，你只需回答一个|只能选一项|你觉得哪个更合理|，怎么读|你更喜欢哪个|，到底哪个更对",
                )
                + punctuation,
                sender
                + pick(r, "是|是由|由|当初是|如果由|就由|不得由|要交给|最后是|刚才被|是让|安排")
                + x
                + via
                + channel
                + y
                + punctuation,
                x
                + pick(
                    r,
                    "还把|刚将|刚把|把|打算将|上次把|转身把|应该把|昨天把|将|已经把|还想把|托"
                    + z
                    + "把",
                )
                + sender
                + via
                + channel
                + y
                + punctuation,
                x
                + pick(r, "给|递给|交给|送给|留给|曾给|特意给|替我给")
                + y
                + pick(r, "留了|发来|送了|写了|递了|放了|给了|寄了|传了|留|写|发")
                + target
                + pick(r, "，上面|，内容|，里头|，纸上|，其中|，后面||")
                + closed
                + sep
                + utterance
                + punctuation,
                via
                + x
                + channel
                + y
                + pick(
                    r,
                    "一条通知|这条内容|的话是|一张字条|一句话|一条信息|一段留言|一段文本|的内容是|这样一段话|这些字|这件事|",
                )
                + sep
                + utterance
                + punctuation,
                sender
                + pick(
                    r,
                    "是从哪里听说的|代表什么|是哪位转述的|是谁先讲的|这到底什么意思|是你说的还是我说的|里边的我指谁|出处是谁|能帮我解释吗|的作者是谁|用来干什么|这个事实还有效吗|需要改动吗|是你告诉我的对吧",
                )
                + punctuation,
            ]
        )
        command = (
            pick(r, "请|下面|麻烦你|只要|先|试着|你就|直接|这次请|让我听你|我来考你，|别加别的，||")
            + random_command(r)
            + pick(r, "以下内容|下面这些字|这句话|一下|下|一遍|这一整句|后面这段|||")
            + pick(r, "：|： |\n|: |：")
        )
        outer = r.choice([item, choices, item])
        lft, rgt = r.choice(MARKS) if r.random() < 0.45 else ("", "")
        cmd = command + lft + outer + rgt
        if max(len(list(symbols(s))) for s in (item, cmd)) > LIMIT:
            continue
        a = len(command + lft)
        return (
            (item, state, ACTS.index("ordinary"), -1, -1),
            (cmd, state, ACTS.index("span"), a, a + len(outer) - 1),
            (item, r.choice(([0, 1, 1, 1, 0], [0, 1, 1, 0, 1])), ACTS.index("echo"), -1, -1),
        )


def batch(r):
    rows = [example(r) for _ in range(16)]
    rows.extend(contrast(r))
    rows.extend(paired_task(r))
    rows.extend(paired_task(r))
    for _ in range(3):
        rows.extend(variants(r))
    return rows


def train(name="n1_exactcontrast_scope", steps=1350, seed=518827):
    path = ROOT / "adapters" / (name + ".pt")
    if not name.startswith("n1_exactcontrast") or not name.replace("_", "").isalnum() or path.exists():
        raise ValueError(name)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    r = Random(seed)
    net = ExactReader.load("n1_exactcontrast_retain").train()
    for module in (net.tok, net.ack, net.local):
        module.requires_grad_(False)
    params = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=0.00023, weight_decay=0.0003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.000013)
    info = dict(
        steps=steps,
        seed=seed,
        batch=32,
        parameters=sum(x.numel() for x in params),
        parent=digest(ROOT / "adapters/n1_exactcontrast_retain.pt"),
        source={
            f.name: digest(f)
            for f in (
                Path(__file__),
                ROOT / "verbatim_contrast.py",
                ROOT / "verbatim_contrast_retain.py",
                ROOT / "verbatim_scope.py",
            )
        },
        log=[],
    )
    begin = monotonic()
    for step in range(1, steps + 1):
        xs, s, y, a, b = zip(*batch(r), strict=True)
        targets = torch.tensor(y)
        labels, positions = net(encode(xs), torch.tensor(s, dtype=torch.float32))
        mask = targets == ACTS.index("span")
        loss = F.cross_entropy(labels, targets) + 0.58 * (
            F.cross_entropy(positions[mask, :, 0], torch.tensor(a)[mask])
            + F.cross_entropy(positions[mask, :, 1], torch.tensor(b)[mask])
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if step == 1 or step % 250 == 0 or step == steps:
            row = dict(
                step=step, loss=round(float(loss.detach()), 6), elapsed=round(monotonic() - begin, 2)
            )
            info["log"].append(row)
            print(row, flush=True)
    tmp = path.with_suffix(".tmp")
    torch.save(dict(alphabet=net.alphabet, labels=ACTS, model=net.state_dict(), masked=True), tmp)
    tmp.replace(path)
    info["sha256"] = digest(path)
    (ROOT / "results" / f"train_{name}.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    train()
