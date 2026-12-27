"""Transfer a citation request reader to indirect requests about recollection.

One current utterance per example. Each affirmative question has a negative
arm with much of the same surface text. No old answer, profile or renderer
is available during fitting.
"""

import argparse
import json
from hashlib import sha256
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .citation import Citation, synthetic
from .citation_quoted import quartet
from .concept_train import ROOT
from .continual import digest
from .timeline import batch_text

NAME = "n1_recall_basis"
PARENT = "n1_citation_quoted"


def pair(r):
    def p(terms):
        return r.choice(terms.split("|"))

    lead = p("|||||咦，|哦，|对了，|我想知道，|有点好奇，|等会，|咱就是说，|方便说说吗，|认真问一下，|讲真的，|先别急，|我还有个疑问，|说实话，|我还是不大懂，")
    they = p("你|你|那么你|所以你|那你|刚才你|你是|你究竟|你当时|所以|这次你是|你到底是|你后来是|你刚才是|请问你是|您|你当时是|")
    how = p("怎么|咋|如何|咋个|靠什么|凭啥|依据什么|靠啥|借助什么|靠哪个提示|凭哪个细节|通过什么|从哪儿|根据哪条线索|因为什么才|根据什么|怎么就|怎样")
    mind = p("知道|回忆起|想起|记住|记起|翻出|想起来|找出来|联想起来|想得到|能想起|回想起|记得|想明白|想出来|回忆起来|找到|看出来|认出来|判断出|推断出|想到了|看出|还记得|猜到|回忆到|能确定|想到|联想到|反应过来|查到|回想起来|发现|对上")
    focus = p("这一点|那回的|这个答案|这茬|这件事|上面那件事|那个结果|刚才说的|它|当时的事情|这条消息|那一回|那一次|这回事|那个细节|先前那一回|这段经历|那次的情况|这条信息|这些|这里面关联|我们聊过的|这几件事||||||")
    basis = p("线索|信息|记录|依据|根据|证据|提示|细节|前文|条件|记忆|几句话|先前的话")
    what = p("哪些|什么|哪几个|哪条|哪几条|哪个|啥|怎样的|哪一处|哪几处")
    tail = p("|||？|？|?|呢|呢？|来着|呀|啊|啊？|嘛|嘛？|的呀|，能说说吗|，可否解释一下|，告诉我一下|呀？|，方便说么")
    why = r.choice((
        they + how + mind + focus + p("|的|的|的呢|的啊|的呀|来的"),
        they + how + mind + p("的|来的|的呀|了这事|了|的啊|的呢|的嘛|的"),
        p("是什么让你|什么事让你|哪句话让你|是哪些细节让你|是哪一个提示让你|是哪条线索让你") + mind + focus + p("的|了||的呢"),
        they + p("刚刚用了|回忆时靠了|从|是靠|抓到了|想起这事靠的|联想到了|靠的是|对上了|记起这件事用了|手上有") + what + basis + p("啊|呢|才想起来|才想起来的|判断的|认出来的|找到的|推出来的|"),
        p("说说|讲一下|能告诉我|给我讲讲|我想听|请列出|告诉我|帮我梳理|能解释一下|解释一下") + p("刚才判断的|你回想的|你用过的|你刚才用到的|你想起来用的|支撑这个答案的|你回忆时用的|你刚才想到的|你提取的") + basis,
        p("刚才这个答案|你说的这件事|你刚才的判断|那段经历|这件事|上面说的|这段记忆|这一条") + p("怎么被你想起来的|来源是哪里|你从哪知道的|你是咋想起来的|是从哪里知道的|有什么依据|你怎么知道的|是怎么找回来的|哪来的|是靠什么想起来的|你从哪里推断的|有啥根据|有什么证据"),
        p("我|我们|刚才我|之前我|原来我") + p("什么时候|哪会儿|到底在哪儿|是在哪一轮|哪句话里|用哪句话|哪次") + p("告诉过你|提过|说过|跟你说过|跟你讲过|聊过") + focus,
    ))
    foil = r.choice((
        p("别说|我没有问|不用告诉我|不要再讲|先别说|别解释|我不想知道|不必解释|不想再听|这次不要讲") + why,
        p("请把这句话翻译成英文|重复下面的话|只照读|照着念|一句台词|小郑问|他刚才说|阿琪打听|这句有什么语病|我想给你示范") + "：“" + why + "？”",
        they + how + p("学会做饭的|能对我这样|不开口了|突然不说话了|还没想起来|总是想不起来|又记错了|把我忘了|不记得了|会忘记|去那个地方|回家|又重复了|有这个名字|给我起的名字|叫你自己|不喜欢这样|让我开心点|才能睡着|变聪明了"),
        p("我|他|她|我该|他们|小黄|我们") + how + p("记住|才能记住|回想|想起|帮你回忆|记得|背下|去找") + focus,
        p("有什么|今天的|明天的|你知道哪个|还有哪些|需要什么") + basis + p("要补充|能找到我的猫|能帮我破案|最重要|值得关注|都删了|需要存档|你没有记住|我该忘掉|可以证明他没来"),
        p("你还记得那回吗|哪一天来着|那我吃了点什么|要不要再想想|我昨天和谁在一起|能再说一遍吗|那是哪家店|哪位还说过这个位置|你觉得我是什么心情|你对我还有印象吗|能帮我回忆一下吗|怎么安慰他|我能给你什么线索|你还有什么想问的|刚才那个东西在哪|这件事我没说过|现在是谁拿着|你刚才想说什么|当时我们做了啥|你还记不记得我的名字"),
    ))
    return (lead + why + tail, 1), (lead + foil + tail, 0)


def batches(seed):
    r = Random(seed)
    while True:
        rows = [x for _ in range(14) for x in pair(r)]
        rows += [x for _ in range(2) for x in quartet(r)]
        rows += [synthetic(r) for _ in range(8)]
        yield rows


def record(h, rows):
    for s, y in rows:
        h.update((str(y) + "\t" + s + "\n").encode())


def train(tag, steps, seed):
    if not tag.isalnum() or steps < 20:
        raise ValueError("bad run")
    name = NAME + "_" + tag
    path = ROOT / "adapters" / (name + ".pt")
    report = ROOT / "results" / ("train_" + name + ".json")
    if path.exists() or report.exists():
        raise FileExistsError(name)
    files = {n + ".py": digest(ROOT / (n + ".py")) for n in (
        "recall_basis_fit", "citation", "citation_quoted", "attribution", "attribution_train", "timeline",
    )}
    parent = ROOT / "adapters" / (PARENT + ".pt")
    original = json.loads((ROOT / "results" / ("train_" + PARENT + ".json")).read_text("utf8"))
    if digest(parent) != original["sha256"]:
        raise ValueError("parent changed")
    torch.manual_seed(seed)
    model = Citation.load(PARENT).train()
    model.requires_grad_(False)
    for unit in (model.tok, model.local, model.read):
        unit.requires_grad_(True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.00062, weight_decay=0.004)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00007)
    history, seq, h, begin = [], batches(seed), sha256(), monotonic()
    for i in range(1, steps + 1):
        batch = next(seq)
        record(h, batch)
        texts, target = zip(*batch, strict=True)
        logits = model.cue(batch_text(texts)[0])
        labels = torch.tensor(target, dtype=torch.float)
        contrasts = logits[:28].reshape(-1, 2)
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        loss = loss + 0.09 * F.relu(6 - contrasts[:, 0] + contrasts[:, 1]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if i in (1, steps) or i % 250 == 0:
            history.append(dict(step=i, elapsed=round(monotonic() - begin, 2), loss=round(float(loss.detach()), 6)))
            print(name, history[-1], flush=True)
    if digest(parent) != original["sha256"] or any(digest(ROOT / p) != v for p, v in files.items()):
        raise ValueError("inputs changed")
    with path.open("xb") as f:
        torch.save(dict(alphabet=model.alphabet, model=model.state_dict()), f)
    result = dict(checkpoint=path.name, sha256=digest(path), steps=steps, seed=seed, batch=len(batch),
                  parent=PARENT, parent_sha256=original["sha256"], parameters=sum(p.numel() for p in params),
                  sources=files, row_sha256=h.hexdigest(), history=history,
                  scope="One current request. No answer, experience or diary during training.")
    with report.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--seed", type=int, default=410802)
    torch.set_num_threads(1)
    train(**vars(p.parse_args()))
