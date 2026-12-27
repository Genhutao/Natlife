"""Distinguish habit evidence from a new question, a quotation or a complaint."""

import argparse
from hashlib import sha256
from pathlib import Path
import json
from random import Random
from time import monotonic

import torch
import torch.nn.functional as F

from .citation import Citation, synthetic
from .citation_quoted import quartet
from .concept_train import ROOT
from .continual import digest
from .recall_basis_fit import NAME, pair, record
from .timeline import batch_text

PARENT = NAME + "_a"


def experience(r):
    def p(choices):
        return r.choice(choices.split("|"))

    lead = p("||||||我不懂，|说起来，|对了，|嗯，|想确认一下，|等下，|所以，|仔细说说，|有点意外，|说实话，|那我想问，")
    end = p("|||？|呢|呐|的啊|嘛|？|呢？|呀|啊？|来着|，能解释解释吗|，可以讲清楚点吗")
    subject = p("你|您|你|你是|你又是|那你是|刚才你|你到底|你这回|你究竟是|所以你|刚才|")
    manner = p("凭什么|为什么|靠哪些事|根据哪几次|是按什么|凭啥|从哪里|是凭哪些信息|凭哪几点|从什么地方|到底怎么|怎么会|怎么算是|哪来的把握|怎样|具体如何|凭哪几回|依据哪些事|靠什么|拿什么|用什么证据|因为什么|咋会|按什么|如何|怎么就|根据啥")
    result = p("断定|看出|得出|判断出|认定|说|会觉得|推测|猜出|得知|发现|看出来|能确定|确定|猜到|证明|认为|敢说|知道|那么肯定|总结出|认准|想起来|分辨出")
    activity = p("吃这个|喝这种茶|在这儿吃饭|点这种小吃|带那只杯子|跟她吃饭|往那边去|约他见面|点这一样|骑车|来这家店|这么做|拿这个|去这儿|吃那道菜|买这种面包|坐地铁|在这里碰面")
    usually = p("平常|平时|一般都|总是|一直|通常|总爱|经常|每次都|隔三差五就|好几次都|老是|以往都|天天|过去常|习惯|常常|反复|老爱|惯常")
    habit = p("习惯|惯例|偏好|固定做法|常态|日常|老习惯|规律|喜好|口味|常规选择|惯常选择|生活习惯")
    description = p("这是我的|那是我的|这个是我的|我有这种|我有这个|这属于我的|这算一种|那是种|我有这样的|这是我一贯的|这都成了|那算是我的") + habit
    frequency = p("我|我们|我们俩|他|她|她们|我和你提到的人") + usually + activity
    proposition = r.choice((frequency, description, description, "我" + usually + p("吃啥|去哪儿|爱点哪样|和谁一起|喜欢干啥|会选什么|去哪里吃|爱做什么")))
    past = p("哪些日子|哪几天|哪几次|之前哪几回|几次经历|哪几条记录|前面哪几次|哪些事情|以前哪些事|哪几段回忆|几次见闻|哪些线索|之前哪些话|哪些细节|哪几条信息|什么事实|哪几天的事")
    evidence = p("凭据|根据|理由|记录|依据|证明|证据|线索|出处|支撑|来由")
    why = r.choice((
        subject + manner + result + proposition,
        subject + manner + result + proposition + p("的|这事|这件事|这一点|呢"),
        subject + manner + result + proposition,
        past + p("表明|能说明|可以看出|让你发现|能让你判断|支持|说明|让你觉得|能证明|能推断出|让你觉得|让你这么确定") + proposition,
        p("你觉得|刚才你说|你刚说|你讲|你断定|你认为|你说的|你认定|你刚刚说") + proposition + p("，有什么|靠的是什么|，有啥|，能列一下|，能给出|，能给我看看|，有没有|，你拿得出什么") + evidence,
        p("你刚才是根据|你刚靠|你总结这个规律用的是|你当时参考的|你说起我的习惯时想起了|你的依据是|你想到的是|你据此作判断的是|你刚说的习惯是基于") + past,
        p("关于这个|刚才那条|你说的|前面提到的|你总结的|我的这个|这个|那个") + habit + p("你是从哪看出来的|你凭啥知道的|的依据在哪|有何依据|从何说起|有啥根据|你怎么发现的|有证据吗|你从哪看出来的|是怎么推出来的|怎么总结出来的|是拿什么判断的|有什么依据|你是咋知道的|是根据哪几次说的"),
        p("说说|给我举出|可以列一下|能回顾一下|我想看|讲讲|能数一数|你是想到了|到底是|回忆一下") + past + p("都发生过这种事|支持你刚才的判断|我都这么做过|都提到过它|我提到过这个|能作为你这么说的依据|所以才说是习惯|让你这么说的|能说明你刚才的说法|你都拿来作了参考|都对得上"),
    ))
    quoted = "“" + why + "？”"
    foil = r.choice((
        subject + p("记不记得|能猜出|知道不知道|还记得|能否想起来|能说说|记得|还知道|有没有印象|是否知道|可知道|能告诉我") + "我" + usually + p("干什么|吃哪种|爱吃什么|往哪走|约谁|点什么|去哪里|什么时候出门|和谁一起|去哪家店|点什么饮料"),
        p("你觉得|你说|你猜猜|你能判断|我想知道|你还记不记得|请问|能否判断|我想听听") + proposition + p("吗|是不是|么|对不对|是吗|没错吧|合适吗"),
        p("其实|刚好|他说|我觉得|是的，|你说错了，|我从没说过|我不同意|我从来没提过|假如|听说|要是|我看未必|并非|我没告诉过你") + proposition,
        p("我不要你解释|我并没问|我没说|我不是想问|我不关心|不用再解释|别跟我讲|别问我|请不要讲|先不说|跳过|我不想知道") + why,
        p("教我把这句说顺|她说的是|他想知道的是|小白刚问|你先读一遍|他昨天问过|我想请你翻译|请转述|他问的是|麻烦复述|我只是学他语气") + quoted,
        quoted + p("是别人的原话|这句话有语病吗|这句怎么翻译|只是我的台词|是她说的|你能照读一遍吗|这句话我没问过|我没打算问你|这话我没说过"),
        p("为什么|怎么|咋|怎么就|你为什么|你怎么|怎么现在|为啥我|为啥你|为什么他") + p("没能|还没有|仍没|没有|又没|没法|到现在还没|都没|一直没|老是没|就是没|不能|又忘了") + p("拿到东西|把它拿回来|拿回来|收到货|等到快递|带到家|找到车|拿到我的包|寄到|取到手|把东西取走|买到票|发过来|吃上饭|拿走它|拿在手里|收到消息|给我答复"),
        p("你|你刚才|你刚刚|你前面|你方才|你上一句|你之前|你前一秒|你刚才是|你最后") + p("在问|想问的|要问的|跟我说了|想知道|问我|问的是|提到的|说的是|说过|想说的|向我打听的|提出的") + p("哪个问题|什么事情|哪回事|哪句话|什么事|啥意思|哪件|哪个东西|什么|啥|谁的事|什么来着|哪条线索|哪一个"),
        p("把|能不能把|你可以把|能否把|把你|麻烦把|帮我把") + p("这句话|上一句|前面的问题|那句话|这条消息|这件事|这个问题|你刚才的话|你最后问的那句") + p("重复一次|再念一遍|再说一次|说清楚|原封不动地读出来|照着念|原样发一次|放一放|再问一遍"),
        p("怎么|能不能|我应该怎么|谁能帮忙|你怎么才能|我想知道怎么|你能教我|你能不能帮我|如何|我该怎么") + p("养成|改掉|保持|培养|改变|戒掉|纠正|摆脱|适应|忘记") + p("这个|他的|她的|我的|这种|原来的|自己的") + habit,
        p("为什么|怎么|凭什么|你怎么|你为啥|你为什么觉得|到底为啥") + p("我会喜欢你|我们要去|我得吃这个|我就得照做|我该换习惯|他们吵架|我不能拒绝|说话难听|你不愿意来|我不肯走|一直重复那句话|会想换工作|有点难过|你没来过|他养成了这个习惯"),
    ))
    return (lead + why + end, 1), (lead + foil + end, 0)


def batches(seed):
    r = Random(seed)
    while True:
        rows = [x for _ in range(11) for x in experience(r)]
        rows += [x for _ in range(7) for x in pair(r)]
        rows += list(quartet(r))
        rows += [synthetic(r) for _ in range(4)]
        yield rows


def train(tag, steps, seed):
    if not tag.isalnum() or steps < 20:
        raise ValueError("run")
    name = NAME + "_" + tag
    path = ROOT / "adapters" / (name + ".pt")
    report = ROOT / "results" / ("train_" + name + ".json")
    if path.exists() or report.exists():
        raise FileExistsError(name)
    parent = ROOT / "adapters" / (PARENT + ".pt")
    saved = json.loads((ROOT / "results" / ("train_" + PARENT + ".json")).read_text("utf8"))
    files = {**saved["sources"], Path(__file__).name: digest(Path(__file__))}
    def check():
        if digest(parent) != saved["sha256"] or any(digest(ROOT / p) != v for p, v in files.items()):
            raise ValueError("changed source or checkpoint")
    check()
    torch.manual_seed(seed)
    net = Citation.load(PARENT).train().requires_grad_(False)
    for unit in (net.tok, net.local, net.read):
        unit.requires_grad_(True)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.00047, weight_decay=0.004)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000045)
    history, batcher, h, start = [], batches(seed), sha256(), monotonic()
    for i in range(1, steps + 1):
        rows = next(batcher)
        record(h, rows)
        texts, labels = zip(*rows, strict=True)
        y = net.cue(batch_text(texts)[0])
        loss = F.binary_cross_entropy_with_logits(y, torch.tensor(labels, dtype=torch.float))
        contrast = y[:36].reshape(-1, 2)
        loss = loss + 0.1 * F.relu(7.0 - contrast[:, 0] + contrast[:, 1]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if i in (1, steps) or i % 200 == 0:
            history.append(dict(step=i, elapsed=round(monotonic() - start, 2), loss=round(loss.item(), 6)))
            print(name, history[-1], flush=True)
    check()
    with path.open("xb") as f:
        torch.save(dict(alphabet=net.alphabet, model=net.state_dict()), f)
    result = dict(checkpoint=path.name, sha256=digest(path), steps=steps, seed=seed, batch=len(rows),
                  parent=PARENT, parent_sha256=saved["sha256"], parameters=sum(p.numel() for p in params),
                  sources=files, row_sha256=h.hexdigest(), history=history,
                  scope="Only current utterance, distinguishing reasons for an observed pattern from requests, reports or complaints.")
    with report.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--steps", type=int, default=1950)
    parser.add_argument("--seed", type=int, default=610916)
    torch.set_num_threads(1)
    train(**vars(parser.parse_args()))
