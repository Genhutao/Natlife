"""Hard-negative and free-form cue curriculum. No evaluation imports."""

import argparse
import json
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .situational_augment import (
    GOAL_WORDS,
    NOUNS,
    PLACES,
    add_quote,
    new_goal,
    new_limit,
    varied,
)
from .situational_lessons import ASK_LIMIT, PEOPLE, Lesson, activity, pick
from .situational_net import SCHEMA, SituationNet
from .situational_train import batch, bindings

TALK = "你说|还有一件事|那我再问一个|刚才突然想到了|顺带问一句|插一句话|我想再问问|换一个话题|换个问题|先等等|对了|另外|先聊点别的|回头再说|现在不说这个|咱们聊别的|我再问个问题|打住|还有啊|问个事|我想请教你|那么|一个小问题|帮我算算|比如说|顺口问问|能不能解释一下|我好奇|我想知道|有个疑问"
GOALS = "我有点想|我下一步想要|我的意向是|我最近在考虑|心里一直想着要|我有个想法想|我现在准备|我临时决定|打算|我最近的目标是|我的新念头是|我脑子里想的是|我抽空想去|打定主意了，我要|我现在打算|想着有空就|我准备|我想|我得|我打算|我计划|我这次要|我在考虑|我最近正在琢磨要不要|我的打算就是|我手里的计划是|我也想|我还想|我接下来打算|想趁空闲|刚才我在想要|这阵子我准备|我有意向去|想试着|我想要|我决定"
LIMIT = "偏偏这时候|难办的地方是|我的问题就在于|可是有件事要考虑，|现在我面临的困难是|麻烦就在于|但是有个小问题，|无奈|我目前的情况就是|倒有件为难的事情，|我的状况是|但有个情况，|不过有一点，|有个小难题，|不过眼下|这次难就难在|这里有个问题，|这事有个麻烦，|现在卡住的原因是|眼下的问题就是|有点头疼，|遇上点问题，|现实点说，|但实际情况是|眼下最担心的是|我现在最大的问题是|主要卡在|可|但|不过|但是|然而|我只想补充一句，|遇到了个麻烦，|我那边的情况是|有个不太好办的地方，|我头疼的是|好像有点麻烦，"
REQUEST = "怎么变一下比较好|有什么建议吗|现在该怎么办才好|有啥建议呢|有没有解决的办法|是不是不行啦|这事怎么安排|怎么弄比较好|给我想个主意呗|你能想想办法不|你说咋办才好|你觉得能成吗|帮我出出点子|给我规划规划|给点建议|帮我想想对策|你能帮我想一想吗|我能怎么解决这个问题|有什么对策吗|有何妙计|现在怎么办|能给我点建议吗|那怎么办才好|帮我琢磨琢磨|你会咋办|有没有转圜的余地"
KINDS = "我的难题|我说的限制|当时困扰我的事|当时的困难|我的难处|问题|不便|我当时的麻烦|我遇到的问题|我的障碍|我所担心的事|最大的困难|我的实际困难|阻碍|我之前提到的麻烦|我刚才的顾虑|我说的困难"
SEP = "，|。|，|？|；|，"


def side_chat(r, entity, limit):
    person = r.choice(PEOPLE)
    where = pick(r, PLACES)
    kind = r.randrange(10)
    if kind < 2:
        num = pick(
            r,
            "两|三|六|八|四|六十|九十|十多|很多|七|五十|数百|十几|十|几百|许多|七十|十四|12|26|31|20|7|9|33|4",
        )
        unit = pick(r, "件|个|盒|张|朵|把|组|套|批|只|台|袋|包|串|棵|块")
        return (
            where
            + pick(r, "有|一共有|放着|摆着|还剩|原本有|之前有|领到了")
            + num
            + unit
            + entity
            + pick(r, SEP)
            + pick(r, "买来|运走|吃了|拿走|又多了|又买了|送给朋友|丢了|卖出|刚才用了|扔掉|放回来|取出")
            + pick(r, "三|五|八|十|二|两|一|几|十二|二十|4|9|10|23|5")
            + unit
            + pick(r, SEP)
            + pick(
                r,
                "现在有多少|合起来有多少|还有多少|总数是多少|结果是多少|还剩几|能剩多少|一共有几|还余几",
            )
            + unit
        )
    if kind < 4:
        return (
            pick(
                r, "为什么|到底为什么|能告诉我|你觉得|怎么解释|你想过没有，|请解释|能讲讲吗，|给我说说||"
            )
            + pick(
                r,
                "火山|云彩|大河|星星|白云|小鸟|天空|他|海浪|瀑布|沙漠|潮汐|大自然|玻璃|鲸鱼|茶水|海豚|猫咪|树叶|白兔|水面|植物|灯光|雾|头发|彩虹|机器人|老鹰|下雨天|岩石|空气|鱼|小孩|雨水|汽车|冬天|果汁|"
                + entity,
            )
            + pick(
                r,
                "为什么会|是怎么|怎么会|能不能|怎么|是如何|会不会|为何|真的会|为什么不|为何不能|是不是会|会|通常在什么时候|为啥要|怎么能",
            )
            + pick(
                r,
                "动|飞起来|长大|不见了|变色|变冷|变红|发光|睡觉|进食|飘着|走路|吃东西|改变|工作|出现|形成|游泳|呼吸|结冰|发热|产生|下雨|下雪|冒泡|思考|流动|发生|发黄|飞到那里",
            )
        )
    if kind == 4:
        return (
            pick(
                r,
                "不能|不许|请不要|别|禁止|我不要你|我只想你|不能再|我没有让你|不要再|别再|能不能别|不要|麻烦你|没让你|你能不能",
            )
            + pick(r, "提到|写出|提起|再回答|重复|照搬|用|说|模仿|翻译|考虑|谈论")
            + pick(
                r,
                "那句话|我的话|这些词|这里的字|这个问题|上面那些话|刚才那个意思|这句话|这个词|原话|刚才的句子|那句话里的词",
            )
            + pick(r, "|，换种说法|，重新来一遍|，再说一次|，你听懂了吗|，再试试|，重说吧")
        )
    if kind == 5:
        return (
            pick(
                r,
                "我从来没有|我根本没|我没有|我没|我没想过|我不曾|我并没有|我没说过|我还没|我不准备|我现在不想|我可没",
            )
            + pick(
                r,
                "同意过|答应过|见过|拒绝|说过|提到|喜欢过|喜欢|告诉过|提及过|找过|碰到过|答复|问过|回答|想过|责怪|误会|批评|说服|忘记|喜欢上|责备",
            )
            + person
        )
    if kind == 6:
        return (
            pick(
                r,
                "你讲|你说过|你刚说|你之前说|你回答|你以为|你觉得|凭什么你觉得|刚才你说|你怎么知道|你才说|你刚刚说",
            )
            + pick(
                r,
                "我的问题是|困扰我的是|我的顾虑是|我的麻烦是|我的限制是|我现在|让我难受的是|我的困难就是|我的实际情况是",
            )
            + limit
            + pick(
                r,
                "，为什么|，真是这样吗|，你怎么知道|，如何得出这个结论|，凭什么这么说|，我可没这么说|，我有说过吗|，我才没这么说呢",
            )
        )
    if kind == 7:
        return (
            person
            + pick(r, "打算|要|想去|计划|准备去|正准备|打算要|正在|刚刚在|刚计划")
            + pick(r, GOAL_WORDS)
            + entity
            + pick(r, "，但是|，然而|，听说|，只是|，却|，他说|，她说")
            + limit
        )
    if kind == 8:
        return pick(r, "我想|我的计划是|我打算|我想要|我希望|我要|我准备") + pick(
            r,
            "等你回答完|让你重新回答|再问问你|听你说|听听你的意见|和你说说话|跟你继续聊|换个话题聊聊|说句话|让你解释一下|和你说会儿话|等你说下去|你给我讲故事|听你唱歌|让你学猫叫|再试一下|你帮我总结一下|问你一个新的问题|让你扮演别人|听听你的看法|问问你的意见|你说说看",
        )
    return (
        pick(r, "先|帮我|你会不会|我想知道怎么|你能|请你|能不能帮我|你愿不愿意|试试")
        + pick(
            r,
            "翻译|解释|介绍|推荐|形容|画出|说说|看看|评价|模仿|聊聊|谈谈|预测|描述|比较|计算|解释一下|回答",
        )
        + entity
    )


def flexible(r):
    t = r.random()
    if t < 0.48:
        return varied(r)
    noun = pick(r, NOUNS)
    goal = r.choice(
        (
            new_goal(r),
            activity(r)[0],
            pick(r, GOAL_WORDS) + noun,
            pick(r, "去|把|给|带|从|在|拿|到") + pick(r, PLACES) + pick(r, GOAL_WORDS) + noun,
        )
    )
    limit = new_limit(r)
    end = pick(r, "？|！|。||。|。|？|？|?|呢|呀|啊|")
    if t < 0.74:
        start = pick(r, TALK) + pick(r, SEP) if r.random() < 0.56 else ""
        return Lesson(start + side_chat(r, noun, limit) + end)
    quote = add_quote(r) if r.random() < 0.19 else ""
    tail = pick(r, SEP) + pick(r, REQUEST) if r.random() < 0.62 else ""
    if t < 0.835:
        return Lesson(quote + pick(r, GOALS) + goal + tail + end, "plan", "focus", goal)
    if t < 0.94:
        return Lesson(quote + pick(r, LIMIT) + limit + tail + end, "limit", "focus", "", limit)
    ref = r.choice(("focus", "first", "named", "focus", "first"))
    if ref == "named":
        start = pick(
            r,
            "再说X|关于X|说一下X|回到X|聊一聊X|继续谈X|先谈谈X|提到X这件事|继续说说X|X那件事情|提起X|说X|回头看X",
        ).replace("X", noun)
    elif ref == "first":
        start = pick(
            r,
            "回到最早的事|起初那个打算|第一件事情|最开始的话题|回到头一个任务|开头谈的事情|开头那一项|再说第一件事|先前第一个目标|最初的事|开头提到的那个安排|最前面那件事|回头看开始的目标|一开始打算的事|最开始提到的计划|说回最早那个任务|头一件事",
        )
    else:
        start = pick(
            r,
            "回头看这件事|我刚才说的|说到之前的事|刚刚那件事|对于我的计划|就这个安排|说到我当时的情况|还记得吗|你帮我回忆回忆|继续说刚才那个打算|之前的事|||",
        )
    q = r.choice(
        (
            pick(r, ASK_LIMIT),
            pick(r, "你还记得|回忆一下|你能说说|记得|你知道|")
            + pick(r, KINDS)
            + pick(
                r,
                "是什么|到底是什么|是什么来着|有哪些|是什么呢|是什么吗|具体是什么|在哪儿|是啥来着|是什么呀|到底在哪儿",
            ),
            pick(r, "当时|那个时候|之前|我刚才提到|我那会儿|刚才|我一开始|我原先|我究竟|我曾经")
            + pick(
                r, "有啥|遇到啥|遇到了什么|觉得哪儿|碰到了什么|有什么|面临什么|受到什么|哪里|碰上了啥"
            )
            + pick(
                r,
                "困难|不便|难题|现实问题|限制|阻碍|不方便|麻烦|难处|不方便的事|不方便的地方|难办的地方|难点",
            ),
        )
    )
    return Lesson(
        (start + "，" if start else "") + q + end, "ask_limit", ref, noun if ref == "named" else ""
    )


def train(name, seed, steps, size, rate):
    if not name.startswith("n1_situational") or not name.replace("_", "").isalnum():
        raise ValueError(name)
    out = ROOT / "adapters" / f"{name}.pt"
    report = ROOT / "results" / f"train_{name}.json"
    if out.exists() or report.exists():
        raise FileExistsError(name)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    r = Random(seed)
    network = SituationNet.load("n1_situational_varied").train()
    network.emb.requires_grad_(False)
    params = [p for p in network.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=rate, weight_decay=0.007)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=rate * 0.11)
    stats = dict(
        seed=seed,
        steps=steps,
        batch=size,
        lr=rate,
        source={
            x: digest(ROOT / x)
            for x in (
                "situational_net.py",
                "situational_lessons.py",
                "situational_train.py",
                "situational_augment.py",
                Path(__file__).name,
                "quantity_net.py",
                "verbatim.py",
            )
        },
        parent=digest(ROOT / "adapters" / "n1_situational_varied.pt"),
        trainable=sum(p.numel() for p in params),
        total=sum(p.numel() for p in network.parameters()),
        train=[],
        scope="Hard-negative and cue phrasing curriculum. Metrics are minibatch diagnostics.",
    )
    start = monotonic()
    ok = total = 0
    for step in range(1, steps + 1):
        x, (act, ref, spans) = batch([flexible(r) for _ in range(size)])
        routes, options, goal = bindings(r, size)
        a, b, p = network(x)
        pred = network.score(routes, options)
        loss = (
            F.cross_entropy(a, act, label_smoothing=0.009)
            + F.cross_entropy(b, ref, label_smoothing=0.009)
            + 0.6 * F.cross_entropy(pred, goal)
        )
        ptr = F.cross_entropy(p.flatten(0, 1), spans.flatten(), reduction="none")
        loss = loss + (ptr * torch.where(spans.flatten().eq(0), 0.9, 2.6)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.3, error_if_nonfinite=True)
        opt.step()
        sch.step()
        ok += int(((a.argmax(-1) == act) & (b.argmax(-1) == ref) & (p.argmax(-1) == spans).all(1)).sum())
        total += len(act)
        if step % 200 == 0 or step in (1, steps):
            row = dict(
                step=step,
                elapsed=round(monotonic() - start, 2),
                exact=round(ok / total, 5),
                loss=round(float(loss.detach()), 5),
            )
            print(row, flush=True)
            stats["train"].append(row)
            ok = total = 0
    torch.save(dict(schema=SCHEMA, model=network.eval().state_dict()), out)
    stats["sha256"] = digest(out)
    report.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="n1_situational_contrast")
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--size", type=int, default=32)
    p.add_argument("--seed", type=int, default=537212)
    p.add_argument("--rate", type=float, default=0.00084)
    train(**vars(p.parse_args()))
