"""Contrast contextual meal recollections with requests and statements about intent."""

import json
import random
from collections import Counter
from hashlib import sha256
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .neural_dialogue import restore
from .occasion_verify_fit import RESERVED, assess, signature
from .occasion_verify_lessons import PAST, SKY, clock, mark, meal, people, place, render
from .occasion_verify_model import ACTS, LIMIT, SCHEMA, Verifier, encode
from .occasion_verify_transfer import NAME as PARENT
from .occasion_verify_transfer import lesson

NAME = "occasion_verify_v3"


def contrast(r):
    if r.random() < 0.51:
        return lesson(r)

    def p(options):
        return r.choice(options.split("|"))

    first = p("||我|我|你|你|他|她|我们|你们|人家|别人|我朋友|我同学")
    before = p("||||刚才|刚刚|之前|当时|上回|那会儿|那天|原来|其实|也|今天|根本|可|一直|又|是不是|真的")
    end = p("||。|。|吗？|呀|？|吧|啊|呢？|么|啦|而已|罢了|来着|来着？|的|吧？|了")
    k = r.random()
    if k < 0.34:
        role = r.choice((before + first, first + before, first, first + before))
        stance = p(
            "不是|真的不是|是在|不是在|并不是在|可不是在|难道不是在|是不是在|并非在|没有在|没打算|也没想|就是在|没有|没|并非|其实是|是在|还在|不是为了|没在|不是想|只是想|没想过|不想|要|想要|想|原本打算|无意|是要|是为了|真是想|没说要"
        )
        action = p(
            "测试|考考|试探|考验|考|检验|试试|试试看|观察|问|骗|逗|怀疑|责怪|埋怨|猜|质疑|为难|针对|责备|指责|喜欢|想念|找|关心|打扰|帮助|安慰|敷衍|打击|反驳|威胁|解释|提醒|让|说服|讨厌|惹|激怒|夸|骂|模仿|复述|学|笑话|挑衅|取笑|调侃|担心|害怕|纠正|怪|评价|要求|挑战|批评|嘲讽"
        )
        obj = p(
            "你|你|你|他|她|我|别人|自己|小猫|我自己|大家|你们|朋友|你一下|一下你|你的记忆|你的能力|你会不会算|你还记不记得|你记住了没有|你能不能算对|你的反应|你的回答|你的判断"
        )
        goal = p(
            "算数|帮我计算|做题|念这句话|重复一遍|给我答案|告诉我结果|陪我说说话|跟着念|说出结果|复述刚才的话|重复刚才的事|听我说话|说话|猜我想法|帮忙|解释原因|记录这些事|照我说的做|哄我|听我讲|先别说出来|接着聊|回答这个问题"
        )
        emotion = p(
            "生气|开心|愤怒|难过|烦|幸福|沮丧|惊讶|不高兴|很累|焦虑|害怕|很担心|有压力|委屈|悲伤|紧张|困扰|没事|觉得好玩|觉得有意思|好奇|无聊"
        )
        text = r.choice(
            (
                role + stance + action + obj,
                role + stance + action + obj,
                role
                + stance
                + action
                + obj
                + p("，只是好奇|，只是想聊天|，我另有原因|。别瞎猜|，就想知道结果|，我只是想让你")
                + goal,
                role + stance + p("请你|让你|叫你|想让你|希望你|想要你|要求你|请我|让我") + goal,
                role + stance + p("在|真的|真|那么|很|有点|太|一点都不|挺|") + emotion,
                role
                + p(
                    "怎么会|干嘛要|为什么会|为什么要|为何|难道|怎么就|怎么知道我|凭什么觉得我|为什么说我"
                )
                + action
                + obj,
                role
                + p("有没有|说的是|会不会|一直在|忘了|是说|猜得出|没说过|一直没说|还记得")
                + p("为什么|什么理由|什么时候|要不要|到底想不想|出于什么原因")
                + action
                + obj,
                role + p("为什么|怎么|想不想|为何|还没|别再|不肯|没有|愿不愿意|让我|请你|答应我") + goal,
                role
                + p("出的是|之前说的|算的是|这道题是|写的是|让你算的不是|问的不是|想问|想让你算")
                + str(r.randrange(500))
                + p("加|乘|除以|+|减|×")
                + str(r.randrange(100)),
                role
                + p("是|不是|难道是|属于|叫|打算叫|想叫|别叫|是不是|长得像")
                + p(
                    "小猫|你的主人|小狗|朋友|机器人|人类|老师|学生|小孩|成年人|同伴|女朋友|你|我|他|她|我的名字|一只猫"
                ),
            )
        )
        return render(text + end, "block")

    who, site = people(r), place(r)
    item, food, verb = meal(r)
    if r.random() < 0.57:
        food, word = r.choice((("soup", "汤"), ("porridge", "粥"), ("porridge", "稀饭")))
        item, verb = mark("food", word), p("吃|喝|喝|喝|喝|点")
    date, day, period = clock(r, "")
    if r.random() < 0.65:
        date, day, period = "", -1, 0
    past = p(PAST)
    pronoun = p("我|我|我|我们|我||我")
    ref = p(
        "||||当时|当时|之前|上回|那次|上次|那天|那顿|那会儿|那时|这回|这次|上一次|那时候|那一回|其实|到底|刚才说的|前一次|当初|还|都|又"
    )
    subject = r.choice(
        (pronoun + ref + date, date + pronoun + ref, ref + date + pronoun, pronoun + date + ref)
    )
    intro = p(
        "||||还记得|你记得|记不记得|你能想起来|我想知道|你还记得|你想想|想问问|你能告诉我|我记不清了，|你回忆一下，|我忘了，"
    )
    suffix = p("？|？|？|呢|啊|来着|来着？|么|吗|吗？|呀|的呀|的|啊？|")
    partner = p(
        "跟谁|和谁|和谁一起|跟谁一起|同谁|跟哪位|和哪位|跟哪位朋友|跟谁一块儿|和谁一块|和谁|跟谁"
    )
    loc = p("在|在|去|到") + site if r.random() < 0.26 else ""
    mid = p("|||过|的|过|的|了|的那碗|的那份|的那次|了那碗|一碗|过一碗|了一碗|过的|了碗")
    eat = verb + mid + item
    if k < 0.51:
        other = p(
            "煮|炖|熬|买|煲|卖|烧|学做|做|去买|去做|做过|送|端|倒|找|加热|打包|冲|泡|烹饪|准备|偷|洒|翻|做过|帮忙煮|付钱买"
        )
        wrong = other + mid + item
        return render(
            intro
            + r.choice(
                (
                    subject + partner + loc + wrong,
                    subject + p("在哪里|在哪|去哪|到哪儿|跟谁一起") + wrong,
                    date
                    + p("谁跟我|谁和我|跟我|和我|陪我|跟我一起|谁陪我|谁跟我一起")
                    + loc
                    + wrong
                    + p("||的是谁|的人是谁|那个人叫什么|的同伴是谁"),
                    date + item + p("是谁和我|是在哪|是谁跟我|我跟谁|我和谁") + other + "的",
                    subject
                    + loc
                    + wrong
                    + p("时跟谁一起|的地方叫什么|时候谁陪着我|那天跟谁一块|当时谁在一边"),
                    subject + p("你|我朋友|他们|老师|她|他|同事|我妈") + partner + eat,
                )
            )
            + suffix,
            "block",
        )
    if k < 0.78:
        pattern = r.choice(
            (
                subject + partner + loc + eat,
                subject + loc + partner + eat,
                subject + partner + loc + eat,
                date + ref + p("谁跟我|是谁陪我|谁和我一起|谁陪我") + loc + eat,
                subject
                + loc
                + eat
                + p(
                    "时谁和我一起|时有谁一起|时谁坐我旁边|时谁在我身边|谁陪我|和谁一起|是哪位陪我|的时候身边有谁|跟谁一起的|时同伴是谁"
                ),
                subject + loc + p("跟谁一起|和谁一起|同谁|跟谁") + eat,
            )
        )
        return render(intro + pattern + suffix, "ask", "person", False, food, 0, day, period)
    if k < 0.87:
        pattern = (
            subject
            + p(
                "在哪喝|在哪儿喝|在哪儿吃|在哪里喝|去哪喝|到哪儿喝|去哪里吃|在哪吃|在哪里吃|到哪儿吃|在何处喝"
            )
            + mid
            + item
        )
        return render(intro + pattern + suffix, "ask", "place", False, food, 0, day, period)
    if k < 0.94:
        no = r.random() < 0.31
        candidate = r.choice(("person", "place"))
        extra = p("不是|并非|可不是|难道不是") if no else p("是|真是|是不是|是否|是在|难道是")
        target = p("跟|和|同") + who if candidate == "person" else p("在|在|去") + site
        return render(
            intro + subject + extra + target + eat + p("吗|吗？|吧|对吗|，对吧|对不对|？|么"),
            "check",
            candidate,
            no,
            food,
            0,
            day,
            period,
        )
    sky = r.randint(1, 8)
    q = r.choice(
        (
            intro
            + past
            + p("的天气|那时候的天气|当时的天气|天气|天气状况")
            + p("还好吗|还记得吗|怎么样啊|如何来着|怎么样来着|是什么样|好不好|呢|怎样"),
            p("我想问一下|你能回忆一下|你记不记得|你能想起|你记得|还记得|别忘了说|你能说说")
            + past
            + p("的天气|天气|的天气情况")
            + p("吗|怎么样|不|是哪种"),
        )
    )
    if r.random() < 0.48:
        sky_word = mark("weather", r.choice(SKY[sky].split()))
        q = intro + past + p("当时有没有|有没有|是不是|天气是|是|当时是|是否|那天有没有") + sky_word
        return render(q + suffix, "check", "weather", False, "none", sky)
    return render(q + suffix, "ask", "weather")


def train(seed=8012561, steps=2600, size=84):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    path = ROOT / "adapters" / (NAME + ".pt")
    out = ROOT / "results" / (NAME + "_train.json")
    if path.exists() or out.exists():
        raise FileExistsError(path)
    old = restore(PARENT)
    sources = {
        **old["meta"]["sources"],
        "occasion_verify_focus.py": digest(ROOT / "occasion_verify_focus.py"),
    }
    if sources != {k: digest(ROOT / k) for k in sources}:
        raise ValueError("changed parent")
    seen = {v.tobytes() for v in old["hashes"].numpy()}
    net = Verifier()
    net.load_state_dict(old["model"])
    net.train()
    rng = random.Random(seed)
    old_count = len(seen)
    counts = Counter()
    # This public, synthetic report is used only to withhold diagnostics. No
    # answer, condition, dialogue history or comparison enters a training row.
    exclusion = ROOT / "results" / "occasion_verify_initial02.json"
    development = json.loads(exclusion.read_text(encoding="utf8"))["cases"]
    reserved = RESERVED | {
        signature(v) for c in development for v in (*c["events"], *(p["line"] for p in c["probes"]))
    }
    validation = set()

    def get(holdout=False):
        data = []
        while len(data) < size:
            text, y, tags = contrast(rng)
            if not 1 <= len(text) <= LIMIT:
                continue
            key = signature(text)
            if key in reserved or key in validation or (holdout and key in seen):
                continue
            (validation if holdout else seen).add(key)
            data.append((text, y, tags))
        lines, labels, tags = zip(*data, strict=True)
        x = encode(lines)
        m = torch.tensor([[-100, *s, *([-100] * (x.size(1) - len(s) - 1))] for s in tags])
        return x, torch.tensor(labels), m

    dev = [get(True) for _ in range(40)]
    opt = torch.optim.AdamW(net.parameters(), lr=0.00082, weight_decay=0.008, foreach=False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00007)
    started = monotonic()
    history = [{"step": 0, **assess(net, dev)}]
    print(history[0], flush=True)
    for step in range(1, steps + 1):
        x, y, m = get()
        counts.update(ACTS[i] for i in y[:, 0].tolist())
        drop = torch.rand(x.shape) < torch.where(
            (m == 1) | (m == 2), 0.08, 0.008 if step < steps * 0.8 else 0.002
        )
        *heads, tags = net(x.masked_fill(drop & x.gt(3), 3))
        loss = sum(
            w * F.cross_entropy(h, y[:, j])
            for j, (w, h) in enumerate(
                zip((2.0, 1.3, 0.85, 1.2, 1.0, 1.0, 1.0, 0.9), heads, strict=True)
            )
        ) + 4.0 * F.cross_entropy(tags.transpose(1, 2), m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if step % 400 == 0 or step == steps:
            row = {
                "step": step,
                "seconds": round(monotonic() - started, 1),
                "loss": round(float(loss.detach()), 5),
                **assess(net, dev),
            }
            print(row, flush=True)
            history.append(row)
    if sources != {k: digest(ROOT / k) for k in sources} or seen & (validation | RESERVED):
        raise ValueError("changed training material or overlap")
    hashes = bytearray(b"".join(sorted(seen)))
    info = {
        "name": NAME,
        "seed": seed,
        "steps": steps,
        "batch": size,
        "cpu_threads": torch.get_num_threads(),
        "parameters": sum(p.numel() for p in net.parameters()),
        "draws": steps * size,
        "unique": len(seen),
        "parent_unique": old_count,
        "parent": digest(ROOT / "adapters" / (PARENT + ".pt")),
        "excluded_report": digest(exclusion),
        "scope": "Third synthetic course. The exclusion set prevents reusing the normalized public "
        "diagnostics during this stage. Prior overlap is reported separately. Validation shares "
        "this stage's grammar but excludes normalized training strings from all stages.",
        "validation": len(validation),
        "reserved": len(reserved),
        "prior_overlap": len(seen & reserved),
        "actions": dict(counts),
        "ledger": sha256(hashes).hexdigest(),
        "history": history,
        "sources": sources,
    }
    with path.open("xb") as f:
        torch.save(
            {
                "schema": SCHEMA,
                "model": net.state_dict(),
                "meta": info,
                "hashes": torch.frombuffer(hashes, dtype=torch.uint8).view(-1, 32),
            },
            f,
        )
    with out.open("x", encoding="utf8") as f:
        json.dump(dict(info, sha256=digest(path)), f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    train()
