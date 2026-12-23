"""Second synthetic course for verb, quotation, role and argument contrasts."""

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
from .occasion_verify_fit import RESERVED, assess, batch, signature
from .occasion_verify_lessons import (
    PAST,
    SKY,
    clock,
    mark,
    meal,
    people,
    place,
    render,
    sample,
)
from .occasion_verify_model import ACTS, LIMIT, SCHEMA, Verifier, encode
from .occasion_verify_model import NAME as PARENT

NAME = "occasion_verify_v2"


def lesson(r):
    if r.random() < 0.49:
        return sample(r)

    def p(s):
        return r.choice(s.split("|"))

    def different(noun):
        return mark(
            noun,
            "".join(
                r.choices(
                    "遥亭桥晴雪风雨云晓筱安庄雨林书溪月霁舟茹邱柳舒若文祺玉萧禾清飞雁梅时榆东巷容新瑞熙坤澜珊宇莲欧槐婵婉睿"
                    + chr(0x3400) * 9,
                    k=r.choice((2, 2, 3, 3, 4)),
                )
            ),
        )

    who = different("person") if r.random() < 0.23 else people(r)
    where = different("place") if r.random() < 0.27 else place(r)
    dish, food, verb = meal(r)
    if r.random() < 0.21:
        dish, food, verb = (
            mark(
                "food",
                p(
                    "汤圆|汤包|小汤圆|汤面|汤饺|汤粉|面包片|面疙瘩|米糕|生煎|蛋挞|排骨汤面|热汤面|汤馄饨|南瓜饼|馄饨|粥粉|甜酒酿|酒酿圆子|糯米糍|面包卷|海鲜面|牛腩面|蒸蛋|热豆花|烤红薯|煲仔饭|汤包子|饼干|煎蛋|芝麻糊"
                ),
            ),
            "exact",
            "吃",
        )
    if r.random() < 0.17:
        ending = p("汤|汤|汤|粥|粥|面|包子|饺子|饭|煎饺")
        dish = mark(
            "food",
            "".join(
                r.choices(
                    "紫甘蓝奶香虾仁虾滑豆花竹笋红枣芋头菜鱼骨菌肉饼翅茶瓜果藕排玉米" + chr(0x3400) * 8,
                    k=r.randint(1, 4),
                )
            )
            + ending,
        )
        food = "exact"
        verb = p("喝|点|吃") if ending in ("汤", "粥") else "吃"
    date, day, period = clock(r, "")
    sky = r.randint(1, 8)
    weather = mark("weather", r.choice(SKY[sky].split()))
    past = p(PAST)
    eat = verb + p("||的|了|过|过的|的那碗|的那份|了碗|了那碗|那份|那碗|的那一碗|了点|了一份|了那份") + dish
    false = p(
        "你|他|她|别人|隔壁的人|朋友|客人|老师|同学|这孩子|我爸|室友|我妹妹|你们|他们|我们老师|那个人|她们|朋友"
    )
    start = p("||||那|我记得|你记得|你还记得|你知道|你觉得|你认为|你说|对了，|现在|请问")
    pre = p("|||刚才|我记得|你说|想想|告诉我|我想确认，|还记得|你记不记得|你有没有印象，|你还记得|我忘了，")
    end = p("？|？|呢？|吗？|来着？|啊|呢|？|吧|吗|呀|对吧？|对吗|来着|嘛|了？|吗？")
    qa = p("跟谁|和谁|同谁|跟谁一起|和谁一块儿|在哪儿|去哪|在哪里|到哪儿|和谁一起|在哪")
    k = r.random()
    if k < 0.46:
        other = p(
            "煮|炖|烧|买|熬|做|卖|买来|学做|煲|准备|打包|预订|倒掉|送|端|加热|热|卖掉|帮忙买|帮忙做|做过|去买|去做|煎|煮过|煮好|去煮"
        )
        who_else = p("你|她|他|你们|他们|那个人|别人|我自己|我一个人")
        fact = p("是|不是|难道是|是不是|居然是|真是") + r.choice((who, where, weather, dish))
        why = p("为什么|为何|你凭什么|你为什么|你为何|什么原因让你|你怎么|你凭什么就|你为什么会")
        question = past + r.choice((fact, "我" + qa + eat, "一起的是" + who, "我在" + where + eat))
        text = r.choice(
            (
                why + p("说|认为|觉得|怀疑|记得|猜|推断|会说|要问") + question,
                p(
                    "我只是在测试|我只是随口问|我随便问一句|他让我问|他问我|我想让你复述|请翻译|请重复|改写|帮我念|请把|她说|她以为|我没问|我没告诉过你|我没提过|别以为|我从没说"
                )
                + question,
                p("我说|你说|她问|小明问|我刚才问|你复述|你说的|把|他说|请把")
                + "“"
                + question
                + "？”"
                + p(
                    "不是真的|是我的假设|我只是试试|这句话重复两遍|翻成英文|怎么翻译|说对了吗|什么意思|只是举例|是我在测试你"
                ),
                p("假设|如果|要是|如果说|假如|但愿|希望|可惜|你觉得|你猜|我猜")
                + question
                + p("||就好了|的话呢|怎么办|会怎样|多好|该怎么办"),
                start
                + p("我|我|我那天|我当时|我昨天|我昨晚|那我|昨天我|前天我|那天我")
                + p("跟|和|是和|不是跟|是不是跟")
                + who_else
                + p("||在")
                + r.choice(("", where))
                + eat,
                false
                + p("昨天|那天|前天|今天|昨晚|当时|")
                + p("是不是|是|不是||也|常常")
                + p("跟|和|同")
                + who
                + eat,
                false + p("是|不是|") + p("跟谁|和谁一起|在哪里|在什么地方|跟谁一起") + eat,
                r.choice((who, false)) + p("当时|昨天|那天|") + "在" + where + eat,
                start + p("我|我们|我上次|那次我|昨天我|我和") + qa + other + p("了|过|的|的那碗|") + dish,
                start + p("我|我们|我上次|那次我|昨天我|我和") + qa + other + p("了|过|的|的一碗|") + dish,
                start
                + p("我|我们|我昨天|那次我|昨天我|我")
                + qa
                + p("喝的|喝了|尝的")
                + p(
                    "白开水|酒|啤酒|果汁|果茶|米酒|豆浆|汽水|水|热可可|酸奶|饮料|可乐|牛奶|奶昔|橙汁|酸梅汁|矿泉水|苏打水|蜂蜜水"
                ),
                p(
                    "今天|今日|现在|这会儿|你那里|你那儿|你那边|目前|今天外面|明天|下周|周末|后天|明早|今天晚上|本周末"
                )
                + p("是不是|是|会|会是|会不会|可能|还|要|到底是|是不是会")
                + weather,
                start
                + p(
                    "我该|我准备|我打算|我下周|将来我|明天我|周末我|我明天|我明晚|我应该|我该不该|我明天应该|你想|我怎么会|我没|我不想|我不会|我没想过|我从来没有"
                )
                + qa
                + eat,
                start
                + p("那份|那碗|我吃的|我点的|之前的|昨天的|那家店的|")
                + dish
                + p(
                    "好喝吗|怎么样|好吃吗|配什么好|是谁做的|是谁煮的|配什么合适|好不好喝|味道怎么样|怎么做|味道不错吧|是甜的吗"
                ),
                start
                + p("你|她|我|我朋友|他|你自己|我弟弟")
                + p("是|是不是|不是|叫|名字叫|的名字是|的家在|的老家是")
                + r.choice((who, where, weather)),
                p(
                    "这是|那是|这是个|这是碗|你喜欢|我爱吃|你愿意吃|你会做|你喜欢吃|你打算喝|它是|你有|你的名字是"
                )
                + dish,
                start
                + p("你|你说他们|你是不是|她|你能|你会|你会不会|你是否")
                + p("喜欢|爱|喜欢喝|认识|喜欢吃|想要|知道|在乎|能理解|愿意去|同意|觉得")
                + r.choice((who, where, weather, dish)),
                p("你能不能|为什么要|你要|我可以|你能|你会|你希望|你打算|我要不要")
                + p("把|忘掉|修改|删除|记得|记住|重复|告诉我|解释一下")
                + past
                + p("的事|的天气|的人|的地点|喝汤的事|吃饭的事"),
                p(
                    "我到底|你是不是|你现在|我是不是|我刚才|我看起来|那天你|那天她|你当时|昨天她|今天我|你怎么知道我"
                )
                + p(
                    "高兴|难过|心情不好|心情怎么样|不开心|生气了|生气|很难受|在想什么|有点不高兴|很紧张|累了|不是很开心|难受|有点难过"
                ),
            )
        )
        return render(text + end, "block")
    if k < 0.58:
        return render(
            r.choice(
                (
                    date + weather + "，我跟" + who + "在" + where + eat + "。",
                    "我" + date + "跟" + who + "在" + where + eat + "。",
                    "我在" + where + "和" + who + eat + "，" + past + "是" + weather + "。",
                    "我"
                    + date
                    + "和"
                    + who
                    + "在"
                    + where
                    + p(
                        "听了歌|读书|订了票|点了一杯咖啡|喝了茶|吃了晚饭|看电影|学游泳|换了鞋|跑步|散步|玩游戏|唱了首歌"
                    )
                    + "。",
                    "我"
                    + qa
                    + p(
                        "喝了茶|去喝咖啡|看书|看电影|唱歌|散步|听的歌|听音乐|读的小说|看的电影|听了音乐|看漫画|唱的歌|喝的茶|喝的咖啡|喝的奶茶|喝了拿铁|去喝奶茶"
                    )
                    + end,
                    p("对了，我想补一句|我忘了说|不对，改一下|说错了|我记错了|我漏说了|我要纠正一下")
                    + "，"
                    + past
                    + p("其实是|应该是|是")
                    + r.choice((who, where, weather, dish))
                    + "。",
                )
            )
        )
    if k < 0.74:
        site = "在" + where if r.random() < 0.58 else ""
        partner = "和" + who if r.random() < 0.33 else ""
        if r.random() > 0.40:
            date, day, period = "", -1, 0
        if r.random() < 0.63:
            pattern = r.choice(
                (
                    "我" + date + p("跟谁|和谁|同谁|和谁一起") + site + eat,
                    date + site + p("谁跟我|谁和我|谁陪着我|谁陪我|跟我一块儿的人是谁，谁跟我") + eat,
                    date
                    + site
                    + eat
                    + p(
                        "的人叫什么|的同伴是谁|那次跟我一起的是哪位|那位朋友叫什么|那个人是谁|那人叫什么|的是哪一位|时身边有谁|跟谁去的"
                    ),
                    date
                    + site
                    + p("那碗|那份|那一份|那顿|那个|")
                    + dish
                    + p("谁陪我|是和谁|是跟谁一起|我和谁一块儿|是谁跟我一块儿|是谁跟我一起")
                    + verb
                    + "的",
                )
            )
            return render(pre + pattern + end, "ask", "person", False, food, 0, day, period)
        pattern = r.choice(
            (
                date + partner + eat + p("的地方叫啥|的地方是哪里|那家店叫什么名字|时人在哪"),
                "我" + date + partner + p("去哪里|在哪儿|在哪|在哪里") + eat,
                date + partner + dish + p("是在什么地方|是在哪儿|在哪里") + verb + "的",
            )
        )
        return render(pre + pattern + end, "ask", "place", False, food, 0, day, period)
    if k < 0.84:
        target = r.choice(("person", "place", "food", "weather", "weather"))
        first, second = {
            "person": (who, people(r)),
            "place": (where, place(r)),
            "food": (dish, meal(r)[0]),
            "weather": (weather, r.choice(SKY[r.randint(1, 8)].split())),
        }[target]
        desc = p(
            {
                "person": "同伴|陪我的人|跟我一起的|一起去的那个人",
                "place": "地点|我去的地方|去的地方",
                "food": "我当时吃的|我点的|我喝的|我吃的",
                "weather": "天气|天气情况|的天气|天气",
            }[target]
        )
        line = r.choice(
            (
                pre + past + desc + p("是|到底是|究竟是") + first + "还是" + second + end,
                pre + past + desc + p("你记得吗|还记得不|还记得吗|怎么样来着|呢|还有印象吗") + "？",
                p(
                    "能不能说说|你还记不记得|你记得|还记得|你记不记得|你能回忆起|你还知道|你能想起|你能想想|你还记得|还记不记得"
                )
                + past
                + desc
                + p("吗|么|不|是什么|是啥")
                + "？",
            )
        )
        return render("".join(c for c in line if ord(c) >= 6), "ask", target)
    target = r.choice(("person", "place", "weather", "weather", "food"))
    negative = r.random() < 0.43
    join = p("不是|难道不是|不就是") if negative else p("是|是|是不是|会不会是|真的是")
    ref = r.choice((past, "", past, "我" + past, "那会儿"))
    if target == "weather":
        if r.random() < 0.29:
            join = p("没|没有|不曾|不是") if negative else p("有没有|会不会|有|")
        use = r.random() < 0.25
        pattern = (eat + p("那天|的时候|那次|那回") if use else ref) + p("||天气|外面|那天") + join + weather
        return render(pre + pattern + end, "check", target, negative, food if use else "none", sky)
    if target == "food":
        pattern = (
            ref
            + p("||我|我当时|当时")
            + r.choice(
                (
                    verb + "的" + join + dish,
                    join + verb + p("的|了|过|了碗") + dish,
                    "那碗" + join + dish,
                    join + dish,
                )
            )
        )
        return render(pre + pattern + end, "check", target, negative, food)
    use = r.random() < 0.6
    if target == "person":
        pattern = r.choice(
            (
                ref + join + who + p("陪我|和我|跟我一起|同我|跟我") + (eat if use else "去的"),
                ref + join + "跟" + who + (eat if use else ""),
                ref + (eat if use else "") + p("的是|的那位|一起的|同伴|那个人|陪我的人") + join + who,
            )
        )
    else:
        pattern = r.choice(
            (
                ref + join + p("在|在|去|到了") + where + (eat if use else ""),
                ref + (eat if use else "") + p("地点|的地方|去的地方|那家店") + join + where,
            )
        )
    return render(pre + pattern + end, "check", target, negative, food if use else "none")


def train(seed=6195281, steps=3700, size=80):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    path = ROOT / "adapters" / (NAME + ".pt")
    out = ROOT / "results" / (NAME + "_train.json")
    if path.exists() or out.exists():
        raise FileExistsError(path)
    old = restore(PARENT)
    sources = dict(
        old["meta"]["sources"],
        **{"occasion_verify_transfer.py": digest(ROOT / "occasion_verify_transfer.py")},
    )
    if sources != {k: digest(ROOT / k) for k in sources}:
        raise ValueError("changed parent")
    seen = {v.tobytes() for v in old["hashes"].numpy()}
    seed_rng = random.Random(old["meta"]["seed"])
    reserved = set()
    for _ in range(32):
        batch(seed_rng, 96, reserved, reserved)
    net = Verifier()
    net.load_state_dict(old["model"])
    net.train()
    rng = random.Random(seed)
    old_count = len(seen)
    counts = Counter()

    def get(development=False):
        data = []
        while len(data) < size:
            text, y, tags = lesson(rng)
            if not 1 <= len(text) <= LIMIT:
                continue
            key = signature(text)
            if key in RESERVED or key in reserved or (development and key in seen):
                continue
            (reserved if development else seen).add(key)
            data.append((text, y, tags))
        lines, labels, tags = zip(*data, strict=True)
        x = encode(lines)
        m = torch.tensor([[-100, *s, *([-100] * (x.size(1) - len(s) - 1))] for s in tags])
        return x, torch.tensor(labels), m

    dev = [get(True) for _ in range(40)]
    opt = torch.optim.AdamW(net.parameters(), lr=0.0010, weight_decay=0.008, foreach=False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00008)
    token_use = torch.zeros(net.embed.num_embeddings, dtype=torch.long)
    started = monotonic()
    history = []
    print("before", assess(net, dev), flush=True)
    for step in range(1, steps + 1):
        x, y, m = get()
        token_use.add_(torch.bincount(x.flatten(), minlength=len(token_use)))
        counts.update(ACTS[i] for i in y[:, 0].tolist())
        drop = torch.rand(x.shape) < torch.where(
            (m == 1) | (m == 2), 0.16, 0.008 if step < steps * 0.8 else 0.002
        )
        *heads, tags = net(x.masked_fill(drop & x.gt(3), 3))
        loss = sum(
            w * F.cross_entropy(h, y[:, j])
            for j, (w, h) in enumerate(zip((1.9, 1.4, 0.8, 1.1, 1.0, 1.0, 1.0, 0.8), heads, strict=True))
        ) + 4.0 * F.cross_entropy(tags.transpose(1, 2), m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if step == steps:
            # New names keep their original spans. Untrained characters use the
            # explicitly supervised unknown embedding, not a random vector.
            with torch.no_grad():
                net.embed.weight[token_use < 16] = net.embed.weight[3].clone()
        if step == 1 or step % 400 == 0 or step == steps:
            row = dict(
                step=step,
                seconds=round(monotonic() - started, 1),
                loss=round(float(loss.detach()), 5),
                **assess(net, dev),
            )
            print(row, flush=True)
            history.append(row)
    if sources != {k: digest(ROOT / k) for k in sources} or seen & (reserved | RESERVED):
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
        "parent": digest(ROOT / "adapters" / (PARENT + ".pt")),
        "parent_unique": old_count,
        "scope": "Continuing synthetic speech-act and slot training. Validation strings disjoint "
        "from both stages after normalization. Validation shares training generators.",
        "validation": sum(len(x) for x, _, _ in dev),
        "excluded": len(RESERVED),
        "overlap": 0,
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
