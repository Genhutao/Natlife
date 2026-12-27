"""Fit an isolated size decision and span reader. Voice weights are frozen."""

import argparse
import json
import re
from random import Random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .neural_dialogue import restore
from .role_description_fit import normalized
from .role_focus import ADAPTER, RoleFocus
from .role_focus_amount import AMOUNT_SCHEMA, SIZES, Measure
from .role_focus_frame_eval import evaluate, held_frames
from .verbatim import encode

PARENT = "n1_role_focus_frame4"
TESTS = (
    ("我可以吃一小口吗？", "small", "一小口"),
    ("我可以吃一大口吗？", "large", "一大口"),
    ("我没有要抢，小块就好", "small", "小块"),
    ("我没有要抢，大块就好", "large", "大块"),
    ("我只想咬小半块，成吗？", "small", "小半块"),
    ("我只想咬大半块，成吗？", "large", "大半块"),
    ("能匀给我一小片尝尝么", "small", "一小片"),
    ("能匀给我一大片尝尝么", "large", "一大片"),
    ("不用都给我，给我一小份就够啦", "small", "一小份"),
    ("不用都给我，给我一大份就够啦", "large", "一大份"),
    ("小块我不想要，换成大块吧。", "large", "大块"),
    ("大块我不想要，换成小块吧。", "small", "小块"),
    ("这张照片里有一大群小猫。", "none", ""),
    ("我没有想要抢你的东西", "none", ""),
    ("给他吧，我不要", "none", ""),
    ("我只要小猫陪我说话。", "none", ""),
    ("先让我试试一丁点行么？", "small", "一丁点"),
    ("我就留那么一点点尝尝。", "small", "一点点"),
    ("舀给我一大勺呗！", "large", "一大勺"),
    ("舀给我一小勺呗！", "small", "一小勺"),
)


def sample(r):
    def p(text):
        return r.choice(text.split("|"))

    if r.random() < 0.24:
        first = p(
            "||喵，|喵！|好呀，|我来吧。|好啦，|肯定有你吃的。|可没忘了你！|给你留着呢。|这就来。|没问题，|大家一起吃吧。|你也可以尝尝。"
        )
        gesture = (
            p(
                "递去|用手托起|慢慢把|用爪子把|站起来把|伸手把|转身把|蹲下来把|拨了拨|托住|轻轻地将|小心翼翼把|亲手将|我把"
            )
            + p(
                "¤|那些东西|那碗食物|点心|甜品|食物|蛋卷|那份吃的|水果|盘子|早餐盘|这个|东西|好吃的|零嘴|勺子|肉松"
            )
            + p(
                "递过去|向你推去|挪给你|放到桌上|移到你面前|放进你的手里|送到你手上|挪到你跟前|往前推|拨到一边|放好|送到面前|让给你|推向你的方向"
            )
        )
        content = (
            first
            + p("（|（|（|")
            + gesture
            + p("）|）|")
            + p("|||呀。|喵！|来呀！|尝尝吧。|你也有份哦。")
        )
        return content, "none", 0, 0
    if r.random() < 0.22:
        return (
            p("我今天|来吧，|听我说，|你看，|啊|哈哈，|刚才|别急|其实|在戏里|小家伙，|")
            + p(
                "我饿啦|慢慢来|我看到你了|他只是问了个问题|东西放在门边|你给他就行|咱们分着吃|"
                "这是给你的|别跟我抢|谢谢你|我想要|可以分给我吗|猫猫好小|我喜欢小狗|我很大方|"
                "我想要那只小猫|我不是要抢的|推到你面前|朝你那边推|奶猫低下头|把食物送到手边|"
                "我把东西递给你|早就给你留好了|我把这个往前挪了挪|你也有份呀|这边有你的份|"
                "大猫看着小狗|小孩子看起来好高兴|我不想吃了|动作小心点|小猫扑向我|一个人过来了|小猫陪我玩|我想和小狗待一会|一大群人|小孩子把杯子放下|我只要小狗玩偶|小猫来跟我聊天|一大群人和小狗|给我个大大的拥抱|我需要小猫安慰我|大伙儿都在|这个孩子太小了|给小狗吃|我喜欢大猫|给我猫粮袋"
            )
            + p("||||。|呀|啊|！|……|吗|好吗|一起吧"),
            "none",
            0,
            0,
        )
    size = r.choice(("small", "large", "small", "large", "other"))
    unit = p("块|块|片|口|口|份|勺|点|杯|碗|条|团|角|颗|把|匙|滴|杯|撮|段|截|粒")
    if size == "other":
        target = p(
            "一半|半块|一点|半份|一些|一份|一份|一半|一半|整份|整盒|整碗|一整份|两份|一整块|一口|几个|一块|一片|三块|两片|半碗"
        )
    else:
        size_char = "小" if size == "small" else "大"
        target = p("|||一|一|一|一") + size_char + p("|||||||半") + unit
        if size == "small" and r.random() < 0.25:
            target = p(
                "一点点|一丁点儿|丁点儿|一丁点|一小点|一点儿|一丢丢|丁点|一小撮|少许|一点点儿|一丝丝|一小截|一咪咪"
            )
    lead = p(
        "||喂，|嗨，|你看我|一起吃吧，|嗯，|刚才说错，|好啊，|真的只要|嗯嗯，|那我就|我要|咱们|昨晚|这次|然后|那就|喵，|小猫，"
    )
    if r.random() < 0.22:
        lead += p(
            "我可没想占便宜|我吃不完|咱俩分吧|干嘛给这么多|我也不会和你争|我不争|给别人留点|我可不希望你破费|我不想全部拿走|我不是来讨的|不必准备太多|不是要一整份|就这么点|我没想拿走全部|这可太多了"
        ) + p("，|。|，|啊，|呀，")
    if r.random() < 0.15 and size != "other":
        other = ("小" if size == "large" else "大") + unit
        lead += (
            p("不要|不需要|别给我|不用|别来|我不再要|我没说要|")
            + other
            + p("我不吃|我不需要|就算啦|不适合我|")
            + p("，|，|。")
            + p("我想换|其实要|我想要|给我|换成|改来|我改要|另给我|只给")
        )
    else:
        lead += p(
            "||给我|我尝|我可以咬|可以尝|我想要|我就要|可以吃|想咬|分给我|给你|我分你|我拿|只吃|给我分|让我吃|想吃|分出|切下|咬下|你尝|给我留|分你|分给朋友|我只能吃|就吃|我给你切|推来|拿了|能给我|请给我|麻烦给我|给我掰"
        )
    suffix = p(
        "||||呀|呢|就可以|就好了|就够了啊|足够啦|我够吃了|就行了|就行|就好|够啦|尝尝|给你|给他|给我|怎么样|会不会太多|行嘛|行不行|可以吗|没问题吧|好不好|吗|吧|咱们一起吃|，你也来点|，快尝尝|，给你留着|，好了|，放这里"
    ) + p("||||。|！|？|喵|。|啊")
    return lead + target + suffix, size, len(lead), len(lead) + len(target) - 1


def run(seed, steps, batch, save):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not re.fullmatch(ADAPTER + r"(?:_[a-z0-9]+)*", save):
        raise ValueError(save)
    path = ROOT / "adapters" / (save + ".pt")
    report = ROOT / "results" / ("train_" + save + ".json")
    if path.exists() or report.exists():
        raise FileExistsError(save)
    torch.manual_seed(seed)
    rng = Random(seed)
    model = RoleFocus.load(PARENT)
    net = model.measure = Measure()
    banned = {normalized(t) for t in [*held_frames(), *(t for t, _, _ in TESTS)]}
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.004)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.00015)
    seen = set()
    for step in range(steps):
        rows = []
        while len(rows) < batch:
            row = sample(rng)
            if normalized(row[0]) not in banned:
                seen.add(normalized(row[0]))
                rows.append(row)
        inputs = encode([row[0] for row in rows])
        inputs[(torch.rand(inputs.shape) < 0.018) & inputs.ne(0)] = 1
        expected = torch.tensor([SIZES.index(row[1]) for row in rows])
        addresses = torch.tensor([row[2:] for row in rows])
        logits, span = net(inputs)
        loss = F.cross_entropy(logits, expected)
        interval = F.cross_entropy(span, addresses, reduction="none")
        loss += (interval * expected.ne(0).unsqueeze(1)).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step == 0 or (step + 1) % 200 == 0:
            print(step + 1, round(loss.item(), 4), flush=True)
    model.eval()
    checks = []
    for text, size, span in TESTS:
        out = net.read([text])[0]
        checks.append(
            {
                "text": text,
                "expected": [size, span],
                "observed": [out.size, out.text],
                "confidence": out.confidence,
                "ok": out.size == size
                and out.text == span
                and (size == "none" or out.confidence >= 0.87),
            }
        )
    stats = {
        "parent": PARENT,
        "parent_sha256": digest(ROOT / "adapters" / (PARENT + ".pt")),
        "seed": seed,
        "steps": steps,
        "batch": batch,
        "threads": 1,
        "unique": len(seen),
        "overlap": len(seen & banned),
        "checks": checks,
        "correct": sum(c["ok"] for c in checks),
        "frame": evaluate(model),
        "code": {p.name: digest(p) for p in sorted(ROOT.glob("role_focus*.py"))},
    }
    print(stats["correct"], len(checks), stats["frame"]["counts"])
    for row in checks + stats["frame"]["rows"]:
        if not row["ok"]:
            print(row)
    ck = restore(PARENT)
    ck.update(amount_schema=AMOUNT_SCHEMA, model=model.state_dict())
    with path.open("xb") as out:
        torch.save(ck, out)
    stats["sha256"] = digest(path)
    loaded = RoleFocus.load(save)
    probes = [t for t, _, _ in TESTS]
    if loaded.measure.read(probes) != net.read(probes):
        raise RuntimeError("amount reload mismatch")
    with report.open("x", encoding="utf-8") as out:
        json.dump(stats, out, indent=2, ensure_ascii=False)
        out.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=447123)
    parser.add_argument("--steps", type=int, default=1100)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--save", required=True)
    run(**vars(parser.parse_args()))
