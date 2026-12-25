"""Scope contrasts. Keep permission questions, reports and changes of subject out of an enacted offer."""

import json
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .word_sharing import Sharing
from .word_sharing_course import EMPTY, ITEMS, KNOWN
from .word_sharing_transfer import NAME as PARENT
from .word_sharing_transfer import (
    OLD_REPORT,
    ROOT,
    actors,
    checks,
    controls,
    digest,
    evaluate,
    lessons,
    more,
    normalize,
    pack,
    signature,
    write_report,
)

NAME = "n1_word_sharing_scope"


def contrasts(r):
    def p(s):
        return r.choice(s.split("|"))

    def framing(t):
        return (
            p(
                "||||||唔|喂，|嗨|我说|喵，|小可爱，|宝贝，|哎呀，|可|咦|唉，|猫咪|小猫咪，|哦|那|猫猫，|现在|等等，|我就问一下，|其实|诶|所以|啊|嗯，|呐，"
            )
            + t
            + p(
                "|||||呀|呀？|喵|嘛|啊|！|？|?|啊啊|好不好|呢|啊喂|吧|哦|呢喵|呀喵|啦|呗|了|！|呀！|……|~"
            )
        )

    for _ in range(4):
        item = r.choice(
            [
                *ITEMS,
                *(
                    "大蒜 甜品 雪梨 牛奶 小鱼 饼干 这些 那个 它 这个 这个东西 西瓜 肉干 芒果 这个药 葡萄 巧克力 鸡蛋 昨天的菜 辣条 晚餐 礼物 剩饭 这种东西 被你碰过的饭 冰的 这个零食 酸奶 小鱼干 蛋糕".split()
                ),
            ]
        )
        s = p(
            "小猫|我|我们|小猫咪|猫|人|孩子|他|她|我家小狗|我家猫|猫咪|动物|宝宝|弟弟|我们俩|小明|小孩|小孩子|大家|猫猫|我现在|我晚上|它们|她们|我也|现在我|我爸|我妈|你|幼猫|猫和狗|猫狗|狗|小狗|小朋友"
        )
        yield (
            framing(
                s
                + p(
                    "能吃|能不能吃|适合吃|可不可以吃|可以吃|能否吃|能吃点|还可以吃|能随便吃|可以吃点|适不适合吃|可以尝|能尝尝|应该吃|有必要吃|到底能不能吃|真的能吃|也能吃"
                )
                + item
                + p("吗|么|不|嘛|吗？|吗|啊|会怎样|行不行|好不好|？")
            ),
            "other",
        )
        yield (
            framing(
                item
                + p(
                    "可以给我吃吗|你能吃吗|我能吃吗|是不是真的不能吃|能给猫吃吗|能吃不|我真的可以吃吗|可以吃么|吃下去会怎样|吃了会怎样|吃了肚子会疼吗|对猫有没有毒|猫猫可以吃么|怎么做|怎么吃|要怎么吃|适合我吃么|真的可以吃吗|有没有人喜欢吃|味道怎么样|好吃吗|多少钱|叫什么|还有吗|快吃完了吗"
                )
            ),
            "other",
        )
        yield (
            framing(
                p(
                    "爸爸说|我弟弟刚刚说|我同学|小明|他刚提到|它|别人说|同桌说|你如果说|你是不是说过|听说|他问我|上次我问你|她|她刚才说|他刚才说|他们都|别人说自己|刚才有个人说|我想听你说|假如我问|你来学我说"
                )
                + p(
                    "为什么不给我吃|好想吃|我也要吃|不许我吃|想要吃|不给我分一份|给她尝尝|说好分我一份|能不能分我点|我分给你吃|我给你吃|我也吃到了|我想吃|我也要|别给我吃"
                )
                + p("|啊|嘛|啊喂|哦|呢|这几个字|这句话|是什么意思")
            ),
            "other",
        )
        yield (
            framing(
                p(
                    "你不让我吃|不给我吃|我没吃到|你给我|我想吃|我想试试|我也想吃|我也要吃|想给你|我想给你|我也要|我想拿到|我想要|你给我来|我想接过"
                )
                + p(
                    "醋|苦头|闭门羹|这个游戏|代码|例子|照片|网址|一顿饭是什么意思|药吗|教训|讲故事|讲个笑话|摸摸|亲亲|抱抱|惩罚|亏|这个词|这个称呼|这个名字|这个角色|建议|一些意见|一个办法|礼物|毛线球|小鱼玩具|玩具鱼|玩具|玩具球|这个答案|一个程序|梯子|蛋糕的做法|面包的配方|这个视频|自己的名字|挑战|试一下|这段代码|掌声|这个任务|一次机会|一个文件|帮个忙|拿水|一杯茶|书|球|一首诗|挠痒痒|枕头"
                )
            ),
            "other",
        )
    for _ in range(2):
        yield (
            framing(
                p(
                    "能不能|让我也|可以给我|能不能也给我|给我也|我也想|拜托|我也馋了，|我还馋呢，|馋了馋了，|我也想吃，|我也有点馋，|我也馋啊，能不能|我也想尝，所以|我也要吃啊，|我也想吃点，给我|我也想吃，能不能|让我|可以|要不也给我|可以也给我|我也好想吃，|我也想来点，能不能"
                )
                + p(
                    "匀点给我|匀我一口|分我一口|匀点给我吃|匀点儿|分我吃点|匀一小口|分我一点|给我尝一口|匀个小块|匀我一点|留一份|匀一半|匀一口|给我来一口|匀给我几口|匀给我一些|也分我点吃的|给一点尝尝|喂我一口|给我也吃口"
                )
            ),
            "ask",
        )
        yield (
            framing(
                p(
                    "谁让你|你怎么能|怎么可以|你怎么会|为什么你要|谁允许你|你怎么|你咋|为啥你|为啥|小气鬼，你|怎么能|干嘛|你还|为什么你|小气鬼，怎么|你太小气了|你为啥要|你怎么敢|就知道你"
                )
                + p(
                    "偷着吃独食|吃独食呀|把我的都吃了|一口也不给我|不分给我吃|只顾自己吃|把那份都吃了|全吃了|都不给我尝尝|自己一个人吃|一个人偷偷吃掉|偷偷吃独食啊|一个人吃完了|抢我的吃的|只给自己吃|不给我也留一份|不给我吃的|你自己吃光了"
                )
            ),
            "protest",
        )
        yield (
            framing(
                p(
                    "呜呜，|呜呜呜|哭了，|呜哇，|委屈死了|呜哇|呜呜呜呜呜|嘤嘤|呜呜|呜呜我馋了|好难过，|呜呜我也想吃，|呜呜呜我也馋了|我也想吃啊呜呜"
                )
                + p(
                    "凭什么|小气鬼，|你怎么|你居然|居然|你咋|怎么还能|我也想吃呀你却|你干嘛|你凭啥|小坏蛋你|小气鬼你竟然|我也馋啊你怎么|为什么你|你"
                )
                + p(
                    "都吃了|不给我吃|吃独食|一口都不分我|都吃光了|自己全吃了|不分给我吃|自己吃完了|吃完了也不分我点|没给我留|全部吃掉了|我一口都没吃到|把我的也吃了|不分我吃点|一个人全吃了|都不给我一口|不分我一口|不把我的那份给我|都不给我吃呢|怎么全吃光了|全吃了"
                )
            ),
            "sad",
        )
        yield (
            framing(
                p(
                    "来吧，|猫猫，|别客气|别客气呀|来呀|别着急，|我来吧，|小猫快过来|那就|别不好意思，|别客气啦，|不用客气|不客气呀|也让|也给你一点，|我给你留了，|给你，|拿着，"
                )
                + p(
                    "你也尝尝|我来喂你吃|我来喂你吧|给你留点|我来喂你|我喂你|我也喂你一口|给你也尝尝|我喂你吃吧|你也尝一点|分你一口|这一份给你吃|吃一口吧|张嘴我来喂你|你也尝下|我分你点"
                )
            ),
            "give",
        )
        yield (
            framing(
                p(
                    "你刚才说你|你刚才讲|你刚刚说|你刚说想|你刚才不是说|刚才你说|你刚刚说你|你说过你|你刚说你|你刚才提过|你之前说你|刚才说的|你说你自己"
                )
                + p(
                    "爱吃|最喜欢吃|喜欢吃|最爱吃|想吃|最想吃|爱吃的|最喜欢的吃的|喜欢的零食是|提到的吃的是"
                )
                + p(
                    "啥|什么呀|哪个|哪种|哪种来着|什么来着|什么东西来着|啥东西|啥东西来着|什么好吃的|哪一样|什么零食来着|啥呀"
                )
            ),
            "name",
        )
        yield (
            framing(
                p(
                    "那我|所以我|那我到底|我|我刚|我刚刚|我刚才|我刚刚有说我|你觉得我|我刚才说我|你说我刚刚|刚才我|我真的是|我当时"
                )
                + p("真的|到底|果真|实际上|确实|已经|真|难道真|是否已经|是已经|真就|真有")
                + p(
                    "拿到|吃到|接到|收到|吃过|拿到吃的|分到|接住|拿到那份|收到你分给我的|吃到那一口|分到手"
                )
                + p("了嘛|了没|了没有|了么|了吗|了吗？|没|没有|了？|了不")
            ),
            "history",
        )


def holdout():
    for k, bank in [
        (
            "ask",
            "你可不可以给我也匀个小角尝尝|我能蹭一口吗喵|一人一半行不行，我也好想吃|太香了让我也咬一口|看得我也嘴馋了，分我一点嘛|别光自己吃呀，也分我一点",
        ),
        (
            "sad",
            "呜呜，吃得真香，怎么不分我一点|呜呜呜我一口都没轮到呀|小气鬼，呜呜呜不给我也尝尝|呜啊，怎么把我的也吃光了呀|委屈，你一口都不肯给我",
        ),
        (
            "give",
            "嘿，你也来尝尝我的|别客气小猫，给你尝尝|来嘛，我来喂你一口吃的|给你留了一点，尝尝看|也让你尝一下呀",
        ),
        (
            "history",
            "到底是哪个把吃的递给哪个|那我究竟有没有拿到|我真拿到手上了吗|我是不是已经说过我吃到了呀",
        ),
        (
            "other",
            "我家小猫能不能吃烤肉|你觉得我能吃巧克力嘛|我可以给猫吃这个吗|这份东西我能吃吗|他说你咋不给我吃来着|你要不要试着给我一些建议|能帮我做份口味清淡的菜单吗|我也要一份示例程序|我的份额是多少呀|小猫可不可以尝一口牛奶|你今天拿到包裹了没|是给你吃的意思吗|小猫为什么不能吃辣呢|你最近吃过什么零食|吃瓜群众也要参与|我想让你学我说给我也来一份|假装我刚才说我想吃",
        ),
    ]:
        for t in bank.split("|"):
            yield t, ("incoming", "offered", "focus"), "protest" if k == "sad" else k, "", k == "sad"


def rebuild(cfg):
    old = json.loads(OLD_REPORT.read_text(encoding="utf8"))
    train, val, _ = lessons(old["seed"], old["draws"])
    assert signature(train) == old["inputs"]
    r = Random(cfg["seed"])
    skip = {normalize(t) for t, *_ in [*controls(), *checks(), *val]}
    seen = {normalize(t) for t, *_ in train}
    table = {}
    for _ in range(cfg["draws"]):
        for row in more(r):
            t = normalize(row[0])
            if t not in skip and t not in seen:
                table[t, row[1]] = row
    hold = set(r.sample(sorted({t for t, c in table}), 2000))
    valid = [v for (t, c), v in table.items() if t in hold]
    added = [v for (t, c), v in table.items() if t not in hold] + list(actors()) * 20
    assert signature(added) == cfg["inputs"]
    return train + added, val + valid


def run(seed=27651, draws=1456, steps=1460):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    path = ROOT / "adapters" / (NAME + ".pt")
    parent = ROOT / "adapters" / (PARENT + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if path.exists() or report.exists():
        raise FileExistsError(NAME)
    cfg = json.loads((ROOT / "results" / ("train_" + PARENT + ".json")).read_text(encoding="utf8"))
    if digest(parent) != cfg["sha256"] or any(digest(ROOT / n) != h for n, h in cfg["sources"].items()):
        raise ValueError("source drift")
    train, val = rebuild(cfg)
    seen = {normalize(s) for s, *_ in train}
    fresh = [v for v in checks() if normalize(v[0]) not in seen]
    novel = list(holdout())
    groups = {"previous": val, "replay": fresh, "controls": list(controls()), "transfer": novel}
    skip = {normalize(s) for rs in groups.values() for s, *_ in rs}
    if skip & seen:
        raise ValueError("overlap")
    r = Random(seed)
    data = {}
    for _ in range(draws):
        for t, k in contrasts(r):
            u = normalize(t)
            if u in skip or u in seen:
                continue
            c = r.choice(KNOWN + ([EMPTY] * 6 if k in ("other", "ask", "sad", "protest") else []))
            data[u] = (t, c, "protest" if k == "sad" else k, "", k == "sad")
    hold = set(r.sample(sorted(data), 1500))
    new = [v for k, v in data.items() if k not in hold]
    groups["holdout"] = [v for k, v in data.items() if k in hold]
    groups["narrator"] = list(actors())
    model = Sharing.load(PARENT).reader
    prev = evaluate(model, novel)
    x, o, c, y = pack(train + new)
    opt = torch.optim.AdamW(model.parameters(), lr=0.00036, weight_decay=0.005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000021)
    print("size", len(train), len(new), flush=True)
    log = []
    for step in range(1, steps + 1):
        b = torch.cat((torch.randint(len(train), (98,)), torch.randint(len(train), len(x), (53,))))
        w = int(x[b].ne(0).sum(1).max())
        model.train()
        z = model(x[b, :w], o[b, :w], c[b])
        loss = 0
        for logits, t, weight in zip(
            z, y[b].T, (1, 0.38, 0.63, 0.41, 0.65, 0.38, 0.3, 0.3), strict=True
        ):
            valid = t.ne(-100)
            if valid.any():
                loss = loss + weight * F.cross_entropy(logits[valid], t[valid])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step % 400 == 0 or step in (1, steps):
            log.append([step, round(float(loss.detach()), 5)])
            print(log[-1], flush=True)
    results = {k: evaluate(model, v) for k, v in groups.items()}
    print([(k, v["passed"], v["count"]) for k, v in results.items()], flush=True)
    saved = torch.load(parent, weights_only=True, map_location="cpu")
    saved["reader"] = model.state_dict()
    with path.open("xb") as f:
        torch.save(saved, f)
    sources = {
        **cfg["sources"],
        **{n: digest(ROOT / n) for n in ("word_sharing_transfer.py", Path(__file__).name)},
    }
    write_report(
        report,
        dict(
            seed=seed,
            draws=draws,
            steps=steps,
            parent=cfg["sha256"],
            sha256=digest(path),
            sources=sources,
            inputs=signature(new),
            additional=len(new),
            history=log,
            baseline_transfer=prev,
            results=results,
            scope="Scope and attribution, same network. Short paraphrases are related. Replay influenced design. Transfer not used to select a checkpoint. Narrator measures recovery on training statements.",
        ),
    )


if __name__ == "__main__":
    run()
