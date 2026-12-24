"""Which person does a reported judgment describe? Rehearse prior concepts."""

import json
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .word_adjustment_continue import AUDIT, TUNED
from .word_adjustment_course import ACTIVE
from .word_adjustment_extra import supplement
from .word_adjustment_fit import (
    FORMS,
    LIMIT,
    MODEL,
    NAME,
    REPORT,
    ROOT,
    Adjust,
    assess,
    cases,
    digest,
    exchange_held,
    held,
    items,
    lesson,
    normalize,
    pack,
    signature,
    write_report,
)

RELEASE = NAME + "_roles"


def outside():
    for k, bank in {
        "own_slow": "人家嫌我回消息太慢呜呜|我被他们嫌打字像蜗牛|有人说我讲话非常慢|她觉得我说得太慢了|同事嫌我老半天才回复|阿姨批评我回话慢|人家说我语速好慢|大家都嫌我回话慢吞吞的",
        "own_fast": "朋友都说我说得太快了|她总嫌我话说得太快|小王嫌我打字飞快|人家说我讲解太快了|他们说我说话太急",
        "other_slow": "我嫌他回话慢吞吞的|我朋友嫌她同桌语速太慢|我是说小汪讲话慢|她说的是她自己打字太慢",
        "other_fast": "我说我闺蜜回得太快|我嫌同事说话太快|她说的是她自己说得很快",
        "what_speed": "那刚才慢的人是谁？|我说的到底是谁慢了|刚才到底谁语速快|我刚刚说的谁回复太慢|我刚才嫌谁说得慢来着|我刚才到底希望你快些还是慢些？",
        "other": "我的朋友说你说得有些快|他指着你说你这打字太慢|别人和我讲你回得迟了|你刚才让我快点是吗|我打字算慢吗|我回得快吗|你嫌我说话慢吗|你认为我说话慢吗|我说话是快还是慢|你觉得我讲话太快了吗|我回消息是不是太慢了|你说话怎么那么好听|你说话奇奇怪怪的|你快点喵喵叫给我听|我没有说你慢啦|你猜是我慢还是你慢|你听说过慢性子吗|他说我跑得太慢了|他们说我太快就放弃了",
        "lag": "你怎么还说要慢一点儿呢|都说你慢了怎么还降速|不是让你更慢啊，我嫌你太慢|我嫌你说得慢，可不是请你说慢点",
        "rush": "有点急啦，你发这么多我怎么看得过来|太急太快我都没跟上|我明明说的是你太快",
        "nice": "你讲话倒是挺干脆|这次解释得不错，挺简洁的",
    }.items():
        for s in bank.split("|"):
            yield s, "other", k, "direct"


def contrast(r):
    p = lambda spec: r.choice(spec.split("|"))
    h = p(
        "||||||我听到|刚才|刚刚|哎|唉|昨天|有一回|前几天|平时|今天|之前|每次|有时候|听说|我想起来了，|我跟你说|我说的是|打个比方，|是这样的，|刚才聊天的时候|现实中|后来|上次|最近|今天早上"
    )
    e = p(
        "|||||。|！|呜|啦|呀|了|啊|了啊|诶|呢|哦|呜呜呜|欸|哭了|，好难过|，怎么办啊|，有点伤心|，其实我不是故意的|嘛|呐|了诶|喵|诶。|，我该怎么办"
    )
    a = p(
        "小明|小方|小雪|他|他|她|她|别人|人家|大家|好友|他俩|她们|他们|我哥|妈妈|我妈妈|爸爸|陌生人|有人|有个朋友|所有人|阿姨|小张|同事|我同事|我的同学|同学|他们都|许多人|隔壁邻居|我妹妹|我哥哥|我的朋友|我朋友|班主任|老板|客户|同桌|朋友|室友|我家里人|舍友|对方|小杰|老李|我的闺蜜|周围的人|那人|你朋友|我爸妈|别人都|人家都|他们全"
    )
    b = p(
        "他|她|小雪|她自己|他自己|你朋友|老师|妹妹|那个孩子|队友|同学|他同事|我姐姐|别人|弟弟|这人|学生|隔壁同学"
    )
    s = p(
        "嫌|嫌|嫌|嫌弃|总嫌|总说|说|说|说|都说|觉得|批评|嫌弃说|认为|总觉得|一直嫌|抱怨|说过|老说|还嫌|老嫌|一直说|居然说|埋怨|评论说|跟我说|告诉我|吐槽|跟我抱怨|居然嫌|会觉得|总抱怨|常说"
    )
    t = p(
        "说话|讲话|回答|回复|打字|打字速度|响应|回信息|接话|反应|回复消息|回话|语速|回得|说得|讲得|解释|发言|声音|讲解|说话速度|回消息|回消息的速度|回他|回答问题|回信|回短信|回答得|开口|说起话来|话说得|回复速度|回人消息"
    )
    degree = p(
        "||好|很|就是|有点|太|太|太|实在太|也太|比较|是太|真的太|真的好|有些|真是|特别|过于|很|真|贼|过|太过|非常|怎么那么|有点太|那么|这么"
    )
    for k, adj, obj in [
        ("fast", "快|快|快|急|快了|飞快|过快|太快|快得很|急了|快得不行|很快|快极了", "快"),
        ("slow", "慢|慢|慢|慢吞吞|磨叽|慢了|龟速|慢半拍|迟|慢得很|慢极了|像乌龟|像蜗牛", "慢"),
    ]:
        fact = t + degree + p(adj)
        yield h + a + s + "我" + fact + e, "own_" + k
        yield (
            h
            + a
            + s
            + p(
                "我这个人|我总是|我自己|我就是|我的|我每次|我老是|我每回|我这人|我最近|我有时候|我这边|我"
            )
            + fact
            + e,
            "own_" + k,
        )
        yield h + a + s + b + fact + e, "other_" + k
        yield h + p("我|我也|我刚才|我|我都") + s + b + fact + e, "other_" + k
        yield (
            h
            + a
            + p("说的是|其实说|讲的是|说的就是|这里指的是|刚才是说|指的其实是|说自己|指的是")
            + p("他自己|她自己|他|她|自己")
            + fact
            + e,
            "other_" + k,
        )
        yield (
            h
            + a
            + p(
                "说|刚跟我说|在说|刚才跟我说|对你说|说过|讲|告诉我|老说|发消息说|曾经说|抱怨|跟你说|提到|说了一句|对我说|转头对你说|开玩笑说|还说|跟你讲|提了一句|说你"
            )
            + p("，|：|，| |")
            + "你"
            + fact
            + e,
            "other",
        )
        yield (
            h
            + p("我|我说我|我自己|我这人|她|他|你觉得我|你嫌我|人家|你看我|你认为我|你会嫌我|会不会嫌我")
            + t
            + p("算|是不是|很|算不算|太||有点|够不够|会不会|看起来|也")
            + obj
            + p("吗|吗？|了嘛|吗啊|了么|么|了吗|了没有|不|不啊|吗喵|嘛？|么？|了没|吗呀"),
            "other",
        )
        yield (
            p(
                "刚才|刚刚|我说的|前面|上次|说起来刚才|刚才我说|我说的是|方才|上一个话题|你记得刚才|前边我说|回想一下，刚才|刚刚我嫌|刚才我嫌|那我刚刚说"
            )
            + p("谁|谁在|到底谁|谁的|到底是谁|哪个人|咱俩谁|指的是谁|我嫌谁|是哪个人")
            + p(
                "||太|有点|比较|更|特别|说话|回话|回复|说话太|打字|语速|说得|打字太|回得|讲得有点|回消息"
            )
            + obj
            + p("||了|来着|呢|啊|啦|？|呀|的|了呢|啊？"),
            "what_speed",
        )
        yield (
            p("我刚才说|之前|刚刚|刚才|刚才说|上回说的|那我刚才说")
            + p("讲话|说得|打字|回复|回消息|语速|回应|回话|讲得|回得|")
            + obj
            + p(
                "的是哪个|的人到底是谁|的到底是我还是你|的那个人是谁|的说的是谁|的是哪一个|的是你还是我|的是谁|的到底是谁|的人是我吗"
            )
            + "？",
            "what_speed",
        )
        yield (
            h
            + p("我没|我并没有|你怎么知道我|我哪有|我什么时候|我从没|我没说过|我何时|我没叫|我有没有")
            + p("嫌你|说你|说你回得|让你|想让你|要求你|叫你|说让你|跟你说要")
            + t
            + obj
            + e,
            "other",
        )
    yield (
        h
        + p(
            "我都说慢了|我嫌你慢|我嫌你回得慢|你都这么慢了|我都等这么久了|你都回得这么慢了|不是，我说你太慢了|我说你慢|已经够慢了|你这速度太慢了|你刚刚回得慢"
        )
        + p(
            "，难道是要你|，你还说要|，你却说|，可不是让你|，不是要你|，还来个|，怎么还要|，怎么还能|，你还要|，我没有让你|，干嘛还得|，还想让我|，怎么又要"
        )
        + p("慢点|慢一点|等等|等你|接着等|慢些|慢下来|更慢|多等会儿|再慢点|放慢速度|放慢点")
        + e,
        "lag",
    )
    yield (
        p(
            "你不是说|你咋又|你还想|怎么还说要|你干嘛还想|为什么还说要|怎么又想|怎么还要|还要我|你为什么还要|居然还要|你怎么还打算|怎么又要|还要再|为什么还想|怎么还让我"
        )
        + p("我等|更慢|继续等|再慢一些|慢一点|放慢|慢点|再等|再慢点|慢点儿|放慢速度|我再等你|慢下来")
        + p("呀|啊|儿吗|？|呢|呢？|吗|嘛|来着|喵|啊？|了？"),
        "lag",
    )
    yield (
        p(
            "你有点急|太着急啦|这么快|好快|也太快了|你发这么多|这么急|太密了|说这么快|打字这么快|你一下发这么多|你发太快了|那么快|接话太急啦|你也太急了吧|你回太快了吧|你太快了|太赶了"
        )
        + p("||，|，我|我|我完全|让人|，我这|我都|我又|我怎么|简直|我真的")
        + p(
            "跟不上|看不懂|来不及看|看不完|来不及回|怎么看得过来|跟都跟不上|没看完|完全跟不上|没听懂|反应不过来|听不懂|都没来得及看"
        )
        + e,
        "rush",
    )
    yield (
        h
        + "你"
        + t
        + p("挺|很|倒是挺|真|特别|还挺|蛮|好|实在是|确实很|十分")
        + p("干脆|清楚|利索|简洁|利落|明白|简明|直接|清晰|简练|详细|精炼|明了")
        + e,
        "nice",
    )
    yield (
        h
        + p("有人说我|别人嫌我|他说我|你说我|我|你|他|咱们|大家|这次|人家")
        + p(
            "跑得|走路|吃饭|学东西|回家|放弃得|走得|开车|开机|洗澡|打扫|做饭|切菜|着急|跳舞|跑步|工作|上班|动作|学会|学得|忘得|动手|开门|运动|心跳|开口唱歌|打游戏|做作业"
        )
        + degree
        + p("快|慢|慢了|快了")
        + e,
        "other",
    )


def run(seed=40851, steps=1260, n=1430):
    start = monotonic()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    pt = ROOT / "adapters" / (RELEASE + ".pt")
    result = ROOT / "results" / ("train_" + RELEASE + ".json")
    if pt.exists() or result.exists():
        raise FileExistsError(pt)
    prior = json.loads(REPORT.read_text("utf8"))
    prev = json.loads(AUDIT.read_text("utf8"))
    parent = json.loads((ROOT / "results" / ("train_" + NAME + ".json")).read_text("utf8"))
    path = ROOT / "adapters" / (NAME + ".pt")
    if (
        digest(path) != parent["sha256"]
        or digest(MODEL) != prior["sha256"]
        or digest(TUNED) != prev["sha256"]
        or any(digest(ROOT / k) != v for k, v in parent["sources"].items())
    ):
        raise ValueError("parent drift")
    rows, val, _ = lesson(prior["seed"], prior["draws"])
    if signature(rows) != prior["inputs"]:
        raise ValueError("replay drift")
    dev = list(cases())
    controls = [(s, "other", "other", "direct") for fn in (held, exchange_held, items) for s, *_ in fn()]
    skip = {normalize(t) for t, *_ in val + dev + controls + rows}
    r = Random(prev["seed"])
    extra = {}
    for _ in range(prev["draws"]):
        for row in supplement(r):
            s, k, *_ = row
            h = normalize(s)
            if h and h not in skip and len(s) <= LIMIT:
                extra[h, k] = row
    if signature(list(extra.values())) != prev["inputs"]:
        raise ValueError("supplement drift")
    rows += list(extra.values())
    r = Random(seed)
    new = list(outside())
    ban = {normalize(t) for t, *_ in new}
    older = ban.intersection(normalize(t) for t, *_ in rows)
    skip.update(ban)
    skip.update(h for h, _ in extra)
    additional = {}
    for _ in range(n):
        for s, k in contrast(r):
            h = normalize(s)
            if not h or len(s) > LIMIT or h in skip:
                continue
            last = r.choice(ACTIVE) if r.random() < 0.32 else "other"
            additional[h, last] = (s, last, k, "direct")
    plus = list(additional.values())
    data = torch.load(path, weights_only=True, map_location="cpu")
    m = Adjust()
    m.load_state_dict(data["reader"])
    first = assess(m, new)
    m.train()
    x, o, c, y = pack(rows + plus)
    replay = [(y[: len(rows), 0] == i).nonzero().flatten() for i in range(len(FORMS))]
    ids = [(y[len(rows) :, 0] == i).nonzero().flatten() + len(rows) for i in range(len(FORMS))]
    groups = [(j, 32 if i == 0 else 3) for i, j in enumerate(replay)] + [
        (j, 13 if i == 0 else 4) for i, j in enumerate(ids) if len(j)
    ]
    print(len(rows), len(plus), len(older), first["passed"], flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=0.00045, weight_decay=0.006)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00004)
    log = []
    for step in range(1, steps + 1):
        b = torch.cat([j[torch.randint(len(j), (z,))] for j, z in groups])
        width = int(x[b].ne(0).sum(1).max())
        out = m(x[b, :width], o[b, :width], c[b])
        loss = sum(
            w * F.cross_entropy(z, label)
            for w, z, label in zip((1.0, 0.4, 0.3, 0.52, 0.27, 0.3, 0.3), out, y[b].T, strict=True)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step == 1 or step % 400 == 0 or step == steps:
            log.append(
                dict(
                    step=step, loss=round(float(loss.detach()), 6), seconds=round(monotonic() - start, 2)
                )
            )
            print(log[-1], flush=True)
    data["reader"] = m.eval().state_dict()
    results = dict(
        synthetic=assess(m, val, 6),
        transfer=assess(m, dev, 200),
        unrelated=assess(m, controls),
        before=first,
        after=assess(m, new),
    )
    with pt.open("xb") as f:
        torch.save(data, f)
    for k, v in results.items():
        print(k, v["passed"], v["count"], flush=True)
    write_report(
        result,
        dict(
            seed=seed,
            steps=steps,
            draws=n,
            training=len(rows) + len(plus),
            added=len(plus),
            inputs=signature(plus),
            older_overlaps=sorted(older),
            history=log,
            params=parent["params"],
            sources={**parent["sources"], Path(__file__).name: digest(Path(__file__))},
            parent=parent["sha256"],
            sha256=digest(pt),
            results=results,
            scope="Rehearsal and speaker contrasts. Fresh wording withheld from this round, same author and issues informed by diagnostics. All original controls unchanged.",
        ),
    )


if __name__ == "__main__":
    run()
