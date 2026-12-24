"""Read how feedback is situated. Rehearse the earlier concepts on fresh draws.

No change to the decision threshold, tense constraints or expression weights.
Seen evaluations are controls and excluded from the new course, including
the failure that led to these lessons. Check unseen groups of distractors.
"""

import json
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .affective_extend import wider
from .word_adjustment_fit import (
    FORMS,
    LIMIT,
    ROOT,
    Adjust,
    assess,
    cases,
    digest,
    exchange_held,
    held,
    items,
    mixed,
    normalize,
    pack,
    signature,
    write_report,
)
from .word_adjustment_roles import ACTIVE, RELEASE, contrast, outside, supplement

NAME = RELEASE + "_context"


def distractors(r):
    for _ in range(6):
        yield wider(r)[0]
    p = lambda s: r.choice(s.split("|"))
    prefix = p(
        "||||唉|哎呀|昨儿|今天|今天|昨天|这阵子|前几天|明天|一整天|最近|刚刚|这一周|这两天|昨天晚上|今晚|这回|这几天|那个时候|上次|这段时间|每次|周末|本来"
    )
    suffix = p("|||||呀|，抱抱|呢|哎|。|！|了|啊|啊啊|呜呜|诶|唉|啦|，喵|，怎么办|了啊|嘛|喵")
    who = p(
        "我|我|我|咱们|我俩|我们|大家|我自己|他|她|那姑娘|他们几个|我的同学|小田|老师|我爸|爸妈|那个人|人家|小猫|你|你们|你跟我|"
    )
    level = p(
        "||过分|好|简直|也太|真是|特别|挺|十分|非常|感觉有点|真|太|蛮|相当|实在|很|有点|有些|有点儿|不大|超级|过于|不太|可真|格外|真不|超|真有点"
    )
    life = p(
        "过得|过得|过得|过的|活得|日子过得|心情|情绪|这段时间|生活|感觉|待得|今天|心里|干得|工作|玩得|状态|考试考得|考得|最近的日子过得|心情变得|睡得|觉得|状态变得|上班|一整天都|怎么过得|看着|好像过得|最近过得|真是|脸色|"
    )
    adjective = p(
        "好|不错|好玩|开心|快活|失落|累|难熬|痛快|快乐|糟糕|低落|烦|闷|不爽|烦心|舒服|想哭|热闹|不开心|好受|差|焦虑|好过|舒坦|郁闷|糟|糟|糟糕|委屈|寂寞|痛苦|难过|不顺|惬意|差劲|累人|幸福|棒|倒霉|失望|恶心|顺利|难受|平淡|一般|充实|不高兴|压抑|生气|烦躁|担心"
    )
    yield prefix + who + life + level + adjective + suffix
    yield who + prefix + life + level + adjective + suffix
    yield (
        p(
            "还记得|你知道|我说过|刚才我说|我有没有提过|你还知道|刚说过|你记得|我之前提到|你觉得|我刚刚告诉你|你还想知道|我说|猜猜"
        )
        + who
        + prefix
        + life
        + p(
            "什么样|如何|怎么样|好不好|怎么样了|咋样|好么|还好吗|好不好啊|怎样|还好么|快不快乐|坏不坏|好不好来着"
        )
        + suffix
    )
    yield (
        prefix
        + who
        + p(
            "今天过得|哭得|跑步|吃得|我走得|算数算得|跑得|走路|车开得|事情办得|听得|看书|睡得|收工|吃完饭|回了家|从这里走到那边|走得|作业写得|键盘的反应|敲代码|做事|走回家|学会了|看得|睡着|心跳|表现得|忘得|处理得|做题|等车的时间|学得"
        )
        + level
        + p("快|慢|久|长|短|好|晚|早|急|迟|迅速|短暂|着急")
        + suffix
    )
    yield (
        prefix
        + p(
            "忘了|算了|不想谈|不用再聊|别跟我讲|不要提|别再提|先不要说|暂停讨论|不用说|别讲|别说|不想说|别管|别再讨论|别想|别谈|都别提|先别提|先不讲|别问|别聊|不谈|不要聊|换个话题别讨论|不想再提|不需要调整|不要在意|不考虑"
        )
        + p(
            "这件事|快慢|你的语速|说话的速度|速度|速度|速度的事|快和慢|你的速度|回复速度|手速|打字|语速|语速问题|那个快慢问题|长短|长短问题|这事|快不快|快慢这回事|详细程度|话多话少|之前的事|刚才的事|这个话题"
        )
        + suffix
    )
    yield (
        prefix
        + p("你觉得|你认为|你猜猜|你说|你看|你猜|你判断|问你一下|")
        + who
        + p("回话|回消息|说话|回答|打字|开口|说得|讲得|语速|敲字|讲话|速度")
        + p(
            "是快还是慢|快还是慢|是不是特别快|是慢还是快|快点好还是慢点好|算慢吗|快慢有区别吗|算特别慢吗|会不会太快了|快不快|真的慢吗|快不快啊|慢吗|速度算不算快|是太慢了吗|够不够快"
        )
        + suffix
    )
    yield (
        prefix
        + p(
            "你快|请尽快|快点|麻烦你快点|你赶快|先别|你能先|赶紧|你赶紧|你立刻|主动点|你先|你快点|你接着|你慢慢|你也|你先不要|快"
        )
        + p(
            "喵喵叫|叫几声|哄哄我|重复后面的话|抱一下|帮我回忆一下|学个猫叫|讲个笑话|学小猫|跑过来|念出来|说爱我|唱歌|叫一声|算道题|叫两声|来一声喵|回答上个问题|别闹了|学我|猜一下|复述刚才的话|做作业|说一句汪汪|学汪汪叫|陪我聊聊天|给我讲故事|别说话|听我说"
        )
        + p("||嘛|给我听|给我看看|试一下|行不行|可以吗|好不好|呀|吧")
        + suffix
    )
    yield (
        p(
            "我没说|我没让|我从没说过|如果|假如|比如|举个例子|他怕|同事说|我才没说|我不是觉得|我也不觉得|我没觉得|我不嫌|我不是嫌|才没嫌|谈不上|不代表|哪能说|没让|你怎么知道|他问我|怎么能说"
        )
        + p("你|我|他")
        + p("回复|讲话|说话|回消息|总是|打字|讲得|")
        + p("快|太快|慢|太慢|磨蹭|很慢|这么快|这么慢")
        + suffix
    )


def focus(r):
    p = lambda s: r.choice(s.split("|"))
    sub = p(
        "家长|她|老师|同事|我父母|朋友|他说他朋友|那家伙|室友|对方|他们|人家|我姐|小林|弟弟|哥哥|同学|她们|老板|小白|闺蜜|隔壁班的同学"
    )
    now = p(
        "|||||刚刚|我说了|刚才|今天|有时候|平时|之前|昨天|我刚才说|刚才聊天的时候|唉|哎|额|就是|其实|那次|我说的是|一般|上次"
    )
    end = p(
        "|||||呀|。|啦|啊|！|了|呢|，好难受|，好烦|，怎么办|，我都不知道怎么办了|，好难过|喵|呜呜|啊啊|怎么办|了呢"
    )
    kind = p(
        "说话|讲话|回话|打字|回消息|回复|开口|语速|发消息|回信息|回人消息|回短信|说得|讲得|回答问题|回电话|回信|回答|回复信息|接话"
    )
    degree = p(
        "|||还真是|有点|真的|太|好|特别|实在太|太|那么|怎么就那么|真是|很|贼|比较|特别|有些|也太|怎么这么"
    )
    reason = p("为什么|怎么|为啥|咋|怎么会|为何|是为什么|干嘛|为什么会|怎么会要|怎么就要|怎么得")
    yield (
        "你"
        + kind
        + reason
        + p("要|还要|花|用了|用|拖了|需要|得|得花|花掉|用掉||")
        + p(
            "那么久|好久|那么长时间|这么久|这么长时间|半天时间|老半天|那么多时间|这么长的时间|这么久才能说完|好半天"
        )
        + p("||啊|？|呢|啊？|喵|呀"),
        "why_lag",
    )
    yield (
        now
        + sub
        + p("嫌我|说我|觉得我|批评我|吐槽我|抱怨我|总说我|说我总是|老是说我")
        + p("半天才|半天都不|隔好久才|老半天才|要等很久才|好久才|很多天才|每次半天才|隔半天才")
        + p("回|回复消息|回他|答复|回信息|回答|回话|开口|回复|回消息|说完")
        + end,
        "own_slow",
    )
    for k, adj in [
        (
            "slow",
            "慢|慢|慢吞吞|磨叽|像蜗牛|像个蜗牛|跟蜗牛一样|比蜗牛还慢|像乌龟|太慢|迟|慢半拍|慢悠悠|龟速",
        ),
        ("fast", "快|快|快|急|着急|飞快|快得离谱|快得很|光速|特别快|太快|太急|飞一般快"),
    ]:
        prop = kind + degree + p(adj)
        yield (
            now
            + p("我被|我又被|我经常被|我常常被|我老是被|我今天被|我总是被|我是被|我还被|我可没少被|我被")
            + sub
            + p("嫌|嫌弃|说我|嫌我|批评我|指责我|吐槽|抱怨我|说|说是|嫌弃我|吐槽我|说我这个人|抱怨|批评")
            + prop
            + end,
            "own_" + k,
        )
        yield (
            now
            + sub
            + p("觉得我|嫌我|说我|总说我|就说我|嫌我每次|说我老是|嫌弃我|说我总是")
            + prop
            + end,
            "own_" + k,
        )
        yield (
            p(
                "我明明说的是|我是在说|我明明是说|我指的是|我抱怨的是|我抱怨|我刚才说的是|我是嫌|我明明说|我说的是|我嫌|我觉得|我刚刚嫌|我明明嫌"
            )
            + "你"
            + p("|回得|讲得|说得|语速|说话|打字|回复|发消息|回话|回复得|回消息|回答得|")
            + p("太|太|太|过于|有点太|有点|实在太")
            + ("快" if k == "fast" else "慢")
            + end,
            "rush" if k == "fast" else "lag",
        )
        adjective, wrong = ("太快", "快") if k == "fast" else ("太慢", "慢")
        yield (
            p(
                "不是让你|我没想让你|不是叫你|我没让你|不是请你|我没说让你|没让你|没叫你|不是让你再|我没想你更"
            )
            + p("||说话|讲|说|发|回复|回得|回话|回答|打字")
            + p("||再|更")
            + wrong
            + p("点|一点|一点儿|嘛|啦|啊||些|点儿")
            + p("，|，|，是|，其实|，我是|，我只是|，我是说|")
            + p("我嫌你|我觉得你|我说你|你|我嫌你说话|你回得|我嫌你回话|我嫌你回得|你说话|你回话|嫌你")
            + adjective
            + end,
            "rush" if k == "fast" else "lag",
        )


def probes():
    q = "今天我过得有点糟|我刚才说今天过得如何？|我今天过得很糟糕|今天说不上开心还是不开心|他过得快不快乐|好像今天我过得不太好|今天过得糟透了|我最近过得一团糟|我的心情起伏好大|我今天过得特别顺|她一天都过得不舒服|他回复我说他心情不太好|我说我过得很快活|刚才过得开心的是谁|我也希望赶快走出来|听上去我过得好惨|她觉得我说得不对|我的声音是不是有点哑|能听见吗我说话|我今天讲话好累|别讨论快慢的问题了|甭提反应速度了|你先学猫叫一声好吗|你唱快歌还是慢歌|说起我打字的时候|快过生日了我|今天我说的话算数吗|小陈最近过得怎么样呀|你说我过得差不差|你的语速像谁|以后不要提打字速度|先等等，你能做一只猫吗|好，换下一个话题吧|你说的没错|我说我好累了|刚才是不是我在叫你|你也喵一喵|我的猫怎么叫得这么快|等我，我还在写|你这么说我有点失落|帮我把话说完吧|你今天过得快乐吗|我好想它快点回来|问你件事，你会算数吗|你快点给我讲讲今天发生了什么|我说的是我自己的事"
    for s in q.split("|"):
        for prior in ("other", "lag", "own_fast", "shorter", "quick"):
            yield s, prior, "other", "direct"


def prepare(r, n):
    checks = dict(
        transfer=list(cases()),
        people=list(outside()),
        controls=[
            (s, "other", "other", "direct") for fn in (held, exchange_held, items) for s, *_ in fn()
        ],
        emotions=list(probes()),
    )
    skip = {normalize(s) for pack_ in checks.values() for s, *_ in pack_}
    rows = {}
    conflict = set()
    for i in range(n):
        many = list(mixed(r, i)) + list(supplement(r))
        for s, k in contrast(r):
            many.append((s, r.choice(ACTIVE) if r.random() < 0.32 else "other", k, "direct"))
        for s, prev, k, d in many:
            j = (normalize(s), prev)
            if j[0] and j[0] not in skip and j not in conflict and len(s) <= LIMIT:
                if j in rows and rows[j][2:] != (k, d):
                    conflict.add(j)
                    del rows[j]
                else:
                    rows[j] = (s, prev, k, d)
    old = list(rows.values())
    skip.update(t for t, _ in rows)
    extras = {}
    for i in range(3 * n):
        for s, k in [*((s, "other") for s in distractors(r)), *focus(r)]:
            h = normalize(s)
            if not h or h in skip or len(s) > LIMIT:
                continue
            prev = r.choice(ACTIVE) if r.random() < 0.45 else "other"
            extras[h] = (s, prev, k, "direct")
    hold = set(r.sample(sorted(extras), 3500))
    checks["generated"] = [v for k, v in extras.items() if k in hold]
    return old, [v for k, v in extras.items() if k not in hold], checks


def run(seed=721108, n=960, steps=1080):
    now = monotonic()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    parent = ROOT / "adapters" / (RELEASE + ".pt")
    output = ROOT / "adapters" / (NAME + ".pt")
    dest = ROOT / "results" / ("train_" + NAME + ".json")
    if output.exists() or dest.exists():
        raise FileExistsError(output)
    cfg = json.loads((ROOT / "results" / ("train_" + RELEASE + ".json")).read_text("utf8"))
    if digest(parent) != cfg["sha256"] or any(digest(ROOT / k) != v for k, v in cfg["sources"].items()):
        raise ValueError("parent drift")
    rows, extra, checks = prepare(Random(seed), n)
    a = torch.load(parent, weights_only=True, map_location="cpu")
    m = Adjust()
    m.load_state_dict(a["reader"])
    before = {k: assess(m, q, 10) for k, q in checks.items()}
    print("before", len(rows), len(extra), {k: v["passed"] for k, v in before.items()}, flush=True)
    x, o, c, y = pack(rows + extra)
    groups = []
    for start, end in [(0, len(rows)), (len(rows), len(y))]:
        for i in range(len(FORMS)):
            idx = (y[start:end, 0] == i).nonzero().flatten() + start
            if len(idx):
                groups.append((idx, (26 if start else 21) if i == 0 else (3 if start else 4)))
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=0.00025, weight_decay=0.006)
    anneal = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000018)
    history = []
    for step in range(1, steps + 1):
        b = torch.cat([j[torch.randint(len(j), (size,))] for j, size in groups])
        width = int(x[b].ne(0).sum(1).max())
        result = m(x[b, :width], o[b, :width], c[b])
        loss = sum(
            w * F.cross_entropy(z, target)
            for w, z, target in zip((1, 0.4, 0.3, 0.52, 0.27, 0.3, 0.3), result, y[b].T, strict=True)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        anneal.step()
        if step % 300 == 0 or step in (1, steps):
            history.append([step, round(float(loss.detach()), 6), round(monotonic() - now, 2)])
            print(history[-1], flush=True)
    after = {k: assess(m, q, 16) for k, q in checks.items()}
    a["reader"] = m.eval().state_dict()
    with output.open("xb") as f:
        torch.save(a, f)
    src = [Path(__file__).name, "affective_data.py", "affective_extend.py", "discourse_train.py"]
    write_report(
        dest,
        dict(
            seed=seed,
            draws=n,
            steps=steps,
            parent=cfg["sha256"],
            sources={**cfg["sources"], **{k: digest(ROOT / k) for k in src}},
            sha256=digest(output),
            samples=len(rows) + len(extra),
            rehearsal=len(rows),
            additional=len(extra),
            inputs=signature(rows + extra),
            checks={k: signature(q) for k, q in checks.items()},
            history=history,
            before=before,
            after=after,
            scope="Current-utterance judgements and one prior conceptual signal. Selected using development observations. New draws and controls withheld from this pass. Prior checkpoints may have seen some wording. No independent general dialogue estimate.",
        ),
    )
    print("after", {k: (v["passed"], v["count"]) for k, v in after.items()}, flush=True)


if __name__ == "__main__":
    run()
