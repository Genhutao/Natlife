"""Counterfactual next questions. Change only the property in active attention."""

import json
from itertools import product
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .moment import LIMIT, inputs
from .word_axis import NAME, PREV, SCHEMA, WHAT, WHICH, Axis
from .word_axis_cases import probes
from .word_episode_cases import probes as actions
from .word_episode_course import lessons
from .word_episode_subject import NAME as PARENT
from .word_focus_fit import (
    ROOT,
    SOCIAL_DEV,
    TASK_DEV,
    all_examples,
    config,
    digest,
    examples,
    moments,
    normalize,
    prompts,
    signature,
    sounds,
)


def draw(r):
    p = lambda s: r.choice(s.split("|"))
    h = p(
        "|||||||不对，|好，|那么|我说|那|我想知道|我问你|我是说|我其实想知道|麻烦你说说|你能说说|你知道|好奇|我想看|那你|喂，|嗯，|既然这样，|明白了，|还有|刚才说的|说说|换成|再说一下|回忆一下|我问的是|之前你|诶，|诶那|那那个|是吗，|给我讲讲|跟我讲一下|还有你"
    )
    e = p(
        "|||||呢|呢|呢|呢？|啊|呀|吧|呢呀|啦|怎么样|是什么|是啥|记得不|你记得吗|还记得么|来着|什么样|能想起来不|告诉我一下|行吗|也说说呗|你知道吗|呢亲|呗|可以吗|知道不|嘛|呢！|的情况|也讲一下|你还记得吗|呢嘛|？"
    )
    t = p("个|次|回|遍|下|声|轮|次|回|次|遍")
    end = p(
        "|||的|那"
        + t
        + "|的那"
        + t
        + "|这"
        + t
        + "|的时候|的一"
        + t
        + "|那一"
        + t
        + "|那一趟|那一下|的那个"
    )
    when = p(
        "第一次|最先|最开始|最早|第一下|初次|一开始|刚开始|最初|开头|起初|开场|最前面|头次|头一"
        + t
        + "|第一"
        + t
        + "|第1"
        + t
    )
    yield h + when + end + e, "first"
    later = p(
        "最近|最后|最晚|末尾|刚刚|刚才|上一次|上回|最新|现在|结尾|刚结束|最后面|这一次|这回|刚才那"
        + t
        + "|上"
        + t
        + "|刚刚那一"
        + t
    )
    yield h + later + end + e, "last"
    yield (
        h + p("第二|第2|第二|第二") + t + p("|||的|那个|的那个|那一回|那次|的时候|的那个呢") + e,
        "second",
    )
    yield (
        h
        + p(
            "倒数第2"
            + t
            + "|上上"
            + t
            + "|上上一"
            + t
            + "|倒数第二"
            + t
            + "|再往前一"
            + t
            + "|前一"
            + t
            + "|再前一"
            + t
            + "|上上回|往前一回|上一次之前那"
            + t
            + "|上回的前一次|刚才那次的前一"
            + t
        )
        + p("|||的|是啥|的时候|的那个")
        + e,
        "before",
    )
    rep = p(
        "|||这两次|两回|前后|前后两次|头两次|你刚刚两次|上面这两次|前一次和后一次|你先后两回|上回和这回|前面两次|你两回|你两次|这两遍|刚才的两次|你刚才那两回"
    )
    cmp = p(
        "|||一样吗|有区别吗|差在哪儿|是一样的吗|相比呢|各是多少|哪次更多|怎么说|怎么比|有差别吗|一样不|有变化吗|怎么不一样|一样多吗|哪个更多|有啥不同|分别是什么|区别呢|有没有变|一样么|相同么"
    )
    yield (
        h
        + rep
        + p("|的|的|你叫的|你模仿的|你学的|模仿的|叫的|你学叫的|发出的|你叫唤的")
        + p("数量|次数|次数|次数|声数|数量|数目|遍数|几声|多少声|几次")
        + cmp
        + e,
        "quantity",
    )
    yield (
        h
        + p("两次|这两次|两回|前后|前后两回|它们|这两遍")
        + p(
            "一样多吗|一样多不|相同数量吗|一样多么|哪回多点|哪次更多|数量一样吗|是不是一样多|一样的次数吗|各多少声|分别几次|各几遍"
        )
        + e,
        "quantity",
    )
    yield (
        h
        + rep
        + p("|的|你学的|模仿的|叫的|发出的")
        + p("声音|叫声|动物|动物种类|动物的叫声|动物叫声|声响|种类")
        + p(
            "||有变化吗|一样吗|一样不|有区别吗|是同一类吗|相同吗|是啥|各是什么|是不是同一种|分别是啥|有什么差别"
        )
        + e,
        "sound",
    )
    yield (
        h
        + p(
            "继续|接着|接下来|再|再|照刚才那样再|不妨再|能不能再|可不可以再|给我再|再给我|你再|再来，|跟上次一样再|请再|能再|像之前那样|能再给我|重复|麻烦再|像上次再|照原样再"
        )
        + p("模仿|学|来|叫|再学|再来|试|模拟|学叫|表演|再试|叫唤|发出|再模仿")
        + p("一下|一次|一声|一遍|一回|一遍|一次|下|一嗓子|一回|一次")
        + p(
            "|||呗|我听听|给我听听|嘛|吧|哈哈|行吗|好不|好不好|嘛呀|好吗|试试看|给我听|听听|可以么|试试|呀|？|~"
        ),
        "repeat",
    )
    yield (
        h
        + p(
            "我|我想|我说|你|不是|她|他们|他说的|我不想再|他|小狗|它|我第一次|我第二次|她最后|那我|她刚才"
        )
        + p("听|问过|想|来|去|做|出门|上班|叫了|学|买|回答|唱|提到|看到|学过|见你|爱|坐|走|认识")
        + t
        + e,
        "none",
    )
    yield (
        h
        + p("第一|第二|第三|最后一|最早那|上|上上|这一|这两")
        + t
        + p(
            "遇见你|我叫什么|你刚才说了什么|你是怎么想的|的结果是什么|为什么学这个|吃的什么|你说你叫什么|那道题|我答对了吗|是什么时候|的故事|去上海|是你赢了|是什么时候开始的|为什么会这样|我都没明白|你不喜欢吗|不许叫了|要不要一起玩|见过你吗|没听见|的算式|是不是算过了|题目呢|想干什么|就停下吧|你先别说了|我还不知道|要改成什么|你的回答有问题|的名字|见到你|可以换个名字吗|别再来了|你怎么不说话了|你会哭吗|我听到你说了什么"
        )
        + e,
        "none",
    )
    yield (
        h
        + p(
            "我想问你|我喜欢|别再|不许|不要|不想|我不想听你|我没叫你|不需要你|不能再|复述：|重复一下|跟我念|我刚才说了|她要你|她让我|你觉得|我没有说|我没问|我想知道你爱听什么"
        )
        + p(
            "再来一次|再叫一声|第一次|前后说了啥|次数|第一回呢|再试一下|学一回|一开始|那次|声音|动物|模仿一遍|叫声|第二回|再学一次|上一次|最后一次|两次|我叫什么|叫什么|再说一次|继续叫一声"
        )
        + e,
        "none",
    )
    yield (
        h
        + p(
            "你呢|你自己呢|你也来吗|再算一次|为什么呢|我呢|请爱我|喵一声|你爱我吗|再叫两声|再叫三声|请你换个声音|不要继续|叫我一声小玉|你模仿小狗|你学鸭子叫|继续吧|你是谁|我喜欢这个|继续讲故事|你要我叫吗|再想想|再说一次我的名字|我好累|我有点难过|你能听见吗|换一题|这两句有关联吗|你为啥叫N1|能继续聊天吗|这是哪里|你会笑吗|再算一遍|给我读一次|我真的很孤单|接下去呢|你会不会|给我讲一下|这两句话的关系|前面说了什么|叫我的名字|你能看到我吗|你爱喝什么|我爱你|怎么称呼你|我说的话你能听懂吗"
        )
        + e,
        "none",
    )
    for t, k in r.sample(list(lessons(r)), 7):
        if k in ("none", "more_two", "more_three", "operands", "tasks", "prior_task", "withhold"):
            yield t, "none"


def label(k, ctx):
    if not ctx or k == "none":
        return "none", "none"
    if k == "sound":
        return "same_sound", "pair"
    if k == "quantity":
        return "same_count", "pair"
    if k == "repeat":
        return "again", "repeat"
    return ("heard" if ctx == 1 else "how_many"), k


def dataset(r, n):
    exclude = {
        normalize(t) for t, *_ in [*probes(), *actions(), *examples(), *all_examples(), *prompts()]
    }
    exclude.update(normalize(t) for t in SOCIAL_DEV + TASK_DEV)
    exclude.update(normalize(t) for d in (sounds, moments) for l in d.values() for t in l.split("|"))
    samples = {}
    for _ in range(n):
        for t, k in draw(r):
            key = normalize(t)
            if not key or len(t) > LIMIT or key in exclude:
                continue
            if key in samples and samples[key][1] != k:
                samples.pop(key)
                exclude.add(key)
                continue
            samples[key] = (t, k)
    hold = set(r.sample(sorted(samples), 850))
    a = []
    b = []
    for key, (t, k) in samples.items():
        for i in range(len(PREV)):
            u, v = label(k, i)
            (b if key in hold else a).append((t, i, WHAT.index(u), WHICH.index(v)))
    return a, b


def pack(rows):
    ids, o = inputs([t[0] for t in rows])
    y = torch.tensor([t[1:] for t in rows])
    return ids, o, F.one_hot(y[:, 0], 3).float(), y[:, 1:]


@torch.inference_mode()
def check(model, data):
    model.eval()
    x, o, c, y = data
    correct = 0
    for i in range(0, len(x), 144):
        j = slice(i, i + 144)
        w = int(x[j].ne(0).sum(1).max())
        z = torch.stack([v.argmax(-1) for v in model(x[j, :w], o[j, :w], c[j])], 1)
        correct += int(z.eq(y[j]).all(1).sum())
    return dict(correct=correct, n=len(y))


def run(seed=514742, steps=2250, draws=3100):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    ck = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if ck.exists() or report.exists():
        raise FileExistsError(ck)
    old = config(PARENT)
    train, held = dataset(Random(seed), draws)
    print(len(train), len(held), flush=True)
    m = Axis.warm(PARENT)
    x, o, c, y = pack(train)
    dev = pack(held)
    opt = torch.optim.AdamW(m.parameters(), lr=0.0011, weight_decay=0.009)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00006)
    start = monotonic()
    logs = []
    for step in range(1, steps + 1):
        m.train()
        i = torch.randint(len(x), (96,))
        w = int(x[i].ne(0).sum(1).max())
        out = m(x[i, :w], o[i, :w], c[i])
        loss = sum(F.cross_entropy(z, t) for z, t in zip(out, y[i].T, strict=True))
        for z, t in zip(out, y[i].T, strict=True):
            top, idx = z.topk(2, dim=1)
            alt = torch.where(idx[:, 0] == t, top[:, 1], top[:, 0])
            loss = loss + 0.1 * (4.8 + alt - z.gather(1, t[:, None])[:, 0]).relu().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if step == 1 or step % 750 == 0:
            row = dict(step=step, seconds=round(monotonic() - start, 2), **check(m, dev))
            logs.append(row)
            print(row, flush=True)
    with ck.open("xb") as f:
        torch.save(dict(schema=SCHEMA, model=m.state_dict()), f)
    m = Axis.load()
    rows = list(probes())
    test = check(
        m,
        pack(
            [
                (t, i, WHAT.index(a), WHICH.index(b))
                for (t, k), i in product(rows, range(3))
                for a, b in [label(k, i)]
            ]
        ),
    )
    errors = []
    for (t, k), i in product(rows, range(3)):
        a, b = label(k, i)
        p = m.query(t, PREV[i])
        if b in ("last", "repeat"):
            b = "latest"
        got = (p.op, p.time) if p else ("none", "none")
        if got != (a, b):
            errors.append((t, PREV[i], a, b, *got))
    print(test, len(errors), errors[:7], flush=True)
    sources = {
        **old["sources"],
        **{k: digest(ROOT / k) for k in (Path(__file__).name, "word_axis.py", "word_axis_cases.py")},
    }
    result = dict(
        seed=seed,
        steps=steps,
        draws=draws,
        sha256=digest(ck),
        parent=old["sha256"],
        sources=sources,
        history=logs,
        parameters=sum(p.numel() for p in m.parameters()),
        training=len(train),
        inputs=signature(train),
        development=dict(
            raw=test, errors=errors, right=len(rows) * 3 - len(errors), total=len(rows) * 3
        ),
        scope="Ellipsis with no active event, focus on a sound, and focus on a count. The live caller uses confirmed prior semantic properties only.",
    )
    with report.open("x", encoding="utf8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    run()
