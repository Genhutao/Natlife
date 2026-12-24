"""Continue the speech-act reader and learn uncertainty residuals offline."""

import json
from collections import Counter
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .joint_turn_data import lessons
from .native_alignment_data import curriculum
from .native_alignment_fit import exclusions
from .native_alignment_probe import inputs as transfer
from .native_balance_cases import inputs as temporal
from .native_balance_fit import situations
from .native_binding_lessons import synthetic
from .native_clause_data import curriculum as clauses
from .native_discourse_data import contrastive
from .native_evidence import ACTIONS, NAME, PARENT, Expression, Status
from .native_evidence_cases import inputs as held_inputs
from .native_phase import PhaseTrace
from .native_trace import CAP, EOS, FIELDS, STEPS, batch
from .native_trace_fit import (
    REPORT,
    ROOT,
    STORE,
    base,
    digest,
    fingerprint,
    labels,
    write_report,
)
from .relationship_appraisal_fit import pairs as relations
from .response_attitude_fit import sample

# Teaching targets only. The evaluator imports none of these strings.
ABSENCE = (
    ("我想不起来了。", "能给我一点提示吗？"),
    ("我不记得放在哪了。", "能提示一下位置吗？"),
    ("我不清楚当时的感受。", "能说说当时的事吗？"),
    ("我不确定谁收的。", "能提醒我是谁吗？"),
    ("我不清楚是谁说的。", "当时还有谁在呢？"),
    ("我记不起吃的什么。", "能提醒我是哪一餐吗？"),
    ("我还不知道你的喜好。", "能给点喜好的线索吗？"),
    ("我想不起角色了。", "你能提示一下角色吗？"),
    ("我不确定是谁打算的。", "能提醒我计划的事吗？"),
    ("我想不起怎么选的了。", "能提醒我有哪些选择吗？"),
)


def expressions(tok, net, steps=450):
    model = Expression()
    keys = torch.arange(len(FIELDS)).repeat_interleave(2)
    actions = torch.arange(2).repeat(len(FIELDS))
    x = F.one_hot(keys, len(FIELDS)).float()
    conditions = F.one_hot(actions, 2).float()
    labels = []
    for a, b in zip(keys, actions, strict=True):
        y = [t for c in ABSENCE[int(a)][int(b)] for t in tok.encode(c, allow_special=False)] + [EOS]
        if len(y) > STEPS:
            raise ValueError((ABSENCE[int(a)][int(b)], len(y)))
        labels.append(y + [EOS] * (STEPS - len(y)))
    target = torch.tensor(labels)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0032, weight_decay=0.007)
    for i in range(steps):
        scores = model(x, conditions)
        loss = (1 - (scores * net.vectors[target]).sum(-1)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        out = model(x, conditions)
        similarities = (out * net.vectors[target]).sum(-1)
        nearest = (out.flatten(0, 1) @ net.vectors.T).argmax(1).reshape(target.shape)
        stats = dict(
            steps=steps,
            rows=len(x),
            exact=int(nearest.eq(target).all(1).sum()),
            minimum=round(float(similarities.min()), 5),
        )
    return model, stats


def forms(r):
    p = lambda s: r.choice(s.split("|"))
    intro = p(
        "|||||||对了，|我跟你说，|说来也奇怪，|那天|后来，|我跟你讲，|说起来|刚才|我想了想，|你记一下，|别听他的，|哎，|好吧，|真的，|我刚想起来，"
    )
    thing = p(
        "背包|相框|充电器|水杯|小木箱|钥匙扣|青铜镜|便签本|棉帽|滑板|护膝|支架|相机|帐篷|水壶|盖子|名牌|零食|礼服|白衬衣|长裤|证件|红笔|短笛|收音器|板擦|胶带|吉他谱|墨水|圆规|手机壳|开瓶器|茶包|果汁|挂件|卡片|棒球|诗集|胸针|纸张|画笔|报纸|唱片|墨镜|柜门|电线|盘子|项链|方巾|演出服|文档|纸筒|图画|灯泡|录音笔|耳机|桌布"
    )
    place = p(
        "过厅|东房|教室|食堂|西门|椅子下|门框上|板凳边|玻璃柜|小桌|队长室|楼上|休息室|墙边|走廊|实验室|通道里|体育馆|包里|学生会|工具箱里|洗手台旁|桌子底下|台灯下|纸箱子里|窗帘后|卫生间|餐厅|书包内|电梯间|收银台|包间|车里"
    )
    who = p(
        "阿离|小海|小禾|阿紫|王墨|木子|小北|大勇|阿双|小君|阿平|航哥|罗雨|老赵|小周|陈老师|小杨|季晴|周一一|阿诚|小白|我姐|哥哥|我爸"
    )
    feeling = p(
        "欢喜|着急|欣慰|兴奋|害怕|开心|高兴|失落|紧张|忐忑|惆怅|忧伤|难过|难受|生气|不安|孤单|惊讶|伤心|沮丧|幸福|感动|心烦"
    )

    def expand(t):
        return t.replace("X", thing).replace("L", place).replace("A", who).replace("R", feeling)

    marker = p(
        "也许|没准|大概|说不定|恐怕|保不齐|可能|估计|多半|兴许|搞不好|估摸着|应该|或许|八成|难道|猜想|指不定|看上去|好像|似乎"
    )
    qualifier = p(
        "我没核实|具体不清楚|还说不准|我不确定|也许吧|我乱说的|我只是猜的|也就猜猜|瞎猜的|我瞎猜的|我瞎想的|不能当真|不敢打包票|也就是个猜测|我没把握|记得不太准|也不能确定|得确认一下|我也不知道|我猜的|谁知道呢|没确认过|我也只是估计|也只是随便一猜|这事没准|我瞎蒙的|不一定啊|我也只是随口一说|我也完全是在猜|还得再看看|得核实一下|不一定|不保证是真的|没有证据|纯属猜测|还没找过|还不能确定"
    )
    loc = p(
        "在L|丢在L|留在L|放在L|被人放到了L|是在L|在L那儿|搁在L|会在L|就在L|就留在L|应该在L|被放在L|被我带到L了|在L吧"
    )
    body = p(
        "X"
        + marker
        + loc
        + "|X"
        + marker
        + loc
        + "|"
        + marker
        + "X"
        + loc
        + "|A"
        + marker
        + "挺R|A"
        + marker
        + "签收了X|"
        + marker
        + "我把X放到了L|"
        + marker
        + "A在L看到了X|我猜X"
        + loc
        + "|有人猜X"
        + loc
        + "|X应该在L|A好像收走了X|我猜是A收的X|A好像有点R"
    )
    claim = p(
        "X在L|我刚把X送到L了|我把X放在L了|X现在在L|A说心里R|A收下了X|A给我签收了X|A说X在L|A觉得很R|A很R"
    )
    tail = p("|||。|。|！|啊|啦|了|吧|哦|呢|呀")
    for phrase in (
        body + p("||呢|吧|啊|的吧|啦") + "，" + qualifier,
        qualifier + p("，|啊，|，不过|，但是") + body,
        body + p("|吧|吧？|呢|啊|的吧"),
        claim
        + p(
            "。不对，我好像搞错了|。我乱说的|，真相是我瞎编的|，刚才是我记错了|，前面那些话别当真|。这是句假话|，这句话其实是编的|。算我说错了|，我说错了，别记|，这是假设|。不对，这事还没确认|。才怪，是我在编故事"
        ),
        p(
            "能不能|有时间|有空|麻烦你|得空|你回去时|明早|回头|这周|等下|下次|记得|拜托|要不你|能否请你|待会儿帮我"
        )
        + p(
            "把X带去L|把X送到L|帮忙签收X|顺便把X送去L|拿X到L|帮我把X放到L|把X丢到L|拿X去L|把X收起来|替我把X放L|代收一下X|把X挪到L"
        )
        + p("||行吗|吧|行不|可以吗|好么"),
        p(
            "这只是台词：|假设|如果|只是假设一下，|比如说|假如|举例用的是|举个例子，|念给我听：|你能不能重复|翻译一下：|我从没说过|有人编了句|不是说|他说着玩的：|假设句：|虽然有人瞎猜|我编个故事：|不是真的："
        )
        + p("||“|‘|「")
        + claim
        + p("||”|’|」。|，你信吗|，那会发生什么|，就是造个句"),
        p("听说|大家猜|有传言|有人猜|朋友瞎猜|瞎说的，|我也只听说")
        + claim
        + p("，我不知道是不是真的|，但还没证实|，我还得确认|，我不信|，谁知道呢"),
    ):
        yield intro + expand(phrase) + tail, 0, 0
    for phrase, query, kind in [
        (
            p(
                "X在L|我刚把X收进L|刚才X还在L|确认了，X就在L|我本来猜别处，亲眼在L看到X了|我去L找到了X|X放在L这事已经核实了|X就在L，刚刚确认的|X现在就在L|X被我搁在L|我把X留在L了|我把X放在L了"
            ),
            p(
                "X我得去哪里拿|我的X是放哪儿的|我要上哪儿去拿X|X得去哪里找|刚才你说我把X放哪来着|我的X给放在什么地方了|上回X扔哪儿了|能不能说一下X的具体位置|我把X搁哪了|X是被谁放在哪里的|你记得X的位置吗|X这会儿在什么地方"
            ),
            "where",
        ),
        (
            p("A刚跟我说自己挺R|今天A很R|A说现在R极了|A告诉我他现在R|A心里觉得特别R|A很R"),
            p("A说自己什么感受|当时A心情怎么样|刚才说到的A当时的感觉如何"),
            "emotion",
        ),
        (
            p("A替我拿走了X|X让A签收了|来帮我取X的是A|X是A签下的|A拿到了X|X到了，是A领的"),
            p("X那天谁帮我签的字|X给谁领走了|那件X是谁收的呀"),
            "parcel",
        ),
    ]:
        yield intro + expand(phrase) + tail, 2, FIELDS.index(kind)
        yield intro + expand(query) + p("|呀|啊|来着|？|？|呢|呢？|呀？"), 1, FIELDS.index(kind)


def course(r):
    pairs = [
        *situations(r),
        *r.sample(contrastive(r), 6),
        *r.sample(clauses(r), 6),
        *r.sample(curriculum(r), 7),
    ]
    pairs.extend(synthetic(r) for _ in range(5))
    for a, b in pairs:
        for row in (a, b):
            u, v = labels(row)[:2]
            yield row[0], u, v
    yield from forms(r)
    yield from forms(r)
    for (t, _), v in r.sample(list(lessons(r)), 4):
        yield t, 0, 0
    for t, v in r.sample(list(relations(r)), 4):
        yield t, 0, 0
    for _ in range(3):
        yield sample(r)[0], 0, 0


def supervise(status, item, roles, topics):
    z, r, t = status(item)
    n = len(z)
    # Always teach a recoverable, a competing, a faded and an empty
    # context for precisely the same input in a single update.
    sim = torch.rand(n, 4)
    sim[:, 0] = 0.76 + sim[:, 0] * 0.24
    sim[:, 1] = 0.20 + sim[:, 1] * 0.52
    sim[:, 2] = 0.71 + sim[:, 2] * 0.29
    sim[:, 3] = -1.0
    strengths = torch.zeros_like(sim)
    strengths[:, 0] = 0.25 + 0.75 * torch.rand(n)
    strengths[:, 2] = 0.20 * torch.rand(n)
    action = torch.zeros_like(sim, dtype=torch.long)
    action[roles == 2] = 1
    action[roles == 1] = torch.tensor([2, 4, 4, 3])
    pred = status.assess(z[:, None].expand(-1, 4, -1), sim, strengths)
    loss = (
        F.cross_entropy(r, roles)
        + 0.8 * F.cross_entropy(t, topics)
        + 1.5 * F.cross_entropy(pred.flatten(0, 1), action.flatten())
    )
    return loss, (pred.argmax(2) == action).all(1).sum(), (r.argmax(1) == roles).sum()


def fit(steps=2550, seed=927540):
    dest = STORE / (NAME + ".pt")
    result = REPORT / ("train_" + NAME + ".json")
    if dest.exists() or result.exists():
        raise FileExistsError(dest)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    rng = Random(seed)
    ck = STORE / f"native_trace_{PARENT}.pt"
    parent = json.loads((REPORT / f"native_trace_fit_{PARENT}.json").read_text(encoding="utf8"))
    if digest(ck) != parent["sha256"]:
        raise ValueError("changed parent")
    tok, net, _ = base(PhaseTrace)
    raw = torch.load(ck, weights_only=True, map_location="cpu")
    net.load_state_dict(raw["state"])
    net.requires_grad_(False).eval()
    probe = json.loads((REPORT / f"native_plastic_probe_{PARENT}.json").read_text(encoding="utf8"))
    blocked = exclusions(
        dict(
            probe,
            distractors=json.loads((REPORT / "native_trace_probe_v5.json").read_text(encoding="utf8"))[
                "distractors"
            ],
        )
    ) | {fingerprint(q) for source in (held_inputs, transfer, temporal) for q in source()}
    status = Status(net)
    phrase, expression_info = expressions(tok, net)
    print("expression", expression_info, flush=True)
    opt = torch.optim.AdamW(
        [
            dict(
                params=[
                    param
                    for key, param in status.named_parameters()
                    if key.startswith(("choose.", "central."))
                ],
                lr=0.0017,
            ),
            dict(
                params=[
                    param
                    for key, param in status.named_parameters()
                    if not key.startswith(("choose.", "central."))
                ],
                lr=0.00027,
            ),
        ],
        weight_decay=0.007,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000035)
    entries = set()
    counters = Counter()
    hist = []
    start = monotonic()
    for step in range(1, steps + 1):
        rows = []
        for text, role, topic in course(rng):
            if not text or len(text) >= CAP:
                continue
            fp = fingerprint(text)
            if fp in blocked:
                counters["protected"] += 1
                continue
            entries.add(fp)
            rows.append((text, role, topic))
        texts, role, topic = zip(*rows, strict=True)
        item = batch(tok, texts)
        loss, exact, speech = supervise(status, item, torch.tensor(role), torch.tensor(topic))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(status.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        counters.update(
            rows=len(rows), actions=len(rows) * 4, all_contexts=int(exact), speech=int(speech)
        )
        if step in (1, 10, 100, steps) or step % 250 == 0:
            info = dict(
                step=step,
                elapsed=round(monotonic() - start, 2),
                loss=round(float(loss.detach()), 6),
                **counters,
            )
            print(info, flush=True)
            hist.append(info)
    if blocked & entries:
        raise RuntimeError("overlap")
    src = [
        Path(__file__).name,
        "native_evidence.py",
        "native_evidence_cases.py",
        "native_balance_fit.py",
        "native_alignment_fit.py",
        "native_balance_cases.py",
        "native_alignment_probe.py",
        "native_trace.py",
        "native_plastic.py",
        "native_trace_runtime.py",
        "native_phase.py",
        "native_clause_data.py",
        "native_alignment_data.py",
        "native_discourse_data.py",
        "native_binding_lessons.py",
        "joint_turn_data.py",
        "response_attitude_fit.py",
        "relationship_appraisal_fit.py",
    ]
    with dest.open("xb") as f:
        torch.save(
            dict(
                schema=(ACTIONS, FIELDS),
                status=status.state_dict(),
                expression=phrase.state_dict(),
                inputs=sorted(entries),
            ),
            f,
        )
    write_report(
        result,
        dict(
            scope="Fitting values. Not a generation evaluation.",
            seed=seed,
            steps=steps,
            history=hist,
            unique=len(entries),
            exclusions=len(blocked),
            expression=expression_info,
            status_parameters=sum(p.numel() for p in status.parameters()),
            expression_parameters=sum(p.numel() for p in phrase.parameters()),
            parent=parent["sha256"],
            sha256=digest(dest),
            sources={n: digest(ROOT / n) for n in src},
        ),
    )


if __name__ == "__main__":
    fit()
