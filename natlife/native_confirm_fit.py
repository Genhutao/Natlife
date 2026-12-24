"""Resume the evidential reader on matched affirmations and retractions.

Uses only synthetic clauses. The cue encoder and uncertainty expressions
stay frozen. Outputs have the same schema as the first evidence experiment.
"""

import json
from collections import Counter
from pathlib import Path
from random import Random
from time import monotonic

import torch

from .native_confirm_cases import inputs
from .native_evidence import ACTIONS, NAME, PARENT, Status
from .native_evidence_fit import (
    course,
    exclusions,
    held_inputs,
    supervise,
    temporal,
    transfer,
)
from .native_phase import PhaseTrace
from .native_trace import CAP, FIELDS, batch
from .native_trace_fit import (
    REPORT,
    ROOT,
    STORE,
    base,
    digest,
    fingerprint,
    write_report,
)

NEW = "confirmation9"


def matched(r):
    sample = lambda options: r.choice(options.split("|"))
    adj = sample(
        "|||小|旧|新|黄|深蓝|红色|古董|圆头|百合|枫叶|燕子|金边|猫爪|虎纹|刺绣|云朵|长款|云南|红茶|新款|长颈鹿|白鲸|蓝鲸|蝴蝶结|猫咪|远程|落日|星空|杰克|手编|桐木|铝合金|新年|蓝莓|透明|飞船|花朵|卷边|药用|钓鱼|羽绒|三层|红木|玻璃|彩色|心形|雕花|原装|接待|纪念"
    )
    x = adj + sample(
        "枕头|笔记|平板|闹钟|背心|钱包|海报|护腕|滑板车|耳机|望远镜|玻璃珠|雨伞|刀架|笛子|图册|地图|吊坠|袋子|枕套|靠垫|扫帚|裙子|会员卡|铁盒|箱扣|夹子|遥控器|面包|信纸|双肩包|羽毛球拍|帽子|水桶|勺子|钳子|钩针|板凳|合照|尺子|发夹|幕布|头绳|奖状|大头贴|玩具车|望远镜盖|收据|手袋|夹克|背包带|玩具熊|手机|演出票"
    )
    places = "座椅上 小屋 玻璃架 台灯下 北房间 足球场 阳台上 会客厅 咖啡厅 楼下 邮箱旁 走道上 镜子旁 讲桌里 电扇边 滑梯旁 海边 书房里 卫生间 客厅 客房里 后座上 旧楼 沙发上 门厅 过道 休息室 教室 厨房 餐馆 老地方 门后 门边 橱柜旁 礼堂 塑料箱 办公室 玩具箱 小阁楼 洗衣房 后院 教学楼 教练室 前台".split()
    a, b = r.sample(places, 2)
    intro = sample(
        "|||||||我看看，|你听我说，|这回|还有啊，|哎呀，|对了，|顺便说下，|昨天|今天|那天|哦，|诶，|我记住了，|还有，|嗯，|喂，|等等，|好吧，|不是，"
    )
    location = sample(
        "X在A|X一直在A|X现在在A|X现在就在A|X还在A|X这会儿在A|X明明搁在A|X放在A了|X现在放A|X让我留在A了|X搁在A呢|X我给移到A了|X原来就在A|X挪到A啦|我把X移去A了|我把X改放在A了|我把X拿去A了|我把X放在A|我把X搁到A啦|我把X放在A了|我把X挪到了A|我把X收到A了|我把X存A了|我把X移到A了|我把X转移到A|我把X带到A了|X给放A了"
    )
    recall = sample(
        "我该去哪里拿X|想找X去哪个地方|你还记得X在哪儿吗|我去哪拿回X|现在上哪拿X呢|X放哪了来着|我的X呢|X给放哪儿了|X究竟在哪|我去哪里拿我的X|去哪儿取回X|我要是找X应该往哪边走|我上次把X收哪儿了"
    )
    interjection = sample(
        "，|。|，|——|；|，，|！|？|…| |啊，|的。|。哎，|，不对啊，|，等等，|。等等！|，啊！|。喂，|。慢着，|……啊，"
    )
    retract = sample(
        "记串了|不对，我口误|记岔了|说的可能不对|我搞混了|刚才记错地方了|刚才那句不算|等我确定|我给搞错了|我不清楚了|我得查下才知道|打住，说错了|我的记性也不好|刚才我说错了|前面弄反了|我记混了|我想错了|我好像记岔了|我把地点弄错了|那只是猜测|好像不对|我真糊涂|这只是个猜想|弄错了|我真的忘了|记不牢|脑子乱了|我乱讲的|这话收回|我是猜的|我搞不清了|这事我记不太清|记不准了|没准儿|说不准|也记不太真了|这是瞎说的"
    )
    erase = sample(
        "|||，你当我没说|，别记呀|，先撤销|，等会儿再说|，等找到了再说|，先别急着去|，不要信这个|，我再想想|，别当真|，作废吧|，取消|，这句不算|，上面那句不算|，不一定对|，别听我的|，我再查查|，不太能信|，别相信|，我再检查下|，我还得再找找"
    )
    qualifier = sample(
        "我刚看到了|亲眼看到了|刚才又确认了一次|没弄错|确认过的|是真的|我保证|刚刚才核对过|这回确定了|是真的，我看到了|我见过了|千真万确|我亲手放的|确定无误|记得很清楚|这一点没错|已经查过了|说的没错|我亲眼见过|这次很确定"
    )
    replacement = sample(
        "，实际在B|，是在B|，其实放B了|，明明就在B嘛|，我最后在B找到X了|。我后来找到了，X在B|，X肯定在B|，原来我把X放在B了|，X现在在B|，X在B才对|，应该说在B|，改成B"
    )

    def sentence(t):
        return (
            intro
            + t.replace("X", x).replace("A", a).replace("B", b)
            + sample("|||。|。|。|哦|呢|呀|啦|吧|啊|呢。|！")
        )

    for payload in (
        location,
        location + "，" + qualifier,
        location + interjection + retract + replacement,
        retract + "，" + location,
        sample("X现在在A|X就在A|X在A|X还在A|X被我放到A|X这会儿在A|X后来在A"),
    ):
        yield sentence(payload), 2, 1
    yield sentence(recall) + "？", 1, 1
    for payload in (
        location + interjection + retract + erase,
        location + interjection + retract + erase,
        location
        + sample(
            "。但我去过了，没看到|，我去看了，根本不在那|，可那里什么也没有|，但他们说错了|，我觉得这个说法不可信|，不过其实没这事|，我瞎说的|。这话有人能证明吗|，真的是这样吗|，这只是我猜的|，其实没有这回事|，不过没人确认过|，但去了没见着"
        ),
        sample(
            "我就盼着|我多希望|你举个例子说|大家以为|我猜|我不清楚是不是|早知道就让|我还以为|我希望|真希望|但愿|听说有可能|我也只能想象|我宁愿|我觉得可能"
        )
        + location,
        sample(
            "上面写着‘|照着说：|分析一下“|帮忙修改：|例子用「|如果写成‘|听说你写了‘|设想一下“|童话里有一句“|在台词里，|重复我的话：|诗里说‘"
        )
        + location
        + sample("”|’|’好不好|」这句话|’怎么样|”通顺吗|，你帮我改改|，这句话如何|，这句话怎么念"),
    ):
        yield sentence(payload), 0, 0


def fit(steps=1350, seed=4628771):
    path = STORE / (NEW + ".pt")
    out = REPORT / ("train_" + NEW + ".json")
    if path.exists() or out.exists():
        raise FileExistsError(path)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    r = Random(seed)
    src = STORE / (NAME + ".pt")
    ck = STORE / ("native_trace_" + PARENT + ".pt")
    old = json.loads((REPORT / ("train_" + NAME + ".json")).read_text(encoding="utf8"))
    if (
        digest(src) != old["sha256"]
        or digest(ck) != old["parent"]
        or any(digest(ROOT / k) != h for k, h in old["sources"].items())
    ):
        raise ValueError("parent changed")
    tok, net, _ = base(PhaseTrace)
    prev = torch.load(ck, map_location="cpu", weights_only=True)
    net.load_state_dict(prev["state"])
    status = Status(net)
    raw = torch.load(src, map_location="cpu", weights_only=True)
    if raw["schema"] != (ACTIONS, FIELDS):
        raise ValueError("schema")
    status.load_state_dict(raw["status"])
    probe = json.loads((REPORT / "native_trace_probe_v5.json").read_text(encoding="utf8"))
    fresh = {fingerprint(t) for source in (transfer, temporal, inputs, held_inputs) for t in source()}
    seen = set(raw["inputs"])
    legacy = exclusions(probe)
    blocked = fresh | legacy
    # The historical 'related' stratum intentionally includes questions
    # already taught to the cue encoder. Keep that overlap explicit.
    familiar = {k: len(set(v) & legacy) for k, v in prev["ledger"].items()}
    if seen & blocked or any(set(k) & fresh for k in prev["ledger"].values()):
        raise ValueError("prior input")
    opt = torch.optim.AdamW(status.parameters(), lr=0.00017, weight_decay=0.007)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00002)
    counts = Counter()
    stats = []
    start = monotonic()
    for i in range(1, steps + 1):
        rows = []
        for t, v, u in [*r.sample(list(course(r)), 58), *matched(r), *matched(r), *matched(r)]:
            fp = fingerprint(t)
            if fp in blocked or len(t) >= CAP:
                continue
            seen.add(fp)
            rows.append((t, v, u))
        texts, roles, topics = zip(*rows, strict=True)
        loss, exact, speech = supervise(
            status, batch(tok, texts), torch.tensor(roles), torch.tensor(topics)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(status.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        plan.step()
        counts.update(rows=len(rows), actions=4 * len(rows), all_contexts=int(exact), speech=int(speech))
        if i in (1, 10, steps) or i % 200 == 0:
            item = dict(
                step=i,
                seconds=round(monotonic() - start, 3),
                loss=round(float(loss.detach()), 6),
                **counts,
            )
            stats.append(item)
            print(item, flush=True)
    raw.update(status=status.state_dict(), inputs=sorted(seen))
    with path.open("xb") as f:
        torch.save(raw, f)
    sources = dict(old["sources"])
    for n in (Path(__file__).name, "native_confirm_cases.py"):
        sources[n] = digest(ROOT / n)
    write_report(
        out,
        dict(
            scope="Training values only. Continue assertion and withdrawal recognition.",
            seed=seed,
            previous=old["sha256"],
            parent=old["parent"],
            history=stats,
            sha256=digest(path),
            steps=steps,
            unique=len(seen),
            sources=sources,
            exclusions=len(blocked),
            parent_legacy_overlap=familiar,
            status_parameters=old["status_parameters"],
            expression_parameters=old["expression_parameters"],
            expression="unchanged",
        ),
    )


if __name__ == "__main__":
    fit()
