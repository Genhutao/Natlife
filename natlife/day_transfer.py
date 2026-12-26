"""Learn update scope from paired speech acts with an invariant calendar.

The language of an incident comes from the training sampler. No evaluation
text is used except as an exclusion fingerprint. Nested edits and denials
preserve existing traces, while an actual withdrawal targets the same content.
"""

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from random import Random

import torch
from torch.nn import functional as F

from .day_lessons import EVENT, ITEMS, ROOMS
from .day_scope import draw
from .day_speech import GATED, Scoped
from .day_speech_course import fresh
from .day_speech_fit import FILES, reserve
from .native_pattern_archive import read
from .native_pattern_data import build
from .native_pattern_learn import DATES, fill, identity, validate
from .native_pattern_runtime import INTENTS, components
from .native_phase import PhaseTrace
from .native_trace import CAP, batch
from .native_trace_fit import (
    REPORT,
    ROOT,
    STORE,
    base,
    digest,
    fingerprint,
    write_report,
)

# Positive memories, amendments to memory, and linguistic operations share
# subjects. Alter the scope independently of topic, speaker and chronology.
DROP = "抹去 撤销 忘掉 清理掉 忘了 清掉 舍弃 撤下 删除 清空 删了 丢掉 擦去 去掉 移除 勾掉 清除 消掉 扔掉 丢弃 删去 划掉 划去 扔了".split()
KEEP = "收录 保存 收藏 保留 登记 记着 留着 记住 记下 收着 留下来 留存 记录 存下来 存着 记在脑子里 记到本子上 留在印象里 放在心里 放在心上 存入档案 备份 惦记 惦念".split()
OBJECT = "这句话 此条 上面的消息 这桩往事 这则消息 方才的内容 这次误报 这件旧事 那段记录 那回的状况 刚才提到的事 先前那件事 这段叙述 这一段 这事 那一笔 这份记忆 已登记的那条内容 这段往事 我的说法 这次记录 原来的描述 这里的情况 上一次的记录".split()
NEG = "别 不再 甭 千万别 再也别 千万不要 不可以 不用 不能 切勿 不该 不需要 不必 不许 请别 可别 没必要 无需 用不着 犯不着 不用再 先不要 别再 不值得".split()
EDIT = "润色 翻译 重复 复读 改写 抄写 摘抄 分析 朗读 概括 转述 转写 复述 默读 拆解 引用 评价 朗诵 理解 校对 誊写 演绎 改编 背诵 解释".split()
WORKS = (
    "法语 日语 德语 西语 韩语 粤语 意大利语 英语 泰语 文言文 古诗 普通话 通俗的说法 更温和的口吻".split()
)
FICTION = "舞台剧 故事书 话剧 喜剧 文案 小品 习题 情景剧 剧本 小说 漫画 文学课 例题 作文 课文".split()


def requests(r):
    obj, neg, drop, keep = map(r.choice, (OBJECT, NEG, DROP, KEEP))
    subject = r.choice(("", "麻烦你", "帮我", "请", "你得", "把", "请将", "能帮忙"))
    tail = r.choice(("吧", "了", "哦", "一下", "啦", "了吧", "", ""))
    smoothing = r.choice(("", "就", "也", "还", "现在", "以后", "麻烦你", "暂时", "以后也"))
    abort = r.choice(
        (
            obj + smoothing + neg + keep,
            neg + keep + obj,
            "我"
            + r.choice(("不再希望", "不想", "不需要", "不打算让"))
            + "你"
            + r.choice(("", "再", "接着", "继续"))
            + keep
            + obj,
            obj + "的内容没必要再" + keep,
            "我更愿意你把" + obj + drop,
            subject + obj + drop,
            "请" + drop + obj,
            "把" + obj + drop + "行吗",
            "那件事我说得不对，作废",
            "刚才弄错了，取消之前的记录",
            "别把" + obj + "当真了，收回",
        )
    )
    hold = r.choice(
        (
            obj + smoothing + neg + drop,
            neg + drop + obj,
            "千万不能把" + obj + drop,
            "我叫你" + keep + obj + "，又没叫你" + drop,
            "没有人让你" + drop + obj,
            "本来就没让你把" + obj + drop,
            "我没有要" + drop + obj + "的意思",
            "我可没打算让你" + drop + obj,
            "请取消" + drop + obj + "的操作",
            "别执行我之前的删除要求",
            "收回我让你" + drop + obj + "的话",
            "把我的撤回申请作废，保留原记录",
            "取消刚刚的清理操作",
            "我反悔了，原先那条别删了",
            "先前的内容继续留着",
        )
    )
    return abort + tail, hold + tail


def wrap(r, operand):
    act, lang, book = map(r.choice, (EDIT, WORKS, FICTION))
    a, b = r.choice((("‘", "’"), ("“", "”"), ("「", "」"), ("", ""), ("『", "』")))
    quoted = a + operand + b
    before = r.choice(("现在", "帮忙", "你试着", "请", "让你", "能不能", "只需", "来", "麻烦", ""))
    inner = r.choice(("句子", "对白", "台词", "内容", "文字", "原话", "部分", "段落", "请求", "说法"))
    return r.choice(
        (
            before
            + act
            + r.choice(("", "以下", "这段", "这句", "一下", "这部分", "下面的"))
            + inner
            + "："
            + quoted,
            before + "把以下" + inner + "译为" + lang + "：" + quoted,
            "试着把" + quoted + r.choice(("翻成", "译成", "翻译为", "改成", "换成")) + lang,
            quoted + r.choice(("能翻成", "可以改成", "怎么译成", "翻为", "怎么写成")) + lang + "吗",
            quoted + "这句" + inner + "要怎样" + act,
            "给我" + act + "一下" + quoted,
            "我在看" + book + "，里面写着" + quoted,
            book + "里的" + inner + "是" + quoted,
            "这是个例子而已：" + quoted,
            quoted + "出自一本" + book,
            "假设别人发来一句" + quoted + "，你有什么感想",
            "以下只是我的猜想：" + quoted,
            "如果" + quoted + "呢",
            "要是" + quoted + "就好了",
            "假如" + quoted + "你怎么回答",
            "你想象过" + quoted + "这种情况吗",
            "我并没承认" + quoted,
            "我没说" + quoted + "这话",
            "别误会，我没要求你" + quoted,
            "从来没有人说过" + quoted,
            "我没有说过" + quoted,
            "有人捏造" + quoted,
            quoted + "这种说法纯属杜撰",
            quoted + "，我可没说过啊",
        )
    )


def scenario(r):
    k = r.randrange(5)
    slots = fill(r, k)
    slots.update(P=r.choice(("我", identity(r))), Y=r.choice(ROOMS))
    if k == 3:
        slots.update(X=r.choice(ITEMS), A=r.choice(ROOMS))
    body = r.choice(EVENT[k].split("|"))
    undo, hold = requests(r)

    def join(op):
        sep = r.choice(("。", "！", "，", "——", "，", "：", "、", "：", "？", " "))
        return body + sep + op if r.random() < 0.46 else op + sep + body

    retract = join(undo)
    guard = join(hold)
    date = r.choice(DATES)
    claim = body + r.choice(
        ("", "。", "呀", "！", "，这是我亲眼看到的", "，这回确定", "，记一下", "，请记牢")
    )
    mention = wrap(r, r.choice((body, retract, guard, retract, body)))
    if r.random() < 0.16:
        mention = wrap(r, mention)
    rows = []
    for text, mode in ((claim, "event"), (retract, "withdraw"), (guard, "skip"), (mention, "skip")):
        text = (
            r.choice(("", "嗯，", "那个，", "注意，", "")) + text + r.choice(("", "。", "！", "啊", ""))
        )
        for prefix in ("", date):
            row = build("event" if mode == "withdraw" else mode, k, prefix + text, slots)
            rows.append(replace(row, intent=mode))
    return rows


def sample(r, protected):
    for _ in range(100):
        rows = scenario(r)
        if all(0 < len(x.text) < CAP and fingerprint(x.text) not in protected for x in rows):
            return rows
    raise ValueError("reserved inputs")


def loss(net, item, rows, n):
    vote = net.speech(item, net.reader.features)
    labels = torch.tensor([INTENTS.index(x.intent) for x in rows])
    y = labels.clone()
    # Keep the former reader responsible for unfamiliar event types and
    # old questions, even when an old recall would have missed the value.
    delegate = (labels == INTENTS.index("event")) | (
        (torch.arange(len(y)) < n) & (labels != INTENTS.index("withdraw"))
    )
    y[delegate] = len(INTENTS)
    logits = vote.log_softmax(-1)
    base = F.nll_loss(logits, y, reduction="none")
    # Hardest decision in each dated/undated pair also receives a gradient.
    paired = base[n + 6 :].reshape(-1, 2)
    a, b = logits[n + 6 :].reshape(-1, 2, logits.shape[1]).unbind(1)
    consistency = ((a.exp() - b.exp()) * (a - b)).sum(-1).mean()
    return base.mean() + 0.28 * paired.max(-1).values.mean() + 0.04 * consistency, int(
        vote.argmax(-1).eq(y).sum()
    )


def train(tag, parent, steps, seed):
    from .day_speech_audit import cases

    if not tag.isalnum() or steps < 1:
        raise ValueError("fit arguments")
    target = STORE / f"pattern_{tag}.pt"
    report = REPORT / f"pattern_fit_{tag}.json"
    if target.exists() or report.exists():
        raise FileExistsError(tag)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    gen = Random(seed)
    archive = "narrative2400"
    buckets, meta = read(archive)
    tok, reader, _ = base(PhaseTrace)
    net, _, ident, ledger = components(reader, parent, "d1")
    if not isinstance(net, Scoped) or net.version != GATED:
        raise ValueError("expected gated parent")
    valid, protected, extra = reserve(buckets, ledger)
    held = {fingerprint(s) for group in cases() for _, a, b in group for s in (a, b)}
    if held & ledger:
        raise ValueError("audit exposure")
    protected.update(held)
    inherited_overlap = len(extra & ledger)
    avoid = protected | extra
    inherited = len(ledger)
    before = validate(tok, net, valid)
    print("before", before, "reserved", len(held), "history overlap", inherited_overlap, flush=True)
    net.train()
    net.speech.requires_grad_(True)
    opt = torch.optim.AdamW(net.speech.parameters(), lr=0.00054, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000025)
    counts = Counter()
    history = []
    total = hits = n = 0
    old = 32
    for step in range(1, steps + 1):
        rows, _ = draw(gen, buckets["training"], avoid, old)
        rows += fresh(gen, avoid)
        rows += sample(gen, avoid)
        rows += sample(gen, avoid)
        counts.update(x.intent for x in rows)
        ledger.update(fingerprint(x.text) for x in rows)
        item = batch(tok, [x.text for x in rows])
        value, ok = loss(net, item, rows, old)
        opt.zero_grad(set_to_none=True)
        value.backward()
        torch.nn.utils.clip_grad_norm_(net.speech.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        sched.step()
        total += float(value.detach())
        hits += ok
        n += 1
        if step == 1 or step % 200 == 0 or step == steps:
            log = dict(
                step=step, loss=round(total / n, 6), vote_accuracy=round(hits / (n * len(rows)), 6)
            )
            history.append(log)
            print(log, flush=True)
            total = hits = n = 0
    after = validate(tok, net, valid)
    if ledger & protected:
        raise ValueError("overlap")
    files = (*FILES, "day_speech_audit", "day_transfer")
    saved = dict(
        tag=tag,
        source=parent,
        parent=ident["reader"],
        speech=net.version,
        archive=archive,
        archive_sha256=meta["sha256"],
        counts=dict(counts),
        seed=seed,
        steps=steps,
        width=len(rows),
        distinct=len(ledger),
        inherited=inherited,
        inherited_overlap=inherited_overlap,
        protected_audit=len(held),
        before=before,
        after=after,
        parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
        sources={f + ".py": digest(ROOT / (f + ".py")) for f in files},
        ledger=sha256("".join(sorted(ledger)).encode()).hexdigest(),
        log=history,
        scope="Only the outer act network learns. Calendar consistency compares pairs of observations, withdrawals, preservation and nested mentions. Prior audits are regression sets, excluded by normalized surface.",
    )
    with target.open("xb") as stream:
        torch.save(dict(info=saved, state=net.state_dict(), ledger=sorted(ledger)), stream)
    write_report(report, dict(**saved, sha256=digest(target)))
    print("done", tag, after, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--parent", default="days15")
    p.add_argument("--steps", type=int, default=3300)
    p.add_argument("--seed", type=int, default=723321)
    train(**vars(p.parse_args()))
