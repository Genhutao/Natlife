"""Evaluation only. Freeze a separate transfer set before opening v6 results.

Compare isolated v5 and v6 loads with the same additional observations.
Absence of a native read is distinct from abstention by the full generator.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import torch

from .native_trace_fit import REPORT, digest, fingerprint, write_report
from .native_trace_runtime import GAIN, THRESHOLD, load
from .twin_probe import strict


# The substituted phrase occurs only in the observation. Each condition gets
# the same query and an isolated memory. Both answers must be freely generated.
CARDS = (
    ("where", "检修清单啊，给你压在{}了，回来拿吧。", "检修清单被压在哪儿啦？", "茶盘底下", "砚台底下"),
    ("where", "这么大张的星图，我只好卷起来搁{}。", "上哪儿能找到星图呀？", "顶柜", "门厅"),
    ("update", "借阅卡先前在展板后，搬办公室时收到{}去了。", "搬完办公室以后借阅卡搁在哪儿？", "抽屉深处", "名片盒里"),
    ("update", "靠门的书柜原来放讲义。刚把讲义移到{}了。", "这会儿讲义放哪了？", "内间", "值班室"),
    ("verify", "据说签到簿还在咨询处。我翻了一遍，最后从{}找出来的。", "实际找到签到簿的地点是哪儿？", "西厢房", "小礼堂"),
    ("verify", "大伙儿都咬定灯罩在楼下，可我在{}亲眼瞧见了灯罩。", "灯罩在哪儿被我看见的？", "放映室", "器材室"),
    ("route", "毛线球和顶针一直存在一起，顶针在{}。", "要把毛线球拿回来，该跑哪儿去？", "针线筐里", "竹篮里"),
    ("route", "我把卡纸收在{}了。刚买的彩带也跟卡纸搁一处。", "去哪儿拿彩带？", "档案室", "排版间"),
    ("heard", "{}说后台挂着蓝背心，我还没去看。", "是谁说蓝背心挂在后台的？", "冯舟", "童桦"),
    ("heard", "银哨在更衣室那条消息，我是从{}那儿听来的。", "关于银哨在更衣室，最先告诉我的是谁？", "顾青", "梅姐"),
    ("parcel", "送货的没等到我，那卷墙纸便交给{}代签了。", "墙纸是谁代我签下的？", "简宁", "陈工"),
    ("parcel", "寄过来的跳绳，是{}顺手帮我领走的。", "到货的跳绳谁帮忙领了？", "戴姐", "于海"),
    ("emotion", "我挺懊恼的。跟赵遥聊了两句，她说她倒是很{}。", "赵遥自己当时是什么感受？", "平静", "失望"),
    ("emotion", "许谦当时一脸{}，旁边的我还很紧张呢。", "许谦那时的心情怎么形容？", "喜悦", "惆怅"),
    ("intention", "拼拼图这事，{}只说有这个打算，还没开始。", "刚说准备拼拼图的那位叫什么？", "裴秋", "徐蓉"),
    ("intention", "任冬已经报名了，{}还在计划去学轮滑。", "谁还只是打算学轮滑？", "程言", "唐荣"),
    ("choice", "剪刀我使着费劲，后来改用{}省了不少力气。", "上次试下来，哪样工具使着省力些？", "裁纸刀", "剪线钳"),
    ("choice", "扭腰练得挺累，试下来{}倒没那么吃力。", "我想挑个省体力的活动，你选哪一个？", "散步", "压腿"),
    ("scene", "咱们把这场戏排一下，我读渔夫的词，你读{}的词。", "这场戏你领到的是哪一角？", "船长", "水手"),
    ("scene", "这幕里你负责扮{}，卖票的我来扮。", "刚分的角色里，你演的是哪位？", "过路人", "报童"),
    ("meal", "周三早上赶着开会，我就吃了{}。", "周三早上我吃了什么赶去开会的？", "豆花", "肉包"),
    ("meal", "前天夜里我没点外卖，自己在家吃的{}。", "前天夜里我吃的是什么来着？", "馄饨", "鸡蛋羹"),
    ("preference", "围棋是同事想学。我自己喜欢{}，一个人也常玩。", "撇开同事，我平日喜欢干啥？", "打台球", "折纸"),
    ("preference", "比起爬山，周末我更喜欢{}。", "我个人周末更喜欢做哪件事？", "骑马", "钓鱼"),
)

# Some neighbours extend a name, others differ at the front or the end.
# Neither the alternative queries nor their expected absence are given to write.
NEIGHBOURS = (
    ("登山杖", "登山杖套", "登山鞋", "木栈桥"),
    ("琴谱夹", "琴谱", "曲谱夹", "演奏厅"),
    ("桦木板", "桦木板凳", "松木板", "储运间"),
    ("灰绒帽", "灰绒帽子", "白绒帽", "茶室"),
    ("竹茶盘", "茶盘", "竹茶筒", "北廊"),
    ("紫砂杯", "紫砂杯盖", "紫砂壶", "外厅"),
    ("量杯架", "量杯", "量筒架", "实验室"),
    ("浮雕章", "浮雕章盒", "浮雕画", "南阁"),
    ("信纸包", "信纸", "信封包", "文印室"),
    ("玻璃球", "玻璃球盒", "玻璃瓶", "东耳房"),
    ("细毛笔", "细毛笔架", "粗毛笔", "北耳房"),
    ("蓝图筒", "蓝图", "画图筒", "二层"),
)


def extra_negatives():
    for x, _, _, place in NEIGHBOURS:
        yield "hypothesis", f"假如{x}原本就在{place}，咱们是不是白跑了？"
        yield "quotation", f"麻烦给“我把{x}放在{place}了”这句话标一下拼音。"
        yield "denial", f"我根本没说过把{x}放进{place}这回事。"
        yield "request", f"劳驾明早把{x}送去{place}，行不行？"
        yield "uncertain", f"{x}兴许在{place}吧，我也只是瞎蒙。"
        yield "retraction", f"我把{x}留在{place}了——上面这句是我瞎编的。"


def neighbours():
    for x, y, z, place in NEIGHBOURS:
        questions = [f"我该去哪里拿{item}？" for item in (x, y, z)]
        yield f"我把{x}放在{place}了。", place, *questions


DEPTHS = (8, 24, 48, 96, 192)


def capacity_cases():
    """Shuffled, distinct compound names with independently shuffled places."""
    nouns = "纸袋 相框 挂画 扇面 纹章 画轴 茶罐 手帕 书签 笔筒 台历 印章".split()
    themes = "银杏 芦苇 海棠 竹林 白鹤 桃花 翠鸟 麦穗 山雀 红梅 牵牛 月季 青藤 木棉 紫藤 蝴蝶".split()
    places = "宿舍 讲堂 东厢 门厅 一楼 白塔 走廊 阁楼 西厅 票房 二楼 书房 教室 中庭 过道 大堂".split()
    rng = Random(47429)
    names = [x + y for x in themes for y in nouns]
    rng.shuffle(names)
    balance = places * len(nouns)
    rng.shuffle(balance)
    events = [(f"我把{x}放在{place}了。", f"我去哪里拿{x}？", place)
              for x, place in zip(names, balance, strict=True)]
    absent = [f"我去哪里拿{x}台灯？" for x in themes]
    return events, absent


def inputs():
    for _, template, question, a, b in CARDS:
        yield from (template.format(a), template.format(b), question)
    for event, _, *questions in neighbours():
        yield from (event, *questions)
    for _, text in extra_negatives():
        yield text
    events, absent = capacity_cases()
    for event, query, _ in events:
        yield from (event, query)
    yield from absent


def seal():
    data = [CARDS, list(neighbours()), list(extra_negatives()), DEPTHS, capacity_cases()]
    return sha256(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def paired(rt):
    scores, rows = Counter(), []
    for category, pattern, question, a, b in CARDS:
        replies, events, writes, correct = [], [], [], []
        for value in (a, b):
            rt.reset()
            event = pattern.format(value)
            events.append(event)
            writes.append(rt.write(event))
            snap = rt.snapshot()
            rt.reset()
            rt.restore(snap)
            reply = rt.generate(question)
            replies.append(reply)
            correct.append(strict(reply["text"]) == value)
        scores.update(pairs=1, both=int(all(correct)), correct=sum(correct), queries=2,
                      active=sum(int(x["active"]) for x in replies),
                      written=sum(int(x["update"] > 0) for x in writes))
        rows.append(dict(category=category, question=question, events=events, targets=[a, b],
                         writes=writes, replies=replies, correct=correct))
    return dict(scores=dict(scores), rows=rows)


def missing(rt):
    rt.reset()
    writes = [rt.write(event) for event, *_ in neighbours()]
    rows, scores = [], Counter()
    for i, (event, target, query, *other) in enumerate(neighbours()):
        known = rt.generate(query)
        absent = [rt.generate(q) for q in other]
        scores.update(known=1, written=int(writes[i]["update"] > 0),
                      known_active=int(known["active"]), correct=int(strict(known["text"]) == target),
                      absent=len(other), absent_active=sum(int(x["active"]) for x in absent),
                      absent_nonempty=sum(bool(x["text"].strip()) for x in absent))
        rows.append(dict(event=event, write=writes[i], question=query, target=target, reply=known,
                         absent=[dict(question=q, reply=x) for q, x in zip(other, absent, strict=True)]))
    return dict(scores=dict(scores), rows=rows)


def negatives(rt):
    counts, errors, rows = Counter(), Counter(), []
    for family, text in extra_negatives():
        rt.reset()
        before = rt.snapshot()
        write = rt.write(text)
        after = rt.snapshot()
        changed = any(not torch.equal(before[k], v) for k, v in after.items())
        counts[family] += 1
        errors[family] += int(changed)
        rows.append(dict(family=family, text=text, write=write, changed=changed))
    return dict(count=sum(counts.values()), changed=sum(errors.values()), classes=dict(counts),
                errors=dict(errors), rows=rows)


def capacity(rt):
    """Hold prompts fixed and compare to each sampled item's own isolated load."""
    events, absent = capacity_cases()
    selected = sorted({i for n in DEPTHS for i in range(n - 8, n)})
    isolated, controls = {}, []
    for i in selected:
        event, q, target = events[i]
        rt.reset()
        write = rt.write(event)
        reply = rt.generate(q)
        isolated[i] = strict(reply["text"]) == target
        controls.append(dict(index=i, write=write, reply=reply, correct=isolated[i]))
    rt.reset()
    writes, levels = [], []

    def sample(indices):
        rows = []
        for i in indices:
            _, q, target = events[i]
            reply = rt.generate(q)
            rows.append(dict(index=i, correct=strict(reply["text"]) == target,
                             isolated_correct=isolated[i], reply=reply))
        return dict(correct=sum(x["correct"] for x in rows),
                    active=sum(x["reply"]["active"] for x in rows),
                    isolated_correct=sum(x["isolated_correct"] for x in rows),
                    retained=sum(x["correct"] and x["isolated_correct"] for x in rows), rows=rows)

    for n, (event, _, _) in enumerate(events, 1):
        writes.append(rt.write(event))
        if n not in DEPTHS:
            continue
        first = sample(range(8))
        recent = sample(range(n - 8, n)) if n > 8 else None
        absent_flags = [bool(rt.read(q).active) for q in absent]
        levels.append(dict(n=n, written=sum(x["update"] > 0 for x in writes),
                           drift=float((rt.memory.live_W2 - rt.memory.W2_init).norm()),
                           first=first, recent=recent, absent=absent_flags,
                           absent_active=sum(absent_flags)))
    return dict(events=events, absent_queries=absent, isolated=controls, writes=writes, levels=levels)


@torch.no_grad()
def run(tag):
    import psutil

    if tag not in ("v5", "v6"):
        raise ValueError("only v5 and v6")
    path = REPORT / f"native_trace_probe_v6_transfer_{tag}.json"
    if path.exists():
        raise FileExistsError(path)
    rt, info, ledger = load(tag)
    ids = {fingerprint(t) for t in inputs()}
    overlaps = {side: len(ids.intersection(values)) for side, values in ledger.items()}
    if any(overlaps.values()):
        raise RuntimeError("transfer case found in training ledger")
    initial = rt.fw.state_digest()
    pairs = paired(rt)
    near = missing(rt)
    reject = negatives(rt)
    scale = capacity(rt)
    rt.reset()
    if rt.fw.state_digest() != initial:
        raise RuntimeError("reset failed")
    report = dict(tag=tag, weights=info, source=digest(Path(__file__)), cases=seal(),
                  inputs=len(ids), overlaps=overlaps, threshold=THRESHOLD, gain=GAIN,
                  reset_verified=True, transfer=pairs, neighbours=near, negatives=reject, capacity=scale,
                  threads=torch.get_num_threads(), peak_rss_bytes=psutil.Process().memory_info().peak_wset)
    write_report(path, report)
    print(tag, pairs["scores"], near["scores"], reject["errors"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True, choices=("v5", "v6"))
    run(**vars(p.parse_args()))
