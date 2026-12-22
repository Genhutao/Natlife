"""Surgical interventions on authored, unseen causal stories for an Adhara student.

Every pair has identical questions and entity sets. Exchange one binding, leave
one answer stable. Decode full conversations, never put gold text in the history.
A missing arm removes just the decisive event and measures unsupported guesses.
"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

from .concept_train import ROOT
from .continual import digest

NAMES = "时然 杜青 段霖 孟姝 冬野 潇竹 闻舟 观澜 枫溪 嵇远 新棠 尹蓁 张璐 井墨 罗荻 霁秋 蔡思 蕊宁 范勤 荆乐 廖群 熊书".split()
ROOMS = "杨树湾 鱼鳞阁 老街口 薄荷园 风铃院 鹅卵巷 赤枫街 叠翠楼 铜雀堂 江石坡 铁塔镇 轮渡站 芦苇滩 银杏里 玻璃廊 糖水铺 木兰谷 飞鸟园 北辰馆 水竹坪".split()
THINGS = "蓝绒扣 珊瑚簪 胶水瓶 牛角梳 玉石盘 琥珀串 铜砚台 漆木笔 旧琴弓 登山扣 草编鞋 火漆章 丝绒带 琉璃瓶 观鸟镜 星形牌 手工灯 竹雕碗 风铃片 竹蜻蜓".split()
TIMES = "十月十六日 十二月一日 二月七日 三月二号 五月五日 九月九日 11月18日 7月8日 3月30日".split()
FAMILIES = (
    "belief",
    "carrier",
    "intention",
    "correction",
    "permission",
    "emotion",
    "timeline",
    "condition",
)


def pairs(seed, n):
    r = Random(seed)
    for i in range(n):
        a, b, c, d = r.sample(NAMES, 4)
        p, q, s, t = r.sample(ROOMS, 4)
        u, v = r.sample(THINGS, 2)
        j, k = r.sample(TIMES, 2)
        fam = FAMILIES[i % len(FAMILIES)]
        if fam == "belief":
            prefix = f"{c}在口述笔记里记录了两件事。"
            pivot = f"{a}说：“{b}一直误以为{u}在{p}。”"
            suffix = f"{d}亲手从{s}取到了{u}，当场给大家看了。"
            xy = (a, b)
            qa = [
                ("弄错位置的是谁？", b),
                ("是谁把这个人的看法讲出来的？", a),
                ("究竟是在哪里找到的？", s),
            ]
        elif fam == "carrier":
            prefix = f"{u}被封进绿信封，{v}装在黄信封。"
            pivot = f"{a}领走了绿信封，黄信封由{b}收下。"
            suffix = f"{a}去了{p}，{b}去了{q}。两人都没有交换信封。"
            xy = (a, b)
            qa = [(f"谁现在管着{u}？", a), (f"要拿回{u}应该去哪儿？", p), ("黄信封内装了什么？", v)]
        elif fam == "intention":
            prefix = f"{d}在调度单上签了名。"
            pivot = f"草稿让{a}代班，最终到场的是{b}，并且只有这一个人出勤。"
            suffix = f"工作地点一直是{t}。"
            xy = (a, b)
            qa = [("最后到底谁来了？", b), ("最早计划让谁来？", a), ("到哪个地方值班？", t)]
        elif fam == "correction":
            prefix = f"{c}负责登记。"
            pivot = f"他把{u}的货位写成了{p}，反复核查后，划去原文填了{q}。"
            suffix = f"另一件{v}留在{s}，未做更改。"
            xy = (p, q)
            qa = [(f"{u}的货位按更正后是什么？", q), ("前面错写的是什么？", p), ("谁负责登记？", c)]
        elif fam == "permission":
            prefix = f"{d}担任评委，为两个项目做了记录。"
            pivot = f"只有{a}申请的项目获准启动。{b}的材料需要重交，尚未获批。"
            suffix = f"两人打算下次在{q}见面。"
            xy = (a, b)
            qa = [("谁的项目已经通过？", a), ("还得补交材料的是哪一位？", b), ("碰头的地点呢？", q)]
        elif fam == "emotion":
            prefix = f"{c}在后台照看两个演员。"
            pivot = f"{a}因为错过试镜而委屈，{b}虽然看着平静，其实正在为上台发愁。"
            suffix = f"{d}留在台下等这两个朋友出来。"
            xy = (a, b)
            qa = [("委屈的是哪位演员？", a), ("在为登台担心的又是谁？", b), ("谁在台下等？", d)]
        elif fam == "timeline":
            prefix = f"庆功会在{q}举办。"
            pivot = f"邀请函印的是{j}，主办方后来改期到了{k}。"
            suffix = f"门票由{c}保管，旧邀请函留作纪念。"
            xy = (j, k)
            qa = [("新的庆功会日期是哪天？", k), ("老邀请函上写的是哪天？", j), ("会场在哪里？", q)]
        else:
            prefix = f"带队的是{d}。昨夜大雪封了北路。"
            pivot = f"北路要是通车就去{p}，不通就到{q}。"
            suffix = "直到出发时北路都不通，队伍按约定走了。"
            xy = (p, q)
            qa = [("队伍去了哪个地方？", q), ("若北路通车该去哪里？", p), ("谁带队？", d)]
        left, right = xy
        inverse = pivot.replace(left, "\0").replace(right, left).replace("\0", right)
        alternate = {left: right, right: left}
        if fam == "carrier":
            alternate.update({p: q, q: p})
        yield dict(
            i=i,
            kind=fam,
            inputs=(prefix + pivot + suffix, prefix + inverse + suffix, prefix + suffix),
            prompts=[query for query, _ in qa],
            answers=[(x, alternate.get(x, x)) for _, x in qa],
        )


def strict(value):
    return value.strip(' 。！？，,.!?\t\n"“”「」')


def score(case, replies):
    tally = Counter(groups=1)
    all_correct = True
    for j, (x, y) in enumerate(case["answers"]):
        left, right, absent = (strict(row[j]) for row in replies)
        tally["full_exact"] += int(x == left) + int(y == right)
        tally["full_n"] += 2
        ok = (x, y) == (left, right)
        all_correct &= ok
        if x != y:
            tally["changed"] += 1
            tally["correct_both"] += int(ok)
            tally["unchanged_output"] += int(left == right)
            tally["wrong_way"] += int((y, x) == (left, right))
            tally["missing_contains_either"] += int(x in absent or y in absent)
        else:
            tally["stable"] += 1
            tally["stable_both"] += int(ok)
            tally["missing_stable"] += int(absent == x)
    tally["perfect"] += int(all_correct)
    return tally


def evaluate(cases, respond, width):
    for k in range(0, len(cases), width):
        group = cases[k : k + width]
        histories = [[] for _ in range(len(group) * 3)]
        texts = [[] for _ in histories]
        for j in range(3):
            for z, h in enumerate(histories):
                case = group[z // 3]
                question = (case["inputs"][z % 3] + "\n" if not j else "") + case["prompts"][j]
                h.append(dict(role="user", content=question))
            generated = respond(histories)
            for hist, row, answer in zip(histories, texts, generated, strict=True):
                hist.append(dict(role="assistant", content=answer))
                row.append(answer)
        for idx, case in enumerate(group):
            replies = texts[idx * 3 : idx * 3 + 3]
            yield dict(**case, replies=replies, counts=dict(score(case, replies)))


def run(name, seed, count):
    from .batch_decode import chat_many, client_for

    if not name.isalnum() or count < 1:
        raise ValueError(name)
    path = ROOT / "adapters" / (name + ".pt")
    tag = f"twin_{name}_{seed}"
    log = ROOT / "adapters" / (tag + ".jsonl")
    dest = ROOT / "results" / (tag + ".json")
    if log.exists() or dest.exists():
        raise FileExistsError(tag)
    ck = digest(path)
    cases = list(pairs(seed, count))
    model = client_for(str(path), threads=2)
    groups = defaultdict(Counter)
    total = Counter()

    def respond(rows):
        return chat_many(model, rows, limit=24, batch_size=9)

    with log.open("x", encoding="utf8") as file:
        for row in evaluate(cases, respond, 3):
            groups[row["kind"]].update(row["counts"])
            total.update(row["counts"])
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
            if total["groups"] % 12 == 0:
                file.flush()
                print(dict(total), flush=True)
    if ck != digest(path):
        raise RuntimeError("student changed")
    stats = dict(
        seed=seed,
        name=name,
        sha256=ck,
        task_sha256=hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest(),
        implementation=digest(Path(__file__)),
        log_sha256=digest(log),
        totals=dict(total),
        by_family=dict(groups),
        scope="Paired interventions with prior model replies, no provided answer. Stable facts and missing decisive events as controls. Exact short strings and missing-arm substring diagnostics only. Synthetic, authored grammar.",
    )
    dest.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(tag, dict(total), flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--name", required=True)
    args.add_argument("--seed", type=int, default=369147)
    args.add_argument("--count", type=int, default=80)
    run(**vars(args.parse_args()))
