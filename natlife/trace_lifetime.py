"""Resume multi-hop numeric associations across fresh processes and simulated days.

The orchestrator alone holds the labels. Workers only get current statements
or current questions, the parameters from previous days and a turn counter.
The teacher, textual history and answer keys never enter a worker.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from hashlib import sha256
from random import Random

import torch

from .concept_trace import ConceptTrace
from .concept_train import ROOT
from .continual import digest
from .durability import Durability
from .imprint import Imprint
from .path_audit import surfaces
from .path_binder import PATH_NAME, PathBinder
from .spoken_probe import codebook, verify

ARMS = ("once", "same", "close", "spaced", "no_prior", "revision")
CALENDAR = {
    "once": (1,),
    "same": (1, 1, 1),
    "close": (1, 2, 3),
    "spaced": (1, 3, 5),
    "no_prior": (1, 3, 5),
    "revision": (1, 3, 5, 6),
}


def examples(seed, n):
    r = Random(seed)
    names = "小安 小张 江舟 小景 小乔 叶舟 阿丹 云岚 小方 唐梨 夏果 松子 小钱 韩冬".split()
    places = "书房 餐厅 厨房 卧室 楼道 客厅 车库 天台 大厅 后院".split()
    mood = "失落 放松 难过 高兴 紧张 期待 委屈 轻松 害怕 兴奋 疲惫".split()
    items = "耳机 手表 门卡 日记本 书签 铅笔 钱包 手册 照片 明信片".split()
    for i in range(n):
        a, b = r.sample(names, 2)
        x, y = r.sample(items, 2)
        l, m = r.sample(places, 2)
        f, g = r.sample(mood, 2)
        k = r.choice(("摄影", "游泳", "唱歌", "弹琴", "做饭", "画画", "写作", "下棋"))
        box = r.choice(("木箱", "布袋", "盒子", "提包", "纸箱", "书包"))
        if i % 3 == 0:
            family = "position"
            waves = (
                (f"我把{x}装进{box}了", f"{box}在{l}"),
                (f"{x}收在{box}里", f"{box}就放在{l}里"),
                (f"{x}放入了{box}", f"{box}现在放在{l}"),
            )
            query = f"装着{x}的箱子放在哪" if box.endswith("箱") else f"装{x}的容器放在哪"
            change = f"更正一下，{box}现在在{m}"
            answer, updated = l, m
            distractor = f"{y}在{m}"
        elif i % 3 == 1:
            family = "recipient"
            waves = (
                (f"我把{x}交给了{a}", f"{a}很{f}"),
                (f"{a}收下了{x}", f"{a}感到{f}"),
                (f"{x}现在归{a}保管", f"{a}说自己很{f}"),
            )
            query = f"最后收下{x}的人心情怎么样"
            change = f"{a}后来感到{g}"
            answer, updated = f, g
            distractor = f"{b}很{g}"
        else:
            family = "interest"
            waves = (
                ("我喜欢" + k, f"{a}打算去{k}", f"{a}今天有点{f}"),
                (f"我最喜欢的活动是{k}", f"{a}最近想去{k}", f"{a}感到{f}"),
                (f"我的爱好是{k}", f"想去{k}的是{a}", f"{a}很{f}"),
            )
            query = "打算尝试我最喜欢的活动的人心情怎么样"
            change = f"{a}后来感到{g}"
            answer, updated = f, g
            distractor = f"{b}感到{g}"
        yield dict(
            family=family,
            waves=[list(v) + [distractor] for v in waves],
            query=query,
            change=change,
            answer=answer,
            updated=updated,
        )


def make_wave(examples, round_no):
    jobs = []
    for i, row in enumerate(examples):
        for arm in ARMS:
            days = CALENDAR[arm]
            if round_no >= len(days):
                continue
            events = row["waves"][round_no] if round_no < 3 else [row["change"]]
            jobs.append(
                dict(
                    slot=i * len(ARMS) + ARMS.index(arm),
                    day=days[round_no],
                    drop_prior=arm == "no_prior",
                    events=events,
                )
            )
    return jobs


def prompts(examples):
    return [
        {"slot": j, "text": ex["query"], "day": CALENDAR[arm][-1]}
        for j, (ex, arm) in enumerate((ex, a) for ex in examples for a in ARMS)
    ]


@torch.no_grad()
def worker(stage, reader):
    torch.set_num_threads(1)
    basis, vocab = codebook()
    from .lexical_reader import ALIGNED, PERMUTED, LexicalReader

    encoder = LexicalReader if reader in (ALIGNED, PERMUTED) else PathBinder
    model = (encoder.load(reader), basis, Imprint.load(), Durability.load())
    packets = json.load(sys.stdin)
    old = packets["states"]
    result = {}
    for event in packets["tasks"]:
        key = str(event["slot"])
        mem = ConceptTrace(*model)
        if key in old:
            state = old[key]
            state["keys"] = torch.tensor(state["keys"], dtype=torch.float32).view(
                -1, mem.rows.keys.shape[1]
            )
            state["values"] = torch.tensor(state["values"], dtype=torch.float32).view(
                -1, mem.rows.values.shape[1]
            )
            for t in state["proof"]:
                t["witnesses"] = tuple(t["witnesses"])
                t["displaced"] = tuple(t["displaced"])
            mem.restore(state)
        if stage == "record":
            for s in event["events"]:
                mem.observe(s, event["day"], mem.turn + 1, without_prior=event["drop_prior"])
            snap = mem.snapshot()
            for k in ("keys", "values"):
                snap[k] = snap[k].tolist()
            result[key] = snap
        elif stage == "probe":
            text = event["text"]
            day = event["day"]

            def ask(offset=0, without=""):
                item = mem.recall(text, day + offset, without=without)
                ids = surfaces(basis, item)
                return dict(
                    value=basis.tokenizer.decode(ids) if ids is not None else None,
                    links=item.links if item is not None else [],
                    old=item.displaced if item else [],
                )

            result[key] = dict(
                parameters=mem.dynamic_parameters,
                durable=sum(int(t.stable) for t in mem.rows.proof),
                immediate=ask(),
                no_carry=ask(0, "carry"),
                late=ask(24),
                slow=ask(24, "recent"),
                no_slow=ask(24, "durable"),
                far=ask(900),
                end=mem.dynamic_parameters,
            )
        else:
            raise ValueError(stage)
    json.dump(result, sys.stdout, ensure_ascii=False)


def dispatch(stage, reader, tasks, prior):
    data = dict(
        tasks=tasks,
        states={str(x["slot"]): prior[str(x["slot"])] for x in tasks if str(x["slot"]) in prior},
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            "-B",
            "-m",
            "natlife.trace_lifetime",
            "--worker",
            stage,
            "--reader",
            reader,
        ],
        text=True,
        encoding="utf8",
        input=json.dumps(data, ensure_ascii=False),
        stdout=subprocess.PIPE,
        check=True,
    )
    return json.loads(proc.stdout)


def score(records, output):
    groups = {a: Counter() for a in ARMS}
    rows = []
    for i, row in enumerate(records):
        width = len(row["waves"][0])
        for j, a in enumerate(ARMS):
            d = output[str(i * len(ARMS) + j)]
            t = groups[a]
            t["items"] += 1
            t["active_parameters"] += d["parameters"]
            t["durable_rows"] += d["durable"]
            t["parameters_left"] += d["end"]
            t["known_absence"] += int(d["late"]["value"] is None)
            reps = 1 if a in ("once", "same") else 3
            expected = [[k + 1 + u * width for u in range(reps)] for k in range(width - 1)]
            answer = row["answer"]
            if a == "revision":
                answer = row["updated"]
                old = expected[-1]
                expected[-1] = [width * 3 + 1]
                t["displaced_sources"] += int(old == d["immediate"]["old"])
                t["stale_late"] += int(d["late"]["value"] == row["answer"])
            for stage in ("immediate", "no_carry", "late", "slow", "no_slow", "far"):
                match = d[stage]["value"] == answer
                t[stage] += int(match)
                t[stage + "_read"] += int(d[stage]["value"] is not None)
                t[stage + "_trace"] += int(match and d[stage]["links"] == expected)
            rows.append(
                dict(index=i, category=row["family"], arm=a, expected=answer, sources=expected, **d)
            )
    return groups, rows


def run(seed, n, reader):
    if n < 1 or n > 150:
        raise ValueError(n)
    _, weights = verify(reader)
    path = ROOT / "results" / f"lifetime_{reader}_{seed}_{n}.json"
    if path.exists():
        raise FileExistsError(path)
    rows = list(examples(seed, n))
    prior = {}
    for i in range(4):
        work = make_wave(rows, i)
        prior.update(dispatch("record", reader, work, prior))
        print("wave", i, len(work), "states", len(prior), flush=True)
    result = dispatch("probe", reader, prompts(rows), prior)
    groups, samples = score(rows, result)
    info = dict(
        weights=weights,
        seed=seed,
        n=n,
        reader=reader,
        data=sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
        sources={
            name: digest(ROOT / name)
            for name in (
                "concept_trace.py",
                "path_binder.py",
                "lexical_reader.py",
                "trace_lifetime.py",
                "path_audit.py",
                "adapters/n1_incremental.pt",
                "adapters/n1_durability.pt",
            )
        },
        scope="Five separate workers, numeric state only across days. Simulated exposures with paraphrases and a distractor. Shared grammar with training, not independent language evidence. Answers checked only after probe workers exit. Late is 24 days after final exposure; no LM or user data.",
        groups=groups,
        samples=samples,
    )
    with path.open("x", encoding="utf8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
        f.write("\n")
    for k, v in groups.items():
        print(
            k,
            v["immediate_trace"],
            v["late_trace"],
            v["late_read"],
            v["durable_rows"],
            v["parameters_left"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reader", default=PATH_NAME)
    parser.add_argument("--worker", choices=("record", "probe"))
    parser.add_argument("--seed", type=int, default=230815)
    parser.add_argument("--n", type=int, default=24)
    a = parser.parse_args()
    if a.worker:
        worker(a.worker, a.reader)
    else:
        run(a.seed, a.n, a.reader)
