"""Measure first retrieval, subsequent discovery, uncertainty and memory costs.

No archived dialogue is passed back to the student. Records are generated
independently of the model. Ground truth is available only to the evaluator.
The structured arm isolates recall from interpretation. The spoken arm includes
prediction of each write, the question and initial selection of the domain.
"""

import argparse
import io
import json
import statistics
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from random import Random
from time import perf_counter

import torch

from .concept_train import ROOT
from .continual import digest
from .neural_dialogue import restore
from .occasion_aspect import ASPECT
from .occasion_bank import OccasionBank
from .occasion_dialogue import resolve
from .occasion_model import PERIODS, WEATHER, Reading
from .occasion_pivot import NAME as PIVOT
from .occasion_pivot import Pivot
from .occasion_state import dump, load
from .spoken_probe import signature


def model():
    m = OccasionBank.load(ASPECT)
    m.pivot = Pivot.load()
    return m


def fact(action="record", *, offset=-1, weather=1, period=2, peer="祝原", food="", place=""):
    return Reading(
        action,
        "food" if action in ("habit", "query") else "none",
        offset,
        period,
        weather,
        (peer, place, food, "", ""),
        0.99,
        (),
    )


def stable(model, food, dates, retold=False):
    s = None
    for i, offset in enumerate(dates, 1):
        item = fact(offset=offset if retold else 0, food=food, place="银沙门")
        s, _ = model.step(s, None, 510 + offset, i, parsed=item)
    return s


def ask(m, s, age, habit):
    x = fact("habit" if habit else "query", offset=-1 if habit else 0)
    _, out = m.step(s, None, 514 + age, s.turn + 1, parsed=x)
    return [out.status, out.value, list(out.sources)]


def after_reopen(folder):
    bank = model()
    data = torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
    got = {key: load(bank, d, 514, 3) for key, d in data.items()}
    x = got["separate"]
    got["without_slow"] = replace(x, habits=())
    got["without_recent"] = replace(x, rows=(), postings=None)
    got["counterfactual"] = replace(x, habits=got["opposite"].habits)
    got["blank"] = replace(x, rows=(), postings=None, habits=())
    result = {}
    for tag, s in got.items():
        result[tag] = dict(
            weights=s.count(),
            recent=len(s.rows),
            slow=len(s.habits),
            current=ask(bank, s, 0, False),
            habit=ask(bank, s, 0, True),
            after24=ask(bank, s, 24, True),
            after900=ask(bank, s, 900, True),
        )
    (folder / "measurements.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf8")


def cold_read(bank):
    with tempfile.TemporaryDirectory() as base:
        folder = Path(base)
        ss = {}
        for tag, days in (
            ("one", (4,)),
            ("consecutive", (2, 3, 4)),
            ("same", (4, 4, 4)),
            ("retold", (0, 2, 4)),
            ("separate", (0, 2, 4)),
            ("opposite", (0, 2, 4)),
        ):
            ss[tag] = dump(
                bank, stable(bank, "萝卜糕" if tag == "opposite" else "松仁饼", days, tag == "retold")
            )
        torch.save(ss, folder / "weights.pt")
        subprocess.run(
            [sys.executable, "-B", "-m", "natlife.occasion_pressure", "--reopen", base],
            check=True,
            timeout=180,
        )
        out = json.loads((folder / "measurements.json").read_text(encoding="utf8"))
    for name, r in out.items():
        if name in ("without_recent", "separate", "counterfactual", "opposite"):
            expected = "萝卜糕" if name in ("counterfactual", "opposite") else "松仁饼"
            assert r["habit"] == r["after24"] == ["answer", expected, [1, 2, 3]]
        else:
            assert r["habit"][0] == "missing"
        if name in ("blank", "without_recent", "retold"):
            assert r["current"][0] == "missing"
        else:
            assert r["current"][1] == ("萝卜糕" if name == "opposite" else "松仁饼")
        assert r["after900"][0] == "missing"
    return out


PEERS = "奚岚 冯灿 邱平 季星 顾青 陈陶 罗云 小栗 唐易 余苑 黎老师 沈师傅 纪叔 丁念 孔怡 许鸣 乔医生 翟飞 范姑姑 李响".split()
PLACES = "水仙巷 东江码头 迎春坊 三台里 花灯铺 晨星桥 白鹿井 新安江 青萝山 文昌阁 塔影街 岚溪村 银杏苑 星光里 柳叶桥 黄鹤路 北滩公园 锡器街 藤萝里 海棠门".split()
DISHES = "菠萝酥 香芋卷 鸳鸯锅 桂花糕 腐竹面 青团 小米粥 山药排骨 槐花饭 花胶鸡 莲子汤 牛肉粉 红烧鱼 鸡蛋面 艾窝窝 玫瑰饼 肠粉 豆腐脑 藕夹 花生糖".split()


def sentence(sample, n):
    peer, place, food, _, _ = sample.words
    period = PERIODS[sample.period]
    weather = WEATHER[sample.weather]
    return (
        f"我{period}和{peer}在{place}吃了{food}，当时{weather}。",
        f"{period}我跟{peer}在{place}吃的{food}，外面{weather}。",
        f"{period}我和{peer}在{place}吃了{food}，那天{weather}。",
    )[n % 3]


def generate(seed, noise, swap):
    r = Random(seed)
    a, b = r.sample(PEERS, 2)
    p, q = r.sample(PLACES, 2)
    u, v, w = r.sample(DISHES, 3)
    meal = v if swap else u
    # Two near matches with independent places and dates. Neither alone
    # can establish what the target meal was.
    raw = [
        (510, fact(peer=a, place=q, food=w)),
        (511, fact(peer=a, place=p, food=meal)),
        (511, fact(peer=b, place=q, food=w)),
    ]
    for _ in range(noise):
        peer = r.choice(PEERS)
        where = r.choice(PLACES)
        period = r.randint(1, 5)
        rain = r.randint(1, 7)
        when = r.choice((510, 511, 511, 512))
        if peer == a or where == p or (period == 2 and rain == 1):
            peer = b
            where = q if where == p else where
            period = 3
        raw.append(
            (when, fact(peer=peer, place=where, food=r.choice(DISHES), weather=rain, period=period))
        )
    ordered = sorted(raw, key=lambda row: row[0])
    writes = [(d, sentence(item, seed + i), item) for i, (d, item) in enumerate(ordered)]
    source = 1 + ordered.index(raw[1])
    # Each question is an independent fork, NOT a cue given to later questions.
    tests = [
        (
            "time_person",
            f"昨天中午我跟{a}吃了什么？",
            fact("query", peer=a, offset=1, weather=0),
            meal,
            source,
        ),
        (
            "place_person",
            f"和{a}在{p}那回，我吃的什么？",
            fact("query", peer=a, place=p, period=0, weather=0),
            meal,
            source,
        ),
        (
            "weather_place",
            f"下雨那天，我在{p}吃了什么？",
            fact("query", peer="", place=p, period=0),
            meal,
            source,
        ),
        (
            "time_place",
            f"我昨天在{p}吃的啥？",
            fact("query", peer="", place=p, offset=1, period=0, weather=0),
            meal,
            source,
        ),
        ("ambiguous", f"下雨那会儿跟{a}吃饭，我吃的啥？", fact("query", peer=a, period=0), None, 0),
        ("absent", f"今天中午我和{a}吃的啥？", fact("query", peer=a, offset=0, weather=0), None, -1),
    ]
    return writes, tests


def score(out, expected, source):
    if out is None:
        return False
    if source < 1:
        return (
            out.status == ("ambiguous" if source == 0 else "missing")
            and not out.sources
            and out.field == "food"
        )
    return (
        out.status == "answer"
        and out.field == "food"
        and out.value == expected
        and out.sources == (source,)
    )


def summary(results):
    groups = defaultdict(list)
    for record in results:
        groups[record["arm"], record["method"], record["block"], record["noise"]].append(record)
    rows = []
    for key, items in sorted(groups.items()):
        stats = Counter()
        pairs = defaultdict(list)
        for x in items:
            stats.update(
                n=1,
                strict=int(x["ok"]),
                answered=int(x["status"] == "answer"),
                false=int(x["status"] == "answer" and not x["ok"]),
                changed=int(x["changed"]),
                first_miss_rescued=int(x["rescued"]),
                ambiguous=int(x["status"] == "ambiguous"),
                missing=int(x["status"] == "missing"),
                budget=int(x["status"] == "budget"),
            )
            if x["answerable"]:
                pairs[x["id"]].append(x["ok"])
        stats.update(contrasts=len(pairs), both=sum(all(c) and len(c) == 2 for c in pairs.values()))
        timing = {}
        for k in ("probes", "visits", "ms"):
            values = sorted(z[k] for z in items)
            timing["mean_" + k] = round(statistics.mean(values), 3)
            timing["p95_" + k] = round(values[max(0, (95 * len(values) + 99) // 100 - 1)], 3)
        rows.append(dict(zip(("arm", "method", "block", "noise"), key, strict=True), **stats, **timing))
    return rows


def pressure(m, seed, repeats):
    records = []
    ledgers = []
    seen = set(restore(PIVOT)["examples"])
    for noise in (0, 12, 72, 168):
        for repeat in range(repeats):
            for swap in (0, 1):
                writes, queries = generate(seed + repeat, noise, swap)
                for arm in ("slots", "spoken"):
                    if arm == "spoken" and noise > 12:
                        continue
                    s = None
                    exact_writes = 0
                    for i, (now, text, obs) in enumerate(writes, 1):
                        if arm == "spoken":
                            s, out = resolve(m, s, text, now, i)
                        else:
                            s, out = m.step(s, None, now, i, parsed=obs)
                        if out and out.status == "record":
                            expected = set(c.address for c in m.unpack(obs, now, i, True).values())
                            exact_writes += int(s.rows[-1].values() == expected)
                    messages = [z[1] for z in writes + queries]
                    buf = io.BytesIO()
                    torch.save(dump(m, s), buf)
                    ledgers.append(
                        dict(
                            noise=noise,
                            arm=arm,
                            repeat=repeat,
                            swap=swap,
                            rows=len(writes),
                            stored=len(s.rows),
                            correct_writes=exact_writes,
                            parameters=s.count(),
                            bytes=buf.tell(),
                            utterances=len(messages),
                            overlap=sum(signature(k) in seen for k in messages),
                            archived_input_tokens=sum(
                                len(m.basis.ids(k)) for k in messages[: -len(queries)]
                            ),
                            current_tokens=sum(len(m.basis.ids(k)) for k in messages[-len(queries) :]),
                        )
                    )
                    for family, q, obs, val, src in queries:
                        if arm == "spoken":
                            then = perf_counter()
                            sq, raw = resolve(m, s, q, 512, s.turn + 1)
                            parsing = (perf_counter() - then) * 1000
                        else:
                            sq, raw = m.step(s, None, 512, s.turn + 1, parsed=obs)
                            parsing = 0.0
                        for block in ("intact", "first", "none"):
                            if family in ("ambiguous", "absent") and block == "first":
                                continue
                            if block == "intact":
                                mask = ()
                            elif block == "none":
                                mask = tuple(c.field for c in sq.focus.anchors) if sq.focus else ()
                            else:
                                mask = (raw.probes[0],) if raw and raw.probes else ()
                            for mode in ("single", "fast", "checked", "adaptive", "walk"):
                                then = perf_counter()
                                out = (
                                    m.retrieve(sq, sq.focus, mode=mode, mask=mask) if sq.focus else None
                                )
                                elapsed = (perf_counter() - then) * 1000
                                ok = score(out, val, src)
                                path = out.probes if out else ()
                                changed = len(set(path)) > 1
                                gain = bool(
                                    ok
                                    and src > 0
                                    and out.discovered > 1
                                    and len(set(path[: out.discovered])) > 1
                                )
                                records.append(
                                    dict(
                                        arm=arm,
                                        method=mode,
                                        block=block,
                                        noise=noise,
                                        id=f"{repeat}-{family}",
                                        swap=swap,
                                        answerable=src > 0,
                                        ok=ok,
                                        status=out.status if out else "pass",
                                        changed=changed,
                                        rescued=gain,
                                        probes=len(path),
                                        visits=sum(out.visits) if out else 0,
                                        ms=round(elapsed, 5),
                                        read_ms=round(parsing, 5),
                                        mask=mask,
                                    )
                                )
        print(f"completed {noise} distractors", flush=True)
    return records, ledgers


def run(tag, seed, repeats):
    path = ROOT / "results" / ("occasion_pressure_" + tag + ".json")
    if path.exists():
        raise FileExistsError(path)
    net = model()
    cold = cold_read(net)
    print("cold reload and edits passed", flush=True)
    rows, ledgers = pressure(net, seed, repeats)
    stats = summary(rows)
    for row in stats:
        if row["method"] == "walk" and row["block"] != "none":
            print(row, flush=True)
    names = (
        "occasion_pressure.py",
        "occasion_state.py",
        "occasion_walk.py",
        "occasion_bank.py",
        "occasion_habits.py",
        "occasion_dialogue.py",
        "occasion_pivot.py",
        "occasion_aspect.py",
        "refocus.py",
    )
    weights = (ASPECT, PIVOT, "n1_refocus_checked", "n1_refocus", "n1_incremental", "n1_durability")
    result = dict(
        tag=tag,
        seed=seed,
        repeats=repeats,
        files={f: digest(ROOT / f) for f in names},
        weights={k: digest(ROOT / "adapters" / (k + ".pt")) for k in weights},
        cold=cold,
        scope=(
            "Synthetic, structured and utterance-level stress test, not a held-out chat benchmark. Spoken includes predicted writes, a single independently read utterance and pivot. "
            "Strict means full status, field, answer and source match. A rescue means the correct row was first seen after changing to a different address. "
            "First masks the usual entry only. None blocks all entry points. Method latency excludes speech processing and archive construction. "
            "Queries are forked from an identical history and methods share the parsed input. Records are ordered by time."
        ),
        summaries=stats,
        histories=ledgers,
        records=len(rows),
    )
    with path.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
        f.write("\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="pivot")
    parser.add_argument("--seed", type=int, default=3476148)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--reopen", type=Path)
    args = parser.parse_args()
    if args.reopen:
        after_reopen(args.reopen)
    else:
        run(args.tag, args.seed, args.repeats)
