"""Isolate categorical cues from the literal observation with and without witnesses."""

import argparse
import json
from itertools import product
from pathlib import Path
from random import Random

import torch

from .concept_train import ROOT
from .continual import digest
from .neural_dialogue import restore
from .occasion_aspect import ASPECT
from .occasion_audit import metrics
from .occasion_bank import OccasionBank
from .occasion_dialogue import hear
from .occasion_hint_audit import CASES, test
from .occasion_holdout import cases
from .occasion_link import NAMES, load
from .occasion_pivot import Pivot
from .spoken_probe import signature


def contrasts(seed):
    r = Random(seed)
    names = "冷月 小雪 晴儿 沐风 朝云 晚晴 霜霜 夏雨 冬梅 白露 阿晨 晓雾".split()
    places = "听潮桥 古琴台 日光岩 小南门 樱桃巷 白鹭洲".split()
    items = "馄饨 红薯面 南瓜粥 烤肉 炒年糕 香菇饭".split()
    for person, weather in product(names, ("", "下着雨", "下雪", "晴天")):
        site, food = r.choice(places), r.choice(items)
        intro = "昨天" + (weather + "，" if weather else "")
        story = intro + "我跟" + person + "在" + site + "吃了" + food + "。"
        ask = "跟" + person + "在" + site + "那一次，我吃了啥来着？"
        yield story, ask, person, site, food, {"": 0, "下着雨": 1, "下雪": 2, "晴天": 3}[weather]


def investigate(bank, seed, seen):
    records = []
    for story, ask, p, site, food, weather in contrasts(seed):
        s, a = hear(bank, None, story, 73123, 1)
        v = bank.reader.read(story)
        w = bank.reader.read(ask)
        valid = bool(
            a
            and a.details["event"] == "record"
            and v
            and v.weather == weather
            and v.period == 0
            and v.attrs() == dict(person=p, place=site, food=food)
        )
        clean = bool(w and not w.weather and not w.period and w.attrs() == dict(person=p, place=site))
        _, answer = hear(bank, s, ask, 73123, 2)
        recall = bool(answer and answer.sources == (1,) and food in answer.text)
        records.append(
            dict(
                story=story,
                ask=ask,
                answer=answer.text if answer else "",
                write=valid,
                query=clean,
                recall=recall,
                both=valid and clean and recall,
                seen=any(signature(t) in seen for t in (story, ask)),
            )
        )
    return dict(
        n=len(records),
        counts={k: sum(x[k] for x in records) for k in ("write", "query", "recall", "both", "seen")},
        records=records,
    )


def run(seed, tag):
    torch.set_num_threads(1)
    dst = ROOT / "results" / ("occasion_link_" + tag + ".json")
    if dst.exists():
        raise FileExistsError(dst)
    bank = load()
    base = OccasionBank.load(ASPECT)
    base.pivot = Pivot.load()
    info = dict(
        seed=seed,
        source=digest(Path(__file__)),
        scope="Public regression plus generated name/weather contrasts. Seen counts normalized inputs for episode readers and pivot with ledgers, not all auxiliary tasks. Structural score uses the literal reader without conversational focus or categories. All probes are development diagnostics.",
        models={k: digest(ROOT / "adapters" / (v + ".pt")) for k, v in NAMES.items()},
    )
    seen = set()
    for name in (NAMES["pivot"], NAMES["occasions"], NAMES["occasion_clause"]):
        seen.update(restore(name)["examples"])
    hint = bank.hint
    rows = []
    for label, events, q, goal in CASES:
        record = dict(case=label, question=q, expected=goal)
        for name, mode in (("without", None), ("with", hint)):
            bank.hint = mode
            record[name] = test(bank, events, q, goal)
        rows.append(record)
    info["concept"] = dict(
        n=len(rows),
        counts={k: sum(v[k]["correct"] for v in rows) for k in ("without", "with")},
        records=rows,
    )
    print("concept", info["concept"]["counts"], flush=True)
    info["names"] = {}
    info["structural"] = {}
    scenarios = tuple(cases(seed))
    info["structural_overlap"] = sum(
        signature(s) in seen for c in scenarios for _, s in (*c["events"], *c["questions"])
    )
    for name, model in (("previous", base), ("candidate", bank)):
        info["names"][name] = investigate(model, seed, seen)
        print("names", name, info["names"][name]["counts"], flush=True)
        # The current conversational setting uses a higher threshold than
        # the bare reader audit. Use the original protocol on both.
        model.hint = None
        acc = metrics(model, scenarios, "walk", 0.65)
        info["structural"][name] = dict(total=acc["total"], family=acc["by_family"])
        print("literal", name, acc["total"], flush=True)
    with dst.open("x", encoding="utf8") as out:
        out.write(json.dumps(info, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=3472510)
    p.add_argument("--tag", required=True)
    run(**vars(p.parse_args()))
