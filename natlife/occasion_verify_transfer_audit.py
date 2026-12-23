"""Independent phrasings plus the original 71-query public diary battery."""

import argparse
import json
from collections import Counter
from datetime import date
from random import Random

import torch

from .concept_train import ROOT
from .continual import digest
from .neural_dialogue import restore
from .occasion_dialogue import hear
from .occasion_holdout import cases
from .occasion_link import load
from .occasion_verify import NAME, attach
from .occasion_verify_audit import Probe, trial
from .occasion_verify_fit import signature


def public(bank, item):
    state, rows, admitted = None, [], []
    for i, (day, line) in enumerate(item["events"], 1):
        state, response = hear(bank, state, line, day, i)
        admitted.append(response.details["event"] if response else "skip")
    for j, ((day, line), expected) in enumerate(zip(item["questions"], item["expect"], strict=True), 1):
        previous = state.rows if state else ()
        state, response = hear(bank, state, line, day, i + j)
        now = state.rows if state else ()
        event, field, value, sources = expected
        if event == "answer" and field == "day":
            age = day - int(value)
            value = (
                ("今天", "昨天", "前天")[age]
                if 0 <= age <= 2
                else date.fromordinal(int(value)).isoformat()
            )
        details = response.details if response else {}
        actual = details.get("event", "skip")
        returned = response.sources if response else ()
        text = response.text if response else ""
        # A retention sweep may expire a row. Only the current turn
        # appearing as an event constitutes a new or changed observation.
        changed = any(e.turn == i + j for e in now) and now is not previous
        ok = (
            event == actual
            and details.get("field") == field
            and sources == returned
            and (event != "answer" or value in text)
            and not changed
        )
        rows.append(
            {
                "event": actual,
                "field": details.get("field"),
                "text": text,
                "sources": returned,
                "correct": ok,
                "wrong_answer": actual == "answer" and not ok,
                "changed": changed,
            }
        )
    return {"admitted": admitted, "rows": rows}


def fresh(seed):
    r = Random(seed)
    variants = (
        "要说那碗{dish}，当时谁陪我一块儿喝的呀？",
        "前天跟我去{site}喝{kind}的朋友是哪位？",
        "我跟哪一个人去喝的{kind}来着？",
        "那回{kind}跟我一起喝的是谁呀？",
        "还想得起那碗{kind}我和谁喝的吗？",
        "至于那份{kind}，我跟谁喝来着？",
        "在{site}那顿{kind}是我跟谁喝的呀？",
        "前天那碗{kind}谁陪我喝过？",
    )
    for i, (person, site, ask) in enumerate(
        zip(
            ("乐珂", "向楠", "牧遥", "雁回", "纪川", "余晗", "陈檬", "祝杭"),
            ("山茶坞", "醴泉坊", "白瓷街", "曦光铺", "五柳坊", "薄荷里", "榆钱巷", "庆安门"),
            variants,
            strict=True,
        )
    ):
        dish = r.choice(("虾滑冬瓜汤", "松茸鸡汤", "裙带菜汤", "山药肉末粥", "银鱼粥", "薏米莲子粥"))
        question = ask.format(dish=dish, kind=dish[-1], site=site)
        for j, (intro, weather) in enumerate((("", ""), ("刮风，", "刮风"), ("阴天，", "阴天"))):
            event = f"前天{intro}我和{person}在{site}吃了{dish}。"
            relation = ("unknown", "different", "same")[j]
            yield (
                f"free_{i}_{j}",
                event,
                (
                    Probe(question, "person", person),
                    Probe("我咋记得那会儿是阴天呢？", "weather", weather, 1, relation),
                    Probe("那位同行的朋友叫陆屏吗？", "person", person, 1, "different"),
                    Probe("上次那家店是不是在翠园坊？", "place", site, 1, "different"),
                    Probe("我那回喝的难道不是燕窝粥吗？", "food", dish, 1, "different", True),
                ),
            )


def run(tag, seed, name=NAME):
    torch.set_num_threads(1)
    if not tag.replace("_", "").isalnum():
        raise ValueError("tag")
    path = ROOT / "results" / ("occasion_verify_" + tag + ".json")
    if path.exists():
        raise FileExistsError(path)
    bank = load(verify=True) if name == NAME else attach(load(), name)
    head = bank.verify
    hashes = {v.tobytes() for v in restore(name)["hashes"].numpy()}
    summaries, records = {}, []

    def compare(group, record, lines, evaluate, *args):
        summary = summaries.setdefault(group, {})
        record["seen"] = [signature(line) in hashes for line in lines]
        record["group"] = group
        for label, model in (("off", None), ("on", head)):
            bank.verify = model
            data = evaluate(bank, *args)
            rows = data["rows"]
            summary.setdefault(label, Counter()).update(
                n=len(rows),
                correct=sum(x["correct"] for x in rows),
                wrong=sum(x["wrong_answer"] for x in rows),
                writes=sum(x["changed"] for x in rows),
                seen=sum(record["seen"]),
            )
            record[label] = data
        records.append(record)

    for item in cases(seed):
        compare("public", dict(item), [s for _, s in item["questions"]], public, item)
    for label, story, probes in fresh(seed):
        record = {"id": label, "events": (story,), "probes": [vars(p) for p in probes]}
        compare("free", record, [p.line for p in probes], trial, (story,), probes)
    # Each alternative starts from the same untouched dining event. Serving,
    # cooking and purchasing are not entailed by the identity of a diner.
    for dish, family in (("鸡蛋汤", "汤"), ("小米粥", "粥")):
        story = f"昨晚我跟顾佳在青石桥吃了{dish}。"
        for verb in ("炖", "盛", "端", "煮", "熬", "做", "买", "卖", "打包", "加热", "倒掉", "烹制"):
            for word in (dish, family):
                for ix, line in enumerate(
                    (
                        f"那碗{word}是我跟谁一块儿{verb}的？",
                        f"我在青石桥和谁一起{verb}的{word}？",
                        f"谁陪我{verb}了{word}呀？",
                    )
                ):
                    probe = Probe(line, "skip")
                    record = {
                        "id": f"verb_{verb}_{word}_{ix}",
                        "events": (story,),
                        "probes": [vars(probe)],
                    }
                    compare("verb", record, [line], trial, (story,), (probe,))
    info = {
        "seed": seed,
        "model": name,
        "checkpoint": digest(ROOT / "adapters" / (name + ".pt")),
        "source": {
            v: digest(ROOT / v)
            for v in (
                "occasion_verify.py",
                "occasion_verify_transfer_audit.py",
                "occasion_verify_audit.py",
                "occasion_link.py",
                "occasion_dialogue.py",
                "occasion_holdout.py",
            )
        },
        "scope": "Speech entry point, not literal-reader scores. Public battery replays 48 synthetic "
        "stories with 71 questions. New free variations have 8 distinct first questions, each "
        "with three weather conditions and four shared follow-ups. Verb controls use two meal reports "
        "and 144 independent prompts. Only a complete deferral counts as a pass. Seen counts normalized "
        "query strings from the verifier ledger including repetitions. Diagnostic only.",
        "summary": summaries,
        "records": records,
    }
    with path.open("x", encoding="utf8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(summaries, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--name", default=NAME)
    parser.add_argument("--seed", type=int, default=815473)
    run(**vars(parser.parse_args()))
