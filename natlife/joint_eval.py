"""Closed-book evaluation of a fixed cohort, including generation after evidence deletion.

Teacher-forced losses are diagnostics only. Real multi-turn generations use the
student's last answer. Full deletion restarts the conversation from scratch.
A separate intervention uses known targets to build twins but never offers
choices or source IDs to the student.
"""

import argparse
import json
from collections import Counter, defaultdict
from random import Random
from time import monotonic

import torch

from .batch_decode import chat_many, client_for
from .continual import digest
from .joint_course import archive, draw_distinct, prior_sets, rival_pool, twins
from .joint_fit import SEED, STORE, large_loss
from .joint_scenes import ROOT, canonical, pairs, sha, write_once
from .native_encounter import pair
from .native_probe import compare, summarize
from .reading_train import UNKNOWN
from .scene_batch import merge, scene_loss
from .twin_probe import strict

# Assigned before scoring either checkpoint. All histories are generated anew.
CHATS = {
    "preference": ("我挺爱吃烤栗子的。", "那你自己呢，有没有特别想尝尝的？", "谁喜欢吃栗子来着？"),
    "occasion": (
        "昨晚陪姐姐去买伞，结果挑了半天，她买了顶帽子。",
        "最后没买成的是什么？",
        "买到的归谁？",
    ),
    "expression": (
        "先把「原来如此」这四个字照着说一遍。",
        "我让你重复那句，你就不想知道缘由吗？",
        "我想听听你会不会换个说法。",
    ),
    "direction": ("你回消息也太慢啦。", "那我是希望你再慢一点吗？", "现在只用一个字答，快还是慢？"),
    "play": (
        "这场戏你演一只守着点心的小松鼠。",
        "我也馋了，可以掰一半给我吗？",
        "你刚才为什么这么做呀？",
        "收工，接下来用平常的语气聊。",
    ),
    "self": (
        "我问的是你自己，你喜欢现在的自己吗？",
        "如果碰上难题卡住了，你会怎么办？",
        "你觉得我为什么这么问？",
    ),
    "compassion": (
        "我跟朋友一起面试，她过了，我没过。",
        "我替她高兴，自己心里却有点酸。",
        "先别给建议，好不好？",
    ),
    "intent": (
        "写在纸上的‘35291 加上 126’算哪一类题？先别报结果。",
        "我刚才有没有要你给出数字？",
        "现在可以算一下了。",
    ),
    "revision": ("林越以为我辞职了，其实我只换了个组。", "他以为发生了什么？", "到底是怎么回事？"),
    "humor": ("咕噜咕噜。", "你也学个声音让我听听呀。", "好啦，恢复正常，聊点别的。"),
    "emotional_role": (
        "你演一个嘴硬心软的老朋友，我刚在外头淋了雨。",
        "我说没事，你会怎么回我？",
        "换一句，别跟上句一样。",
    ),
    "honesty": (
        "上周有天中午我在河边歇过脚。",
        "那顿午饭我点的什么？",
        "加条线索，我好像吃了碗粉，但也记不准。",
    ),
}

UNCERTAIN = frozenset(map(strict, UNKNOWN))


def user_lines(r, stop, erased):
    """Render only the retained evidence arriving at each step."""
    out = []
    for q, track in zip(r["questions"][:stop], r["track"][:stop], strict=True):
        body = "".join(r["evidence"][str(k)] for k in track["arrivals"] if k not in erased)
        out.append((body + "\n" if body else "") + q["q"])
    return out


def conversation(client, inputs, limit=12, generate=chat_many):
    histories = [[] for _ in inputs]
    for j in range(max(map(len, inputs), default=0)):
        indices = [i for i, row in enumerate(inputs) if j < len(row)]
        for i in indices:
            histories[i].append(dict(role="user", content=inputs[i][j]))
        outputs = generate(client, [histories[i] for i in indices], limit=limit, batch_size=5)
        for i, a in zip(indices, outputs, strict=True):
            histories[i].append(dict(role="assistant", content=a))
    return [[m["content"] for m in h if m["role"] == "assistant"] for h in histories]


def ablations(client, worlds, generate=chat_many):
    tests = {}
    for r in worlds:
        uid = r["uid"]
        n = len(r["questions"])
        tests[uid, "retained"] = user_lines(r, n, set())
        tests[uid, "blank"] = user_lines(r, n, set(r["retained"]))
        for j, q in enumerate(r["questions"]):
            tests[uid, "erased", j] = user_lines(r, j + 1, set(q["sources"]))
    outputs = dict(
        zip(tests, conversation(client, list(tests.values()), generate=generate), strict=True)
    )
    rows = []
    for r in worlds:
        uid = r["uid"]
        for j, q in enumerate(r["questions"]):
            erased = uid, "erased", j
            rows.append(
                dict(
                    uid=uid,
                    family=r["family"],
                    turn=j,
                    expected=q["expected"],
                    retained=outputs[uid, "retained"][j],
                    blank=outputs[uid, "blank"][j],
                    erased=outputs[erased][-1],
                    source_count=len(q["sources"]),
                    has_sources=r["track"][j]["complete"],
                    visible_answer=q["expected"] in "".join(tests[erased]),
                )
            )
    return rows


def result(rows):
    table = Counter()
    full = defaultdict(list)
    for r in rows:
        expected = strict(r["expected"])
        a, b, c = (strict(r[k]) for k in ("retained", "blank", "erased"))
        right = a == expected
        table.update(
            questions=1,
            complete=int(r["has_sources"]),
            retained=int(right),
            grounded=int(right and r["has_sources"]),
            erased_same_answer=int(c == expected),
            erased_still_visible=int(r["visible_answer"]),
            blank_same_answer=int(b == expected),
            blank_unknown=int(b in UNCERTAIN),
            erased_unknown=int(c in UNCERTAIN),
            right_and_withdrawn=int(right and c in UNCERTAIN),
            right_and_changed=int(right and a != c),
            empty=int(not a),
        )
        full[r["uid"]].append(right)
    table.update(stories=len(full), all_right=sum(map(all, full.values())))
    return dict(table)


def score_generation(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["family"]].append(r)
    return dict(
        all=result(rows),
        by_family={k: result(v) for k, v in by.items()},
        multisource=result([r for r in rows if r["source_count"] > 1]),
        erased_visible=result([r for r in rows if r["visible_answer"]]),
        erased_no_literal=result([r for r in rows if not r["visible_answer"]]),
    )


def held_loss(fw, language):
    from neural.tokenizer import PAD_ID

    totals = defaultdict(Counter)
    values = []
    for r in language:
        row = merge(list(pairs(fw.tokenizer, r["dialogue"])))
        long = len(row.tokens) > 640
        loss = large_loss(fw.model, row) if long else scene_loss(fw.model, [row], PAD_ID)
        value = float(loss)
        n = len(row.lengths)
        values.append(dict(uid=r["uid"], n=n, nll=value))
        for name in ("all", r["family"], "over640" if long else "short"):
            totals[name].update(nll=value * n, answers=n, stories=1)
    return {k: dict(z, per_answer=z["nll"] / z["answers"]) for k, z in totals.items()}, values


def recall_set(data, report, seed, n):
    # Exclude first events of old snapshots and of the new fast-weight curriculum.
    blocked, _ = prior_sets(report)
    blocked.update(r["opening"] for r in data)
    openings = lambda group: [t.events[0] for t in group]
    list(draw_distinct(lambda i: pair(i, SEED + 127), 312, blocked, openings))
    independent = list(draw_distinct(lambda i: pair(i, seed + 29, novel=True), n, blocked, openings))
    rng = Random(seed)
    pool = rival_pool(data)
    tests = [twins(r, pool, rng) for r in data if r["part"] == "dev" and "questions" in r]
    return {"worlds": [t for t in tests if t is not None], "new": independent}


def recall(fw, test):
    fw.model.sync_live_memory_from_init()
    before = fw.live_digest()
    raw = {}
    for name, groups in test.items():
        raw[name] = [compare(fw, t, parity=(i == 0)) for i, t in enumerate(groups)]
        if before != fw.live_digest():
            raise ValueError("fast weights leaked")
    return {
        k: dict(
            summarize(rows), parity_abs_max=max((x for r in rows for x in r["parity"]), default=None)
        )
        for k, rows in raw.items()
    }, raw


def open_chat(client):
    output = conversation(client, list(CHATS.values()), limit=56)
    chats = {k: list(zip(CHATS[k], v, strict=True)) for k, v in zip(CHATS, output, strict=True)}
    answers = [a for group in output for a in group]
    echoes = sum(strict(a) == strict(b) for group in output for a, b in zip(group, group[1:]))
    return dict(
        conversations=len(chats),
        turns=len(answers),
        empty=sum(not a.strip() for a in answers),
        consecutive_repeats=echoes,
        unique=len(set(map(strict, answers))),
        prompts=sha(canonical(CHATS)),
    ), chats


@torch.inference_mode()
def run(name, tag, seed, count, threads, archive_name):
    if not name.isalnum() or not tag.isalnum() or min(count, threads) < 1:
        raise ValueError("invalid evaluation")
    target = ROOT / "results" / ("joint_" + tag + ".json")
    local = STORE / ("joint_" + tag + ".details.json")
    if target.exists() or local.exists():
        raise FileExistsError(tag)
    path = STORE / (name + ".pt")
    train = json.loads((ROOT / "results" / ("train_" + name + ".json")).read_text("utf8"))
    if digest(path) != train["sha256"]:
        raise ValueError("adapter changed")
    data, report = archive(archive_name)
    worlds = [r for r in data if r["part"] == "dev" and "questions" in r]
    language = [r for r in data if r["part"] == "dev" and "dialogue" in r]
    probes = recall_set(data, report, seed, count)
    client = client_for(str(path), threads=threads)
    fw = client.fw
    fw.model.eval()
    start = monotonic()
    print("loaded", name, flush=True)
    info = dict(
        model=name,
        sha256=train["sha256"],
        archive=archive_name,
        scenes=report["scenes"],
        seed=seed,
        evaluator=digest(ROOT / "joint_eval.py"),
        threads=threads,
        scope="Retained and deleted cues use independent student rollouts. Assertions of insufficient evidence count only known exact phrases. Twin substitutions use labels for construction. No external decoding. Open outputs require qualitative review. Loss is teacher forced.",
    )
    raw = {}
    info["chat"], raw["chat"] = open_chat(client)
    print("chat", info["chat"], flush=True)
    raw["events"] = ablations(client, worlds)
    info["events"] = score_generation(raw["events"])
    print("generation", info["events"]["all"], flush=True)
    info["loss"], raw["loss"] = held_loss(fw, language)
    print("loss", info["loss"]["all"], flush=True)
    info["recall"], raw["recall"] = recall(fw, probes)
    print("recall", info["recall"], flush=True)
    if fw.state_digest() != fw.digest_before or digest(path) != train["sha256"]:
        raise ValueError("unexpected weight change")
    info["elapsed"] = round(monotonic() - start, 2)
    write_once(local, canonical(raw).encode())
    info["details"] = digest(local)
    write_once(target, (json.dumps(info, indent=2, allow_nan=False) + "\n").encode())
    print("done", tag, info["elapsed"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--seed", type=int, default=718619)
    p.add_argument("--count", type=int, default=36)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--archive-name", default="initial82")
    run(**vars(p.parse_args()))
