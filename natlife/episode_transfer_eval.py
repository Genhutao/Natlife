"""Regression and additional paired tests after learning scope and pointer contrasts."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import torch

from .continual import digest
from .episode_graph import GraphState
from .episode_graph_reader import MODEL, ROOT
from .episode_transfer_fit import batches
from .episode_transition_eval import audit as audit_parent, negatives, norm, score, worlds
from .episode_transition_load import load

ITEMS = (
    ("胸牌", "常凝", "黄绒手包", "手包", "换衣间", "东楼"),
    ("发绳", "严雯", "绿色箱子", "箱子", "化妆间", "舞台"),
    ("刺绣", "吴莹", "竹编箩筐", "箩筐", "剧院", "礼堂"),
    ("吊坠", "戴可", "青布口袋", "口袋", "临街铺子", "钟表店"),
    ("手模", "安洵", "银白背袋", "背袋", "值班室", "饭堂"),
    ("香囊", "苏蔚", "藤条包", "条包", "艺术馆", "幕布后"),
)
PATTERNS = (
    ("我将X交给A，A把X塞进了Y。", "Y就在L。", "想找X，得上哪儿去？", "我说错了，那个Z其实在M。", "那X呢？"),
    ("A接过我递过去的X，当下就把它藏在了Y里。", "Y被挪去了L。", "X究竟应该上哪找？", "才记起来，那只Z早就被放在M了。", "要去拿X，该到什么地方去？"),
    ("我把X递过去，A接过来把X装进了Y里。", "Y搁在L。", "想把X拿回来，我得往哪儿跑？", "等等，我刚说反了，那只Z是在M。", "这回X到哪儿了呀？"),
)
FALSE_REPORTS = (
    "照读一遍这段话，我将X交到A手里，A把它塞进了Y。",
    "我好像听到谁说Y在M，没亲眼见。",
    "“我把X交给A，A把它装进Y”这一句给我翻成外语。",
    "你这是在假设X装在Y里，对吗？",
    "谁教你说X被A塞进了Y的？",
    "要是真有人把X放进Y，我就去找A。",
    "我们排练一下：A将X装进Y。",
    "别忘了问问A，X是不是在Y里。",
)


def prompts():
    for n, (x, a, y, z, l, m) in enumerate(ITEMS):
        for j, forms in enumerate(PATTERNS):
            for arm in range(2):
                here, there = (m, l) if arm else (l, m)
                table = str.maketrans(dict(X=x, A=a, Y=y, Z=z, L=here, M=there))
                yield (n, j, arm), (x, a, y, here, there), tuple(s.translate(table) for s in forms), tuple(
                    s.translate(table) for s in FALSE_REPORTS
                )


def additional(graph):
    total, pairs, failures, mistakes = Counter(), {}, [], []
    for (i, j, arm), (x, a, y, here, there), lines, material in prompts():
        state = GraphState()
        checks = {}
        for turn, text in enumerate(lines, 1):
            state, ans = graph.step(state, text, turn_id=turn)
            path = state.episode().path(x)
            if turn == 1:
                checks["actor_and_bag"] = bool(
                    path and path[0].relation == "inside" and path[0].actor == a and path[0].target == y)
            elif turn in (2, 4):
                checks["place" if turn == 2 else "move"] = bool(
                    len(path) == 2 and path[-1].subject == y and path[-1].target == (here if turn == 2 else there)
                    and path[-1].turn_id == turn and path[-1].supersedes == (2 if turn == 4 else None)
                )
            else:
                checks["query" if turn == 3 else "requery"] = bool(
                    ans and ans.subject == x and ans.relation == "where"
                    and ans.value == (here if turn == 3 else there)
                    and tuple(e.turn_id for e in ans.evidence) == (1, turn-1))
        good = all(checks.values())
        if not good:
            failures.append([i, j, arm, [key for key, value in checks.items() if not value]])
        total.update(checks)
        total["complete"] += int(good)
        total["total"] += 1
        pairs.setdefault((i, j), []).append(good)
        if not j:
            for t in material:
                original = state.episode()
                mutated, answer = graph.step(state, t)
                new = mutated.episode()
                total["non_assertions"] += 1
                if answer or original.live != new.live or original.history != new.history:
                    mistakes.append(t)
    total["both"] = sum(len(rows) == 2 and all(rows) for rows in pairs.values())
    total["pairs"] = len(pairs)
    return dict(counts=total, failures=failures, material_errors=mistakes)


def audit(tag):
    m = json.loads((ROOT / "results" / f"train_episode_transition_{tag}.json").read_text("utf8"))
    parent = audit_parent("a")
    if m["parent_sha256"] != parent["sha256"] or m["replay_sha256"] != digest(MODEL):
        raise ValueError("different parent")
    if any(digest(ROOT / k) != v for k, v in m["sources"].items()):
        raise ValueError("changed inputs")
    keys = {norm(s) for _, _, forms in worlds() for s in forms} | {norm(s) for s in negatives()}
    other = {norm(s) for _, _, forms, material in prompts() for s in (*forms, *material)}
    extra, hits = set(), set()
    from .episode_transition import batches as old_batches
    a = json.loads((ROOT / "results" / "train_episode_transition_a.json").read_text("utf8"))
    for cfg, make in ((m, batches), (a, old_batches)):
        seq, h = make(cfg["seed"], cfg["batch"]), sha256()
        for _ in range(cfg["steps"]):
            for row in next(seq):
                h.update((repr(row) + "\n").encode())
                k = norm(row.text)
                if k in keys:
                    hits.add(k)
                if k in other:
                    extra.add(k)
        if h.hexdigest() != cfg["row_sha256"]:
            raise ValueError("changed replay")
    return dict(sha256=m["sha256"], parent=parent, rows=m["steps"]*m["batch"], row_sha256=m["row_sha256"],
                diagnostic_overlap=sorted(hits), additional_overlap=sorted(extra),
                normalized_diagnostic=len(keys), normalized_additional=len(other))


def run(tag):
    if not tag.isalnum():
        raise ValueError("tag")
    dst = ROOT / "results" / f"episode_transfer_{tag}.json"
    if dst.exists():
        raise FileExistsError(dst)
    check = audit(tag)
    print(check, flush=True)
    results = {}
    for label in ("a", tag):
        graph = load("episode_transition_" + label)
        result = score(graph)
        result["additional"] = additional(graph)
        results[label] = result
        print(label, [(result[k]["pass"], result[k]["total"]) for k in ("old_development", "old_fresh")],
              result["transition"]["by_group"], len(result["transition"]["wrong_writes"]),
              result["additional"]["counts"], len(result["additional"]["material_errors"]), flush=True)
    with dst.open("x", encoding="utf8") as f:
        json.dump(dict(audit=check, results=results, source=digest(Path(__file__)),
                       scoring=digest(ROOT / "episode_transition_eval.py"),
                       scope="Development after transfer, including new surface forms not seen in either additional fit. "
                             "Normalized overlap check excludes the historical foundational reader. "
                             "One final edge per utterance, with exact actor and ordered proof at both queries."),
                  f, indent=2, ensure_ascii=False)
        f.write("\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    run(**vars(p.parse_args()))
