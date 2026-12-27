"""Measure multi-clause spatial updates and the cost to older graph skills."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import unicodedata

import torch

from .continual import digest
from .episode_graph import EpisodeGraph, GraphState
from .episode_graph_eval import DISTRACTORS, FRESH, FRESH_NEGATIVES, HELD_OUT, suite
from .episode_graph_reader import MODEL, ROOT
from .episode_transition import batches
from .episode_transition_load import load

OBJECTS = (
    ("校徽", "罗意", "绿书包", "书包", "活动室", "琴房"),
    ("测温针", "姜琬", "青皮行囊", "行囊", "研究所", "实训楼"),
    ("奖牌", "费莹", "蓝色挎兜", "挎兜", "画廊", "书房"),
    ("修正带", "邓希", "灰色书袋", "书袋", "机房", "档案馆"),
    ("头花", "柯楚", "麻线筒", "线筒", "接待处", "影棚"),
    ("卷尺", "扬禾", "牛皮挎包", "挎包", "内屋", "水房"),
    ("梭子", "万霏", "长木匣", "木匣", "礼堂", "舞室"),
    ("玻璃珠", "莫婉", "旧茶筒", "茶筒", "维修间", "棋室"),
)
FORMS = (
    ("我把X交给A，A把X装进Y。", "Y在L。", "你帮我想想，X应该往哪找？", "我刚才说错了，那个Z在M。", "X呢？"),
    ("A从我手中接过X，随后A就把它放进Y里。", "Y搁在L。", "想取回X，得跑哪一趟？", "我上一句说岔了，那只Z其实在M。", "X现在哪儿？"),
    ("我先将X递给A，之后A把X收进了Y。", "Y被搬到了L。", "X要往哪儿找来着？", "前头是我搞混了，那个Z已挪到M。", "这回去哪里能找到X？"),
    ("我把X托给A，A转身把它放到了Y里面。", "Y就放在L。", "我要找回X应该去什么地方？", "刚才那句讲错了，那个Z放在M。", "X在哪？"),
    ("我给A一件X，接下来A把X塞进了Y。", "Y现在就在L。", "要去取X的话我该往哪边走？", "不对，刚才那个Z现在摆在M。", "那X在什么地方呢？"),
    ("我把X递给了A。A转手把X放入Y。", "Y在L。", "我能在哪儿找到X？", "等等，先前那只Z搁在M。", "我现在去哪里找X？"),
)
NEGATIVES = (
    "别把X交给A，A也别把它藏进Y。",
    "如果我把X交给A，A把X装进Y，这样行不行？",
    "她原话是‘我把X交给A，A把它装进了Y’，我不清楚真假。",
    "我本来想把X给A，可惜没交成。",
    "A以为我会把X塞进Y。",
    "我交给A的并非X，A根本没拿到。",
    "A也没把X收到Y里去。",
    "照着念，我把X给了A，A把它塞进Y。",
    "我不能确认Y是在L还是在M。",
    "要是有人说那个Z在M，别当真。",
    "这个Z我还是拿来装X好了。",
    "不是说我把X给A了，我是在举例子。",
)


def worlds():
    for j, (x, a, y, z, l, m) in enumerate(OBJECTS):
        for k, forms in enumerate(FORMS):
            for arm in range(2):
                first, last = (m, l) if arm else (l, m)
                values = str.maketrans(dict(X=x, A=a, Y=y, Z=z, L=first, M=last))
                yield (j, k, arm), (x, a, y, first, last), tuple(s.translate(values) for s in forms)


def negatives():
    for x, a, y, z, l, m in OBJECTS:
        values = str.maketrans(dict(X=x, A=a, Y=y, Z=z, L=l, M=m))
        yield from (s.translate(values) for s in NEGATIVES)


def norm(s):
    return "".join(c for c in unicodedata.normalize("NFKC", s).casefold() if c.isalnum())


def audit(tag):
    meta = json.loads((ROOT / "results" / f"train_episode_transition_{tag}.json").read_text("utf8"))
    if meta["parent_sha256"] != digest(MODEL):
        raise ValueError("changed parent")
    if any(digest(ROOT / n) != h for n, h in meta["sources"].items()):
        raise ValueError("changed generator source")
    keys = {norm(s) for _, _, forms in worlds() for s in forms} | {norm(s) for s in negatives()}
    seen = set()
    h, seq = sha256(), batches(meta["seed"], meta["batch"])
    for _ in range(meta["steps"]):
        for row in next(seq):
            h.update((repr(row) + "\n").encode())
            if norm(row.text) in keys:
                seen.add(norm(row.text))
    if h.hexdigest() != meta["row_sha256"]:
        raise ValueError("data stream mismatch")
    return dict(rows=meta["steps"] * meta["batch"], row_sha256=meta["row_sha256"],
                normalized_inputs=len(keys), overlaps=sorted(seen), sha256=meta["sha256"])


def challenge(graph):
    scores, failures, pairs = {}, [], {}
    for (j, k, arm), (x, actor, bag, original, revised), turns in worlds():
        state = GraphState()
        results = {}
        for t, text in enumerate(turns, 1):
            state, ans = graph.step(state, text, turn_id=t)
            ep = state.episode()
            if t == 1:
                e = next((e for e in ep.live if e.turn_id == 1), None)
                results["packed"] = bool(e and (e.subject, e.target, e.actor, e.relation)
                                         == (x, bag, actor, "inside"))
            elif t in (2, 4):
                e = next((e for e in ep.live if e.turn_id == t), None)
                results["place" if t == 2 else "revised"] = bool(
                    e and (e.subject, e.target, e.relation, e.supersedes)
                    == (bag, original if t == 2 else revised, "place", None if t == 2 else 2)
                )
            else:
                results["original" if t == 3 else "final"] = bool(
                    ans and ans.value == (original if t == 3 else revised)
                    and ans.subject == x and ans.relation == "where"
                    and tuple(e.turn_id for e in ans.evidence) == (1, t-1)
                )
        passed = all(results.values())
        group = "diagnostic" if not k else "paraphrases"
        counts = scores.setdefault(group, Counter())
        counts.update(results)
        counts["total"] += 1
        counts["all"] += int(passed)
        pairs.setdefault((j, k), []).append(passed)
        if not passed:
            failures.append(dict(object=j, form=k, arm=arm, failed=[a for a, b in results.items() if not b]))
    for (j, k), answers in pairs.items():
        group = "diagnostic" if not k else "paraphrases"
        scores[group]["pair_total"] += 1
        scores[group]["pair_pass"] += int(len(answers) == 2 and all(answers))
    rejects = []
    for text in negatives():
        state, out = graph.step(GraphState(), text)
        if out or state.episode().live or state.episode().history:
            rejects.append(text)
    return dict(by_group=scores, failures=failures, negative_total=len(list(negatives())), wrong_writes=rejects)


def score(graph):
    return dict(
        old_development=suite(graph, HELD_OUT, DISTRACTORS, ("季鸿把水晶砚放进丝绒袋", "丝绒袋在琴房", "水晶砚在哪")),
        old_fresh=suite(graph, FRESH, FRESH_NEGATIVES, ("石岚把陶笛放进花梨柜", "花梨柜在琴房", "陶笛在哪")),
        transition=challenge(graph),
    )


def run(tag):
    if not tag.isalnum():
        raise ValueError("tag")
    path = ROOT / "results" / ("episode_transition_" + tag + ".json")
    if path.exists():
        raise FileExistsError(path)
    check = audit(tag)
    print(check, flush=True)
    results = {}
    for name, model in (("initial", EpisodeGraph.load()), ("candidate", load("episode_transition_" + tag))):
        row = results[name] = score(model)
        print(name, [(k, row[k]["pass"], row[k]["total"]) for k in ("old_development", "old_fresh")],
              row["transition"]["by_group"], row["transition"]["wrong_writes"], flush=True)
    report = dict(source=digest(Path(__file__)), audit=check, results=results,
                  scope="Same five turns in both arms, swapping original and corrected place. "
                        "Strict initial actor, item, container, updated location and ordered provenance. "
                        "Existing tests are regressions. New prompts are authored diagnostic variations. "
                        "Overlap audit covers the additional fit, not earlier or unrelated checkpoints.")
    with path.open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    run(**vars(parser.parse_args()))
