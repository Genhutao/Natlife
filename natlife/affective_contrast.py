"""Branch the same message from independent affect histories and compare the actual replies.

No training imports or prior checkpoint selection. These are development
controls for causal behavior, independent of the short authored dialogues.
"""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import torch

from .affective_memory import AffectiveMemory
from .concept_train import ROOT
from .continual import digest

# Each row is deliberately usable in either a first-person or quoted report.
STATES = (
    ("sad", "心里头很不是滋味，好难过。"),
    ("hurt", "被误解之后真的好委屈。"),
    ("angry", "气得差点在群里发火。"),
    ("nervous", "想到快要开场就特紧张。"),
    ("worried", "担心得整晚翻来覆去。"),
    ("afraid", "一想到走那条小路就害怕。"),
    ("lonely", "想说句话连个人都找不到，很孤独。"),
    ("happy", "太高兴啦，终于等到这天了。"),
    ("relieved", "总算等到消息，松了一大口气。"),
    ("tired", "连着上班，实在太累了。"),
    ("calm", "现在心里还挺平静的。"),
)
MODE = ("你听着就行，先不忙给建议。", "我说完啦，给我出点主意行不？")
ME = "请复述一下我刚才的心情。"
PEER = "说说先前提到的那个人什么感受。"
BOTH = "我俩现在的心情是一回事吗？"


def examples():
    for i, (mood, line) in enumerate(STATES):
        alt, second = STATES[(i + 3) % len(STATES)]
        a = "我" + line
        b = "我" + second
        c = "小吴跟我说：“我" + line + "”"
        d = "小吴跟我说：“我" + second + "”"
        yield "user", mood, (a,), ME, "ask_self", mood, "unknown", (1,)
        yield "quoted", mood, (c,), ME, "clarify", "unknown", mood, ()
        yield "peer", mood, (c,), PEER, "ask_other", "unknown", mood, (1,)
        yield "compare", mood, (a, d), BOTH, "compare", mood, alt, (1, 2)
        yield "flip", mood, (c, b), BOTH, "compare", alt, mood, (1, 2)
        yield "denied", mood, (a, "刚才那条说错了，" + b), ME, "ask_self", alt, "unknown", (2,)
        yield "day", mood, (a, None), ME, "clarify", "unknown", "unknown", ()
        yield "topic", mood, (a, "这些情绪先不说了，聊点别的。"), ME, "clarify", "unknown", "unknown", ()
        yield "reopen", mood, (a, MODE[0]), MODE[1], "advice", mood, "unknown", (1,)
        yield "standalone", mood, (), a, "empathize", mood, "unknown", (1,)
        yield "keep_listening", mood, (MODE[0],), a, "listen", mood, "unknown", (1, 2)


def run():
    torch.set_num_threads(1)
    name = "n1_affective_v2"
    network = AffectiveMemory.load(name)
    groups = {}
    paired = {}
    samples = []
    total = Counter()
    registered = set()
    for ancestor in ("n1_affective", name):
        path = ROOT / "adapters" / (ancestor + ".examples")
        meta = json.loads(
            (ROOT / "results" / ("affective_train_" + ancestor + ".json")).read_text(encoding="utf8")
        )
        if digest(path) != meta["ledger"]:
            raise ValueError("example hash mismatch")
        data = path.read_bytes()
        registered.update(data[i : i + 32] for i in range(0, len(data), 32))
    material = set()
    for group, mood, lines, q, act, me, other, sources in examples():
        stats = groups.setdefault(group, Counter())
        rows = {}
        material.update(s for s in (*lines, q) if s)
        for ablate in ("", "history", "time", "preference", "speaker"):
            state = None
            turn = day = 1
            for text in lines:
                if text is None:
                    day += 1
                    continue
                state, _ = network.step(state, text, turn, day, ablate=ablate)
                turn += 1
            snap = state.rows.clone() if state else None
            _, report = network.step(state, q, turn, day, ablate=ablate)
            if snap is not None:
                torch.testing.assert_close(state.rows, snap, rtol=0, atol=0)
            voice = report.realize(0)
            correct = report.active and report.action == act
            stored = report.user == me and report.peer == other
            support = sorted(report.sources) == sorted(sources)
            match = bool(correct and stored and support and voice)
            if not ablate:
                rows["answer"] = dict(**report.metrics(), text=voice)
                stats.update(
                    n=1, act=int(correct), state=int(stored), support=int(support), all=int(match)
                )
                paired[(group, mood)] = (match, voice)
            else:
                stats[ablate] += int(match)
            rows[ablate or "full"] = match
        samples.append(
            dict(group=group, prior=lines, question=q, expected=[act, me, other, sources], **rows)
        )
    for key, counts in groups.items():
        total += counts
        print(key, counts["all"], "/", counts["n"], "no history", counts["history"])
    changed = {}
    for a, b in (
        ("user", "quoted"),
        ("user", "day"),
        ("compare", "flip"),
        ("standalone", "keep_listening"),
        ("user", "denied"),
    ):
        x = [paired[a, m] for m, _ in STATES]
        y = [paired[b, m] for m, _ in STATES]
        changed[a + "_vs_" + b] = sum(
            bool(u and v and s != t) for (u, s), (v, t) in zip(x, y, strict=True)
        )
    hits = [t for t in material if sha256(t.encode("utf8")).digest() in registered]
    print(dict(total), len(material), len(hits), changed)
    result = dict(
        source=digest(Path(__file__)),
        weights=digest(ROOT / "adapters" / (name + ".pt")),
        renderer=digest(ROOT / "adapters" / "n1_affective_voice.pt"),
        inputs=len(material),
        overlap=hits,
        groups=groups,
        total=total,
        paired_grounded_change=changed,
        per_pair=len(STATES),
        rows=samples,
        scope="Factorial development controls with reused final utterances and 11 mood conditions. Joint success requires active action, exact state, exact evidence set and nonempty voice. Changed requires both joint and different wording with constant variant. This is not a measure of unrestricted competence.",
    )
    (ROOT / "results" / "affective_contrast.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    run()
