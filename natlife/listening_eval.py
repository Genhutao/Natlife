"""Evaluate recall, correction and affect separately from the web turn policy.

The local prompts below are original regression material. Natural held-out
stories are evaluated by serial after both arms received independent labels.
The latter review is by the same provider as generation, not a human judgment.
"""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from random import Random

import torch

from .concept_train import ROOT
from .continual import digest
from .listening import Listener, Trace
from .listening_course import labels, norm, read_pairs, split
from .listening_fit import NAME, batches, signature, teacher
from .listening_voice import ListeningVoice

STORIES = (
    ("replaced", "used", "最后装上去的是别的版本，换之前没人知会我。", "就用我的版本了，都没让改。"),
    (
        "excluded",
        "included",
        "我还没轮到说两句，大伙就把名单敲定了。",
        "大家等我提完意见才一块儿定下名单。",
    ),
    (
        "stolen",
        "credited",
        "明明我也有份，结果作者只列了另外两位。",
        "主持人点了我的名，专门肯定了我这一块的工作。",
    ),
    ("lost", "won", "她考中了，我却没通过。", "她没能过，我这次倒是考上了。"),
    ("stood_up", "showed_up", "结果约好的人压根没有到场。", "眼看就要散场了，他总算践约来了。"),
    ("blamed", "believed", "后来他们说是我的错，可那天我根本不在场。", "他们看过录像后还了我清白。"),
    ("overload", "shared", "又临时让我多接了两个人的工作。", "没想到有人主动过来替我承担了一部分。"),
    ("dismissed", "heard", "结果只得到一句‘是你太敏感了吧’。", "她没打断过我，最后还说她能理解我。"),
    ("alone", "invited", "他们几个倒是都约了，就我没收到邀请。", "没想到他们特意来找我一起去。"),
    ("setback", "fixed", "一次故障，害得我从零开始重新做。", "以为全毁了，结果最后关头把它救回来了。"),
    ("won", "lost", "我拿到了名额，她没拿到。", "她拿到了名额，我没拿到。"),
    ("lost", "won", "我没考上，他入围了。", "我进了，他这回没有过。"),
)
QUESTION = {
    "open": "都讲完啦，想听你说几句。",
    "hear": "好了，陪我坐一会，不用想对策。",
    "idea": "你建议我下一步怎么处理好？",
    "why": "你能听明白我为什么会有这种感受吗？",
}
FEELS = (
    ("relieved", "说来奇怪，我反倒轻松多了。"),
    ("sad", "可我现在依然有点儿难过。"),
    ("guilty", "其实我挺过意不去的。"),
    ("happy", "我心里倒是蛮高兴的。"),
)
STAKE = (("effort", "为了这事我忙活了九天。", "九天"), ("hope", "这回我真的好期待能成。", ""))
PAUSE = "我中间出去喝了口水。"
OUTSIDE = (
    "先不让你开口，我还在说。",
    "之前我讲的事全都撤回。",
    "改聊别的了，今天几号？",
    "她对我说，‘我说完了，你讲吧’。",
    "咱们去吃点啥？",
    "麻烦把这段改成英文。",
    "你是从哪儿来的？",
    "为什么有闰年？",
    "明天聊吧，先别出声。",
    "学一声青蛙叫。",
)


@dataclass(frozen=True)
class Scene:
    group: str
    index: int
    history: tuple
    ask: str
    expected: tuple | None
    positions: tuple = ()
    duration: str | None = None


def cases():
    for i, (a, b, left, right) in enumerate(STORIES):
        for j, (event, obs) in enumerate(((a, left), (b, right))):
            for k, (request, q) in enumerate(QUESTION.items()):
                yield Scene("event", 4 * i + k, (obs, PAUSE), q, (event, request, "", ""), (0, 1, 0))
            for k, (investment, s, d) in enumerate(STAKE):
                yield Scene(
                    "investment",
                    2 * i + j,
                    (s, obs, PAUSE),
                    QUESTION["open"],
                    (event, "open", investment, ""),
                    (1, 2, 0),
                    d,
                )
            for k, (feeling, s) in enumerate(FEELS):
                yield Scene(
                    "feeling",
                    4 * i + 2 * j + k // 2,
                    (obs, s, PAUSE),
                    QUESTION["open"],
                    (event, "open", "", feeling),
                    (0, 1, 2),
                )
            prev = right if not j else left
            yield Scene(
                "correction",
                i,
                (prev, "说反了，" + obs, PAUSE),
                QUESTION["why"],
                (event, "why", "", ""),
                (0, 2, 0),
            )
            yield Scene("withdraw", i, (obs, "前面那段不算，我编的。"), QUESTION["open"], None)
            yield Scene("empty", i, (PAUSE,), QUESTION["open"], None)
            yield Scene("unrelated", i, (obs,), OUTSIDE[(2 * i + j) % len(OUTSIDE)], None)


def score(model, scenes, probe=None):
    lines = sorted(set(s for z in scenes for s in (*z.history, z.ask)))
    coded = {}
    for i in range(0, len(lines), 48):
        chunk = lines[i : i + 48]
        coded.update(zip(chunk, model.reader.read(chunk), strict=True))
    if probe is not None:
        probe.update(norm(s) for s in lines)
    paired = {}
    counts = {}
    failed = []
    for s in scenes:
        key = s.group, s.index
        summary = counts.setdefault(s.group, Counter())
        summary["total"] += 1
        state = Trace()
        for j, text in enumerate(s.history, 1):
            state = state.add(1, j, coded[text])
        out = model.decide(state, coded[s.ask], 1 + len(s.history), 1)
        got = (out.event, out.request, out.effort, out.feeling) if out else None
        if s.expected and out:
            summary["event"] += int(got[0] == s.expected[0])
            summary["request"] += int(got[1] == s.expected[1])
            summary["sources"] += int(out.selected == s.positions)
        if not s.expected:
            passed = out is None
        else:
            passed = (
                got == s.expected
                and out.selected == s.positions
                and (s.duration is None or out.duration == s.duration)
            )
        summary["passed"] += int(passed)
        summary["spoke"] += int(out is not None)
        if not passed and len(failed) < 90:
            failed.append(
                dict(
                    group=s.group,
                    index=s.index,
                    expected=s.expected,
                    got=got,
                    selected=out.selected if out else None,
                )
            )
        paired.setdefault(key, []).append(passed)
    for (group, _), v in paired.items():
        if len(v) != 2:
            raise ValueError("unpaired controls")
        counts[group]["both"] += int(all(v))
    return dict(groups=counts, errors=failed)


def natural(model, corpus, partition):
    # For natural data grade the outcome and request. The first two lines
    # have no supervised effort span or emotion. Do not count either as correct.
    data = []
    for i, row in read_pairs(*[corpus[k] for k in ("start", "stop", "seed", "through")]):
        if split(i, corpus["seed"]) != partition:
            continue
        _, a, b, q = labels(i, corpus["seed"], row)
        for record in (a, b):
            data.append((i, row[1], row[2], record, q))
    if not data:
        raise ValueError("no evaluation data")
    texts = sorted({x for _, c, e, s, q in data for x in (c, e, s.text, q.text)})
    values = {}
    for pos in range(0, len(texts), 32):
        chunk = texts[pos : pos + 32]
        values.update(zip(chunk, model.reader.read(chunk), strict=True))
    pairs = {}
    result = Counter()
    for i, c, e, s, q in data:
        state = Trace()
        for n, text in enumerate((c, e, s.text), 1):
            state = state.add(1, n, values[text])
        out = model.decide(state, values[q.text], 4, 1)
        result["total"] += 1
        result["spoke"] += int(out is not None)
        result["event_label"] += int(values[s.text].mode == s.label)
        result["ask_label"] += int(values[q.text].mode == q.label)
        ok = bool(out and out.event == s.label and out.request == q.label and out.selected[1] == 3)
        result["passed"] += int(ok)
        pairs.setdefault(i, []).append(ok)
    result["both"] = sum(len(v) == 2 and all(v) for v in pairs.values())
    return result


def audit(tag, probe):
    path = ROOT / "results" / ("train_" + NAME + tag + ".json")
    meta = json.loads(path.read_text("utf8"))
    if meta["sha256"] != digest(ROOT / "adapters" / meta["checkpoint"]) or any(
        digest(ROOT / p) != s for p, s in meta["sources"].items()
    ):
        raise ValueError("source changed")
    cohort = meta["teacher"]
    fitted, reserved = [], set()
    if cohort:
        fitted, reserved, spec = teacher(*[cohort[k] for k in ("start", "stop", "seed", "through")])
        if spec != cohort:
            raise ValueError("changed reviewed examples")
    h = sha256()
    seen = set()
    for block in batches(Random(meta["seed"]), meta["steps"], meta["width"], fitted, reserved):
        signature(h, block)
        for ex in block:
            k = norm(ex.text)
            if k in probe:
                seen.add(k)
            if k in reserved:
                raise ValueError("contaminated held-out story")
    if meta["row_sha256"] != h.hexdigest():
        raise ValueError("curriculum drift")
    return dict(
        sha256=meta["sha256"], stream=h.hexdigest(), overlap=len(seen), unique=len(probe), natural=cohort
    )


def run(tag, output):
    if not tag.isalnum() or not output.isalnum():
        raise ValueError("invalid name")
    torch.set_num_threads(1)
    model = Listener.load(NAME + tag, ListeningVoice.load())
    scenes = list(cases())
    probe = set()
    result = score(model, scenes, probe)
    current = audit(tag, probe)
    result.update(
        check=current,
        model=tag,
        evaluator=digest(ROOT / "listening_eval.py"),
        scope="Author-written contrast and abstention cases. No turn dispatch or open text score. Natural metrics exclude unlabelled effort and sentiment.",
    )
    cohort = current["natural"]
    if cohort:
        result["natural_dev"] = natural(model, cohort, 1)
    print(result["groups"], flush=True)
    print(current["overlap"], current["unique"], result.get("natural_dev"), flush=True)
    with (ROOT / "results" / ("listening_eval_" + output + ".json")).open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("output")
    run(**vars(p.parse_args()))
