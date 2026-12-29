"""Separate a hold request from comfort, reported orders and a genuine return."""

import argparse
from collections import Counter
import json

import torch

from .concept_train import ROOT
from .continual import digest
from .listening_attending import ATTENDING, OBSERVATION, REVISIT, load
from .listening_branched import DUAL
from .listening_course import norm
from .listening_edits_eval import repair_score
from .listening_eval import cases, natural, score
from .listening_floor_fit import batches
from .listening_joint import LABELS
from .listening_joint_eval import timing
from .listening_turns_eval import audit, questions
from .listening_joint_fit import archive
from .listening_turns_fit import BASE, read
from .quantity_net import code
from .scoped_turn import load_scope


# All pairs communicate about speaking or listening, but only the first
# addresses a request to yield the floor. Pairs are fixed after the fit.
CONTRASTS = (
    ("我不需要人劝，耐心等我说完就行啦", "我不需要人劝，给个拥抱可以吗"),
    ("让我先讲，你听到最后再接话，成不？", "你先讲，我听到最后再接话，成不？"),
    ("先别应声，听我说会儿话吧。", "她只说了一句‘先别应声，听我说会儿话吧’。"),
    ("能安静听我说到最后吗", "刚才我有安静听你说到最后吗"),
    ("别给我想主意，你就安安静静听着呗", "别给我想主意，现在陪我聊会儿呗"),
    ("我这件事得讲挺久，请暂时先别回。", "我这件事得讲挺久，你愿意听吗？"),
    ("我还有好几段没打出来，听完一起回吧", "他让我听完一起回，我该怎么做呢"),
    ("不要打断，我还没把事情交代完。", "请照原文朗读，不要打断，我还没把事情交代完。"),
    ("先别忙着回应，等我把这几句话发完", "不用再等我发消息了，你说吧。"),
    ("我就想有人听听，先不要抢着说话", "我就想有人听听，你能说点安慰我的话吗？"),
    ("我分开来发，先别搭腔哈。", "请把‘我分开来发，先别搭腔哈’翻成英文"),
    ("能不能让我说够了你再接着说？", "能不能让我听听你的看法？"),
    ("听我慢慢讲完，先不要安慰也不用分析。", "你不用分析，我是想让你现在哄哄我。"),
    ("这次只管听我讲，等我讲完再回答。", "你不用只管听我讲，我现在就想知道答案。"),
    ("别出声，等我叫你说再说。", "我当时就是跟弟弟说别出声，等我叫你说再说。"),
    ("暂时别给任何回应，我还想说点事。", "她总是不给任何回应，我真的很伤心。"),
)
RETURNS = (
    "我全都讲完啦，你觉得呢？", "事情就这么个事，换你来聊聊吧。", "你现在可以开口了，安慰我一下好吗？",
    "就说这些了，想听听你怎么看。", "这下真的说完了，你明白我为什么心里难受吗？",
    "到这里就讲完了，给个能马上做的建议吧。", "好啦，轮到你说说看了。", "这次我说完了，陪陪我好吗？",
)
CONTINUATIONS = (
    "他又说我讲完啦，接着却又讲了一个钟头。", "之后我自己坐在路边等了好久。", "后来我让他们也说说看。",
    "你知道我当时都干了些什么吗？", "结果他竟然根本就没打算过来。", "她说你现在可以开口了。",
    "那时我真希望有人愿意陪我。", "中间还有一件事我没告诉你呢。",
)


@torch.inference_mode()
def controls(listener, scope):
    rows = [x for p in CONTRASTS for x in p] + list(RETURNS) + list(CONTINUATIONS)
    admitted = scope.read_many(rows)
    _, _, logits = listener.reader.joint(*code(rows))
    prob, idx = logits.softmax(-1).max(-1)
    counts, failed, pair = {}, [], []
    for i, (sc, p, k) in enumerate(zip(admitted, prob, idx, strict=True)):
        if i < 2 * len(CONTRASTS):
            label = "keep_open" if i % 2 else "hold"
        elif i < 2 * len(CONTRASTS) + len(RETURNS):
            label = "release"
        else:
            label = "continue"
        cue = LABELS[int(k)] if float(p) >= 0.92 else "inherit"
        # With no active episode, a non-hold is handed to the original
        # controller. This is eligibility, not the controller's decision.
        granted = sc.kind == "interaction" and cue == "hold"
        ok = {"hold": granted, "keep_open": not granted,
              "release": cue == "release", "continue": cue != "release"}[label]
        counts.setdefault(label, Counter()).update(correct=int(ok), total=1)
        if i < 2 * len(CONTRASTS):
            pair.append(ok)
        if not ok:
            failed.append(dict(i=i, target=label, scope=sc.kind, cue=cue, p=round(float(p), 4)))
    return dict(counts=counts, pairs=len(pair)//2, both=sum(a and b for a,b in zip(pair[::2], pair[1::2])),
                errors=failed)


def evaluate(tag, observation=None):
    if not tag.isalnum():
        raise ValueError("bad tag")
    dst = ROOT / "results" / ("listening_floor_" + tag + ".json")
    if dst.exists():
        raise FileExistsError(dst)
    observation = observation or OBSERVATION
    meta = json.loads((ROOT / "results" / ("train_" + observation + ".json")).read_text("utf8"))
    if observation == OBSERVATION:
        base, samples, reserved = read()
        if meta["teacher"] != base["teacher"]:
            raise ValueError("changed model or training data")
    else:
        base = json.loads((ROOT / "results" / ("train_" + BASE + ".json")).read_text("utf8"))
        teacher = meta["teacher"]
        samples, reserved, archived = archive(teacher["start"], teacher["stop"], teacher["seed"], teacher["through"])
        if archived != teacher:
            raise ValueError("changed candidate teacher view")
    if (meta["parent_sha256"] != base["sha256"]
            or digest(ROOT / "adapters" / base["checkpoint"]) != base["sha256"]
            or any(digest(ROOT/k) != v for k, v in meta["sources"].items())):
        raise ValueError("changed model or training data")
    scope = load_scope("utterance_scope_v6")
    targets = {norm(t) for pair in CONTRASTS for t in pair}
    targets.update(norm(t) for t in RETURNS+CONTINUATIONS)
    observed, surfaces = {}, set()
    for key in (DUAL, ATTENDING):
        model = load(key, observation=observation)
        count = controls(model, scope)
        groups = score(model, list(cases()), surfaces)["groups"]
        dev = natural(model, meta["teacher"], 1)
        observed[key] = dict(controls=count, groups=groups, dev=dev,
                             timing=timing(model, meta["teacher"], 1),
                             edits=repair_score(model.reader)["categories"], questions=questions(model))
        print(key, count, dev, {k: (r["passed"], r["total"]) for k,r in groups.items()}, flush=True)
    report = dict(models=observed, audit=audit(meta, batches, samples, reserved, dict(controls=targets, events=surfaces)),
                  code={k: digest(ROOT/k) for k in ("listening_floor_eval.py", "listening_attending.py",
                  "listening_eval.py", "listening_turns_eval.py", "listening_joint_eval.py", "listening_edits_eval.py")},
                  teacher=meta["teacher"], vocabulary=scope.sha256, observe=meta["sha256"],
                  revisit=digest(ROOT/"adapters"/(REVISIT+".pt")),
                  scope="Component diagnostic. Opening requires a directed hold with at least 0.92 confidence. "
                  "Keep-open counts absence of this new grant only. Release and continuation score timing suggestions, "
                  "not actual speech. Natural outcomes use development pairs. Overlap covers only the latest fit.")
    with dst.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(report["audit"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--observation", help="candidate observation checkpoint name; default is the deployed observation head")
    torch.set_num_threads(1)
    args = p.parse_args()
    evaluate(args.tag, observation=args.observation)
