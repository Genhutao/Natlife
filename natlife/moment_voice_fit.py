"""Fit the character reader to time, role and status. Copy numeric evidence at inference."""

import json
from itertools import product
from pathlib import Path
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .moment_voice import NAME, SCHEMA, TEMPLATES, MomentVoice
from .role_goal_plan import vector

LESSONS = {
    "formula": "T的题目是 A。|T你问的是 A。|T我记下的算式是 A。",
    "value": "T的结果是 A。|T我算到的是 A。|T那道题得出的数是 A。",
    "held": "T那道 A 还没算过。|T我只记下了 A，没算出答案。|T我听懂了 A，还没动手算。",
    "failed": "T那道 A 我没能算出有效的结果。|T我试过算 A，结果没核实。|T的 A 没有可以确认的结果。",
    "unknown": "那一版没找到，我怕把几次改动记混了。能再给点提示吗？|我没把那一次的题目找回来。你还记得其中哪个数吗？|那次我想不起来了，能提醒我一点吗？",
    "uncertain": "我还没找到你那时亲口说的感受。愿意提醒我一下吗？|我没把那次的感受记清楚，不想替你下结论。|我还不确定你当时是怎么看自己的。你愿意讲讲吗？",
    "kind": "T你说过挺喜欢自己。|T你提到了对自己的肯定。|T听你说起来，你愿意接纳自己。",
    "hurt": "T你说有些不喜欢自己。|T你提到对自己不太满意。|T听你说起来，你对自己有点失望。",
    "change": "最初是 A，后来改成了 B。|之前的题是 A，现在这道是 B。|从 A 改到了 B。",
    "both": "原题算出 A，改后是 B。|最初的结果是 A，最新的是 B。|两次分别是 A 和 B。",
    "waiting": "原题算出了 A，后来那道 B 还没有能确认的结果。|开头的结果是 A，改成 B 之后还没确认新答案。|最早那道是 A，最后的 B 还没有确认的结果。",
    "wait_first": "原先那道 A 没有确认的结果，后来算出的是 B。|一开始的 A 没有核实过答案，改后得到 B。|最早的 A 没有可确认的答案，后来的结果是 B。",
    "neither": "原题 A 和后来的 B 都没有确认的结果。|从 A 改到 B，两道题都还没有核实过的答案。|我记得题是 A 和 B，两次都没有可以报出的结果。",
    "again": "我只找到 A 这一版，还比不了两次。|我这儿只有 A 这道题，拿什么跟它比呢？|我只记得一版，是 A。你还记得另一版吗？",
    "paired": "目前只记得你说过一次，还不能比较前后。|我只找到一次亲口描述，暂时说不准有什么变化。|我记得你提过自己的感受，还没找到另一次可以对照的说法。",
    "uplift": "最初你说不太喜欢自己，后来你说喜欢了。这中间发生了什么？|你先前对自己有些失望，后来却愿意接纳自己了。|从不太满意自己，到能肯定自己，我记得这两次你说得不一样。",
    "down": "起初你挺肯定自己，后来却说不喜欢自己了。想说说发生了什么吗？|你先说喜欢自己，后来提到对自己有些失望。|你起初对自己还挺满意，后来好像更苛刻了。我愿意听。",
    "stable_kind": "前后几次你都说挺喜欢自己。|每次说起来，你都能看到自己好的一面。|听你说起自己时，我听到了好几次肯定。",
    "stable_hurt": "几次聊到自己，你都不太满意。我在听。|你不止一次说过不太喜欢自己。|你几次都说不太喜欢自己。那样的感受不太好受吧。",
    "return_kind": "你起初挺喜欢自己，中间有些失望，后来又肯定了自己。|你先说喜欢自己，有一阵子不太满意，最近又说喜欢了。|我记得你先肯定了自己，中间也有过自我怀疑，后来又能接纳自己了。",
    "return_hurt": "你起初不太喜欢自己，中间也肯定过自己，后来又有些失望。|你先说不喜欢自己，后来喜欢了，最近又说不喜欢了。|你有一阵子挺喜欢自己，但在那前后都提过对自己不太满意。我在听。",
    "vary_kind": "你对自己的感觉变过好几次，最近说的是挺喜欢自己。|我记得你有过失望，也肯定过自己。最近一次你说喜欢自己。|你对自己的看法有几次起伏，后来又能接纳自己了。",
    "vary_hurt": "你对自己的感觉有过几次起伏，最近一次说不太喜欢自己。|你有时肯定自己，有时又很失望，最近说的是不太喜欢自己。|这中间有过好几次变化。最后一次说起自己时，你有些不满意。",
}


def rows():
    assert LESSONS.keys() == TEMPLATES.keys()
    for t, a, s, v in product(*SCHEMA):
        if a in ("unknown", "uncertain"):
            pass
        elif (t == "compare") != (a not in ("formula", "value", "held", "failed", "kind", "hurt")):
            continue
        j = SCHEMA[-1].index(v)
        time = dict(
            first=("最开始", "一开始", "最初"),
            previous=("上一次", "改动前", "上一回"),
            latest=("最近一次", "最后一次", "后来"),
            compare=("", "", ""),
        )[t][j]
        if a in ("kind", "hurt") and t == "previous":
            time = ("在这之前，", "上一次，", "前一次，")[j]
        line = LESSONS[a].split("|")[j].replace("T", time)
        prefix = dict(
            none=("", "", ""),
            cat=("喵，", "喵呜，", "喵～"),
            knight=("阁下，", "", "让我想想。"),
            villain=("让我想想。", "", "哼，"),
        )[s][j]
        if (
            a in ("down", "stable_hurt", "hurt", "uncertain", "return_hurt", "vary_hurt")
            and s == "villain"
        ):
            prefix = ""
        yield (t, a, s, v), prefix + line


def run(seed=281369):
    dst = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if dst.exists() or report.exists():
        raise FileExistsError(dst)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    data = list(rows())
    width = max(len(s) for k, s in data) + 1
    vocab = ("", *sorted(set("".join(s for k, s in data))))
    features = vector([k for k, s in data], SCHEMA)
    y = torch.tensor([[vocab.index(c) for c in s] + [0] * (width - len(s)) for k, s in data])
    m = MomentVoice(SCHEMA, width, vocab)
    opt = torch.optim.AdamW(m.parameters(), lr=0.004)
    start = monotonic()
    for step in range(1, 2201):
        ix = torch.randint(len(data), (100,))
        loss = F.cross_entropy(m(features[ix]).transpose(1, 2), y[ix])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 100 == 0:
            with torch.inference_mode():
                correct = int(m(features).argmax(-1).eq(y).all(1).sum())
            print(step, correct, len(data), flush=True)
            if correct == len(data) and float(loss.detach()) < 0.006:
                break
    assert all(m.spell(k) == s for k, s in data)
    with dst.open("xb") as f:
        torch.save(dict(model=m.state_dict(), schema=SCHEMA, dictionary=(width, vocab)), f)
    loaded = MomentVoice.load()
    assert all(loaded.spell(k) == s for k, s in data)
    info = dict(
        scope="Expression cells and literal slots, memorization only",
        seed=seed,
        training=len(data),
        exact=correct,
        steps=step,
        params=sum(p.numel() for p in m.parameters()),
        elapsed=round(monotonic() - start, 2),
        sha256=digest(dst),
        sources={
            n: digest(ROOT / n) for n in [Path(__file__).name, "moment_voice.py", "role_goal_plan.py"]
        },
    )
    with report.open("x", encoding="utf8") as f:
        json.dump(info, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    run()
