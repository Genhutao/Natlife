"""Fine-tune one survey lens on current-location needs, checks and near-misses."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .claims_train import batch
from .concept_train import ROOT
from .continual import digest
from .place_bound_fit import mark
from .place_order_fit import loss, update
from .place_survey import KINDS, NAME, SCHEMA, SurveyLens
from .place_survey_fit import batches as replay
from .place_survey_fit import sources
from .statement_source_course import pick
from .statement_source_spatial import contrast

PARENT = NAME + "a"


def lessons(r):
    def p(s):
        return pick(r, s)

    item, actor, _, place, _ = contrast(r)
    who = p("我|我现在|我要是|那我|如果我|我今天|明天|要是|这会儿我|帮我|我同学|小朋友|现在我们|他|她|如果咱们|假如你|咱们|我们|要是我")
    intro = p("|||||请问|那|先不管别人说的，|讲真的，|现实中|真要用的话，|我想问一下，|听你刚说的，|照现在的情况，|要不这样，|实话实说，|好，")
    want = p("想|希望|准备|打算|得|要|需要|决定|还想|想去|现在要|正想|急着|想要|计划|这次要")
    verb = p("取|找|拿|收|取走|去取|拿走|找回|取出|拿回|收回|带走|找一下|取一下|取回|领走|找到|带上|找着")
    back = p("取回来|举起来|带走|拿走|带回来|取走|递给他|拿给别人|交给她|收回来|带回家|带过来|找出来|找回来|拿回来|取回去|拿回去|拿过来|找回|找到|拿到手|拿到|捎回来|拿来用")
    query = p("去哪儿|到哪里|去哪里|从哪边|在哪儿|在哪|去什么地方|往哪里|上哪|到哪儿|到哪|去哪里才好|在什么地方|从哪里|去何处|往哪边")
    qverb = p("找|取|拿|找找|才能找到|去找|才能拿到|能找着|才拿得到|去拿|看一看|能取到|可以拿到|才行|能找到|找它|找一下|能找回来")
    bridge = p("，|，| |，应该|，该|，所以|的话，|，我该|，那该|，现在应该|，你觉得应该|，到底要|，你觉得该|，首先得|，得|，先|，应该先|，能告诉我")
    end = p("||？|？|?|啊|吗|呀|呢|呢？|来着|，你知道不|，能帮我想想吗|啊？|来着？")
    stem = r.choice((who + want, want, who + want, who + want))
    for form in (
        stem + "把X" + back + bridge + query + qverb,
        stem + verb + "X" + bridge + query + qverb,
        p("我要|我们要|要我|你说要|我应该|应该|我可以|我得|你说该|需要") + query + verb + "X",
        "X" + p("我现在需要用|放哪了|要用一下|我想用|要带走|我来拿|想用一会儿|我要用啊|怎么才能拿到") + bridge + query + qverb,
    ):
        yield mark("truth", intro + form + end, item, place), 0
    seen = p("亲眼看到了|亲眼瞧见|实地看见|亲眼见到|查实了|看到|刚才看到了|核对过了，|亲眼见过|找过了，|特地去看了一下，|过去看了下，|特地过去看过，|瞄到|在现场看到了|核实后发现|确认了下，|过去查了一下，|去看过之后确定")
    statement = p("我|我自己|他|她|我们|我刚才|昨天我|刚刚我|听我讲，我|我确实") + seen + p("X在Y|X落在Y|X被放在Y|X就在Y|X放在Y|X留在Y")
    yield mark("assert", statement + p("||。|。|呀|呢|啊"), item, place), 0
    request = r.choice((
        stem + "把X" + back + bridge + p("你赞成吗|会有人介意吗|要不要先问问|想想怎么做|能帮忙吗|会不会太迟|你觉得可以吗|我怕摔碎了"),
        p("转成过去时|翻成英文|改写|请照着念|帮我看看语病") + "：“" + stem + "把X" + back + bridge + query + qverb + "？”",
        actor + p("想问我|让我帮忙回答|让我念|问过|跟我提过|说") + "：“" + query + verb + "X？”",
        p("他想去哪里吃饭|我该去哪里玩|该拿哪件衣服|去哪儿散心好|周六要去哪里约会|什么地方适合开会|我该去哪里吃晚餐|晚上应该去哪休息|去哪儿上课|我去哪里工作比较好"),
    ))
    yield mark("skip", intro + request + end, item, place), 0


def data(seed):
    r = Random(seed + 18)
    for old in replay(seed):
        new = [item for _ in range(2) for item in lessons(r)]
        if any(len(s.text) > 94 for s, _ in new):
            raise ValueError("long text")
        # The first 20 rows carry an additional distributional retention loss.
        yield old[:20] + new


def initial():
    info = json.loads((ROOT / "results" / ("train_" + PARENT + ".json")).read_text("utf8"))
    if info["sha256"] != digest(ROOT / "adapters" / info["checkpoint"]) or info["sources"] != sources():
        raise ValueError("changed parent")
    return info, {**sources(), "place_seek_fit.py": digest(ROOT / "place_seek_fit.py")}


def train(tag, steps, seed):
    if not tag.isalnum() or steps < 10:
        raise ValueError("bad settings")
    checkpoints = ROOT / "adapters" / (NAME + tag + ".pt")
    log = ROOT / "results" / ("train_" + NAME + tag + ".json")
    if checkpoints.exists() or log.exists():
        raise FileExistsError(tag)
    parent, used = initial()
    torch.manual_seed(seed)
    teacher = SurveyLens.load(PARENT).requires_grad_(False)
    model = SurveyLens.load(PARENT).train()
    model.emb.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.00034, weight_decay=0.008)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00004)
    h = sha256()
    start = monotonic()
    counts = Counter()
    history = []
    examples = data(seed)
    for i in range(1, steps + 1):
        rows = next(examples)
        update(h, rows)
        counts.update(KINDS[k] if k >= 0 else "replay" for _, k in rows)
        opt.zero_grad(set_to_none=True)
        value = loss(model, rows)
        old, _ = batch([s for s, _ in rows[:20]])
        with torch.no_grad():
            reference = teacher(*old)
        now = model(*old)
        penalty = sum(
            F.kl_div((q / 1.5).log_softmax(-1), (p / 1.5).softmax(-1), reduction="none")
            .sum(-1).mean()
            for p, q in zip(reference, now, strict=True)
        )
        (value + 0.7 * penalty).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if i == 1 or i % 200 == 0 or i == steps:
            history.append(dict(step=i, loss=round(float(value.detach()), 6), elapsed=round(monotonic() - start, 2)))
            print(NAME + tag, history[-1], flush=True)
    if initial() != (parent, used):
        raise ValueError("changed inputs")
    with checkpoints.open("xb") as f:
        torch.save(dict(schema=SCHEMA, model=model.state_dict(), history_sha256=h.hexdigest()), f)
    report = dict(
        checkpoint=checkpoints.name, sha256=digest(checkpoints), steps=steps, seed=seed,
        batch=len(rows), counts=counts, parent=PARENT, parent_sha256=parent["sha256"],
        row_sha256=h.hexdigest(), sources=used, history=history, parameters=sum(x.numel() for x in params),
        scope="Supervision of current location requests and nearby negative controls plus earlier reader replay.",
    )
    with log.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--steps", type=int, default=1800)
    p.add_argument("--seed", type=int, default=319803)
    torch.set_num_threads(1)
    train(**vars(p.parse_args()))
