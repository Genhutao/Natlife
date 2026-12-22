"""Short second pass on nickname boundaries and varied quotation verbs."""

import argparse
import json
import random
import time

import torch

from .statement_source import CHECKPOINT, ROOT, StatementReader
from .statement_source_course import MAX_DEPTH, QUOTES, Example, pick, site
from .statement_source_train import digest, objective, save
from .statement_source_transfer import _mind, _verify, draw, person, relay, thing


def _speaker(r):
    if r.random() < 0.56:
        return person(r)
    prefix = pick(r, "大|阿|小|老||")
    middle = r.choice("乔刘丁胡梁郭洪白符阮阳萍甘香晓宝晗筱云易伍盛姜陈杨宁方史卫冯柳林欣唐沈于谢张简文甘李江林裴")
    tail = pick(r, "儿|儿|儿|先生|姑娘|小哥|姐|哥|伯|师傅|医生|老师|叔|总|子|仔|阿姨|小姐|同志|队长")
    return middle + tail if len(tail) > 1 or r.random() < 0.7 else prefix + middle + tail


def _saying(r):
    if r.random() < 0.35:
        return relay(r)
    if r.random() < 0.38:
        verb = pick(r, "写在|记在|写进|补在|留在|印在|填在")
        medium = pick(r, "日记|纸上|记录本|文件|信|便签|便笺|短信|留言|画册|门口|桌角|备忘录|稿件")
        return verb + medium + pick(r, "上|里|中|的是|的话是|")
    extra = pick(r, "后来|曾|曾经|私下|悄悄|刚才|又|随后|低声|大声|小声|转身|回头|接着|特意|刚刚|当时|那时|还|忽然|当面|")
    body = pick(r, (
        "说|补充|讲|说起|提及|讲述|透露|转述|引用|叙述|强调|传话|发信|写信|讲明|写|提醒|"
        "给我写信|对我讲|和我讲|跟我提到|告诉我|向我透露|来信|给我发消息|给我打电话|"
        "在电话中说|在信中说|在本子上写|在纸条里写|给我捎信|在群里发言|对大家说"
    ))
    return extra + body + pick(r, "|道|说|：|过|过，|的话是")


def extra(r):
    if r.random() < 0.69:
        return draw(r)
    ex = Example()
    n = r.randint(1, MAX_DEPTH)
    tails = []
    for _ in range(n):
        left, right = r.choice(QUOTES)
        ex.mark("source", _speaker(r))
        ex.add(_saying(r) + pick(r, "：|，||||") + left)
        tails.append(right)
    candidate = _speaker(r)
    obj = thing(r)
    prior = ex.emit("belief", _mind(r), h=candidate, x=obj, p=site(r))
    for close in reversed(tails):
        ex.close(close)
    if r.random() < 0.4:
        ex.add(pick(r, "。|。随后|，其实|，但后来|，最终|；后来"))
        form = r.choice((
            _verify(r, False, False), "A查实后发现，X确实在P", "A已经查证，X还在P",
            "A核查后确认，X就在P", "A核实结果是X确实在P", "A后来证实它在P",
            "A再次查验，X真正在P", "A查过以后发现它在P", "A确认了，X实际在P",
        ))
        ex.emit("verified", form, x=obj, p=site(r), a=_speaker(r), prior=prior)
    ex.add("。")
    return ex


def refine(*, path=CHECKPOINT, seed=138587, steps=1850, size=24):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    meta = json.loads((ROOT / "results" / (path.stem + "_train.json")).read_text(encoding="utf8"))
    if meta["sha256"] != digest(path) or "second_pass" in meta:
        raise ValueError("expected the unmodified first pass")
    if not all(digest(ROOT / s) == value for s, value in meta["sources"].items()):
        raise ValueError("training sources changed")
    rng = random.Random(seed)
    net = StatementReader.load(path).model.train()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.00058, weight_decay=0.009)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.00008)
    started = time.monotonic()
    progress = []
    for step in range(1, steps+1):
        optimizer.zero_grad(set_to_none=True)
        examples = [extra(rng) for _ in range(size)]
        if any(len(c.chain) > MAX_DEPTH for ex in examples for c in ex.claims):
            raise ValueError("curriculum depth exceeded")
        loss, _, _ = objective(net, examples, replace=0.13)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if step == 1 or step % 400 == 0 or step == steps:
            row = dict(step=step, elapsed=round(time.monotonic()-started, 2), batch_loss=round(loss.item(), 5))
            progress.append(row)
            print(row, flush=True)
    output = path.with_name("statement_source_refined.pt")
    if output.exists():
        raise FileExistsError(output)
    save(net, output, meta["threshold"])
    meta["sources"]["statement_source_refine.py"] = digest(ROOT / "statement_source_refine.py")
    meta["second_pass"] = dict(
        seed=seed, steps=steps, batch=size, learning_rate=0.00058,
        parent_sha256=meta["sha256"], progress=progress,
    )
    meta["sha256"] = digest(output)
    (ROOT / "results" / (output.stem + "_train.json")).write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1850)
    torch.set_num_interop_threads(1)
    refine(**vars(parser.parse_args()))

