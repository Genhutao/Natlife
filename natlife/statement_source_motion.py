"""Learn the boundary between a named object and a predicate in reported motion.

Identical actors and object names appear in assertions, hearsay, beliefs
and requests. The original source reader and training objective are reused.
No model-generated or private dialogue is a target.
"""

import json
import random
import time
from hashlib import sha256
from pathlib import Path

import torch

from .statement_source import ROOT, StatementReader
from .statement_source_course import MAX_DEPTH, Example, pick, site
from .statement_source_refine import _speaker
from .statement_source_spans import OUT as PARENT
from .statement_source_spans import entity, original
from .statement_source_train import digest, objective, save
from .statement_source_transfer import thing

OUT = PARENT.with_name("statement_source_motion.pt")


def cohort(r):
    def p(s):
        return pick(r, s)

    obj = entity(r, thing, (1, 2, 2, 2, 3, 3, 4, 4, 5, 6))
    place = entity(r, site, (1, 2, 2, 2, 3, 4, 5))
    actor = entity(r, _speaker, (2, 2, 3, 4))
    other = entity(r, _speaker, (2, 2, 3))
    motion = p(
        "放在|还在|在|在|就在|落在|留在|落在|丢在|放到了|落到了|放进了|扔到了|掉在|掉到了|摆到了|摔在|搁在|搁到了|藏到了|塞到了|挪到了|移到了|被留在|被丢在|被放到|被藏在|遗落在|留在了|放在了|丢在了|掉到|遗失在|寄到了|送到了|藏在|摆在|被放在|被移到了|被落在|找到了，就在|找到了，在|可能留在|刚放在|原先在|已经摆在|现在在|最后在|一直在|确实在|一直放在|明明在"
    )
    place_suffix = p("||||||||里|里面|那儿|那里")
    # Do not normalize spatial relationship terms like 旁边 or 下方.
    core = "X" + motion + "P" + place_suffix
    report = (
        p(
            "S说|S说过|S刚才说|S提到|S跟我说|S跟我讲|S告诉我|听S讲|听S说|S指出|S讲|据S说|S曾经说|S对我说|S说，|S提起|S对我讲|S发消息说|S发来消息说|S来信说|S说过，|据S说，|S上回说|听S说，|S告诉我，"
        )
        + core
    )
    who = r.choice((actor, actor, "我", "我", other))
    verified = (
        p(
            "A确认|A亲自确认|A核对过了，|A去查了，|A查证了，|A看过了，|A确认了，|A查过了，|A刚核实，|A亲眼看到|A证实|A亲眼看到了|A亲眼看见|A确认过|A已经确认过，|A去找过了，|A去看过，|A核对过，|A看到了，|A核实过|A已经证实|经A核实，|核对过了，|A检查过，"
        )
        + core
    )
    belief = "H" + p("认为|觉得|误以为|猜测|以为|估计|觉得应该是|确信|一直以为|坚持认为") + core
    ask = r.choice(
        (
            p("谁说|最先谁说的，|你听谁说|谁告诉你|谁确认|谁以为|是不是|你确定|你说") + core,
            core
            + p(
                "是谁说的|，这是谁讲的|的消息从哪来的|是谁核实的|是真的吗|对吗|吗|你确定吗|这话是谁说的"
            ),
            "S说" + core + "吗",
        )
    )
    negative = p("假若|如果|倘若|设想一下，|要是") + core
    cases = []
    for role, form in (
        ("hearsay", report),
        ("verified", verified),
        r.choice(
            (
                ("belief", belief),
                ("skip", ask),
                ("skip", ask),
                ("correction", p("更正一下，|不对，其实|我记错了，|纠正一下，") + core),
                ("hypothetical", negative),
            )
        ),
    ):
        objex = Example()
        objex.add(p("|||||||昨天，|刚才|后来|今天|对了，|另外，|之前，|最后|刚刚|实际上，"))
        if role == "skip":
            objex.add(
                form.replace("X", obj).replace("P", place).replace("S", actor) + p("？|?|呢|呢？|呀")
            )
        else:
            objex.emit(role, form, h=actor, a=who, source=actor, x=obj, p=place)
            objex.add(p("||||。|。|！|呀|啊|呢。"))
        cases.append(objex)
    return cases


def block(rng, size):
    rows = [x for _ in range(3) for x in cohort(rng)]
    rows.extend(original(rng) for _ in range(size - len(rows)))
    rng.shuffle(rows)
    return rows


def train(seed=897216, steps=2300, size=20):
    report = ROOT / "results" / (OUT.stem + "_train.json")
    if OUT.exists() or report.exists():
        raise FileExistsError(OUT)
    meta = json.loads((ROOT / "results" / (PARENT.stem + "_train.json")).read_text(encoding="utf8"))
    if digest(PARENT) != meta["sha256"] or not all(
        digest(ROOT / p) == h for p, h in meta["sources"].items()
    ):
        raise ValueError("unexpected parent")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = StatementReader.load(PARENT).model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=0.00042, weight_decay=0.008)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00008)
    start = time.monotonic()
    history = []
    checksum = sha256()
    for i in range(1, steps + 1):
        cases = block(rng, size)
        for c in cases:
            checksum.update((c.text + "\n").encode())
        if any(len(c.chain) > MAX_DEPTH for row in cases for c in row.claims):
            raise ValueError("depth")
        opt.zero_grad(set_to_none=True)
        loss, _, _ = objective(model, cases, replace=0.09)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if i % 200 == 0 or i == 1:
            mark = dict(
                step=i,
                batch_loss=round(float(loss.detach()), 6),
                seconds=round(time.monotonic() - start, 2),
            )
            print(mark, flush=True)
            history.append(mark)
    save(model, OUT, meta["threshold"])
    meta["motion_transfer"] = dict(
        training=checksum.hexdigest(),
        seed=seed,
        steps=steps,
        batch=size,
        parent_sha256=meta["sha256"],
        progress=history,
    )
    meta["sources"].update(
        {
            p.name: digest(p)
            for p in (
                Path(__file__),
                ROOT / "statement_source_spans.py",
                ROOT / "statement_source_composed.py",
            )
        }
    )
    meta["sha256"] = digest(OUT)
    report.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    torch.set_num_interop_threads(1)
    train()
