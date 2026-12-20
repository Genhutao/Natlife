"""Neural memory diagnostics. No system prompt and no hand-specified source at inference."""

import argparse
import json
import random
from dataclasses import asdict

import torch

from .concept_model import ConceptNatlife
from .concept_train import ROOT, batch, pack, scenario, tokenizer, tokens
from .continual import digest
from .model import NatlifeConfig

KINDS = ["direct", "implicit", "chain", "implicit_chain", "affect", "expired", "update"]
ABLATIONS = ["", "focus", "concept", "hop", "decay", "affect"]

# Separate manual probes. A one-token item, clarification or support action is the whole output space of this task.
MANUAL = [
    (["手机在盒子里。", "盒子在卧室里。", "雨伞在学校。"], "手机在哪个房间？", "卧室"),
    (["钥匙放在箱子。", "箱子放在客厅。", "先说说钥匙。"], "它在哪个房间？", "客厅"),
    (["钱包放在桌子。", "手机放在书架。", "钱包放在沙发。"], "钱包直接放在哪里？", "沙发"),
    (["妈妈把钢笔放进盒子。", "盒子被送到了办公室。"], "钢笔最后在哪儿？", "办公室"),
    (["我的日记收在书架上。", "书架在书房。", "现在我们聊日记。"], "它在哪个房间？", "书房"),
    (["小明的搭档是小红。", "小红感觉难过。", "小李感觉开心。"], "小明的搭档需要哪种回应？", "陪"),
    (["小明的搭档是小红。", "小红感觉开心。", "小李感觉难过。"], "小明的搭档需要哪种回应？", "赞"),
    (["小王跟小李一组。", "小李很生气。"], "应该怎么回应小王的搭档？", "听"),
    (["手机在盒子里。", "盒子在厨房。", "刚才说的是手机。", "钱包在桌子上。"], "它在哪个房间？", "厨房"),
    (["苹果放进箱子。", "箱子搬到了客厅。", "等等，换到厨房了。"], "苹果在哪个房间？", "厨房"),
    (["手机放在沙发。", "手机没有放在卧室。"], "手机直接放在哪里？", "沙发"),
    (["我早上把书挪到书房了。", "钥匙放在桌子上。"], "我的杯子在哪？", "问"),
]


def load(path):
    c = torch.load(path, map_location="cpu", weights_only=True)
    if c.get("mixture"):
        from .memory_mixture import MemoryMixture

        model = MemoryMixture(NatlifeConfig(**c["config"]))
        model.load_state_dict(c["model"])
        return model.eval()
    model = ConceptNatlife(
        NatlifeConfig(**c["config"]),
        log_age=c.get("mixed", False),
        lexical=c.get("natural", False),
        adaptive=c.get("adaptive", False),
        conflict=c.get("conflict", False),
    )
    model.load_state_dict(c["model"])
    return model.eval()


def expert_usage(model, result):
    if "strength" in result:
        return dict(
            context=model.context.behavior.last_active_experts,
            revision=model.revision.behavior.last_active_experts,
            revision_weight=float(result["strength"].sigmoid().item()),
        )
    return model.behavior.last_active_experts


@torch.inference_mode()
def stream(model, turns, q, limit=256):
    state = None
    for turn in turns:
        ids, l = pack([turn])
        state = model.remember(ids[:, None], l[:, None], state, limit=limit)
    if state is None:
        raise ValueError("empty history")
    result = model(*pack([q]), memory=state)
    n = state.key.shape[1]

    def source(k):
        i = result[k][0].argmax().item()
        return i + len(turns) - n if i < n else None

    return dict(
        token=tokenizer().decode([result["logits"][0].argmax().item()]),
        sources=[source(k) for k in ("focus", "first", "second")],
        gates=[round(float(x), 3) for x in result["decisions"][0].sigmoid()],
        experts=expert_usage(model, result),
        **(
            dict(third=source("third"), support=result["support"][0].sigmoid().tolist())
            if "support" in result
            else {}
        ),
    )


@torch.inference_mode()
def score(model, count=128, seed=11023, variant=False, extra=0, ablate=True):
    rng = random.Random(seed)
    scores = {}
    failure = []
    for kind in KINDS:
        runs = ABLATIONS if ablate else [""]
        row = {a or "full": 0 for a in runs}
        row["evidence"] = 0
        for start in range(0, count, 32):
            samples = [scenario(rng, True, kind, variant, extra) for _ in range(min(count - start, 32))]
            x, l, q, ql = batch(samples)
            state = model.remember(x, l)
            for a in runs:
                result = model(q, ql, memory=state, ablate=a)
                pred = result["logits"].argmax(-1)
                correct = pred == torch.tensor([tokens(s.target)[0] for s in samples])
                row[a or "full"] += int(correct.sum())
                if not a:
                    sourced = correct.clone()
                    for field in ("first", "second", "focus"):
                        labels = torch.tensor(
                            [
                                getattr(s, field) if field != "focus" or s.switches[0] else -100
                                for s in samples
                            ]
                        )
                        sourced &= (labels == -100) | (labels == result[field].argmax(-1))
                    row["evidence"] += int(sourced.sum())
                    if not correct.all() and not any(item["kind"] == kind for item in failure):
                        idx = int((~correct).nonzero()[0, 0])
                        failure.append(
                            dict(**asdict(samples[idx]), actual=tokenizer().decode([int(pred[idx])]))
                        )
        scores[kind] = row
    return dict(
        n=count * len(KINDS),
        per_kind=count,
        correct=sum(r["full"] for r in scores.values()),
        results=scores,
        examples_of_errors=failure,
    )


def run(path):
    torch.set_num_threads(3)
    m = load(path)
    report = dict(
        sha256=digest(path),
        standard=score(m),
        rephrased=score(m, 64, 739, variant=True, ablate=False),
        long=score(m, 64, 3901, extra=20, ablate=False),
        manual=[],
    )
    for turns, q, target in MANUAL:
        r = stream(m, turns, q)
        report["manual"].append(
            dict(turns=turns, query=q, target=target, **r, correct=r["token"] == target)
        )
    report["manual_correct"] = sum(r["correct"] for r in report["manual"])
    report["rates"] = torch.nn.functional.softplus(m.decay).tolist()
    (ROOT / "results" / f"eval_{path.stem}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(
        path.stem,
        [report[k]["correct"] for k in ["standard", "rephrased", "long"]],
        report["manual_correct"],
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    args = ap.parse_args()
    for name in args.names:
        run(ROOT / "adapters" / (name + ".pt"))
