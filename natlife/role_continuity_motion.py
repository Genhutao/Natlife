"""Fit a new action projection while retaining the trained transition and copy checks."""

import argparse
import json
from itertools import product
from pathlib import Path

import torch
from torch.nn import functional as F

from .continual import digest
from .neural_dialogue import restore
from .role_goal_plan import MOTION, Speller, vector

ROOT = Path(__file__).resolve().parent

# Each utterance must work when the address contains a landmark, a transport
# facility, a modified noun or the obstruction itself. Training data only.
LINES = {
    "none": ("", "", ""),
    "open": (
        "O这边过不去，能请你帮我开条路吗？",
        "我被拦在O这儿了，能不能帮忙放行？",
        "能帮我把通路打开吗？我现在卡在O这边了。",
    ),
    "illuminate": (
        "O太暗了，能借盏灯给我吗？",
        "我看不清O的情况，能帮忙照个亮吗？",
        "可以借我一支火把吗？O实在太黑了。",
    ),
    "cross": (
        "O这边没法过去，能借条船送我到对面吗？",
        "我在O这边受阻了，你知道哪儿能坐船过去吗？",
        "能帮我找条船吗？从O这边走不通。",
    ),
    "guide": (
        "去O该往哪边走？你能指个方向吗？",
        "我不认得去O的路，可以请你带我一程吗？",
        "能替我指指路吗？我得赶到O。",
    ),
    "lift": (
        "能帮我把O抬起来吗？我一个人抬不动。",
        "O太沉了，能不能一起把它搬走？",
        "请搭把手，和我一起抬O好吗？",
    ),
    "reach": (
        "O太高了，能帮我取下来吗？",
        "我够不着O，可以请你替我拿下来吗？",
        "能想办法把O取下来吗？我够不到。",
    ),
    "mend": (
        "能借我一点针线补好O吗？",
        "O破了，能请你帮我缝上吗？",
        "想请你帮我补一补O，可以吗？",
    ),
    "tend": (
        "我伤到了O，能扶我一把吗？",
        "O伤得不轻，能陪我去找大夫吗？",
        "可以扶我到安全的地方吗？我的O受伤了。",
    ),
    "other_gate": (
        "我先绕开O，找找其他通道。",
        "我去O附近看看有没有别的入口。",
        "O这边行不通，我去打听别的路。",
    ),
    "wait_light": (
        "我先停下，等O亮一些再走。",
        "O这边看不清，我去别处借一盏灯。",
        "我先找人借盏灯，照亮O再往前走。",
    ),
    "seek_bridge": (
        "O这边走不通，我去打听哪里还有渡口。",
        "我先在O附近打听一下，看看还有哪座桥能走。",
        "我换个方向，去找离O最近的渡口。",
    ),
    "ask_path": (
        "我去找块路牌，看看O在哪个方向。",
        "我找个行人问问去O的路。",
        "我翻翻地图，找出去O的路线。",
    ),
    "use_cart": (
        "我找辆小车来运O。",
        "我先去叫其他人一起搬O。",
        "那我去借一辆推车，再来取O。",
    ),
    "ladder": (
        "我找找有没有工具能把O取下来。",
        "我去请别人帮忙取下O。",
        "我去借根长杆，看看能不能够到O。",
    ),
    "sewing": (
        "我去找针线，试着自己补好O。",
        "我带上O，去找附近的裁缝。",
        "我先把O收好，找个地方修补。",
    ),
    "rest": (
        "我先停一停，免得O伤得更重。",
        "我找个地方歇脚，请人看看我的O。",
        "我暂时不走了，先找人检查O的伤势。",
    ),
}


def train(base, name, seed):
    if any(
        not k.startswith("role_continuity_") or not k.replace("_", "").isalnum() for k in (base, name)
    ):
        raise ValueError(name)
    path = ROOT / "adapters" / (name + ".pt")
    report = ROOT / "results" / (name + "_train.json")
    if path.exists() or report.exists():
        raise FileExistsError(name)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    checkpoint = restore(base)
    grid = list(product(*MOTION))
    lines = [LINES[act][MOTION[1].index(variant)] for act, variant in grid]
    if any(
        s.count("O") != int(action != "none") or "P" in s or "G" in s
        for (action, _), s in zip(grid, lines, strict=True)
    ):
        raise ValueError("invalid motion address")
    steps = max(map(len, lines)) + 1
    vocab = "\0" + "".join(sorted(set("".join(lines))))
    target = torch.tensor(
        [[vocab.index(c) for c in s] + [0] + [-100] * (steps - len(s) - 1) for s in lines]
    )
    x = vector(grid, MOTION)
    layer = Speller(MOTION, steps, vocab)
    opt = torch.optim.AdamW(layer.parameters(), lr=0.004)
    log = []
    for i in range(1, 451):
        opt.zero_grad(set_to_none=True)
        scores = layer(x)
        loss = F.cross_entropy(scores.flatten(0, 1), target.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(layer.parameters(), 1.5, error_if_nonfinite=True)
        opt.step()
        if i == 1 or i % 100 == 0 or i == 450:
            exact = ((scores.argmax(-1) == target) | target.lt(0)).all(1)
            log.append(
                {
                    "step": i,
                    "loss": round(float(loss.detach()), 6),
                    "exact": int(exact.sum()),
                    "rows": len(grid),
                }
            )
    layer.eval()
    with torch.inference_mode():
        if [layer.spell(factors) for factors in grid] != lines:
            raise RuntimeError("incomplete learned phrases")
    checkpoint.update(motion_schema=MOTION, motion_dictionary=(steps, vocab), motion=layer.state_dict())
    with path.open("xb") as handle:
        torch.save(checkpoint, handle)
    stats = {
        "base": base,
        "seed": seed,
        "steps": 450,
        "threads": 1,
        "device": "cpu",
        "training_grid": log,
        "params": sum(p.numel() for p in layer.parameters()),
        "source": digest(Path(__file__)),
        "sha256": digest(path),
        "base_sha256": digest(path.with_name(base + ".pt")),
    }
    with report.open("x", encoding="utf8") as stream:
        json.dump(stats, stream, indent=2)
        stream.write("\n")
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="role_continuity_avg50")
    p.add_argument("--name", default="role_continuity_motion")
    p.add_argument("--seed", type=int, default=34091)
    train(**vars(p.parse_args()))
