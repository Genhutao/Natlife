"""Training-only supervision for N1's limited scene simulation and voice factors."""

import argparse
import json
from itertools import product
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .role_goal_model import AFFECT, INTENT, OBSTACLE
from .role_goal_plan import (
    ACTIONS,
    AIM,
    CAST,
    FORMAT,
    MOTION,
    PHASES,
    READ,
    VARIANTS,
    WRITE,
    Planner,
    vector,
)


def simulate(intent, phase, before, observed, block, goal):
    mood = observed if observed != "none" else before
    if intent == "scene" and observed == "none":
        mood = "none"
    active = goal == "present" and block != "none"
    phase = "idle" if not active else "blocked" if intent in ("scene", "alter") else phase
    act = "silent"
    motion = "none"
    pace = "normal"
    if intent in ("stop", "reset"):
        return "idle", "none", "silent", "none", "normal"
    if active and intent not in ("cast", "pass"):
        if intent == "deny":
            phase, act = "declined", "adapt"
            mood = "sad" if before in ("uneasy", "hope") else "steady"
        elif intent == "grant":
            phase, act, mood = "free", "accept", "relief"
        elif intent == "purpose":
            act = "explain"
        elif phase in ("free", "moving"):
            phase, act = "moving", "advance"
        elif phase == "declined":
            act = "pause" if mood == "sad" and intent == "emotion" else "adapt"
        elif phase == "blocked":
            act = "specify" if intent in ("help", "next", "line") else "ask"
        if act in ("ask", "specify", "adapt"):
            motion = ACTIONS[OBSTACLE.index(block) + (8 if act == "adapt" else 0)]
            if mood in ("uneasy", "anger"):
                pace = "urgent"
            elif mood in ("sad", "steady"):
                pace = "deliberate"
    return phase, mood, act, motion, pace


def course(rng, n):
    # Most updates come from sequential rollouts. Random restarts sample rare
    # combinations like permission immediately after a refusal, or a new scene.
    rows = []
    while len(rows) < n:
        phase = rng.choice(PHASES)
        mood = rng.choice(AFFECT)
        block = rng.choice(OBSTACLE[1:])
        for ix in range(7):
            intent = rng.choice(
                INTENT + ("help", "next", "emotion", "line", "scene", "alter", "deny", "grant")
            )
            if intent in ("scene", "alter") or ix == 0:
                block = rng.choice(OBSTACLE[1:]) if rng.random() < 0.92 else "none"
                goal = "present" if rng.random() < 0.90 else "absent"
            feeling = (
                rng.choice(AFFECT[1:])
                if intent in ("scene", "emotion") and rng.random() < 0.80
                else "none"
            )
            x = (intent, phase, mood, feeling, block, goal)
            y = simulate(*x)
            rows.append((x, y))
            phase, mood = y[:2]
            if phase == "idle":
                break
    return rows[:n]


POSTURE = {
    "cat": (
        "（仰起脸）喵，|喵呜，|（抬起一只爪子）喵，",
        "（耳朵紧贴着脑袋）喵，|（急得直打转）喵，|（尾巴紧紧绕着爪子）喵，",
        "（尾巴高高翘起）喵！|（眼睛一亮）喵，|（耳朵一下竖起来）喵呜！",
        "（尾巴猛地一甩）喵！|（背上的毛都竖起来了）喵，|（爪子在地上挠了挠）喵，",
        "（松了口气，尾巴垂下来）喵，|（放松了爪子）喵呜，|（轻轻呼噜起来）喵，",
        "（耷拉着耳朵）喵……|（爪尖蹭着地）喵呜……|（垂下眼睛）喵，",
        "（蹲好，深吸一口气）喵，|（尾巴慢慢扫过地面）喵，|（抬眼望过来）喵呜，",
    ),
    "knight": (
        "（抬起面甲）|（行了个礼）|（按剑致意）",
        "（攥紧缰绳）|（匆忙掀开面甲）|（盔甲里传出急促的喘息）",
        "（挺起胸膛）|（眼里有了光）|（满怀期待地抬起头）",
        "（紧咬牙关）|（甲片随着拳头收拢咔哒作响）|（强压怒火）",
        "（长舒一口气）|（紧绷的肩膀松弛下来）|（松开紧握的剑柄）",
        "（低下头盔）|（神色黯淡）|（沉默片刻，低声道）",
        "（站稳了，郑重地说）|（扶正头盔）|（收起剑，平静地说）",
    ),
    "villain": (
        "（眯起眼）|（慢悠悠地鼓了两下掌）|（嘴角微微上扬）",
        "（笑容有些僵硬）|（悄悄抹去额角的汗）|（不耐地踱了几步）",
        "（眸中闪过一丝兴奋）|（露出志在必得的笑）|（愉快地扬眉）",
        "（冷笑一声）|（声音冷了下来）|（指节攥得发白）",
        "（终于舒展了眉头）|（假装若无其事地松了口气）|（轻轻笑了起来）",
        "（笑容慢慢消失）|（掩不住眼底的失落）|（苦笑了一声）",
        "（不动声色地抬眼）|（缓缓开口）|（语气平静得出奇）",
    ),
    "named": (
        "（走近一步）|（抬起头）|（轻轻招手）",
        "（有些发抖）|（急得声音都变了）|（不安地望着你）",
        "（眼睛发亮）|（欣喜地笑了）|（期待地看着你）",
        "（深吸一口气，压住火气）|（皱紧眉头）|（气得声音发颤）",
        "（长出了一口气）|（露出放松的笑容）|（终于松了口气）",
        "（垂下眼帘）|（强忍住眼泪）|（声音低了下来）",
        "（镇定地说）|（定了定神）|（平静地开口）",
    ),
}
EXPRESS = {
    "silent": "||",
    "ask": "我得G。|我想G。|我正准备G。",
    "specify": "我想G。说具体点，|为了G，|我得G，所以",
    "explain": "是为了G。这件事我记着呢。|我这么做，是想G。|我心里惦记着一件事，就是G。",
    "adapt": "我还是想G。|我还得G。|G这件事我还没放弃。",
    "accept": "谢谢！这下我可以G了。|多亏你帮忙，我这就动身，争取早点G。|太好了！我可以接着想办法G了。",
    "advance": "我继续往前走，争取早点G。|趁现在顺利，我打算一鼓作气G。|接下来，我就全力G。",
    "pause": "我想先缓口气。我还想G。|容我想一想，怎么才能G。|让我静一会儿吧。我还惦记着G。",
}
ACT = {
    "none": "||",
    "open": "能替我打开O，让我过去吗？|麻烦你把O打开，放我过去吧。|请开一下O，让我过去好吗？",
    "illuminate": "O太黑了，能借我盏灯照路吗？|能帮我照亮O吗？|请拿盏灯来，帮我照照O吧。",
    "cross": "O拦着路，能借条船送我过去吗？|你能带我坐船过O吗？|能帮我找条船，渡过O吗？",
    "guide": "能给我指指去O的路吗？|你能带我到O吗？|请告诉我O在哪边，好吗？",
    "lift": "能搭把手，和我一起抬O吗？|请帮我把O搬过去吧。|能帮我抬一抬O吗？",
    "reach": "能替我把O取下来吗？|请帮我拿下高处的O吧。|你能帮我把O拿下来吗？",
    "mend": "能帮我把O缝好吗？|可以借我针线补补O吗？|请帮我修补一下O，好吗？",
    "tend": "我伤了O，能扶我一下吗？|O受伤了，能陪我去找人帮忙吗？|请扶我一下好吗？我伤到了O。",
    "other_gate": "既然O过不去，我去找别的入口。|那我就绕开O，找找别的路。|我先看看O附近还有没有其他通道。",
    "wait_light": "我先留在原地，等O亮一点再走。|那就等天亮再穿过O吧。|我去借一盏灯，再回O。",
    "seek_bridge": "我沿着O找找看，说不定有桥。|那我去找一座能过O的桥。|我先看看O附近有没有渡口。",
    "ask_path": "我去路口看看有没有指向O的路牌。|我去问别的行人怎么到O。|我再找找地图，看看O在哪。",
    "use_cart": "我去找辆推车来运O。|我找其他人一起来抬O。|先去借辆小车，再回来搬O。",
    "ladder": "我去借工具来取O。|我再去找人帮忙把O拿下来。|我找根长杆试试，看能不能够到O。",
    "sewing": "我去附近的裁缝铺修补O。|我先把O收好，另找针线。|那我去找人补一补O。",
    "rest": "我先停下，免得O伤得更重。|那我先歇下，等人来看看O。|我先找人看看受伤的O。",
}


def phrase(index, keys):
    v = VARIANTS.index(keys[-1])
    if index == 0:
        role, mood, peer, _ = keys
        return POSTURE[role][AFFECT.index(mood)].split("|")[v] + ("P，" if peer == "present" else "")
    if index == 1:
        act, pace, _ = keys
        lead = ""
        if act in ("ask", "specify", "adapt"):
            lead = {"normal": "", "urgent": "时间紧，", "deliberate": "让我想想。"}[pace]
        return lead + EXPRESS[act].split("|")[v]
    return ACT[keys[0]].split("|")[v]


def voice_table(index, schema):
    grid = list(product(*schema))
    lines = [phrase(index, row) for row in grid]
    maxlen = max(map(len, lines)) + 1
    vocab = "\0" + "".join(sorted(set("".join(lines))))
    targets = torch.tensor(
        [[vocab.index(c) for c in s] + [0] + [-100] * (maxlen - len(s) - 1) for s in lines]
    )
    return (maxlen, vocab), vector(grid, schema), targets


def teach(name, seed, steps):
    if not name.startswith("n1_role_goal") or not name.replace("_", "").isalnum():
        raise ValueError("invalid output")
    path = ROOT / "adapters" / (name + ".pt")
    if path.exists():
        raise FileExistsError(path)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    rng = Random(seed)
    torch.manual_seed(seed)
    tables = [voice_table(i, s) for i, s in enumerate((CAST, AIM, MOTION))]
    dictionaries = [row[0] for row in tables]
    model = Planner(dictionaries)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0005)
    stats = {
        "name": name,
        "seed": seed,
        "steps": steps,
        "source": digest(ROOT / "role_goal_teach.py"),
        "model": digest(ROOT / "role_goal_plan.py"),
        "params": sum(t.numel() for t in model.parameters()),
        "log": [],
    }
    t = monotonic()
    for i in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        rows = course(rng, 256)
        x = vector([x for x, _ in rows], READ)
        ys = torch.tensor(
            [[schema.index(c) for schema, c in zip(WRITE, y, strict=True)] for _, y in rows]
        )
        prog = model.transition(x)
        loss = sum(F.cross_entropy(head, y) for head, y in zip(prog, ys.T, strict=True))
        hits = sum((head.argmax(-1) != y).long() for head, y in zip(prog, ys.T, strict=True)).eq(0).sum()
        misses = []
        if i <= 450:
            for voice, (_, features, target) in zip(model.voices, tables, strict=True):
                logits = voice(features)
                loss = loss + F.cross_entropy(logits.flatten(0, 1), target.flatten())
                misses.append(int(((logits.argmax(-1) != target) & target.ge(0)).any(1).sum()))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if i == 1 or i % 200 == 0 or i == steps or i == 450:
            log = {
                "step": i,
                "time": round(monotonic() - t, 2),
                "loss": round(float(loss.detach()), 5),
                "policy_hits": int(hits),
                "total": len(rows),
                "voice_misses": misses,
            }
            stats["log"].append(log)
            print(log, flush=True)
    with torch.inference_mode():
        for voice, (_, features, targets) in zip(model.voices, tables, strict=True):
            pred = voice(features).argmax(-1)
            if ((pred != targets) & targets.ge(0)).any():
                raise ValueError("invalid voice")
    tmp = path.with_suffix(".pending")
    torch.save({"model": model.state_dict(), "format": FORMAT, "dictionaries": dictionaries}, tmp)
    tmp.replace(path)
    stats["sha256"] = digest(path)
    (ROOT / "results" / ("role_goal_train_" + name + ".json")).write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="n1_role_goal_policy")
    p.add_argument("--seed", type=int, default=997221)
    p.add_argument("--steps", type=int, default=1900)
    teach(**vars(p.parse_args()))
