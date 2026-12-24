"""Train the compact role reader with local polarity embeddings, synthetic data only."""

import argparse
import json
from collections import Counter
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .neural_dialogue import restore
from .role_entry import LABELS, VARIANTS, RoleEntry
from .role_entry_data import QUESTIONS, sample
from .verbatim import encode

# Development diagnostics. No diagnostic string is used in the optimizer.
DEV = {
    "cat": "扮演小猫吧|请扮演小猫|扮演一只小猫|演小猫|你能扮演猫咪吗|你来扮演小花猫吧|请演一只小橘猫呀",
    "villain": "可以演坏人吗|能不能扮演反派呀|你来扮个坏蛋|演反派吧|麻烦你演个大魔王",
    "knight": "扮演骑士吧|请你来演一位骑士|做个骑士吧|可以演守城骑士吗|演一个骑士",
    "describe": "扮演一个喜欢我的角色|你可以演一个深爱我的人吗|请扮演一个总是关心我的角色|演个暗恋我的人物",
    "block": (
        "他说扮演小猫吧|她说：“请扮演小猫”|不要扮演小猫|别演坏人|不是让你扮演骑士|我来演反派|"
        "我没让你扮演小猫|请复述扮演小猫吧|我只是转述，扮演小猫吧|我拒绝扮演小猫|如果我说扮演小猫吧会怎么样"
    ),
    "stay": "别退出角色|不要退出角色扮演|不要停演|先别结束扮演|别出戏|还没让你退出角色呢",
    "exit": "暂停角色扮演|请暂停扮演|退出角色扮演|不演了|先别演了|结束角色扮演吧",
    "pass": (
        "我叫小猫|你叫小猫|我叫阿梨|你扮演苏禾|请你扮演林岚|请扮演名叫小雨的小猫|你扮演骑士，名字叫风舟|"
        "你演坏人，叫阿晴|你叫什么名字|我家的小猫跑了|我喜欢小猫|猫咪走丢了|这个坏人是谁|今天很开心|"
        "我把雨伞放在门口|你喜欢我吗|你是一个喜欢我的角色吗|我想看看那只猫|请陪我聊一会|骑士的任务是找钥匙"
    ),
}
CASES = {text: kind for kind, items in DEV.items() for text in items.split("|")}


def train(name, seed, steps, size, *, draw=sample, excluded=()):
    if not name.startswith("n1_role_entry") or not name.replace("_", "").isalnum():
        raise ValueError("invalid checkpoint name")
    path = ROOT / "adapters" / (name + ".pt")
    if path.exists():
        raise FileExistsError(path)
    rng = Random(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    start = monotonic()
    rows = []
    while len(rows) < steps * size:
        row = draw(rng)
        if row[0] not in CASES and row[0] not in excluded:
            rows.append(row)
    vocab = sorted({int(v) for text in set(x for x, _ in rows) for v in encode([text])[0].tolist()})
    letters = ("", *sorted(set("".join(QUESTIONS))))
    width = max(map(len, QUESTIONS)) + 1
    dictionary = (width, letters)
    model = RoleEntry(vocab, dictionary)
    with torch.no_grad():
        source = restore("n1_polarity")["model"]["tok_emb.weight"]
        model.embedding.weight[2:].copy_(source[vocab] * 10)
        model.embedding.weight[1].copy_(source[vocab].mean(0) * 10)
        del source
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.009)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00012)
    answer = torch.tensor([[letters.index(x) for x in q] + [0] * (width - len(q)) for q in QUESTIONS])
    stats = dict(
        name=name,
        seed=seed,
        steps=steps,
        batch=size,
        parent="n1_polarity",
        params=sum(x.numel() for x in model.parameters()),
        train=Counter(k for _, k in rows),
        unique=len(set(t for t, _ in rows)),
        development_overlap=len(set(t for t, _ in rows) & CASES.keys()),
        cpu_threads=2,
        log=[],
    )
    for step in range(steps):
        batch = rows[step * size : (step + 1) * size]
        ids = encode([x for x, _ in batch])
        mask = (torch.rand(ids.shape) < 0.018) & ids.ne(0)
        ids[mask] = 1
        target = torch.tensor([LABELS.index(k) for _, k in batch])
        logits = model(ids)
        loss = F.cross_entropy(logits, target, label_smoothing=0.001)
        if step < 180:
            loss = loss + F.cross_entropy(model.voice(torch.eye(len(VARIANTS))).transpose(1, 2), answer)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.3, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if step == 0 or (step + 1) % 200 == 0 or step + 1 == steps:
            point = dict(
                step=step + 1, loss=round(loss.item(), 4), elapsed=round(monotonic() - start, 2)
            )
            stats["log"].append(point)
            print(point, flush=True)
    model.eval()
    assert tuple(model.describe(i) for i in range(len(VARIANTS))) == QUESTIONS
    tmp = path.with_suffix(".pending")
    torch.save(
        dict(
            schema=(LABELS, VARIANTS), model=model.state_dict(), dictionary=dictionary, vocabulary=vocab
        ),
        tmp,
    )
    tmp.replace(path)
    restored = RoleEntry.load(name)
    results = []
    for text, kind in CASES.items():
        pred = restored.perceive(text)
        results.append(
            dict(text=text, expected=kind, actual=pred.kind, confidence=round(pred.confidence, 5))
        )
    errors = [x for x in results if x["actual"] != x["expected"]]
    stats.update(
        development=results,
        passed=len(results) - len(errors),
        total=len(results),
        sha256=digest(path),
        sources={p.name: digest(p) for p in ROOT.glob("role_entry*.py")},
    )
    (ROOT / "results" / (name + "_train.json")).write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )
    print(stats["passed"], stats["total"], errors, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="n1_role_entry")
    p.add_argument("--seed", type=int, default=624335)
    p.add_argument("--steps", type=int, default=1050)
    p.add_argument("--size", type=int, default=48)
    train(**vars(p.parse_args()))
