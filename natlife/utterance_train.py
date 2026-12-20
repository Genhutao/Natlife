"""Train a small generative head on frozen, label-free memory features."""

import json
import random
import time

import torch
from torch.nn import functional as F

from .concept_eval import load
from .concept_train import MOODS, ROOT, Sample, batch, diverse, tokens
from .continual import digest
from .depth_train import depth_case
from .idle_train import episode
from .turn_curriculum import BOXES, natural_sample
from .utterance import BOS_ID, EOS_ID, Utterance

# These are supervision only. Inference does not import this module.
ACTIONS = {
    "陪": [
        "我在这儿陪你。想说什么都可以。",
        "听起来你有点难过，我陪你待一会儿吧。",
        "我陪着你，不急着想办法。",
    ],
    "赞": ["听到这个消息，我也替你开心！", "太好了，真替你高兴！", "替你开心！愿意多讲一点吗？"],
    "听": ["我先听你说，不急着给建议。", "我在听，你慢慢说。", "我听着，先不打断你。"],
    "等": ["不用着急，我们慢慢来。", "先缓一缓，准备好了再说。", "别紧张，我等你。"],
    "问": [
        "线索不够，我还不能确定。能再给一点提示吗？",
        "我不确定。能补充一点线索吗？",
        "我还不清楚，能说得具体一点吗？",
    ],
    "停": ["我先停下来。", "先暂停，等下一条消息。", "好，先不打扰了。"],
    "做": ["接着做还没完成的部分。", "继续手上的任务。", "继续之前的工作。"],
    "查": ["先查清上次失败的原因。", "先检查哪里出了问题。", "我想先核对失败的原因。"],
}


def reply(s, rng):
    if s.target in ACTIONS:
        return tokens(rng.choice(ACTIONS[s.target]))
    place = tokens(s.target)
    if s.switches[1] and s.first >= 0 and s.second >= 0 and s.third < 0:
        # Supervise copying both the destination and the container where it is unambiguous.
        boxes = [
            v for v in BOXES if v in s.turns[s.first] and (s.kind == "carry" or v in s.turns[s.second])
        ]
        if len(boxes) == 1:
            return tokens("去") + place + tokens("找") + tokens(boxes[0]) + tokens("。")
    return tokens("在") + place + tokens("。")


@torch.no_grad()
def prepare(m, head, rng, rounds):
    features, targets = [], []
    for i in range(rounds):
        n = rng.choice([8, 9, 12])
        samples = [
            episode(rng, n, varied=True, stale=rng.random() < 0.1)
            if j < 7
            else depth_case(rng, n)
            if j < 11
            else diverse(rng, n - 8)
            if j < 16
            else natural_sample(rng, n, Sample, MOODS, tokens, True)
            for j in range(32)
        ]
        x, l, q, ql = batch(samples)
        out = m(q, ql, memory=m.remember(x, l))
        feats = head.features(out, m.tok_emb.weight)
        predictions = out["logits"].argmax(-1).tolist()
        for j, s in enumerate(samples):
            if predictions[j] != tokens(s.target)[0]:
                continue
            features.append(feats[j])
            targets.append(torch.tensor([BOS_ID] + reply(s, rng) + [EOS_ID]))
    return torch.stack(features), torch.nn.utils.rnn.pad_sequence(
        targets, batch_first=True, padding_value=-100
    )


def train(steps=2400):
    torch.set_num_threads(4)
    torch.manual_seed(113)
    rng = random.Random(113)
    base = ROOT / "adapters" / "n1_mixture.pt"
    path = ROOT / "adapters" / "n1_voice.pt"
    m = load(base).requires_grad_(False)
    head = Utterance()
    vocab = F.normalize(m.tok_emb.weight, dim=-1)
    start = time.perf_counter()
    feats, seq = prepare(m, head, rng, 640)
    print(feats.shape, seq.shape, flush=True)
    used = seq[seq >= 0].unique()
    opt = torch.optim.AdamW(
        [
            dict(
                params=[v for k, v in head.named_parameters() if k not in ("bias", "precision")],
                lr=0.002,
            ),
            dict(params=[head.bias], lr=0.014),
            dict(params=[head.precision], lr=0.03),
        ]
    )
    nearby = (vocab[used] @ vocab.T).topk(18, dim=-1).indices.flatten().unique()
    record = dict(
        seed=113,
        steps=steps,
        rows=len(seq),
        trainable=sum(p.numel() for p in head.parameters()),
        parent_sha256=digest(base),
        log=[],
    )
    for step in range(1, steps + 1):
        full = step > steps - 230
        if step == steps - 229:
            for group in opt.param_groups:
                group["lr"] *= 0.25
        idx = torch.randint(len(seq), (16 if full else 48,))
        y = seq[idx]
        # Always include all training targets plus new negative examples. Decode against all 32768.
        candidates = (
            torch.arange(len(vocab))
            if full
            else torch.cat(
                (used, nearby[torch.randint(len(nearby), (720,))], torch.randint(len(vocab), (320,)))
            ).unique()
        )
        labels = torch.searchsorted(candidates, y[:, 1:].contiguous()).masked_fill(y[:, 1:] < 0, -100)
        f = feats[idx].clone()
        # Present near-matches on either side of a bridge, with no answer labels at inference.
        for j, sign in ((2, 1), (5, -1)):
            mask = torch.rand(len(idx)) < 0.25
            noise = vocab[torch.randint(len(vocab), (len(idx),))]
            strength = 0.28 + 0.46 * torch.rand(len(idx), 1)
            original = f[:, j]
            perturbed = F.normalize(original * (1 - strength) + noise * strength, dim=-1)
            cost = 1 - (perturbed * original).sum(-1)
            f[mask, 7] -= sign * cost[mask, None]
            f[mask, j] = perturbed[mask]
        pred, _ = head(
            f + 0.01 * torch.randn_like(f),
            vocab[y[:, :-1].clamp_min(0)],
            vocab[candidates],
            candidates=candidates,
        )
        loss = F.cross_entropy(pred.transpose(1, 2), labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % 200 == 0:
            row = dict(
                step=step, loss=round(loss.item(), 4), elapsed=round(time.perf_counter() - start, 2)
            )
            record["log"].append(row)
            print(row, flush=True)
    torch.save(dict(model=head.state_dict(), parent_sha256=record["parent_sha256"]), path)
    record["precision"] = head.precision.item()
    record["sha256"] = digest(path)
    (ROOT / "results" / "train_n1_voice.json").write_text(json.dumps(record, indent=2), encoding="utf8")


if __name__ == "__main__":
    train()
