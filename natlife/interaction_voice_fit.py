"""Fit acknowledgments using addressed, role-conditioned demonstrations."""

import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .dialogue_voice import BOS, EOS, MAX_NAME, MOODS, ROLES, VARIANTS
from .interaction_voice import ACTS, NAME, Acknowledge
from .timeline import symbols

LINES = {
    "play": "原来你喜欢我偶尔卖个关子呀。|好呀，有时我会先逗你一下。|听起来你还挺喜欢我调皮一点。|嗯，偶尔开个玩笑也挺有意思的。",
    "direct": "好，你喜欢我直接说结果。|懂了，你更喜欢我答得干脆些。|嗯，你喜欢直截了当的答法。|原来直接给答案更合你心意。",
    "less_play": "好的，我少开点玩笑。|听到了。我会收一收，不故意卖关子。|明白，我少绕弯子。|嗯，我会注意分寸，少逗你。",
    "less_direct": "你不喜欢太直接的答法。你希望我先讲题意，还是轻松点说？|好，你不喜欢我一上来就报答案。接下来想听我怎么说？|原来这样直说不太合你心意。你喜欢什么样的回应？|我听到了。你希望我多解释些，还是先跟你聊两句？",
    "only_play": "那这回就调皮一点。|好，今天先放松点。|行呀，就这回，我可以先逗你一下。|这回可以开个玩笑，对吧？",
    "only_direct": "这回认真答，明白。|嗯，这次我会直接一点。|好，只说这次，咱们直奔主题。|听到了，这回我不绕弯子。",
    "only_unknown": "这一次你想让我换种方式。想听我怎么说？|我先不猜别的。你这次想听哪种回答？",
    "unsure": "你是说我刚才的语气，还是说答案本身？|我想确认一下，你在说刚才的答法吗？",
    "rollback": "好，我撤回刚才那条评价。|刚才那次反馈已撤回。|好，刚才那次反馈不算了。|嗯，我不会再把刚才那句算进去。",
    "replay": "好，我改过来。你喜欢我答得俏皮些。|明白了，我刚才弄反了。你更喜欢我开个玩笑。",
    "redirect": "我改过来了，你更喜欢我直接答。|好，按你更正的意思，你喜欢我干脆一点。",
    "mismatch": "刚才我的答法跟你说的有点出入。你指的是哪次？|我不确定咱俩说的是同一次回答。你指的是哪一回？",
    "ambiguous": "你更希望我怎么答呢？我先不猜。|好，那你希望我换成什么样的答法？",
    "usual_play": "按前几次的反馈，你好像喜欢我先开个玩笑，再看要不要算。|我印象里你喜欢我答得俏皮点。今天也想这样吗？|有几次你都挺喜欢我调皮一点，不过这回还是看情况。|平时你似乎挺喜欢我偶尔卖个关子。",
    "usual_direct": "之前几次，你似乎更喜欢我直接答，少开玩笑。|我印象里你喜欢我认真点，直接给结果。|按以前的反馈，直接回答可能更合你心意。|我记得你平时更倾向于让我直接答。",
    "unclear": "我还拿不准你平常喜欢哪种答法。|我还没有把握说你平时喜欢我怎么答。|我不确定。你更喜欢我直接答，还是偶尔逗你一下？|之前的印象还不够清楚，我先不猜。",
    "temporary_conflict": "这回我先听你刚说的。以后怎么答，我再多留意。|明白。这回照你刚说的来，不急着当成习惯。",
    "none": "我没找到刚才能撤回的反馈。|上一轮没有可以撤销的答题评价。",
}
CAT = {
    "play": "好呀，那我偶尔藏一下答案，喵。|原来你喜欢我调皮呀，喵！|喵，我还可以偶尔逗你一下。|看来我偶尔卖个关子，你还挺喜欢的，喵。",
    "direct": "收到，喵。你喜欢我直接答。|好，我把答案摊在爪心，直接给你看。|懂了喵，你更喜欢干脆的回答。|你喜欢我直接报结果呀，喵。",
    "less_play": "好啦，喵，我少逗你。|我知道了，喵，我会少开点玩笑。",
    "usual_play": "喵，按之前几次的反馈，你好像喜欢我偶尔卖个关子。|我记得你挺喜欢我调皮一点的，喵。",
    "usual_direct": "喵，你平时好像更喜欢我直接说结果。|我记得你更喜欢干脆的回答，喵。",
    "unclear": "喵，我还拿不准你平时喜欢哪种答法。|我还不太确定，喵。你想让我直接说还是先逗逗你？",
    "rollback": "那句反馈撤回啦，喵。|喵，刚才那次评价不算啦。",
}


def examples():
    for role, items in (("none", LINES), ("cat", CAT)):
        for act, s in items.items():
            options = s.split("|")
            for v in range(VARIANTS):
                yield act, role, v, options[v % len(options)]


def run(seed=493237, steps=1950):
    out = ROOT / "adapters" / (NAME + ".pt")
    rep = ROOT / "results" / ("train_" + NAME + ".json")
    if out.exists() or rep.exists():
        raise FileExistsError(NAME)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rows = list(examples())
    alphabet = [0, 0, EOS] + sorted({token for *_, s in rows for token in symbols(s)})
    values = {k: i for i, k in enumerate(alphabet)}
    ids = torch.tensor([[ACTS.index(a), ROLES.index(role), v] for a, role, v, _ in rows])
    y = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor([BOS, *(values[u] for u in symbols(s)), EOS]) for *_, s in rows], batch_first=True
    )
    net = Acknowledge(alphabet, 128, styles=ACTS)
    net.voiced = tuple(sorted({(a, role) for a, role, _, _ in rows}))
    opt = torch.optim.AdamW(net.parameters(), lr=0.0043)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00017)
    stats = []
    for i in range(steps):
        ix = torch.randint(len(y), (32,))
        a, b, v = ids[ix].T
        ctx = net.condition(
            F.one_hot(a, len(ACTS)).float(),
            F.one_hot(b, len(ROLES)).float(),
            F.one_hot(torch.zeros_like(a), len(MOODS)).float(),
            F.one_hot(v, VARIANTS).float(),
            torch.zeros(len(ix), MAX_NAME),
        )
        seq = y[ix]
        pred, _ = net(ctx, seq[:, :-1])
        loss = F.cross_entropy(pred.transpose(1, 2), seq[:, 1:], ignore_index=0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if (i + 1) % 390 == 0:
            hits = sum(net.say(a, b, v) == s for a, b, v, s in rows)
            log = dict(step=i + 1, exact=hits, total=len(rows), loss=float(loss.detach()))
            print(log, flush=True)
            stats.append(log)
    if hits != len(rows):
        raise RuntimeError("incomplete reproduction")
    with out.open("xb") as f:
        torch.save(
            dict(
                schema=(ACTS, ROLES, VARIANTS),
                alphabet=alphabet,
                width=128,
                model=net.state_dict(),
                voiced=net.voiced,
            ),
            f,
        )
    data = dict(
        scope="Reproduction of synthetic demonstrations only.",
        seed=seed,
        steps=steps,
        params=sum(p.numel() for p in net.parameters()),
        stats=stats,
        distinct=len({s for *_, s in rows}),
        source={
            p: digest(ROOT / p)
            for p in (Path(__file__).name, "dialogue_voice.py", "interaction_voice.py")
        },
        sha256=digest(out),
    )
    with rep.open("x", encoding="utf8") as f:
        f.write(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    run()
