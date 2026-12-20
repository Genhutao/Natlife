"""Synthetic and authored utterance supervision. Only the learned weights are deployed."""

import json
import random
import time

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .dialogue_examples import REPLIES
from .dialogue_state import MAX_NAME, MOODS, ROLES, STYLES
from .dialogue_voice import BOS, EOS, VARIANTS, DialogueVoice
from .timeline import symbols

TEXT = {
    **REPLIES,
    "other": (
        "嗯，我在听。你想从哪儿聊起？",
        "我还没完全跟上。能再说具体一点吗？",
        "你愿意多说一点吗？",
        "这部分我还不太确定。",
    ),
    "yes": ("能",),
    "no": ("不能",),
    "repeat": ("你希望我回答前面哪件事？",),
    "surprise": ("怎么啦？", "刚才哪句话让你意外了？", "咦，怎么了？", "嗯？我在。"),
    "role_keep": ("我还在呢。咱们继续。",),
    "role_exit": (
        "好，先演到这里。我是 N1。",
        "好，回到正常聊天。",
        "这段先收尾啦。",
        "好，我们接着聊。",
    ),
    "named": (
        "我是@。你想跟我说什么？",
        "嗯，我是@，请多指教。",
        "我叫@。很高兴见到你。",
        "叫我@就好。",
    ),
    "cat": (
        "喵呜。小猫悄悄蹭了蹭你的手。",
        "喵～要摸摸我的耳朵吗？",
        "（轻轻跃上窗台）喵？",
        "小猫歪着头，朝你伸出爪子。",
    ),
    "villain": (
        "如今整座城都在我手里。你还要赌吗？",
        "（合上怀表）迟了，你的盟友已经走了。",
        "王座归谁，由我来定。",
        "你以为我会在这里认输？",
    ),
    "knight": (
        "（俯身行礼）殿下，听候您的差遣。",
        "我会守在门前，殿下。",
        "（举起盾牌）您的骑士到了。",
        "请放心，殿下。我将与您同行。",
    ),
    "see": (
        "不能。我只能读到你发来的文字。",
        "我看不见你周围的环境，也听不到声音。",
        "我没有接入你的摄像头或麦克风。",
        "不能，我只收到你输入的内容。",
    ),
    "self_feel": (
        "我能根据对话调整回应。至于主观感受，我没法证明自己有。",
        "我有可变化的内部状态，还不能确定那算不算感受。",
        "我能识别一些情绪线索，没法确认自己有人的感受。",
        "我无法证实自己有主观体验。",
    ),
    "role_talk": ("你希望接下来发生什么？", "接下来想怎么演？"),
    "noted": ("嗯，我听到了。", "好，我记下这件事了。", "收到。", "嗯，记下了。"),
    "self_remember": ("我还缺少明确的线索。",),
    "correct": (
        "刚才的回答可能有误。你指的是哪一部分？",
        "谢谢你指出来，我先不沿用刚才的判断。",
        "我可能理解错了。我们重新理一理。",
        "先撤回我刚才的说法。你指的是哪一点？",
    ),
    "hint": ("能再给一点线索吗？",),
    "topic": ("好，换个话题。", "先放一放。想聊点什么？", "好呀，从哪里开始？", "那就翻篇吧。"),
    "uncertain": (
        "我还不确定你指的是哪件事。",
        "能再给一点线索吗？",
        "我怕自己猜错了，你指什么？",
        "我还没弄明白。能具体说说吗？",
    ),
    "check": (
        "我想先弄清哪一步出错了。",
        "得先核对失败时的实际结果。",
        "我想看看预期和结果在哪里分开了。",
        "先找出上一次出错的位置。",
    ),
    "plan": (
        "先明确目标，再挑一件能立即验证的小事。",
        "我先梳理一下目标和手头的条件。",
        "我想先把这件事分成可以检查的小步。",
        "先看看还缺哪些信息。",
    ),
    "compose": (
        "下一步可以写下预期结果，再做一次最小尝试。",
        "第一步，列出已知条件和还要确认的地方。",
        "先试一个最小的例子，记下结果。",
        "第一步，选一个能直接检查的目标。",
    ),
    "quiet": ("",),
    "recall": ("我想起了@。", "刚才提到了@。", "我记得是@。", "我想到的是@。"),
    "reflect": ("我想先听听你的感受。",),
    "ask": ("可以再说清楚一点吗？",),
}
ACTING = {
    "cat": {
        "identity": "我是一只小猫，喵。",
        "affection": "喜欢呀，喵～（轻轻蹭蹭你的手）",
        "role_keep": "喵，我还在呢。（尾巴绕着你的手腕）",
        "surprise": "（竖起耳朵）喵？怎么啦？",
        "role_talk": "（小猫眨眨眼，凑近了一点）喵。",
        "greet": "喵～你来啦！",
    },
    "knight": {
        "identity": "我是守护您的骑士，殿下。",
        "affection": "喜欢您，殿下。请允许我陪您走完这一程。",
        "role_keep": "我仍在您身旁，殿下。",
        "surprise": "殿下，出什么事了？",
        "role_talk": "（向前一步）殿下，我会守住这道门。",
        "greet": "向您致意，殿下。",
    },
    "villain": {
        "identity": "我是坐在这座王城暗处的那个人。",
        "affection": "哼，喜欢。别以为这能让我让出王位。",
        "role_keep": "我的戏还没落幕，别急。",
        "surprise": "怎么，这就让你吃惊了？",
        "role_talk": "（指尖敲着王座）你想拿什么来和我谈条件？",
        "greet": "你终于敢来见我了。",
    },
    "named": {
        "identity": "我叫@。",
        "affection": "喜欢呀，我想多陪你一会儿。",
        "role_keep": "我还在呀，我是@。",
        "surprise": "怎么啦，是我吓到你了吗？",
        "role_talk": "（轻轻点头）好，我跟着你。",
        "greet": "你好呀，我是@。",
    },
}
REFLECT = {
    "lonely": "你刚说想有人陪。我还在这儿。",
    "sad": "我记得你说心里难受。你不用急着振作。",
    "angry": "刚才那件事让你很生气，我还在听。",
    "anxious": "听起来你还有些担心。要不要一起理一理？",
    "happy": "刚才的好消息，我还想多听一点。",
    "relieved": "听你说已经好些了，咱们可以缓一缓。",
}
ADVICE = {
    "lonely": "可以先给一个你想念的人发句问候，或者我们先聊会儿。",
    "sad": "难过的时候，先给自己留点时间。要不要说说最难受的那一刻？",
    "angry": "先把想说的话写下来，等气缓一些再决定要不要发。",
    "anxious": "把最担心的事写成一句话，再找一件现在能做的小事。",
    "happy": "可以把这份喜悦记下来，或分享给愿意听的人。",
    "relieved": "先歇一歇，再回头看看什么办法帮你缓了过来。",
}


def supervision(style, role, mood, variant, available):
    options = TEXT[style]
    if style in ACTING.get(role, {}):
        options = [ACTING[role][style]]
    if style == "reflect" and mood in REFLECT:
        options = [REFLECT[mood]]
    if style == "advice" and mood in ADVICE:
        options = [ADVICE[mood]]
    content = options[variant % len(options)]
    if "@" in content and not available:
        content = TEXT["uncertain"][variant]
    return content


def corpus():
    # The decoder emits a pointer at each position in the arbitrary copied entity.
    for style in STYLES:
        for role in ROLES:
            for mood in MOODS:
                for variant in range(VARIANTS):
                    for size in (
                        [0, 1, 2, 3, 4, 5, 6, 7, 8]
                        if style in ("recall", "named") or role == "named" and style in ACTING["named"]
                        else [0]
                    ):
                        reply = supervision(style, role, mood, variant, size)
                        yield style, role, mood, variant, size, reply


def train(steps=3000, situated=False):
    rng = random.Random(636)
    torch.manual_seed(636)
    torch.set_num_threads(3)
    rows = list(corpus())
    base = len(rows)
    events = 0
    labels = [0] * base
    if situated:
        import hashlib

        from .affect_data import partition

        lessons = partition()[0]
        training_id = hashlib.sha256(
            repr([(m, c, t[:3]) for m, c, t, r in lessons]).encode()
        ).hexdigest()
        events = 1 + len(lessons)
        for index, (mood, _, _, answers) in enumerate(lessons, 1):
            for style in (mood, "reflect"):
                for role in ROLES:
                    for v in range(VARIANTS):
                        rows.append((style, role, mood, v, 0, answers[v % 2]))
                        labels.append(index)
        gold = torch.tensor(labels)
        sensitive = torch.tensor([float(s in MOODS[1:] or s == "reflect") for s in STYLES])
    alphabet = [0, 0, EOS] + sorted(
        set(i for row in rows for i in symbols(row[-1]) if i != ord("@") + 8)
    )
    vocab = {v: i for i, v in enumerate(alphabet)}
    m = DialogueVoice(alphabet, width=192 if situated else 144, events=events)
    examples = []
    by_style = {s: [] for s in STYLES}
    for style, role, mood, variant, size, reply in rows:
        prev = [BOS]
        for code in symbols(reply):
            if code == ord("@") + 8:
                prev.extend(range(len(alphabet), len(alphabet) + size))
            else:
                prev.append(vocab[code])
        prev.append(EOS)
        if len(examples) < base:
            by_style[style].append(len(examples))
        examples.append((STYLES.index(style), ROLES.index(role), MOODS.index(mood), variant, size, prev))
    features = torch.tensor([e[:-1] for e in examples])
    ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(e[-1]) for e in examples], batch_first=True)
    targets = torch.tensor([len(e[-1]) for e in examples])
    opt = torch.optim.AdamW(m.parameters(), lr=0.0038, weight_decay=0.01)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.00025)
    start = time.perf_counter()
    report = dict(
        seed=636,
        steps=steps,
        rows=len(rows),
        unique_strings=len(set(r[-1] for r in rows)),
        alphabet=len(alphabet),
        parameters=sum(x.numel() for x in m.parameters()),
        log=[],
    )
    for step in range(1, steps + 1):
        choices = [rng.choice(by_style[rng.choice(STYLES)]) for _ in range(44 if not situated else 26)]
        if situated:
            choices.extend(rng.randrange(base, len(rows)) for _ in range(18))
        y = ids[choices, : int(targets[choices].max())]
        style, role, mood, variant, size = features[choices].unbind(-1)

        def feature(x, n):
            noise = 0.1 * torch.rand(len(x), 1)
            return F.one_hot(x, n) * (1 - noise) + noise * F.one_hot(torch.randint(n, (len(x),)), n)

        present = (torch.arange(MAX_NAME)[None, :] < size[:, None]).float()
        event = None
        if situated:
            codes = gold[choices]
            # Teach other intents to disregard old situations while preserving their exact output.
            distract = (
                (codes == 0)
                & (sensitive[style] == 0)
                & (torch.rand_like(codes, dtype=torch.float) < 0.65)
            )
            codes = torch.where(distract, torch.randint(1, events, codes.shape), codes)
            confidence = torch.where(
                codes > 0, 0.80 + 0.20 * torch.rand(len(codes)), torch.zeros(len(codes))
            )
            uncertain = (codes == 0) & (torch.rand(len(codes)) < 0.5)
            confidence = torch.where(uncertain, torch.rand(len(codes)) * 0.48, confidence)
            active = torch.where(uncertain, torch.randint(1, events, codes.shape), codes)
            event = F.one_hot(active, events).float() * confidence[:, None]
        context_style = feature(style, len(STYLES))
        ctx = m.condition(
            context_style,
            feature(role, len(ROLES)),
            feature(mood, len(MOODS)),
            F.one_hot(variant, VARIANTS).float(),
            present,
            event,
        )
        z, _ = m(ctx, y[:, :-1])
        loss = F.cross_entropy(z.transpose(1, 2), y[:, 1:], ignore_index=0)
        if situated:
            loss = loss + 0.25 * F.binary_cross_entropy_with_logits(
                m.attend(context_style)[:, 0], sensitive[style]
            )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        lr.step()
        if step % 250 == 0 or step == 1 or step == steps:
            row = dict(
                step=step,
                loss=round(loss.item(), 6),
                exact=int(((z.detach().argmax(2) == y[:, 1:]) | (y[:, 1:] == 0)).all(1).sum()),
                elapsed=round(time.perf_counter() - start, 1),
            )
            print(row, flush=True)
            report["log"].append(row)
    path = ROOT / "adapters" / ("n1_empathy.pt" if situated else "n1_speech.pt")
    tmp = path.with_suffix(".pending")
    weights = dict(model=m.state_dict(), alphabet=alphabet, styles=STYLES)
    if situated:
        weights.update(events=events, incidents_sha256=training_id, width=m.width)
        report.update(events=events, incidents_sha256=training_id, width=m.width)
    torch.save(weights, tmp)
    tmp.replace(path)
    report["sha256"] = digest(path)
    (ROOT / "results" / ("train_" + path.stem + ".json")).write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--situated", action="store_true")
    args = parser.parse_args()
    train(steps=4600 if args.situated else 3000, situated=args.situated)
