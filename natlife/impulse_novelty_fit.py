"""Train on intents from two different voices with common labels."""

import json

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .impulse_novelty import ACTS, NAME, Novelty, units
from .impulse_voice_fit import LANGUAGE, TONE, TOPIC
from .initiative_phrases import PHRASES

PRIMARY = {
    "concern": "feeling permission listen company",
    "delight": "detail celebrate share celebrate",
    "company": "company company small story",
    "curiosity": "ask ask ask ask",
    "imagination": "scene scene scene scene",
}
TONES = {
    "sad": "concern permission listen feeling",
    "lonely": "company company company ask",
    "angry": "ask listen listen feeling",
    "anxious": "feeling ask listen choice",
    "relieved": "celebrate detail ask permission",
}
PRIOR = {
    "company": "company company company company",
    "share": "small small small small",
    "step_lonely": "choice ask small ask",
    "step_sad": "ask choice ask permission",
    "step_angry": "ask ask ask choice",
    "step_anxious": "ask choice ask choice",
    "step_happy": "detail detail detail ask",
    "step_relieved": "detail permission ask choice",
    "warm_sad": "empathy company empathy permission",
    "warm_happy": "celebrate permission celebrate celebrate",
    "warm_relieved": "permission celebrate empathy permission",
    "warm_angry": "empathy empathy listen empathy",
    "warm_lonely": "empathy empathy empathy empathy",
    "warm_anxious": "empathy empathy empathy permission",
}
EXTRA = {
    "small": ("今天碰到什么好玩的小事了吗？", "最近发生了什么有意思的事？", "今天有没有你在意的小事？"),
    "feeling": ("你现在还好吗？", "现在心情有没有好一点呀？", "还难受吗？", "好些了吗？"),
    "story": ("想不想听我讲个故事？", "给你讲一段好玩的故事，好不好？"),
    "permission": ("不用逼自己开心起来。", "慢一点也没关系。", "不必急着回复我。"),
    "listen": ("想聊什么都可以，我会认真听。", "你愿意说的话就慢慢说，我听着。"),
    "company": ("我可以陪你。", "想聊点什么呀？", "想陪你在这儿待一会儿。"),
    "celebrate": ("我听着真为你感到高兴！", "真开心呀！", "太棒了！"),
    "detail": ("最让你高兴的是哪一刻？", "能说说最喜欢的那个细节吗？"),
    "ask": ("那时候你最想说的是什么？", "可以从最难过的地方开始讲。"),
    "concern": ("心里还是有点惦记你。", "挺放心不下你的。"),
    "other": ("我记下这件事了。", "十六。", "你好呀。", "我知道了。", "明天再见。", "好，先不打扰你。"),
}


def course():
    for bank, labels in ((LANGUAGE, PRIMARY), (PHRASES, PRIOR)):
        for key, acts in labels.items():
            yield from zip(bank[key], acts.split(), strict=True)
    for (_, mood), lines in TONE.items():
        yield from zip(lines, TONES[mood].split(), strict=True)
    for word in ("屋顶", "野餐", "可可", "旅行"):
        for line in TOPIC:
            yield line.replace("#", word), "revisit"
    for act, lines in EXTRA.items():
        for line in lines:
            yield line, act
    for key in ("thanks", "bye", "repair", "clarify"):
        for line in PHRASES[key]:
            yield line, "other"


def run(seed=191774, steps=430):
    dest = ROOT / "adapters" / (NAME + ".pt")
    info = ROOT / "results" / ("train_" + NAME + ".json")
    if dest.exists() or info.exists():
        raise FileExistsError(dest)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rows = list(course())
    alphabet = sorted({k for line, _ in rows for k in units(line)})
    m = Novelty(alphabet)
    x = m.encode([s for s, _ in rows])
    y = torch.tensor([ACTS.index(a) for _, a in rows])
    opt = torch.optim.AdamW(m.parameters(), lr=0.009)
    for _ in range(steps):
        loss = F.cross_entropy(m(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    score = int((m.eval()(x).argmax(-1) == y).sum())
    print(score, len(rows), float(loss.detach()))
    if score != len(rows):
        raise RuntimeError("failed to acquire intent labels")
    with dest.open("xb") as f:
        torch.save(dict(acts=ACTS, alphabet=alphabet, model=m.state_dict()), f)
    report = dict(
        seed=seed,
        steps=steps,
        rows=len(rows),
        acts=len(ACTS),
        fitted=score,
        parameters=sum(p.numel() for p in m.parameters()),
        sha256=digest(dest),
        source={
            p: digest(ROOT / p)
            for p in (
                "impulse_novelty.py",
                "impulse_novelty_fit.py",
                "initiative_phrases.py",
                "impulse_voice_fit.py",
            )
        },
    )
    info.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    run()
