"""Learn Chinese realizations of relation views with role-copy operands.

The grammar has no question strings, personal names, or stored answers. It
teaches how to verbalize an ordered tuple of variable actor and content slots.
"""

from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F

from .neural_dialogue import restore

# Projection order is distinct from quotation dependencies. An exact quote
# uses O verbatim. A deictic question also checks whether O actually uses that
# pronoun, even though it only renders A or C.
VIEWS = {
    "chain": "ABC",
    "source": "A",
    "via": "B",
    "target": "C",
    "speaker": "A",
    "listener": "C",
    "quote": "O",
    "forward": "CAO",
    "pair": "AC",
    "teacher": "A",
    "student": "C",
    "topic": "O",
    "ask": "",
    "ask_topic": "O",
    "incomplete": "AB",
    "via_gap": "AC",
    "topic_pair": "ACO",
    "missing": "",
    "ambiguous": "",
    "empty_body": "",
    "no_referent": "",
    "show_gap": "",
}
CONCEPTS = "ABCO"
STYLES = tuple(VIEWS)


class FrameVoice(nn.Module):
    def __init__(self, alphabet, length):
        super().__init__()
        self.alphabet = alphabet
        self.length = length
        self.plan = nn.Sequential(
            nn.Linear(len(STYLES) + 3 + 4, 96),
            nn.SiLU(),
            nn.LayerNorm(96),
            nn.Linear(96, 96),
            nn.SiLU(),
            nn.Linear(96, len(alphabet) * length),
        )

    def forward(self, style, variant):
        mask = torch.tensor(
            [[float(q in VIEWS[s]) for q in CONCEPTS] for s in STYLES], device=style.device
        )
        x = torch.cat((F.one_hot(style, len(STYLES)), F.one_hot(variant, 3), mask[style]), dim=-1)
        return self.plan(x).reshape(len(style), self.length, len(self.alphabet))

    @classmethod
    def load(cls, name="n1_participant_frames_voice"):
        ck = restore(name)
        if ck["styles"] != STYLES:
            raise ValueError("incompatible projections")
        net = cls(ck["alphabet"], ck["length"])
        net.load_state_dict(ck["model"])
        return net.eval()

    @torch.inference_mode()
    def render(self, act, values, variant):
        logits = self(torch.tensor([STYLES.index(act)]), torch.tensor([variant % 3]))[0]
        seq = "".join(self.alphabet[i] for i in logits.argmax(-1).tolist()).partition("\0")[0]
        if not seq or Counter(c for c in seq if c in CONCEPTS) != Counter(VIEWS[act]):
            raise RuntimeError("ill-formed role projection")
        return "".join(values[CONCEPTS.index(c)] if c in CONCEPTS else c for c in seq)


def train(name):
    import json

    from .concept_train import ROOT
    from .continual import digest

    corpus = {
        "chain": ("A托B把话带给C。", "A请B转告C。", "起头的是A，中间由B传话，最后交给C。"),
        "source": ("是A托人传的。", "A是委托人。", "这句话来自A。"),
        "via": ("B负责传话。", "中间递话的是B。", "是B帮忙转达的。"),
        "target": ("最后说给C听。", "收话的是C。", "这话是带给C的。"),
        "speaker": ("原话里的“我”指A。", "这里的“我”是A。", "说“我”的是A。"),
        "listener": ("原话里的“你”指C。", "这里的“你”是C。", "说的“你”是C。"),
        "quote": ("O", "O", "O"),
        "forward": ("C，A让我转告你：“O”", "C，A托我给你带句话：“O”", "C，A请我把这句话带给你：“O”"),
        "pair": ("A教C。", "A示范，C来学。", "A是老师，C是学生。"),
        "teacher": ("A来教。", "老师是A。", "是A在教。"),
        "student": ("C来学。", "学生是C。", "是C跟着学。"),
        "topic": ("学的是O。", "要学的是O。", "这次学O。"),
        "ask": ("那我先做什么？", "我该从哪一步开始？", "能先教我第一步吗？"),
        "ask_topic": ("学O的话，我先做什么？", "O的第一步怎么做？", "我想学O，该怎么开始？"),
        "incomplete": ("A请B带话，要带给谁呢？", "A托B传话，收话的是谁？", "A请B传话给谁？"),
        "via_gap": ("A有话给C，是谁帮忙传的？", "A要告诉C，中间由谁转达？", "A请谁给C捎话？"),
        "topic_pair": ("A教C学O。", "A带C学O。", "A来教，C来学，学的是O。"),
        "missing": (
            "这点我还没弄清楚，能再补充一下吗？",
            "从前面的话里还确定不了。",
            "我没找到能确定这一点的线索。",
        ),
        "ambiguous": (
            "这里有几件事都对得上，你指哪件？",
            "有不止一种可能，你指哪一次？",
            "能再给个线索吗？我还分不清是哪一次。",
        ),
        "empty_body": (
            "还没听到原话，具体要传哪一句？",
            "原话是什么？我不想替人编一句。",
            "我还不知道那句话的原文。",
        ),
        "no_referent": (
            "原话里没有这个称呼。",
            "那段引语里没有这个代词。",
            "这句原话里没用到这个称呼。",
        ),
        "show_gap": (
            "现在轮到我示范了，但我还没弄清具体做法。",
            "这次该我教了，具体步骤我还不确定。",
            "我来示范，不过我还不知道确切的步骤。",
        ),
    }
    cases = [(i, k, s) for i, act in enumerate(STYLES) for k, s in enumerate(corpus[act])]
    alphabet = "\0" + "".join(sorted(set("".join(s for _, _, s in cases))))
    length = max(len(s) for _, _, s in cases) + 1
    torch.set_num_threads(1)
    torch.manual_seed(2732)
    model = FrameVoice(alphabet, length)
    styles = torch.tensor([i for i, _, _ in cases])
    variants = torch.tensor([k for _, k, _ in cases])
    labels = torch.tensor([[alphabet.index(c) for c in s.ljust(length, "\0")] for _, _, s in cases])
    opt = torch.optim.AdamW(model.parameters(), lr=0.008)
    for step in range(300):
        opt.zero_grad(set_to_none=True)
        logits = model(styles, variants)
        weight = torch.ones(len(alphabet))
        weight[0] = 0.14
        loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), weight=weight)
        loss.backward()
        opt.step()
        if step > 65 and torch.equal(logits.argmax(-1), labels) and loss.item() < 0.005:
            break
    if not torch.equal(logits.argmax(-1), labels):
        raise RuntimeError("unfit")
    model.eval()
    for i, k, s in cases:
        assert model.render(STYLES[i], CONCEPTS, k) == s
    path = ROOT / "adapters" / (name + ".pt")
    if path.exists():
        raise FileExistsError(name)
    torch.save(dict(model=model.state_dict(), alphabet=alphabet, length=length, styles=STYLES), path)
    report = dict(
        name=name,
        steps=step + 1,
        fit=len(cases),
        parameters=sum(p.numel() for p in model.parameters()),
        sha256=digest(path),
        scope="training reconstruction of delexicalized surfaces only",
    )
    (ROOT / "results" / "participant_frame_voice.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    print(report)


if __name__ == "__main__":
    train("n1_participant_frames_voice")
