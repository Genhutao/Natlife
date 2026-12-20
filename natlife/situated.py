"""Web affect state driven by measured events and a small supervised appraisal model."""

import re
import time
from collections import deque
from functools import lru_cache

import torch

from .dialogue_focus import CHANGE, DENY, LISTEN
from .emotion import NatlifeEmotion
from .idle_evidence import anchors
from .life_memory import SENSITIVE, grams

CUES = [
    r"开心|高兴|好消息|太棒|太好了|激动|成功|通过了|考上|获奖|毕业|惊喜|升职|快乐",
    r"生气|气愤|气死|不公平|委屈|愤怒|气坏|气人|被冤枉|火大",
    r"难过|伤心|沮丧|失落|孤独|寂寞|想哭|低落|难受|分手|悲伤|心碎",
    r"害怕|担心|紧张|焦虑|恐惧|慌|恐慌|不安|忐忑|怕自己",
]
NAMES = ["喜悦", "愤怒", "悲伤", "担忧"]
ACTIONS = ["分享喜悦", "先听委屈", "留出倾诉空间", "先安抚"]
# progress, certainty, warmth, threat, loss, unfairness
APPRAISALS = [
    [1, 0.8, 1, 0, 0, 0],
    [0, 0.7, 0, 0.3, 0.2, 1],
    [0, 0.4, 0.2, 0, 1, 0],
    [0, 0.1, 0.1, 1, 0.2, 0],
]


@lru_cache(maxsize=1)
def trained_core():
    with torch.random.fork_rng():
        torch.manual_seed(811)
        net = NatlifeEmotion()
        x = torch.tensor([[0.0] * 6, *APPRAISALS], dtype=torch.float32)
        y = torch.cat([torch.zeros(1, 4), torch.eye(4)])
        yv = torch.tensor([0.0, 0.8, -0.7, -0.8, -0.65])
        ya = torch.tensor([0.1, 0.8, 0.95, 0.25, 0.85])
        opt = torch.optim.Adam(net.core.parameters(), lr=0.035)
        for _ in range(140):
            out = net.core(x)
            loss = (
                ((out["channels"] - y) ** 2).mean()
                + ((out["valence"] - yv) ** 2).mean()
                + ((out["arousal"] - ya) ** 2).mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.core.eval()


def emotion_event(text):
    text = re.split("但是|不过|其实|现在|而是", text)[-1]
    if re.search("什么意思|翻译|造句|假如|举例|怎么写|如何表达|如果|扮演", text):
        return None
    for i, pattern in enumerate(CUES):
        for m in re.finditer(pattern, text):
            before = text[: m.start()]
            if not re.search(r"(?:不|没|不再|并不|没有|别|并没有|不太|不怎么|不那么)$", before):
                return i
    return None


class Situated:
    def __init__(self):
        self.core = trained_core()
        self.clear()

    def clear(self):
        self.history = deque(maxlen=4)
        self.state = None
        self.turn = 0
        self.generation = getattr(self, "generation", 0) + 1
        self.last = time.monotonic()
        self.aim = "等待对话"
        self.path = ""
        self.review_count = 0
        self.wild_count = 0

    @torch.no_grad()
    def observe(self, text, *, store=True):
        now = time.monotonic()
        if not store or SENSITIVE.search(text) or CHANGE.match(text) or now - self.last > 900:
            self.clear()
        self.turn += 1
        self.last = now
        channel = emotion_event(text)
        appraisal = [0.0] * 6 if channel is None else APPRAISALS[channel]
        self.state = self.core(
            torch.tensor(appraisal, dtype=torch.float32),
            prev=self.state,
            decay=0.65 if channel is None else 0.18,
        )
        level, i = self.state["channels"][0].max(dim=0)
        if DENY.fullmatch(text):
            self.aim = "复核先前判断"
        elif LISTEN.search(text):
            self.aim = "倾听"
        elif level > 0.36:
            self.aim = ACTIONS[int(i)]
        else:
            self.aim = "理解当前请求"
        if (
            store
            and not SENSITIVE.search(text)
            and len(grams(text)) >= 2
            and not re.match("为什么这么说|你觉得呢|我没有啊|你是谁|请继续|^然后呢", text)
        ):
            self.history.append(text[:120])
        return int(i) if level > 0.36 else None

    def info(self):
        vals = self.state["channels"][0].tolist() if self.state is not None else [0.0] * 4
        return dict(
            name="Galaxy v0.1",
            turns=self.turn,
            goal=self.aim,
            branch=self.path,
            channels={k: round(v, 2) for k, v in zip(NAMES, vals)},
            reviews=self.review_count,
            wild=self.wild_count,
        )

    def seed(self):
        if not self.history:
            return None
        n = self.review_count + self.wild_count
        if n % 5 == 4:
            return None
        return self.history[-1] if n % 5 != 2 else self.history[-min(2, len(self.history))]

    def review(self, seed, idea):
        self.review_count += 1
        keys = anchors(seed)
        common = keys & anchors(idea)
        if (
            common
            and (len(common) >= 2 or len(keys) == 1)
            and not SENSITIVE.search(idea)
            and idea.strip().endswith(("？", "?"))
        ):
            return f"依据「{seed[:52]}」 · 设想：{idea[:92]}"
        # Keep the source and a real outstanding check visible if the draft drifted.
        if self.aim == "复核先前判断":
            return f"待核对「{seed[:60]}」中哪些是用户明确说过的，哪些是我自己的推断。"
        if self.aim in ("倾听", "先听委屈", "留出倾诉空间", "先安抚"):
            return f"回顾「{seed[:60]}」时，先确认对方需要倾听、陪伴还是具体建议。"
        if len(self.history) > 1 and self.history[-2] != seed:
            return f"待核对「{seed[:48]}」是否更新了之前的「{self.history[-2][:48]}」。"
        return f"待确认「{seed[:60]}」里还有哪些细节没有交代。"
