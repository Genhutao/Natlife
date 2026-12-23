"""Bounded user-only planning memory, with independently learned reading and speech.

The parser sees one utterance. Source addresses are Python character offsets, never
tokenizer offsets. State can cross an unrelated turn without admitting an implicit
write to the dormant topic. No suggestion or assistant text is a memory operand.
"""

from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).parent
WEIGHTS = ROOT / "adapters" / "n1_practical.pt"
WEIGHTS_V2 = ROOT / "adapters" / "n1_practical_v2.pt"
INTENTS = (
    "pass",
    "mention",
    "plan",
    "append",
    "replace",
    "drop",
    "clear",
    "cancel",
    "recall",
    "original",
    "previous",
    "advise",
    "keep",
    "resume",
)
DOMAINS = (
    "none",
    "general",
    "cook",
    "travel",
    "study",
    "exercise",
    "tidy",
    "work",
    "errand",
    "social",
    "make",
    "shop",
)
LIMITS = (
    "none",
    "time",
    "cost",
    "quiet",
    "space",
    "equipment",
    "access",
    "energy",
    "weather",
    "weight",
    "company",
    "anxiety",
    "ease",
    "focus",
    "food",
    "privacy",
    "schedule",
    "other",
)
LABELS = (INTENTS, DOMAINS, LIMITS, LIMITS)
FRAMES = (
    "start",
    "adapt",
    "add",
    "change",
    "removed",
    "free",
    "recall",
    "original",
    "empty",
    "repeat",
    "several",
    "unsure",
)
SCHEMA = (LABELS, FRAMES, 2)
# The integer assignments in the first course are permanent. This also
# keeps old states and reports readable if the new course is installed.
DOMAINS_V2 = DOMAINS + ("water", "grow", "clean", "laundry", "air")
LIMITS_V2 = LIMITS + ("spill", "damp", "away", "save_water", "delicate")
LABELS_V2 = (INTENTS, DOMAINS_V2, LIMITS_V2, LIMITS_V2)
SCHEMA_V2 = (LABELS_V2, FRAMES, 2)
MAX_TEXT, MAX_AGE, MAX_TOPICS, MAX_LIMITS = 112, 24, 3, 4


class Block(nn.Module):
    def __init__(self, d, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.conv = nn.Conv1d(d, d * 2, 3, padding=dilation, dilation=dilation)
        self.drop = nn.Dropout(0.05)

    def forward(self, x, valid):
        h = self.conv((self.norm(x) * valid).transpose(1, 2)).transpose(1, 2)
        return (x + self.drop(F.glu(h, dim=-1))) * valid


@dataclass(frozen=True)
class Reading:
    intent: str
    domain: str
    limit: str
    target: str
    goal: tuple
    constraint: tuple
    # Intent, domain, new/target limit, and weakest pointer for each span.
    scores: tuple

    def spans(self, text):
        return tuple(text[a:b] for a, b in (self.goal, self.constraint))


class Reader(nn.Module):
    def __init__(self, vocab, d=48, labels=LABELS):
        super().__init__()
        self.vocab = vocab
        self.labels = labels
        self.lookup = nn.Embedding(len(vocab) + 2, d, padding_idx=0)
        self.norm = nn.LayerNorm(d)
        self.offset = nn.Linear(4, d)
        self.blocks = nn.ModuleList(Block(d, k) for k in (1, 1, 2, 4, 8))
        self.attn = nn.Linear(d, 6)
        self.pool = nn.Sequential(
            nn.Linear(6 * d, 144), nn.SiLU(), nn.LayerNorm(144), nn.Dropout(0.06)
        )
        self.kinds = nn.Linear(144, sum(map(len, labels)))
        self.null = nn.Linear(144, 4)
        self.query = nn.Linear(144, d)
        self.key = nn.Linear(d, d)
        self.address = nn.Linear(d, 4)
        self.tags = nn.Linear(d, 3)

    def encode(self, texts):
        width = max(map(len, texts))
        return torch.tensor(
            [[self.vocab.get(c, 1) for c in s] + [0] * (width - len(s)) for s in texts]
        )

    def forward(self, ids):
        valid = ids.ne(0).unsqueeze(-1)
        pos = valid.float().cumsum(1)
        length = valid.float().sum(1, keepdim=True).clamp_min(1)
        coords = torch.cat(
            (pos / length, 1 - pos / length, pos.eq(1).float(), pos.eq(length).float()),
            -1,
        )
        x = (self.norm(self.lookup(ids)) + self.offset(coords)) * valid
        for block in self.blocks:
            x = block(x, valid)
        w = self.attn(x).masked_fill(~valid, -1e4).transpose(1, 2).softmax(-1)
        summary = self.pool((w @ x).flatten(1))
        cats = self.kinds(summary).split(tuple(map(len, self.labels)), -1)
        points = self.address(
            F.gelu(self.key(x) + self.query(summary)[:, None])
        ).masked_fill(~valid, -1e4)
        return (
            *cats,
            torch.cat((self.null(summary)[:, None], points), 1).transpose(1, 2),
            self.tags(x),
        )

    @torch.inference_mode()
    def supports_append(self, text):
        """Disentangle certainty of an addition from certainty of its category.

        If losing one symbol changes the speech act, avoid a speculative write.
        A stable addition with an ambiguous category may still be copied and
        clarified without committing to a task-specific recommendation.
        """
        n = min(12, len(text))
        ids = self.encode([text]).repeat(n, 1)
        positions = torch.linspace(0, len(text) - 1, n).round().long()
        ids[torch.arange(n), positions] = 1
        logits = self(ids)[0]
        return float(logits.softmax(-1)[:, INTENTS.index("append")].mean())

    @torch.inference_mode()
    def parse(self, texts):
        *categories, points, tags = self(self.encode(texts))
        preds = [o.softmax(-1).max(-1) for o in categories]
        # Joint start/end posterior. Sum the local inside-vs-outside evidence
        # over each legal interval; the only legal absent span is (0, 0).
        delta = (tags[:, :, 1:] - tags[:, :, :1]).clamp(-5, 5).transpose(1, 2)
        mass = F.pad(delta.cumsum(-1), (1, 0))
        base = F.pad(mass[:, :, :-1], (1, 0))
        intervals = mass.unsqueeze(2) - base.unsqueeze(3)
        score = (
            points[:, ::2].unsqueeze(3)
            + points[:, 1::2].unsqueeze(2)
            + 0.15 * intervals
        )
        width = points.size(-1)
        k = torch.arange(width)
        valid = ((k[:, None] > 0) & (k[:, None] <= k[None, :])) | (
            (k[:, None] == 0) & (k[None, :] == 0)
        )
        probs = score.masked_fill(~valid, -1e4).flatten(2).softmax(-1).reshape_as(score)
        best = probs.flatten(2).argmax(-1)
        result = []
        for j, text in enumerate(texts):
            cats = [
                group[int(p.indices[j])] for group, p in zip(self.labels, preds, strict=True)
            ]
            slots, ptr = [], []
            for t, index in enumerate(best[j].tolist()):
                a, b = divmod(index, width)
                slots.append((a - 1, b) if 1 <= a <= b <= len(text) else (0, 0))
                ptr.append(
                    min(float(probs[j, t, a, :].sum()), float(probs[j, t, :, b].sum()))
                )
            scores = tuple(float(p.values[j]) for p in preds) + tuple(ptr)
            result.append(Reading(*cats, *slots, scores))
        return result


class Policy(nn.Module):
    """Learn a joint action from a task and the two most recent constraints."""

    def __init__(self, n_actions, labels=LABELS):
        super().__init__()
        self.n_domains = len(labels[1])
        self.n_limits = len(labels[2])
        self.net = nn.Sequential(
            nn.Linear(self.n_domains + 2 * self.n_limits, 128),
            nn.SiLU(),
            nn.Linear(128, n_actions),
        )

    def forward(self, domains, limits, earlier):
        features = torch.cat(
            (
                F.one_hot(domains, self.n_domains),
                F.one_hot(limits, self.n_limits),
                F.one_hot(earlier, self.n_limits),
            ),
            -1,
        )
        return self.net(features.float())


class Voice(nn.Module):
    """Character decoder for independent speech acts and action descriptions."""

    def __init__(self, n_actions, alphabet, width):
        super().__init__()
        self.alphabet = alphabet
        self.width = width
        self.head = nn.Sequential(
            nn.Embedding(n_actions + len(FRAMES), 64),
            nn.Linear(64, width * 40),
            nn.Unflatten(-1, (width, 40)),
            nn.Linear(40, len(alphabet)),
        )

    def forward(self, codes):
        return self.head(codes)

    def spell(self, code):
        ids = self(torch.tensor([code]))[0].argmax(-1).tolist()
        if 0 not in ids:
            return ""
        return "".join(self.alphabet[i] for i in ids[: ids.index(0)])


@dataclass(frozen=True)
class Evidence:
    """A typed, bounded pointer into exactly one input. Offsets use [start, end)."""

    ids: tuple
    turn: int
    start: int
    code: int

    @classmethod
    def copy(cls, text, turn, bounds, code):
        a, b = bounds
        return cls(tuple(map(ord, text[a:b])), turn, a, code)

    def value(self):
        return "".join(map(chr, self.ids))

    def address(self):
        return (self.turn, self.start, self.start + len(self.ids))


@dataclass(frozen=True)
class Topic:
    goal: Evidence
    limits: tuple = ()
    first: Evidence | None = None
    updated: int = 0
    revision: int = 0
    visits: int = 0


@dataclass(frozen=True)
class State:
    topics: tuple
    turn: int
    active: int


@dataclass(frozen=True)
class Reply:
    text: str
    intent: str
    action: str
    sources: tuple
    confidence: float
    goal: Evidence
    limits: tuple
    revision: int

    def report(self):
        return {
            "operation": "practical",
            "event": self.intent,
            "action": self.action,
            "sources": list(self.sources),
            "confidence": round(self.confidence, 4),
            "goal_source": self.goal.turn,
            "goal_span": self.goal.address(),
            "constraint_spans": [c.address() for c in self.limits],
            "constraints": [LIMITS_V2[c.code] for c in self.limits],
            "domain": DOMAINS_V2[self.goal.code],
            "revision": self.revision,
        }


def topic_index(topics, reference):
    """Resolve a copied task mention. Ambiguous substring matches are not a focus change."""
    matches = []
    for i, topic in enumerate(topics):
        a, b = topic.goal.value(), reference
        if a == b:
            return i
        if min(len(a), len(b)) >= 2 and (a in b or b in a):
            matches.append(i)
    return matches[0] if len(matches) == 1 else None


@dataclass
class Practical:
    reader: Reader
    policy: Policy
    voice: Voice
    actions: tuple

    @classmethod
    def load(cls, path=WEIGHTS):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data["schema"] not in (SCHEMA, SCHEMA_V2):
            raise ValueError("incompatible practical reader")
        labels = data["schema"][0]
        reader = Reader(data["vocab"], data["reader"]["lookup.weight"].size(1), labels)
        reader.load_state_dict(data["reader"])
        n = len(data["actions"])
        policy = Policy(n, labels)
        policy.load_state_dict(data["policy"])
        voice = Voice(n, data["alphabet"], data["width"])
        voice.load_state_dict(data["voice"])
        return cls(reader.eval(), policy.eval(), voice.eval(), data["actions"])

    @torch.inference_mode()
    def step(self, previous, text, turn):
        """Consume each user turn, even after a different expert answered one.

        Returns (new numeric state or None, optional reply). A new task without
        a request is remembered silently; a dormant topic accepts only explicit
        resumption, a recall, or a new task carrying its own subject.
        """
        if previous is not None and turn <= previous.turn:
            previous = None
        topics = (
            tuple(t for t in previous.topics if turn - t.updated <= MAX_AGE)
            if previous
            else ()
        )
        active = int(
            bool(topics) and topics[0] == previous.topics[0] and previous.active
        )
        paused = State(topics, turn, 0) if topics else None
        if turn < 1 or not text.strip() or len(text) > MAX_TEXT:
            return paused, None
        read = self.reader.parse([text])[0]
        kind = read.intent
        intent, task, limit, target, goal_p, limit_p = read.scores
        if kind == "pass" or intent < 0.76:
            return paused, None
        if kind == "keep":
            return (State(topics, turn, active) if topics else None), None
        goal, constraint = read.spans(text)
        if len(goal) > 44 or len(constraint) > 52:
            return paused, None
        if (
            goal
            and constraint
            and max(read.goal[0], read.constraint[0])
            < min(read.goal[1], read.constraint[1])
        ):
            return paused, None
        if kind == "append" and (
            not active
            or self.reader.supports_append(text) < (0.90 if limit < 0.59 else 0.70)
        ):
            return paused, None
        if kind in ("mention", "plan"):
            if len(goal) < 2 or goal_p < 0.42:
                return paused, None
        elif kind != "recall" and goal:
            return paused, None
        if (kind in ("append", "replace") and not constraint) or (
            kind not in ("append", "replace", "plan") and constraint
        ):
            return paused, None
        if constraint and (
            read.limit == "none" or len(constraint) < 2 or limit_p < 0.40
        ):
            return paused, None
        if not constraint and read.limit != "none" and limit >= 0.62:
            return paused, None
        if (
            kind in ("append", "replace", "drop", "clear", "cancel", "advise")
            and not active
        ):
            return paused, None
        if kind in ("drop", "clear", "cancel", "replace") and intent < 0.86:
            return paused, None
        if kind == "cancel":
            return (State(topics[1:], turn, 0) if len(topics) > 1 else None), None

        index = topic_index(topics, goal) if goal else (1 if kind == "previous" else 0)
        if kind == "recall" and not goal:
            # An unrelated newly mentioned task may have no constraints at all.
            # Recall selects the most recent topic with a constraint history;
            # an explicit removal is itself evidence and must suppress stale facts.
            index = next(
                (i for i, t in enumerate(topics) if t.limits or t.revision), None
            )
        if kind in ("mention", "plan") and index is None:
            domain = (
                read.domain if task >= 0.58 and read.domain != "none" else "general"
            )
            pointer = Evidence.copy(text, turn, read.goal, DOMAINS_V2.index(domain))
            topic = Topic(pointer, updated=turn)
            others = topics
        elif index is not None and index < len(topics):
            topic = topics[index]
            others = topics[:index] + topics[index + 1 :]
        else:
            return paused, None

        old = topic.limits
        current = old
        revision = topic.revision
        confidence = min(
            intent, goal_p if goal else 1.0, limit_p if constraint else 1.0
        )
        if kind == "clear":
            if not old:
                return paused, None
            current = ()
            revision = turn
        if kind in ("replace", "drop"):
            if not old or (read.target == "none" and kind == "drop") or target < 0.60:
                return paused, None
            if read.target == "none" and any(
                c.code == LIMITS_V2.index(read.limit) for c in old
            ):
                # A new budget or duration revises the matching dimension, even
                # when a different constraint was added more recently.
                which = max(
                    i for i, c in enumerate(old) if c.code == LIMITS_V2.index(read.limit)
                )
                current = old[:which] + old[which + 1 :]
            elif read.target in ("none", "other"):
                current = old[:-1]
            else:
                current = tuple(c for c in old if c.code != LIMITS_V2.index(read.target))
                if len(current) == len(old):
                    return State(topics, turn, active), None
            revision = turn
            confidence = min(confidence, target)
        if constraint:
            code = read.limit if limit >= 0.56 else "other"
            fact = Evidence.copy(text, turn, read.constraint, LIMITS_V2.index(code))
            # Repetition refreshes the evidence address, without evicting a different fact.
            current = tuple(c for c in current if c.ids != fact.ids) + (fact,)
            current = current[-MAX_LIMITS:]
            if topic.first is None:
                topic = replace(topic, first=fact)
        requests = topic.visits
        if kind in ("append", "replace", "clear", "drop", "plan"):
            requests = 1
        elif kind in ("advise", "resume"):
            requests += 1
        topic = replace(
            topic,
            updated=turn,
            limits=current,
            revision=revision,
            visits=requests,
        )
        state = State((topic, *others[: MAX_TOPICS - 1]), turn, 1)
        if kind == "mention":
            return state, None
        if kind in ("recall", "previous", "original"):
            if kind == "original" and topic.first:
                return state, self.reply(
                    topic, (topic.first,), "original", kind, turn, confidence
                )
            if not current and not revision:
                return state, None
            frame = "recall" if current else "empty"
        elif kind in ("drop", "clear"):
            frame = "removed" if current else "free"
        elif not current:
            frame = "start"
        elif kind == "replace":
            frame = "change"
        elif kind == "append" and old:
            frame = "add"
        elif kind in ("advise", "resume"):
            frame = "repeat" if topic.visits % 2 == 0 else "several"
        else:
            frame = "adapt"
        if (
            current
            and LIMITS_V2[current[-1].code] == "other"
            and frame not in ("recall", "empty")
        ):
            frame = "unsure"
        return state, self.reply(topic, current, frame, kind, turn, confidence)

    def reply(self, topic, facts, frame, kind, turn, confidence):
        skeleton = self.voice.spell(FRAMES.index(frame))
        code = "none"
        action = ""
        if "%" in skeleton:
            alternate = kind in ("advise", "resume") and topic.visits % 2 == 0
            domain = 0 if alternate else topic.goal.code
            issue = facts[-1].code if facts else 0
            prior = facts[-2].code if len(facts) > 1 else 0
            logits = self.policy(
                torch.tensor([domain]), torch.tensor([issue]), torch.tensor([prior])
            )
            n = int(logits.argmax(-1)[0])
            code = self.actions[n]
            action = self.voice.spell(len(FRAMES) + n)
            if not action:
                return None
        if not skeleton:
            return None
        values = {
            "@": topic.goal.value(),
            "#": "」、「".join(f.value() for f in facts),
            "%": action,
        }
        text = "".join(values.get(c, c) for c in skeleton)
        revision = 0 if kind == "original" else topic.revision
        refs = tuple(
            sorted({turn, topic.goal.turn, revision, *(f.turn for f in facts)} - {0})
        )
        return Reply(text, kind, code, refs, confidence, topic.goal, facts, revision)
