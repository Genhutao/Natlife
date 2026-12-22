"""Inside the event head: digit transitions, learned realization and independent verification."""

from collections import Counter
from itertools import product

import torch
from torch import nn
from torch.nn import functional as F

from .neural_dialogue import restore

VIEWS = {
    "total": "VU",
    "record": "VUI",
    "value": "V",
    "recall": "N",
    "hypothesis": "VU",
    "unknown": "",
    "ambiguous": "",
    "impossible": "",
    "missing_note": "",
    "inexact": "",
    "indeterminate": "",
    "transfer": "",
}
GLYPHS = "VUIN"
ROWS = [
    (a, b, carry, op)
    for op in range(3)
    for carry in range(1 if op == 2 else 2)
    for a, b in product(range(10), repeat=2)
]


class Machine(nn.Module):
    def __init__(self, alphabet, limit):
        super().__init__()
        self.alphabet = alphabet
        self.limit = limit
        self.column = nn.Sequential(
            nn.Linear(25, 112), nn.SiLU(), nn.Linear(112, 128), nn.SiLU(), nn.Linear(128, 20)
        )
        self.speech = nn.Sequential(
            nn.Linear(len(VIEWS) + 3, 72),
            nn.SiLU(),
            nn.LayerNorm(72),
            nn.Linear(72, limit * len(alphabet)),
        )

    def forward(self, rows, variants):
        x = torch.cat([F.one_hot(c, n) for c, n in zip(rows.T, (10, 10, 2, 3), strict=True)], dim=1)
        styles = torch.cat(
            [F.one_hot(c, n) for c, n in zip(variants.T, (len(VIEWS), 3), strict=True)], dim=1
        )
        return self.column(x.float()).reshape(-1, 2, 10), self.speech(styles.float()).reshape(
            -1, self.limit, len(self.alphabet)
        )

    @classmethod
    def load(cls, name="n1_quantity_machine"):
        ck = restore(name)
        if ck["views"] != VIEWS or ck["columns"] != ROWS:
            raise ValueError("incompatible quantity machine")
        net = cls(ck["alphabet"], ck["limit"])
        net.load_state_dict(ck["model"])
        return net.eval().compile_heads()

    @torch.inference_mode()
    def compile_heads(self):
        variants = list(product(range(len(VIEWS)), range(3)))
        digits, words = self(torch.tensor(ROWS), torch.tensor(variants))
        # Cache predicted transitions for the finite state space once per load.
        self.table = dict(zip(ROWS, digits.argmax(-1).tolist(), strict=True))
        self.views = {}
        for (view, variant), ids in zip(variants, words.argmax(-1).tolist(), strict=True):
            style = tuple(VIEWS)[view]
            pattern = "".join(self.alphabet[c] for c in ids).partition("\0")[0]
            if not pattern or Counter(c for c in pattern if c in GLYPHS) != Counter(VIEWS[style]):
                raise ValueError("incomplete quantity voice")
            self.views[style, variant] = pattern
        return self

    def render(self, view, variant=0, **values):
        return "".join(values[c] if c in GLYPHS else c for c in self.views[view, variant % 3])

    def _sum(self, x, y, subtract=False):
        a, b = str(x)[::-1], str(y)[::-1]
        k = max(len(a), len(b))
        carry = 0
        out = []
        for p, q in zip(a.ljust(k, "0"), b.ljust(k, "0"), strict=True):
            digit, carry = self.table[int(p), int(q), carry, int(subtract)]
            if carry > 1:
                raise ArithmeticError("invalid carry")
            out.append(digit)
        if carry:
            if subtract:
                raise ArithmeticError("unexpected borrow")
            out.append(carry)
        return int("".join(str(c) for c in reversed(out)))

    def _product(self, x, y):
        acc = 0
        for i, a in enumerate(str(x)[::-1]):
            for j, b in enumerate(str(y)[::-1]):
                lo, hi = self.table[int(a), int(b), 0, 2]
                acc = self._sum(acc, int(f"{hi}{lo}" + "0" * (i + j)))
        return acc

    def _divide(self, x, y):
        # Exact integer division only. At most 9 subtractions per column.
        rem = 0
        output = ""
        for c in str(x):
            rem = int(str(rem) + c)
            digit = 0
            while rem >= y:
                if digit >= 9:
                    raise ArithmeticError("invalid quotient")
                rem = self._sum(rem, y, True)
                digit += 1
            output += str(digit)
        return int(output) if rem == 0 else None

    def compute(self, op, x, y):
        if not 0 <= x < 10**16 or not 0 <= y < 10**16:
            return None
        if op == "plus":
            result = self._sum(x, y)
            valid = x + y == result
        elif op == "minus":
            result = self._sum(x, y, True) if x >= y else -self._sum(y, x, True)
            valid = x - y == result
        elif op == "times":
            result = self._product(x, y)
            valid = x * y == result
        elif op == "split" and y:
            result = self._divide(x, y)
            valid = result is not None and result * y == x
        else:
            return None
        # Fail closed on a neural miscalculation. Never use the verifier as a source.
        return result if valid else None


def train(name="n1_quantity_machine"):
    import json
    from pathlib import Path

    from .concept_train import ROOT
    from .continual import digest

    corpus = {
        "total": ("一共VU。", "算下来是VU。", "有VU。"),
        "record": ("记下了，VUI。", "好，现在有VUI。", "VUI，记住了。"),
        "value": ("V", "V", "V"),
        "recall": ("你刚才提到的是「N」。", "你说过「N」。", "你当时补充的是「N」。"),
        "hypothesis": ("那样就有VU。", "按这个假设算是VU。", "这样的话，是VU。"),
        "unknown": ("还缺一个数，暂时算不出。", "这里的数量没给全。", "还差个条件，没法确定数量。"),
        "ambiguous": (
            "你指的是哪一批？",
            "有几组都对得上，想问哪一组？",
            "能说一下是谁的、哪种东西吗？",
        ),
        "impossible": (
            "要拿走的比原来还多，数量对吗？",
            "原来的数量不够，能核对一下吗？",
            "这样算就不够了，能再核对一下吗？",
        ),
        "missing_note": ("我还没想起那条限制。", "没找到你提过的具体困难。", "那一点我没记清。"),
        "inexact": ("不能正好分完。", "有余数，没法整分。", "这样分会有剩余。"),
        "indeterminate": ("除数不能是零。", "不能除以零。", "零不能作除数。"),
        "transfer": ("记下这次转交了。", "好，转交的数量记了。", "这笔变动记好了。"),
    }
    torch.manual_seed(74106)
    torch.set_num_threads(1)
    dest = ROOT / "adapters" / (name + ".pt")
    if dest.exists():
        raise FileExistsError(dest)
    labels = []
    for a, b, k, op in ROWS:
        value = (a + b + k, a - b - k, a * b)[op]
        labels.append([value % 10, abs(value // 10)])
    examples = [corpus[v][i] for v in VIEWS for i in range(3)]
    alphabet = "\0" + "".join(sorted(set("".join(examples))))
    limit = max(map(len, examples)) + 1
    net = Machine(alphabet, limit)
    targets = torch.tensor([[alphabet.index(t) for t in s.ljust(limit, "\0")] for s in examples])
    args = torch.tensor(ROWS), torch.tensor(list(product(range(len(VIEWS)), range(3))))
    nums = torch.tensor(labels)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.009)
    streak = 0
    for step in range(1, 1001):
        digits, letters = net(*args)
        loss = F.cross_entropy(digits.flatten(0, 1), nums.flatten()) + F.cross_entropy(
            letters.flatten(0, 1), targets.flatten()
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        n = int(digits.argmax(-1).eq(nums).all(-1).sum())
        m = int(letters.argmax(-1).eq(targets).all(-1).sum())
        streak = streak + 1 if n == len(ROWS) and m == len(examples) else 0
        if streak == 60:
            break
    else:
        raise RuntimeError("column or projection error")
    net.eval().compile_heads()
    tmp = dest.with_suffix(".part")
    torch.save(
        {
            "views": VIEWS,
            "columns": ROWS,
            "alphabet": alphabet,
            "limit": limit,
            "model": net.state_dict(),
        },
        tmp,
    )
    tmp.replace(dest)
    stats = {
        "steps": step,
        "parameters": sum(p.numel() for p in net.parameters()),
        "transition_training_exact": n,
        "voice_training_exact": m,
        "sha256": digest(dest),
        "file": digest(Path(__file__)),
    }
    (ROOT / "results" / "quantity_machine.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf8"
    )
    print(stats)


if __name__ == "__main__":
    train()
