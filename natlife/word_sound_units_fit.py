"""Contrast the same syllables repeated, embedded in words or used as a name."""

import json
from random import Random

import torch
from torch.nn import functional as F

from .word_exchange import NAME as PARENT
from .word_exchange import Exchange
from .word_exchange_cases import held
from .word_exchange_fit import ROOT, config, dev, digest, normalize, signature
from .word_phonation import TYPES, Reader
from .word_sound_units import NAME, clean
from .word_sound_units import Units as Phonation


def train(seed):
    r = Random(seed)
    # Include unknown letters in negative examples, including invisible separators.
    pieces = (
        ("喵", "咪呜", "喵呜", "喵嗷", "喵喵", "喵"),
        ("汪", "汪嗷", "汪汪", "汪呜", "汪"),
        ("嘎", "嘎嘎", "嘎"),
    )
    sep = " ...……，,、！!？?～~。—-  "
    non = "我他她你叫是的在也咪哈好呜呀喜欢名猫声呢说了和请来再吗吧来鸭小嗷真一谁前得就嗯还喵汪嘎"
    ban = {normalize(t) for t, k in held()}
    rows = {}
    for _ in range(9600):
        k = r.randint(1, 3)
        s = r.choice(("", "", r.choice(sep))) + "".join(
            r.choice(pieces[k - 1]) + r.choice(("", "", r.choice(sep))) for _ in range(r.randint(2, 8))
        )
        if len(s) <= 29 and normalize(s) not in ban:
            rows[s] = k
        diff = r.choice(
            [
                r.choice(non[:-3]),
                r.choice(non[:-3]) + "的",
                r.choice("🐱雨衣小你X%猫丨*&|等🎈🦊20#"),
                r.choice(pieces[k % 3]),
            ]
        )
        j = r.randrange(len(s) + 1)
        negative = s[:j] + diff + s[j:]
        if not any(ch in s for ch in "喵汪嘎"):
            continue
        if normalize(negative) not in ban:
            rows[negative] = 0
    for _ in range(2600):
        t = "".join(r.choice(non[:-3] + sep) for _ in range(r.randint(1, 8)))
        if t.strip() and normalize(t) not in ban:
            rows[t] = 0
    # Other leading/trailing or mixed syllables must not be imported into a single kind.
    for t in "喵汪 汪喵 汪嘎 喵嘎 嘎汪 嘎喵".split():
        for n in range(2, 9):
            z = t * n
            if z not in ban:
                rows[z] = 0
    return sorted(set(sep + non)), list(rows.items())


def run(seed=21109, steps=1100):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    ck = ROOT / "adapters" / (NAME + ".pt")
    dst = ROOT / "results" / ("train_" + NAME + ".json")
    if ck.exists() or dst.exists():
        raise FileExistsError(ck)
    letters, pairs = train(seed)
    # The first sampler could put a permitted trailing vowel on an
    # otherwise valid syllable to produce a contradictory negative.
    groups = {}
    for t, k in pairs:
        key = "".join(sorted(set(clean(t))))
        if k:
            groups[key] = k
    pairs = [(t, k) for t, k in pairs if k or "".join(sorted(set(clean(t)))) not in groups]
    triples = []
    for j, phonemes in enumerate(("喵 喵呜 喵嗷 咪呜 喵咪呜", "汪 汪呜 汪嗷", "嘎"), 1):
        for u in phonemes.split():
            triples.extend([(u * 10, j)] * 90)
            for c in "这次你我她的是好可爱叫嘛呀好想再来哈不汪喵嘎♫2阿声小鸭猫狗一呢快学":
                if c not in u:
                    triples.extend([(u * 9 + c, 0)] * 3)
    triples.extend([(c * 9, 0) for c in "咪呜嗷"] * 40)
    if any(normalize(t) in {normalize(z) for z, _ in held()} for t, _ in triples):
        raise ValueError("overlap")
    pairs += triples
    m = Phonation(letters)
    x = m.encode([r[0] for r in pairs])
    y = torch.tensor([r[1] for r in pairs])
    opt = torch.optim.AdamW(m.parameters(), lr=0.012)
    for step in range(steps):
        i = torch.randint(len(y), (224,))
        z = m(x[i])
        loss = F.cross_entropy(z, y[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with ck.open("xb") as f:
        torch.save(dict(reader=m.state_dict(), letters=letters, types=TYPES), f)
    reader = Reader(Exchange.load(PARENT), Phonation.load(NAME))
    tests = [(t, k if k in TYPES else "other") for t, k in held()]
    errors = []
    for t, k in tests:
        result = reader.sound.read(t)
        v = result[0] if result else "other"
        if v != k:
            errors.append([t, k, v])
    actual = dev(reader)
    print(len(tests), errors, actual["matched"], actual["n"], actual["failures"], flush=True)
    old = config(PARENT)
    report = dict(
        seed=seed,
        steps=steps,
        training=len(y),
        parameters=sum(p.numel() for p in m.parameters()),
        parent=old["sha256"],
        sha256=digest(ck),
        inputs=signature(pairs),
        sources={
            **old["sources"],
            **{
                k: digest(ROOT / k)
                for k in ("word_sound_units_fit.py", "word_sound_units.py", "word_phonation.py")
            },
        },
        isolated=dict(n=len(tests), errors=errors),
        development=actual,
        scope="Lexical and contextual development probes. Unsupported direct actions still pass to the other readers.",
    )
    with dst.open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    run()
