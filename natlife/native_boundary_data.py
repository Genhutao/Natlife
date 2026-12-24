"""Re-use semantic forms with different constituents and noisy adjacent context.

The truth and the retrieval question are edited together, at generation time.
No evaluation sample is an input to a transformation.
"""

import re

from .native_clause_data import SCENES, generate
from .native_discourse_data import KINDS, complex_fact, denials, pick, unreal
from .native_phase_data import PROSE, lesson


def perturb(r, example):
    (a, events), (b, queries) = example
    occupied = set()
    for row in events:
        occupied.update(w for w in row[1:] if w)
    if not occupied:
        return example
    names = sorted(occupied, key=lambda w: (-len(w), w))
    if any(x in y for x in names for y in names if x != y):
        return example
    mapping = {}
    for old in names:
        if r.random() < 0.29:
            continue
        # Draw ordinary characters also used in surrounding grammar. Vary
        # lengths, repeated initials and suffixes across the same frames.
        freq = "要拿找收到放在起算机东边西看看说完上下边再移回出那过她小又以前面我的你今要收好茶包器家手前去有桥天还车师业饭包水子课本台桌衣架底门里中会场板灯日卡笔件布片头活动室心花夜都一我发高低手"
        alphabet = "".join(names) + freq
        for _ in range(24):
            n = r.choice([2, 2, 3, 3, 4, 4, 5, 6, 7])
            start = r.choice(alphabet)
            t = r.choice(
                [
                    start * 2,
                    start * 2 + r.choice(alphabet),
                    "".join(r.choices(alphabet, k=n)),
                    r.choice(freq) + old[-min(3, len(old)) :],
                    old[:2] + r.choice(freq),
                    r.choice(alphabet) * 2 + old[:2],
                    "".join(r.choices(alphabet, k=n)),
                ]
            )
            if t not in a + b and not any(s in t or t in s for s in names + list(mapping.values())):
                mapping[old] = t
                break

    def replace(row):
        s, rows = row
        sub = re.sub("|".join(map(re.escape, names)), lambda m: mapping.get(m[0], m[0]), s)
        return sub, tuple((k, *(mapping.get(w, w) for w in rest)) for k, *rest in rows)

    return replace((a, events)), replace((b, queries))


def extras(r):
    p = lambda s: pick(r, s)
    where = p(
        "我把X搁L了|X就放在L|X在L那边|去L能找到X|X在L那儿没动过|我找了半天，原来X搁在L了|L那边能拿到X|去L就能找到X|我看见L那儿有个X|我刚找到了X，在L|X现在在L|L有个X|放在L的那件是X|上次说的X我挪到L了"
    )
    q = p(
        "X呢，在什么地方|去什么地方能拿到X|我要上哪取X|那我拿X要往哪走|你记得X搁哪儿|哪里能找到X|我得上哪儿拿X|到哪可以去找X|去哪儿找X才对|我问你X的位置|回头想用X要去哪拿|那个X去哪里找|我要去找X，到哪里去|我能去哪里拿X|X的话要去哪边拿|想拿X该去哪|我想要X，去哪找|我去什么地方取回X"
    )
    h = p(
        "|||照我刚才说的，|按我刚提的，|根据眼下的情况，|刚才我们聊过，|那依你说，|等等，|照现在的情形，|那这次，|最后一次提到的，|我重新问，|只考虑现在，"
    )
    from .native_discourse_data import bind

    one = bind(r, where, h + q, [("where", "X", "", "L")])
    two = generate(r, r.choice(tuple(SCENES)))
    three = complex_fact(r, r.choice(KINDS))
    four = lesson(r, r.choice([*PROSE, "two"]))
    for x in (one, two, three, four):
        yield x
        yield perturb(r, x)
    yield (denials(r), unreal(r, two[0][0]))
    yield (unreal(r, three[0][0]), unreal(r, one[0][0]))
