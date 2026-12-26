"""Train address invariance under changes of adverb, tense, position and speaker.

Addresses use differentiable span distributions. A correct argmax is not
enough: sub-word uncertainty can rotate an otherwise accurate cue far from
its previous use. Give a geometry target using only training annotations.
"""

import torch
from torch.nn import functional as F

from .native_pattern_data import build
from .native_trace import CAP
from .native_trace_fit import fingerprint


def geometry(net, item, out, rows):
    with torch.no_grad():
        labels = torch.tensor([r.fields for r in rows])
        raw = torch.tensor([r.spans for r in rows]).reshape(len(rows), 2, 3, 2)
        ideal = net.bind(
            item,
            F.one_hot(labels, out.field.shape[-1]).float() * 32,
            F.one_hot(raw, out.spans.shape[-1]).float() * 32,
        )
    err = 1 - (ideal * out.cue).sum(-1)
    # Dates that drift produce false reinforcement on the same day.
    return err[labels.ne(0)].mean()


def invariant_draw(r, data, protected, width):
    from .day_lessons import EVENT, ITEMS, NORMAL, RECENT, ROOMS
    from .day_rehearsal import replay
    from .native_pattern_learn import fill, identity

    rows, groups = replay(r, data, protected, width)
    if r.random() < 0.33:
        return rows, groups
    for _ in range(150):
        k = r.choice((0, 1, 2, 3, 3, 3, 4))
        s = fill(r, k)
        s["Y"] = r.choice(ROOMS)
        if r.random() < 0.60:
            s["P"] = "我"
        if k == 3 and r.random() < 0.68:
            s["X"], s["A"] = r.choice(ITEMS), r.choice(ROOMS)
        p = lambda stem: r.choice(stem.split("|"))

        def seen():
            if k == 3 and r.random() < 0.58:
                base = p(
                    "P在A找到了X|P在A找到X啦|P在A找着X了|P在A翻到了X|P从A找回了X|P在A找到X|P最后在A发现了X|P去A捡回了X"
                )
            else:
                base = p(EVENT[k])
            prefix = p("||这次|今天|其实|后来|啊，|昨天|说来也是，|唉，|方才")
            adverb = p(
                "|||这回|今天|今早|最后|上午|夜里|早上|刚才|刚刚|又|这次|昨天|明明|终于|又一次|倒是|前天|下午|晚上|刚刚又|还是|那天|后来|今天早晨|一下子|近来|没想到|这一次|那时候|之前|有次|现在|不久前"
            )
            return "M月D日，" + prefix + base.replace("P", "P" + adverb) + p("|！|。|呢|呀|。|。")

        v = dict(s, D=str(int(s["D"]) % 28 + 1))
        mode = p("habit|latest")
        question = p(NORMAL[k] if mode == "habit" else RECENT[k]) + p("||？|啊|？|来着？|呢")
        change = "X" if k == 3 and r.random() < 0.45 else "P"
        a, b = seen(), seen()
        if k == 4:
            z = build("event", 1, "M月D日，P喜欢吃A。", fill(r, 1))
        else:
            u = dict(s)
            while u[change] == s[change]:
                u[change] = identity(r) if change == "P" else r.choice(ITEMS)
            z = build("event", k, a, u)
        trials = [build("event", k, a, s), build("event", k, b, v), build(mode, k, question, s), z]
        if all(len(t.text) < CAP and fingerprint(t.text) not in protected for t in trials):
            # Matched event/query/foil group is already optimized by matches().
            rows[0:4] = trials
            return rows, groups
    raise RuntimeError("no invariant group available")
