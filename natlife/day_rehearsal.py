"""Regularize adaptation against a frozen reader on earlier unmodified episodes."""

import torch
from torch.nn import functional as F


def distill(net, inputs, predictions, rows):
    """Only correct previous posteriors and addresses are useful targets.

    Correctness is checked on the current *training* slice. This suppresses
    imitation when the earlier reader missed a negation or mixed up a source.
    """
    from .native_pattern_data import KINDS

    with torch.no_grad():
        prior = net(inputs)

    def divergence(before, now, target):
        mask = before.argmax(-1).eq(target)
        soft = (before / 1.75).softmax(-1)
        d = F.kl_div((now / 1.75).log_softmax(-1), soft, reduction="none").sum(-1)
        return ((d * mask).sum() / mask.sum().clamp_min(1)) * 1.75**2

    role = divergence(prior.role, predictions.role, torch.tensor([KINDS.index(r.intent) for r in rows]))
    fields = divergence(prior.field, predictions.field, torch.tensor([r.fields for r in rows]))
    spans = torch.tensor([r.spans for r in rows]).view(len(rows), 2, 3, 2)
    boundary = divergence(prior.spans, predictions.spans, spans)
    return role + 0.75 * fields + 1.8 * boundary


def replay(r, data, protected, width):
    from .day_corrections import temporal_draw
    from .native_pattern_data import build
    from .native_pattern_learn import fill, identity
    from .native_pattern_rehearse import draw_rehearsal
    from .native_trace import CAP
    from .native_trace_fit import fingerprint

    if r.random() < 0.25:
        return draw_rehearsal(r, data, protected, width)
    rows, groups = temporal_draw(r, data, protected, width)
    first = groups * 4
    upper = width - 4 * (width // 8)
    if r.random() < 0.60:
        for _ in range(100):
            topic = r.choice((1, 4))
            slots = fill(r, topic)
            slots.update(Z=identity(r))
            pick = lambda s: r.choice(s.split("|"))
            lead = pick("M月D日，|M月D号，|M月D日，|M月D日下午，")
            if topic == 4:
                obj = pick(
                    "心事|经历|委屈|想法|故事|那件事|烦恼|打算|计划|心里话|经过|原委|理由|意见|说辞|感受|难处|疑虑"
                )
                act = pick(
                    "仔细地|认真|专心|安静地|慢慢地|耐心地|坐着|专注地|专心地|默默地|静静|一直在|全程|很耐心地"
                )
                a = pick(
                    "A@听我说完了#|A@听完我说的#|A@听完我的#|我讲了很久的#，A@听到最后|A@听我把#讲完|我总算讲完了#，A才表态|A@听我讲#直到最后|A等我把#讲完才说话"
                )
                b = pick(
                    "我@听完A的#|我@听A讲完了#|我@听完了A的#|A没等我把#说完便走了|我一直在听A说#|A没听我讲#|A打断我说#|我和A一起@听完了Z的#|A@听完Z的#|A不愿听我说#|A还没听我说完#就插嘴|A根本不想听#|我听A说#到了最后|A听到一半就不想听我讲#了|A打岔了，我只说了一半#|A听我只说了半句#就走了"
                )
                a, b = (v.replace("@", act).replace("#", obj) for v in (a, b))
            else:
                a = pick(
                    "P说自己很爱吃A|P觉得A特别对自己的胃口|P盛赞A的滋味|P喜欢A的口感|P称赞A很美味|A挺对P胃口|P喜欢吃A|P吃了A说味道太好了"
                )
                b = pick(
                    "P说自己不想再吃A|P说不想吃A|P半点都不想尝A|P说再也不吃A|P说自己不太爱吃A|P不敢再吃A|P说自己再也不会吃A了|P吃不了A|P不想吃A了|P的同学很喜欢吃A|P的好朋友很爱吃A|P听说A挺好吃|P的亲戚夸A好吃|P的表弟赞A美味|P觉得A不好吃|P没说过爱吃A|P以为Z喜欢吃A"
                )
            tail = pick("。|。|！|~|")
            group = (
                build("event", topic, lead + a + tail, slots),
                build("skip", topic, lead + b + tail, slots),
            )
            if all(len(v.text) < CAP and fingerprint(v.text) not in protected for v in group):
                i, j = r.sample(range(first, upper), 2)
                rows[i], rows[j] = group
                break
        else:
            raise RuntimeError("insufficient replay pairs")
    return rows, groups
