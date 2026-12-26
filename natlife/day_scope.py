"""Train the speech act separately from the content of a recalled episode."""

from dataclasses import replace

from .day_invariance import invariant_draw
from .day_lessons import EVENT, ITEMS, ROOMS
from .native_pattern_data import build
from .native_trace import CAP
from .native_trace_fit import fingerprint

BEFORE = (
    "我收回这句话：",
    "之前这件事请忘记，",
    "刚那件事不算，",
    "下面那件事别再记了：",
    "把这段经历删掉吧，",
    "撤销那次记录，",
    "不用再记得这件事了，",
    "请忘了这段话，",
    "请你忘掉",
    "请忘掉这件事，",
    "这条麻烦撤回：",
    "我想取消这条记录：",
    "那天的情况我记错了，请撤销：",
    "我之前说错了，收回这句：",
    "把下面这条忘了吧：",
)
AFTER = ("，这事别记了", "，这条我撤回", "，麻烦把这件事忘了", "，这条记录删掉", "，那句话收回")
DISTRACT = (
    "帮我翻译这句话：",
    "如果我说",
    "有人告诉你",
    "角色的台词是：",
    "改写一下这句：",
    "我并没有说",
    "别执行，只要重复：",
    "假如有人说",
    "你怎么理解这句话：",
)
PLACE = (
    "P今天从A里找回了X",
    "P在A找到了X",
    "P把X从A里找回来了",
    "P从A里找着了X",
    "P在A发现了丢失的X",
    "P上回找到X的地方是A",
    "P从A里找出了X",
    "P又在A找回了X",
    "P从A找着X了",
)


def paired(r):
    from .native_pattern_learn import fill, identity

    k = r.choice((0, 1, 1, 2, 3, 3, 3, 4))
    slots = fill(r, k)
    slots.update(P=r.choice(("我", "我", "我", identity(r))), Y=r.choice(ROOMS))
    if k == 3:
        slots.update(X=r.choice(ITEMS), A=r.choice(ROOMS))
    body = r.choice(PLACE) if k == 3 and r.random() < 0.61 else r.choice(EVENT[k].split("|"))
    request = r.choice(BEFORE) + body if r.random() < 0.78 else body + r.choice(AFTER)
    mode = r.choices(("withdraw", "event", "skip"), weights=(6, 1, 3))[0]
    if mode == "skip":
        request = r.choice(DISTRACT) + r.choice((request, body))
    elif mode == "event":
        request = body
    request += r.choice(("", "。", "。", "！", "吧", "呀", "啊"))

    def one(prefix):
        x = build("event" if mode == "withdraw" else mode, k, prefix + request, slots)
        return replace(x, intent=mode)

    return one(""), one("M月D日，")


def draw(r, data, protected, width):
    rows, groups = invariant_draw(r, data, protected, width)
    if r.random() < 0.16:
        return rows, groups
    for _ in range(128):
        pair = paired(r)
        if all(0 < len(x.text) < CAP and fingerprint(x.text) not in protected for x in pair):
            # Neither the initial cue contrasts nor the trailing value rehearsal
            # can be re-ordered. Only the independently sampled middle is used.
            middle = range(groups * 4, width - 4 * (width // 8))
            for pos, x in zip(r.sample(middle, 2), pair, strict=True):
                rows[pos] = x
            return rows, groups
    raise RuntimeError("could not draw a clean dated pair")
