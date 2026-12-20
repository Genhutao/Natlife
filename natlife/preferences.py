"""Resolve expressed preferences by object and event time. Never infer their cause."""

import re

REPORT = re.compile(
    r"我(?:现在|最近|目前|如今)?(?:很|最|特别|已经|也|挺)?(不再喜欢|不喜欢|讨厌|喜欢)([^，,。？！!?；;]{1,22}?)(?:了)?[。！! ]*"
)
QUERY = re.compile(
    r"(?:你还记得|你记得)?我(?:现在|目前|如今)?(?:到底|还|是否|还会|到底还)?(?:喜不喜欢|喜欢|讨不讨厌|讨厌)([^，,。？！!?；;]{1,22}?)(?:了)?(?:吗|么|嘛|呢|呀|啊)?[？?。]*"
)
UNCLEAR = re.compile(
    "什么|哪个|哪些|谁|多久|吗|么|嘛|呢|是不是|但是|还是|因为|或者|如果|假如|以前|当时|不代表|并不|从没|的时候|的话|应该|为什么|可能|似乎|好像|开玩笑|你爱|你喜|你说|你问|你叫|这种|这样|这个|那个|它|他|她|自己|^你$|^我$"
)


def preference(s):
    m = REPORT.fullmatch(s.strip())
    if not m or UNCLEAR.search(m[2]):
        return None
    return m[2], m[1] == "喜欢"


def requested(s):
    if not re.search("吗|呢|嘛|么|[?？]|是否|喜不喜欢|讨不讨厌", s):
        return None
    if re.search(
        "什么|哪些|哪个|谁|哪种|哪类|啥|怎么|为何|为什么|还是|哪里|刚才|以前|之前|昨天|上次|今天|曾经", s
    ):
        return None
    m = QUERY.fullmatch(s.strip())
    if m and not UNCLEAR.search(m[1]):
        return m[1]


def statements(episodes, obj):
    # Preserve insertion order for events on the same day.
    found = []
    for e in episodes:
        if e.metadata.get("source") != "user":
            continue
        p = preference(e.gist)
        if p and p[0] == obj:
            found.append((e, p[1]))
    return sorted(found, key=lambda pair: pair[0].time_ref)


def response(q, episodes):
    """Render only an explicit update or object-specific lookup with its source IDs."""
    p = preference(q)
    obj = p[0] if p else requested(q)
    if not obj:
        return
    entries = statements(episodes, obj)
    if p:
        if entries and entries[-1][1] != p[1]:
            old = entries[-1][0]
            return (
                f"你在 {old.time_ref} 说过「{old.gist}」。现在你说「{q.rstrip('。！! ')}」，我按这次的说法理解。",
                [old.patch_id],
            )
        if not p[1]:
            return f"明白了，你{REPORT.fullmatch(q.strip())[1]}{obj}。", []
        return
    if not entries:
        return
    latest = entries[-1][0]
    return f"最近一次是 {latest.time_ref}，你说「{latest.gist}」。", [latest.patch_id]
