"""Fixed edited claims with two opposite histories and identical current wording."""

from dataclasses import dataclass

from .occasion_model import Reading


@dataclass(frozen=True)
class Correction:
    field: str
    old: str
    other: str
    amended: str
    claim: str
    reject: tuple


def corrections():
    entries = (
        (
            "food",
            "胡麻酥",
            "山药丸子",
            "紫苏烧饼",
            "我吃的",
            "哎等会，我讲颠倒了。我的那份其实是{}。",
            "我的饭不是{}，是{}才对。",
        ),
        (
            "person",
            "詹晓",
            "司琴",
            "吴丰",
            "陪我去的",
            "对不住，上句说错了，同行的其实叫{}。",
            "我和谁一块去的记反了，不是{}，是{}。",
        ),
        (
            "place",
            "素心桥",
            "青羊路",
            "红枫园",
            "地点",
            "我前面弄混了，去的那家店叫{}。",
            "那儿我记串了，实际去的不是{}，是{}。",
        ),
        (
            "feeling",
            "烦躁",
            "平静",
            "惊讶",
            "我的心情",
            "我措辞不准，我那时候的心情其实是{}。",
            "情绪刚刚写反了，心里并非{}，应该是{}才对。",
        ),
    )
    for field, old, other, new, label, single, pair in entries:
        for stale, alternative in ((old, other), (other, old)):
            decline = (
                f"刚刚那句没说反，{label}是{new}吗？",
                f"她转述的是“我刚才写错了，{label}是{new}”。",
                f"要是前面的说法不对，{label}会不会是{new}？",
                f"等一下，别改成{new}，我其实也记不太清。",
                f"那句‘我搞错了，{label}是{new}’帮我换个说法。",
                f"我没说{label}是{new}，你先别动。",
                f"你记反了吧，{label}是{new}吗？",
                f"小周说她先前讲错了，她那份其实是{new}。",
            )
            for text in (single.format(new), "等下，" + pair.format(stale, new)):
                yield Correction(field, stale, alternative, new, text, decline)


def observation(field, value):
    facts = {"person": "安雪", "place": "风荷里", "food": "木樨饭", "feeling": "舒畅"}
    facts[field] = value
    return Reading(
        "record",
        "none",
        -1,
        2,
        0,
        (facts["person"], facts["place"], facts["food"], "", facts["feeling"]),
        0.99,
        (),
    )
