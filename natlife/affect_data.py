"""Split by underlying incident before any sentence augmentation or role labels are drawn."""

from collections import defaultdict
from functools import lru_cache

from .contrastive_turns import CAUSE, DIRECTIVE, MOOD_CUES, phrase
from .dialogue_state import MOODS
from .situated_emotion import SCENES
from .timeline import symbols
from .turn_perception import contextual


@lru_cache(maxsize=1)
def partition():
    # Keep two paired and two unique incidents per mood entirely out of training.
    edges = set()
    moods = MOODS[1:]
    for i, mood in enumerate(moods):
        edges.add(frozenset((mood, moods[i - 1])))
    by_cause = defaultdict(list)
    for row in SCENES:
        by_cause[row[1]].append(row)
    chosen = set()
    quotas = defaultdict(int)
    for key, rows in by_cause.items():
        if len(rows) == 2:
            edge = frozenset(row[0] for row in rows)
            if edge in edges:
                edges.remove(edge)
                chosen.add(key)
        elif quotas[rows[0][0]] < 2:
            quotas[rows[0][0]] += 1
            chosen.add(key)
    if edges:
        raise ValueError("the mood cycle needs a paired incident per edge")
    train = tuple(row for row in SCENES if row[1] not in chosen)
    test = tuple(row for row in SCENES if row[1] in chosen)
    if len(train) != 72 or len(test) != 24:
        raise ValueError("unexpected incident split")
    return train, test


@lru_cache(maxsize=1)
def causes():
    return {(mood, event): i + 1 for i, (mood, event, _, _) in enumerate(partition()[0])}


PREFIX = (
    "",
    "刚才我没细说。",
    "我得和你说个事，",
    "我才到家，",
    "其实吧，",
    "你听我讲，",
    "对了，",
    "一直没好意思说，",
    "我来啦，",
    "",
    "",
)
INDIRECT = {
    "lonely": "真想找个人说说话|特别想有个人陪|心里空荡荡的|好想有人能一起|想找个人搭话都难|剩我一个了|一个人好没劲|身边连个能分享的人都没有|这么大的屋子就我一个人",
    "sad": "心里像缺了一块|鼻子有些酸|眼泪直打转|说不出的失落|没心情做别的|好心酸|差点就哭了|我没忍住掉了眼泪|心都凉了|还是有点遗憾|挺不是滋味的",
    "angry": "越想越火大|我拳头都硬了|凭什么要这样对我|气得脑袋疼|我一肚子气|怎么可以这么过分|实在是太过分了|我恼得很|我真想找他吵一架|这口气真咽不下去",
    "anxious": "怕出岔子|我脑子里停不下来|坐也不是站也不是|我胆子都快吓破了|心跳得很快|翻来覆去睡不着|我完全没底|还不知道到时候会怎么样|我直冒冷汗|这让我很不安|我整个人绷得很紧",
    "happy": "想把这件事告诉所有人|我嘴角都压不住了|我能乐好几天|心里美滋滋的|开心得不要不要的|别提有多高兴了|笑出声了|我激动得快跳起来了|忍不住想庆祝一下|今天真值得纪念",
    "relieved": "那口气终于吐出来了|这下能睡个好觉了|终于不用提心吊胆了|肩膀一下就松了|我总算可以歇一会儿了|心里的石头落地了|悬着的心终于放下了|好险好险|这下我可安心了|松了口气",
}


def sample(rng):
    p = rng.random()
    if p < 0.54:
        return (*contextual(rng), 0)
    rows = partition()[0]
    idx = rng.randrange(len(rows))
    mood, event, wordings, _ = rows[idx]
    key = idx + 1
    if p < 0.715:
        text = rng.choice(wordings[:3])
    elif p < 0.925:
        if rng.random() < 0.45:
            mood = rng.choice(MOODS[1:])
        if rng.random() < 0.24:
            event = phrase(rng, CAUSE[rng.choice(MOODS[1:])])
        key = causes().get((mood, event), 0)
        feeling = phrase(rng, rng.choice((MOOD_CUES, INDIRECT))[mood])
        text = rng.choice(
            (
                event + "，" + feeling,
                event + "。我现在" + feeling,
                feeling + "，" + event,
                event + "，说实话" + feeling,
                event + "，我的感受是" + feeling,
            )
        )
        if rng.random() < 0.3:
            old = rng.choice([k for k in MOODS[1:] if k != mood])
            text = "本来" + phrase(rng, MOOD_CUES[old]) + "，但" + text
    elif p < 0.975:
        mood = rng.choice(tuple(DIRECTIVE))
        text = rng.choice((event, rng.choice(wordings[:3]))) + "。" + phrase(rng, DIRECTIVE[mood])
        key = 0
    else:
        # Other-speaker and unspecified mood controls. Do not infer the user's mood from an event alone.
        text = rng.choice((event, "我听他说" + event, "同学告诉我，" + event, "她说：" + event))
        mood = "other"
        key = 0
    text = rng.choice(PREFIX) + text + rng.choice(("", "。", "！", "～", "", ""))
    if len(list(symbols(text))) > 94:
        return sample(rng)
    return text, mood, "", key


def stream(rng):
    return sample(rng)[:3]
