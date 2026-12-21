"""Colloquial exchanges recounted by one speaker, including corrections."""

from __future__ import annotations

from random import Random

from .participant_lessons import Participant
from .timeline import symbols


_DOMAINS = {
    "送": "gift", "分": "split", "借": "loan", "递": "pass", "交": "handover",
    "寄": "mail", "发": "share", "还": "return", "带": "bring",
}
_SLOTS = ("sender", "receiver", "item")
_FAMILIES = {
    f"exchange_{domain}_{slot}": (verb, index)
    for verb, domain in _DOMAINS.items()
    for index, slot in enumerate(_SLOTS)
}

# Each entry starts with a single classifier. The answer to a 什么 question
# names the object, without the numeral or classifier.
_THINGS = {
    "送": "本书 束花 张门票 盒巧克力 条围巾 枚徽章 套明信片 盆薄荷 双手套 个杯子 本画册 只玩偶".split(),
    "分": "块蛋糕 片西瓜 瓣橘子 把瓜子 袋饼干 份薯条 串葡萄 颗糖 块披萨 包坚果".split(),
    "借": "本漫画 把雨伞 台相机 支铅笔 辆单车 个充电宝 副耳机 套工具 本词典 根数据线".split(),
    "递": "支笔 张便签 杯水 双筷子 块毛巾 瓶汽水 把剪刀 张纸巾 只勺子 个话筒".split(),
    "交": "把钥匙 份合同 封信 张收据 本相册 份报告 袋材料 张房卡 个文件夹 枚印章".split(),
    "寄": "张明信片 箱苹果 盒茶叶 本杂志 件外套 封贺信 个包裹 幅挂画 双球鞋 袋咖啡豆".split(),
    "发": "张照片 段视频 份课表 条语音 份清单 张截图 段录音 张地图 份文档 个链接".split(),
    "还": "本小说 支钢笔 张借书证 把吉他 套积木 件雨衣 个背包 顶帽子 副球拍 根跳绳".split(),
    "带": "杯豆浆 份早餐 袋面包 盒酸奶 碗馄饨 杯咖啡 串糖葫芦 盒草莓 瓶果汁 个饭团".split(),
}

_NAMES = (
    "小满 阿宁 乐乐 小林 阿杰 小周 晓雨 小何 安安 阿文 小唐 小叶 朵朵 老陈 阿哲 小方 "
    "欣怡 林可 周洋 阿岚 小胡 果果 阿辉 阿蓉 小杨 许悦 丁宇 夏晴 陆明远 杨晓彤 陈子轩 方小北"
).split()
_PEOPLE = ("我", "你", *_NAMES)

_CHAT = (
    "等下，手机快没电了。",
    "今天有点冷。",
    "楼下那只猫又来了。",
    "刚才断网了。",
    "对了，周末好像要下雨。",
    "外面还挺热闹。",
    "这儿信号不太好。",
    "水烧开了。",
    "地铁到站啦。",
    "窗外的花开了。",
    "哈哈，刚打了个喷嚏。",
    "天都黑了。",
    "你那边下雨了吗？",
    "我刚从楼下回来。",
    "我先喝口水。",
    "对了，你也早点休息。",
)

_REVISE = ("哎，说错了，", "等等，上一句不对，", "刚才记岔了，", "不对不对，应该是")
_LEADS = ("", "", "", "对了，", "跟你说，", "我想起来了，", "嗯，")
_ENDS = ("", "", "。", "！")

# s = giver, r = recipient, c = classifier, o = object, v = action.
# Only the following active forms allow the speaker's subject to be left out.
_ACTIVE = (
    "{s}把这{c}{o}{v}给{r}啦",
    "{s}刚{v}给{r}一{c}{o}",
    "{s}把{o}{v}给{r}了",
    "这{c}{o}，{s}已经{v}给{r}了",
    "刚才{s}把一{c}{o}{v}给{r}了",
)
_GIFT = ("{s}把这{c}{o}送{r}啦", "{s}送{r}一{c}{o}", "{s}把{o}送{r}了")
_PREP = ("{s}给{r}{v}了{c}{o}", "{s}刚给{r}{v}了一{c}{o}")
_EXPLICIT = ("那{c}{o}是{s}{v}给{r}的", "{s}把那{c}{o}{v}给了{r}")
_RECEIVED = {
    "送": "{r}收到了{s}送的那{c}{o}",
    "分": "{r}拿到一{c}{o}，是{s}分的",
    "借": "{r}从{s}那儿借走了一{c}{o}",
    "递": "{r}接过了{s}递来的那{c}{o}",
    "交": "{r}从{s}手里接过了那{c}{o}",
    "寄": "{r}收到了{s}寄来的一{c}{o}",
    "发": "{r}刚收到{s}发的那{c}{o}",
    "还": "{r}刚拿回那{c}{o}，是{s}还的",
    "带": "{r}拿到了{s}带来的那{c}{o}",
}
_SHARE = ("{s}把这{c}{o}分享给了{r}", "{s}跟{r}分享了一{c}{o}")
_ASK = (
    ("谁把{o}{v}给{r}了", "那{c}{o}是谁{v}给{r}的", "谁{v}给{r}一{c}{o}来着", "{o}谁{v}给{r}的"),
    ("{s}把{o}{v}给谁了", "那{c}{o}，{s}{v}给谁了", "{s}是把{o}{v}给谁的"),
    ("{s}{v}给{r}的是什么", "{s}把什么{v}给{r}了", "{s}{v}给{r}啥了", "{s}{v}给{r}什么来着"),
)
_ASK_OTHER = {
    "送": ("{r}那{c}{o}是谁送的", "谁收了{s}送的{o}", "{r}收到了{s}送的什么"),
    "分": ("{r}那{c}{o}是谁分的", "{s}给谁分了{c}{o}", "{s}给{r}分了什么"),
    "借": ("{r}找谁借了{o}", "谁从{s}那儿借走了{o}", "{r}跟{s}借了啥"),
    "递": ("{r}手里的{o}是谁递的", "谁接过了{s}递来的{o}", "{r}从{s}手里接过了什么"),
    "交": ("{r}从谁手里接过了{o}", "{s}把{o}交到谁手里了", "{s}交到{r}手里的是啥"),
    "寄": ("谁给{r}寄了{c}{o}", "{s}给谁寄了{c}{o}", "{s}给{r}寄了啥"),
    "发": ("谁跟{r}分享了{o}", "{s}把{o}分享给谁了", "{s}跟{r}分享了什么"),
    "还": ("谁把{o}还给了{r}", "{s}把那{c}{o}还给了谁", "{s}把哪样东西还给了{r}"),
    "带": ("谁给{r}带了{c}{o}", "{s}给谁带了{c}{o}", "{s}给{r}带了啥"),
}
_ASK_GIFT = (
    ("谁送{r}的{o}", "谁送了{r}一{c}{o}"),
    ("{s}送谁一{c}{o}了", "{s}把{o}送谁啦"),
    ("{s}送{r}啥了", "{s}送了{r}什么"),
)
_OPEN = ("", "", "", "", "还记得吗，", "对了，", "问一下，")
_CLOSE = ("？", "？", "", "呀？")


def _forms(verb, implicit):
    active = _ACTIVE
    if verb == "送":
        active += _GIFT
    # 给你借 and 给你还 may mean borrowing or returning on your behalf.
    if verb in "送分递寄发带":
        active += _PREP
    if implicit:
        return active
    return active + _EXPLICIT + (_RECEIVED[verb],) + (_SHARE if verb == "发" else ())


def _cues(verb, recipient):
    yield verb + "给" + recipient
    if verb == "送":
        yield "送" + recipient
    if verb in "送分递寄发带":
        yield "给" + recipient + verb


def _words(verb, fact):
    s, r, thing = fact
    return dict(v=verb, s=s, r=r, c=thing[0], o=thing[1:])


def _statement(rng, verb, fact, lead, slot=None, implicit=False):
    words = _words(verb, fact)
    if implicit:
        words["s"] = ""
    if slot is not None and not (implicit and slot == 0):
        field = "sro"[slot]
        word = words[field]
        # The lead may itself contain 我 or 你. Mark the actual mention.
        words[field] = "\0" + word
    form = rng.choice(_forms(verb, implicit))
    if implicit and form == "{s}送{r}一{c}{o}" and fact[1] != "你":
        lead = "刚才"
    text = lead + form.format(**words) + rng.choice(_ENDS)
    if slot is None:
        return text, None
    if implicit and slot == 0:
        word = next(cue for cue in _cues(verb, fact[1]) if cue in text)
        left = text.index(word)
    else:
        left = text.index("\0")
    return text.replace("\0", ""), (left, left + len(word))


def _question(rng, verb, target, slot):
    forms = _ASK[slot] + (_ASK_OTHER[verb][slot],)
    if verb == "送":
        forms += _ASK_GIFT[slot]
    words = _words(verb, target)
    del words["sro"[slot]]
    return rng.choice(_OPEN) + rng.choice(forms).format(**words) + rng.choice(_CLOSE)


def _label(word):
    return {"我": "peer", "你": "self"}.get(word, "copy")


def sample(rng: Random) -> Participant:
    """Sample one chat from the user's perspective, using only the supplied RNG."""
    verb = rng.choice(tuple(_DOMAINS))
    slot = rng.choice((0, 0, 0, 1, 1, 2, 2))
    family = f"exchange_{_DOMAINS[verb]}_{_SLOTS[slot]}"
    mode = rng.random()
    missing = mode < 0.13
    revised = 0.13 <= mode < 0.32
    implicit = 0.32 <= mode < (0.70 if slot == 0 else 0.46)
    a, b, x, y, spare = rng.sample(_NAMES, 5)
    if implicit:
        s, r = "我", rng.choice(("你", "你", "你", b))
    else:
        s, r = rng.choice((("我", "你"), ("你", "我"), ("我", b), (a, "我"), ("你", b), (a, "你"), (a, b)))
    thing, other, *rest = rng.sample(_THINGS[verb], 8)
    target = (s, r, thing)
    question = _question(rng, verb, target, slot)
    n = rng.choice((1, 1, 1, 1, 1, 2, 2, 3, 4, 5, 6, 7))

    # A missing event is present only in the opposite direction. No background
    # event shares the target pair or object, even after applying a correction.
    pairs = ((s, x), (y, r), (x, y), (x, s), (r, y), (y, x))
    fillers = [(u, v, obj) for (u, v), obj in zip(pairs, rest, strict=True)]
    count = max(0, n - 1 - int(revised))
    n_chat = rng.randint(0, count)
    turns = rng.sample(_CHAT, n_chat)
    for fact in rng.sample(fillers, count - n_chat):
        turns.append(_statement(rng, verb, fact, rng.choice(_LEADS))[0])
    # An omitted speaker can follow small talk, but no competing antecedent.
    if implicit:
        pos = rng.randint(0, n_chat) if n_chat else 0
        tail = turns[pos:]
        rng.shuffle(tail)
        turns[pos:] = tail
    else:
        rng.shuffle(turns)
        pos = rng.randrange(len(turns) + 1)
    if missing:
        turns.insert(pos, _statement(rng, verb, (r, s, thing), rng.choice(_LEADS))[0])
        return Participant(family, tuple(turns), question, (), "missing")

    lead = "" if implicit else rng.choice(_LEADS)
    if revised:
        old = list(target)
        old[slot] = other if slot == 2 else spare
        turns.insert(pos, _statement(rng, verb, old, lead)[0])
        pos += 1
        lead = rng.choice(_REVISE)
    text, span = _statement(rng, verb, target, lead, slot, implicit)
    turns.insert(pos, text)
    label = "implicit_peer" if implicit and slot == 0 else _label(target[slot])
    return Participant(family, tuple(turns), question, ((pos, *span),), label)


def audit(row: Participant) -> None:
    """Validate the original character offsets and dialogue-relative answer class."""
    if row.family not in _FAMILIES or not 1 <= len(row.turns) <= 7:
        raise ValueError("invalid exchange or turn count")
    if any(not text or "\0" in text or len(list(symbols(text))) > 64 for text in (*row.turns, row.question)):
        raise ValueError("invalid prompt")
    if len(set(row.turns)) != len(row.turns):
        raise ValueError("duplicate turn")
    if row.answer_as == "missing":
        if row.answers:
            raise ValueError("missing answer carries evidence")
        return
    if len(row.answers) != 1:
        raise ValueError("one evidence span required")
    t, left, right = row.answers[0]
    if not (0 <= t < len(row.turns) and 0 <= left < right <= len(row.turns[t])):
        raise ValueError("invalid character offsets")
    text = row.turns[t]
    word = text[left:right]
    if len(list(symbols(word))) > 8:
        raise ValueError("evidence too long")
    verb, slot = _FAMILIES[row.family]
    if row.answer_as == "implicit_peer":
        people = [p for p in _PEOPLE if p in text]
        if slot != 0 or len(people) != 1 or people[0] == "我" or word not in _cues(verb, people[0]):
            raise ValueError("invalid implicit speaker evidence")
    elif _label(word) != row.answer_as:
        raise ValueError("incorrect speaker perspective")
    elif slot == 2:
        if not any(obj[1:] == word for obj in _THINGS[verb]):
            raise ValueError("expected a complete item")
    elif word not in _PEOPLE:
        raise ValueError("expected a participant")
