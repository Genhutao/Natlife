"""Detect committed, high-emotion events that deserve a durable episode row."""

import re

EVENT = re.compile(
    r"吵架|争吵|大吵|决裂|分手|失去|去世|受伤|获奖|录取|毕业|结婚|崩溃|背叛|被辞退|被拒绝"
)
FEELING = re.compile(r"非常难过|很难过|特别难过|难过|伤心|痛苦|崩溃|气坏了|愤怒|害怕|孤独|绝望")
MODAL = re.compile(r"如果|假如|假设|要是|可能|会不会|要不要|打算|准备|想要|想和|想跟|想成为")
QUESTION = re.compile(r"[？?]$|什么|为什么|怎么|是否|吗")
PERSON = re.compile(r"(?:我和|跟|与)([\u4e00-\u9fff]{1,4}?)(?=彻底|突然|终于|已经|大声|之间|开始|吵架|争吵|分手|[，,。])")


def activity(text):
    if not isinstance(text, str):
        return ""
    found = EVENT.search(text)
    return found[0] if found else ""


def person(text):
    if not isinstance(text, str):
        return ""
    found = PERSON.search(text)
    return found[1] if found else ""


def feeling(text):
    if not isinstance(text, str):
        return ""
    found = FEELING.search(text)
    return found[0] if found else ""


def question(text):
    """A past-tense question about a salient event or feeling."""
    if not isinstance(text, str):
        return False
    clean = text.strip()
    if not QUESTION.search(clean) or MODAL.search(clean):
        return False
    if re.search(r"是什么|什么意思|什么是|定义", clean):
        return False
    return bool((EVENT.search(clean) or FEELING.search(clean))
                and re.search(r"之前|以前|那次|当时|发生|记得|回想|想起|还记得|怎么了|为什么", clean))


def statement(text):
    """Only witnessed/past-tense high-impact statements qualify."""
    if not isinstance(text, str) or len(text.strip()) > 240:
        return False
    clean = text.strip()
    if QUESTION.search(clean) or MODAL.search(clean):
        return False
    if activity(clean) and re.search(r"今天|昨天|前天|刚才|刚刚|已经|彻底|最终|了|过", clean):
        return True
    return bool(feeling(clean) and re.search(r"今天|昨天|刚才|刚刚|已经|彻底|了", clean)
                and re.search(r"我|他|她|我们|他们", clean))
