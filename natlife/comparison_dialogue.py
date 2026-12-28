"""Recognize explicit comparison questions before broad trait/growth heads.

The handler confirms what is being compared and which relation is requested.
It does not claim world knowledge or choose a preferred side.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

LEAD = r"(?:请问|你知道|你明白|你觉得|请|帮我|麻烦)?(?:比较|对比)(?:一下|下)?"
JOIN = r"(?:和|与|跟|同)"
ASPECT = r"(?:异同|区别|差别|不同|差异|相同点|共同点|不同点|联系)"
BANNED = re.compile(r"如果|假如|假设|要是|据说|听说|转述|翻译|举例|这句话|刚才说|引用|[“”\"]")
WITH_DE = re.compile(
    rf"^(?:{LEAD})?(?P<a>[^，,。！？?！？]{{1,24}}?){JOIN}(?P<b>[^，,。！？?！？]{{1,24}}?)"
    rf"(?:之间)?的(?P<aspect>{ASPECT})"
    r"(?:是什么|在哪里|在哪儿|有哪些|有啥|是啥|怎么样)?[呢吗呀啊？?。!！]*$"
)
WITH_HAVE = re.compile(
    rf"^(?:{LEAD})?(?P<a>[^，,。！？?！？]{{1,24}}?){JOIN}(?P<b>[^，,。！？?！？]{{1,24}}?)"
    r"(?:之间)?(?:究竟|到底)?(?:有|存在)?(?:哪些|什么|啥)(?P<aspect>相同点|不同点|共同点|区别|差别|不同|差异|联系)"
    r"(?:点|之处|的地方)?[呢吗呀啊？?。!！]*$"
)
EQUALITY = re.compile(
    rf"^(?:{LEAD})?(?P<a>[^，,。！？?！？]{{1,24}}?){JOIN}(?P<b>[^，,。！？?！？]{{1,24}}?)"
    r"(?:之间)?(?:是否|是不是|有没有)?(?:一样|相同|一样吗|相同吗|一样不|相同不|有区别吗|有区别么|有什么区别|有差别吗)"
    r"[呢吗呀啊？?。!！]*$"
)
GENERIC_PREFIX = re.compile(
    rf"^(?:请问|你知道|你明白|你觉得|请|帮我|麻烦)?(?:比较|对比)(?:一下|下)?"
    rf"(?P<a>[^，,。！？?！？]{{1,24}}?){JOIN}(?P<b>[^，,。！？?！？]{{1,24}}?)"
    r"(?:，|,)?(?:怎么样|如何|谁好|哪个好|哪一个好)?[呢吗呀啊？?。!！]*$"
)
GENERIC = re.compile(
    rf"^(?:请问|你知道|你明白|你觉得|请|帮我|麻烦)?(?P<a>[^，,。！？?！？]{{1,24}}?){JOIN}"
    rf"(?P<b>[^，,。！？?！？]{{1,24}}?)(?:相比(?:怎么样|如何)?|对比(?:怎么样|如何)?|比较|怎么样|如何|谁好|哪个好|哪一个好)"
    r"[呢吗呀啊？?。!！]*$"
)

@dataclass(frozen=True)
class Reading:
    text: str
    sources: tuple
    details: dict
    state: object = None

    def report(self):
        return self.details


def _clean(value):
    return value.strip(" ，,。.!！？?：:、")


def parse(text):
    if not isinstance(text, str):
        return None
    clean = text.strip()
    if not clean or len(clean) > 64 or BANNED.search(clean) or re.match(r"^(?:比如|例如)", clean):
        return None
    for relation, pattern in (("similarities_and_differences", WITH_DE), ("similarities_and_differences", WITH_HAVE),
                              ("equality", EQUALITY), ("comparison", GENERIC_PREFIX), ("comparison", GENERIC)):
        found = pattern.fullmatch(clean)
        if found is None:
            continue
        left, right = _clean(found["a"]), _clean(found["b"])
        if not left or not right or left == right or len(left) > 20 or len(right) > 20:
            return None
        aspect = found.groupdict().get("aspect") or ("equal" if relation == "equality" else "general")
        return dict(left=left, right=right, relation=relation, aspect=aspect, text=clean)
    return None


def propose(text, turn=0, variant=0):
    parsed = parse(text)
    if parsed is None:
        return None
    left, right = parsed["left"], parsed["right"]
    relation = parsed["relation"]
    if relation == "similarities_and_differences":
        options = (
            f"你在比较「{left}」和「{right}」，想知道它们的共同点、差异或联系。我理解这个比较关系，但目前没有可靠知识逐项判断。",
            f"这句话把「{left}」和「{right}」放在一起比较，并询问「{parsed['aspect']}」。我能确认比较对象和问题类型，不能把猜测当成两者的事实。",
            f"我听到的是：比较「{left}」与「{right}」，找出相同或不同之处。这是比较理解，不是让我先偏向其中一个。",
            f"你想知道「{left}」与「{right}」在哪些方面相同、哪些方面不同。我明白问题结构，但现有依据还不足以给出可靠答案。",
        )
    elif relation == "equality":
        options = (
            f"你在问「{left}」和「{right}」是否一样或相同。这是一个等价比较问题，我需要可靠依据才能判断，不能凭字面先答一样或不一样。",
            f"这句话比较「{left}」与「{right}」的同一性。我理解它在询问是否相等，目前不能确认。",
            f"我明白你想核对「{left}」和「{right}」是否相同；这只是确认语义，还没有事实依据下结论。",
            f"你让我比较「{left}」与「{right}」是否一致。问题听懂了，但相等与否需要可核实的材料。",
        )
    else:
        options = (
            f"你在让我比较「{left}」和「{right}」。我理解这是对比问题，但还缺可靠的比较依据，不能先替它们下结论。",
            f"这句话把「{left}」与「{right}」作为比较对象。我能确认意图，暂时不能判断谁更好或有什么差异。",
            f"我听到的是对「{left}」和「{right}」做比较。先确认比较关系，不凭固定偏好选边。",
            f"你是在对比「{left}」与「{right}」。我理解比较结构，具体结论还需要事实或你的评价标准。",
        )
    from .dialogue_repair import Pending

    return Reading(
        options[int(variant) % len(options)],
        (int(turn),),
        dict(event="comparison", action="clarify", left=left, right=right, relation=relation,
             aspect=parsed["aspect"], asked="similarities_and_differences" if relation == "similarities_and_differences" else relation,
             confidence=0.97, answered=False, written=False, grounded=False, fixed_persona=False),
        Pending("comparison", parsed["text"], int(turn)),
    )
