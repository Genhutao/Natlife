"""Clarify nested belief reports and ambiguous long-distance pronouns without guessing."""
from __future__ import annotations

from dataclasses import dataclass
import re

NAME = r"[\u4e00-\u9fffA-Za-z]{1,6}"
REPORT = re.compile(
    rf"^(?P<outer>{NAME})说(?P<believer>{NAME})(?:觉得|认为|以为)"
    rf"(?P<target>{NAME}?)(?:会|要|可能)(?P<claim>[^，,。；;！!？?]{{1,14}})"
    rf"[，,](?:他|她)自己(?:却|但|并)?(?P<contrast>[^，,。；;！!？?]{{1,14}})"
    r"[。.!！]?谁可能(?P<ask>[^？?。！!]{1,14})[？?]?$"
)
REFERENT = re.compile(
    r"^(?:可能|到底|究竟)?(?:指|指代|是)?(?:谁|哪个人|哪一个)(?:呀|啊|呢|吗|嘛)?[？?。！!]*$"
)
QUOTES = "\"“”'‘’「」『』 "


@dataclass(frozen=True)
class Pending:
    outer: str
    believer: str
    target: str
    claim: str
    contrast: str
    turn: int


@dataclass(frozen=True)
class Reading:
    text: str
    sources: tuple
    details: dict
    state: object = None

    def report(self):
        return self.details


def expired(state, turn):
    return state is not None and not 0 <= turn - state.turn <= 3


def step(state, text, turn, variant=0):
    if not isinstance(text, str) or not text.strip():
        return state, None
    clean = text.strip()
    found = REPORT.fullmatch(clean)
    if found is not None:
        outer, believer = found["outer"], found["believer"]
        target, claim, contrast, ask = found["target"], found["claim"].strip(), found["contrast"].strip(), found["ask"].strip()
        if len({outer, believer, target}) != 3:
            return state, None
        if ask == claim:
            options = (
                f"这句话嵌套了两层信息：{outer}转述{believer}的看法，{believer}觉得{target}可能{claim}；同时{outer}自己{contrast}。所以按{believer}的看法，可能{claim}的是{target}，这仍只是被转述的看法，不是已确认事实。",
                f"拆开看，{believer}认为{target}会{claim}，而{outer}自己{contrast}。问谁可能{claim}时，文本指向{target}的可能，但没有把它当成现实结论。",
                f"我理解为：{outer}说{believer}认为{target}可能{claim}，后面又对比说{outer}自己{contrast}。如果回答谁可能{claim}，只能说明{believer}这么看，不能替事实下结论。",
                f"这里有观点层和事实层。观点是{believer}觉得{target}可能{claim}；补充事实是{outer}自己{contrast}。因此可能{claim}的候选按原话是{target}，但仍是转述判断。",
            )
        else:
            options = (
                f"这句话有三个角色：转述者{outer}、持有看法的{believer}、被谈到的{target}。{believer}觉得{target}可能{claim}，而{outer}自己{contrast}。我先把观点和补充事实分开。",
                f"我听懂的是两层转述。{believer}认为{target}可能{claim}，{outer}又补充自己{contrast}。不能把这些自动当成已发生的事实。",
                f"原句把{outer}的话、{believer}的判断和{target}的行为放在一起。观点部分说{target}可能{claim}，对比部分说{outer}自己{contrast}。",
                f"这句话需要区分谁在说、谁在想、说的是谁。{outer}转述了{believer}对{target}可能{claim}的判断，随后又说明{outer}自己{contrast}。",
            )
        details = dict(event="nested_pronoun", action="clarify", outer=outer,
                       believer=believer, target=target, claim=claim, contrast=contrast,
                       candidates=[outer, target], fact_status="believed_not_observed",
                       ambiguity=True, answered=False, fixed_persona=False, confidence=0.97)
        return Pending(outer, believer, target, claim, contrast, int(turn)), Reading(
            options[int(variant) % len(options)], (int(turn),), details, None
        )
    if state is not None and expired(state, int(turn)):
        return None, None
    if state is not None:
        bare = clean.strip()
        match = re.fullmatch(r"[“\"'‘「『]?(?:他|她)自己[”\"'’」』]?(.+)", bare)
        if match is not None and REFERENT.fullmatch(match.group(1).strip(QUOTES)):
            options = (
                f"这里的“他自己”不能唯一确定。它可能回指{state.outer}，也可能靠近指{state.target}；单凭这句存在指代歧义。",
                f"“他自己”至少有两个可能指代：{state.outer}和{state.target}。需要更多上下文才能唯一确定。",
                f"我不能把“他自己”硬绑给某一个人。{state.outer}和{state.target}都在候选里，原句不足以消除歧义。",
                f"原句的“他自己”可能指{state.outer}，也可能指{state.target}。我先保留两个候选，不把猜测当答案。",
            )
            details = dict(event="nested_pronoun", action="resolve_reference",
                           candidates=[state.outer, state.target], ambiguity=True,
                           resolved=False, fixed_persona=False, confidence=0.96)
            reading = Reading(options[int(variant) % len(options)], (state.turn,), details, None)
            return None, reading
    return state, None
