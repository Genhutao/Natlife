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
ATTITUDE = (
    r"(?:不(?:喜欢|爱|讨厌|恨|相信|怀疑|知道|了解|在乎|需要|想要|在意|尊重|信任)"
    r"|喜欢|爱|讨厌|恨|相信|怀疑|知道|了解|在乎|需要|想要|在意|尊重|信任)"
)
NESTED = re.compile(
    rf"^(?P<outer>{NAME})说(?P<believer>{NAME})(?:觉得|认为|以为|相信)"
    rf"(?:(?P<target>{NAME}?)(?:会|要|能|可能)(?P<modal>[^，,。；;！!？?]{{1,18}})"
    rf"|(?P<attitude_target>{NAME}?)(?P<claim>{ATTITUDE}[^，,。；;！!？?]{{0,16}}))"
    r"[。.!！]?$"
)
HOLDER = re.compile(
    r"^(?:到底|究竟)?(?:是)?谁(?:会)?(?:认为|觉得|相信|以为)(?P<claim>[^？?。！!]{1,24})[呀啊呢吗嘛]*[？?。]*$"
)
SPEAKER = re.compile(r"^(?:是)?谁说的(?:呀|啊|呢|吗)?[？?。]*$")
WITNESS = re.compile(r"^(?P<who>[一-鿿A-Za-z]{1,6}?)(?:真的|确实|亲眼|到底|究竟)?(?:看见|看到|见到|亲眼看见|亲眼看到)(?P<event>[^？?。！!呀啊呢吗嘛]{1,24})[呀啊呢吗嘛]*[？?。]*$")
KNOWLEDGE = re.compile(
    rf"^(?P<who>{NAME}?)(?:真的|确实|到底|究竟)?(?:知道|了解|清楚|确认|核实|证实)"
    r"(?P<topic>[^？?。！!呀啊呢吗嘛]{1,24})[呀啊呢吗嘛]*[？?。]*$"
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
    kind: str = "contrast"
    modality: str = "reported_belief"


@dataclass(frozen=True)
class Reading:
    text: str
    sources: tuple
    details: dict
    state: object = None

    def report(self):
        return self.details


def _claim(value):
    return re.sub(r"(?:会|要|能|可能|把|将|已经|真的|确实|亲口)", "", value.strip("，,。.!！？? "))


def _concept(value):
    text = _claim(value)
    return re.sub(r"(?:交给|交出去|交上去|送出去|借出去|出去|回来|给|了)+", "", text)


def _related(left, right):
    a, b = _concept(left), _concept(right)
    return bool(a and b and (a == b or a in b or b in a))


def _belief_match(clean):
    found = NESTED.fullmatch(clean)
    if found is None:
        return None
    outer, believer = found["outer"], found["believer"]
    if found["modal"] is not None:
        target, claim = found["target"], found["modal"].strip()
    else:
        target, claim = found["attitude_target"], found["claim"].strip()
    if outer == believer or not claim or not target:
        return None
    return outer, believer, target, claim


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
    belief = _belief_match(clean)
    if belief is not None:
        outer, believer, target, claim = belief
        options = (
            f"我拆成观点层：{outer}转述了{believer}的认为，{believer}觉得{target}可能会「{claim}」。这只说明{believer}持有什么看法，没有确认事情已经发生。",
            f"这句话里说话的是{outer}，持有看法的是{believer}，被谈到的是{target}。观点内容是「{claim}」，仍属于转述判断，不是观察事实。",
            f"我听见两层信息：外层是{outer}在转述，内层是{believer}认为{target}会「{claim}」。我不会把内层观点直接写成一件事已经发生。",
            f"这里需要分开三个人：{outer}负责转述，{believer}持有看法，{target}是看法中行动的人。对「{claim}」目前只有被转述的看法层。",
        )
        details = dict(event="nested_pronoun", action="clarify", outer=outer, believer=believer,
                       target=target, claim=claim, reporter=outer, holder=believer, subject=target,
                       relation=claim, modality="reported_belief", fact_status="believed_not_observed",
                       observed=None, answered=False, fixed_persona=False, confidence=0.97)
        state = Pending(outer, believer, target, claim, "", int(turn), kind="belief", modality="reported_belief")
        return state, Reading(options[int(variant) % len(options)], (int(turn),), details, state)
    if state is not None and expired(state, int(turn)):
        return None, None
    if state is not None and state.kind == "belief":
        asked = HOLDER.fullmatch(clean)
        if asked is not None:
            if _claim(asked["claim"]) != _claim(state.claim):
                return state, Reading(
                    "刚才的观点内容和你现在问的不是同一件事。我不能换成另一项行动再回答持有人。",
                    (state.turn,), dict(event="nested_pronoun", action="holder_mismatch",
                                        holder=state.believer, reporter=state.outer, claim=state.claim,
                                        observed=None, fact_status="believed_not_observed", confidence=0.95), state
                )
            options = (
                f"持有这个看法的是{state.believer}。更外层还由{state.outer}转述，所以只能说{state.believer}认为会「{state.claim}」。",
                f"按原话，「{state.claim}」是{state.believer}的看法，{state.outer}是转述者。两层身份不能混在一起。",
                f"回答是{state.believer}。句子结构是“{state.outer}说 → {state.believer}认为”，这没有把它升级成事实。",
                f"认为这件事会发生的人是{state.believer}；{state.outer}只是把{state.believer}的看法说出来。",
            )
            return state, Reading(options[int(variant) % len(options)], (state.turn,),
                dict(event="nested_pronoun", action="resolve_holder", holder=state.believer, reporter=state.outer,
                     subject=state.target, claim=state.claim, relation=state.claim,
                     observed=None, fact_status="believed_not_observed", confidence=0.98), state)
        if SPEAKER.fullmatch(clean):
            return state, Reading(
                f"说这句话的外层说话人是{state.outer}，原话中的看法持有人是{state.believer}，行动主体是{state.target}。三者在原句里分工不同。",
                (state.turn,), dict(event="nested_pronoun", action="resolve_speaker", reporter=state.outer,
                                    holder=state.believer, subject=state.target, observed=None, confidence=0.97), state
            )
        known = KNOWLEDGE.fullmatch(clean)
        if known is not None:
            who, topic = known["who"], known["topic"].strip()
            about = state.target in topic or "态度" in topic
            if about and who in (state.outer, state.believer):
                options = (
                    f"原话只显示{state.outer}转述{state.believer}“认为”。没有说{state.believer}亲眼观察或核实过{state.target}的真实态度；“认为”不等于“知道”。",
                    f"不能确认{state.believer}知道{state.target}的态度。这里能回查的只是{state.believer}被转述持有“{state.claim}”这个看法，观察与核实证据仍然缺失。",
                    f"“{state.believer}认为{state.target}{state.claim}”是一层转述看法。原句没有给出{state.believer}知道、看见或验证过{state.target}态度的记录。",
                    f"回查原话，只有{state.outer}说{state.believer}怎么想，没有{state.believer}知道真实态度的证据。我需要把看法层和核实层分开。",
                )
                return state, Reading(options[int(variant) % len(options)], (state.turn,),
                    dict(event="nested_pronoun", action="knowledge_unstated", asked_knower=who,
                         topic=topic, reporter=state.outer, holder=state.believer,
                         subject=state.target, claim=state.claim, relation=state.claim,
                         modality="reported_belief", observed=None,
                         fact_status="believed_not_observed", confidence=0.98), state)
        seen = WITNESS.fullmatch(clean)
        if seen is not None and _related(seen["event"], state.claim):
            who = seen["who"]
            options = (
                f"原句没有说{who}亲眼看见。它只说{state.outer}转述{state.believer}认为会「{state.claim}」，所以观察事实仍然未知。",
                f"不能确认{who}看见了。这里能回查的只有看法层：{state.believer}认为、{state.outer}转述；缺少亲眼观察的证据。",
                f"“认为”不等于“看见”。原句没有给出{who}的观察记录，我不能用转述补成事实。",
                f"关于{who}是否亲眼见到「{state.claim}」，原话没有说。现在只能确认这是{state.believer}被转述的看法。",
            )
            return state, Reading(options[int(variant) % len(options)], (state.turn,),
                dict(event="nested_pronoun", action="witness_unstated", asked_witness=who,
                     holder=state.believer, reporter=state.outer, claim=state.claim,
                     observed=None, fact_status="believed_not_observed", confidence=0.98), state)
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
