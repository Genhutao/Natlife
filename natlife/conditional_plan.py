"""Typed short-lived memory for explicit if/then conditions in conversation.

The model stores which condition is linked to which action, not the claim
that the action is unconditional. A reversed or unrelated condition cannot be
answered by inventing a rule. No conditional statement enters long-term facts.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import re

MARKERS = ("如果", "要是", "假如", "倘若", "万一")
MARKER = "|".join(MARKERS)
TIME = ("明天", "今天", "后天", "今晚", "明晚", "周末", "下周", "到时候")
TIME_RE = re.compile("^(?:" + "|".join(TIME) + ")")
ADVERBS = re.compile(r"^(?:真的|确实|一定|肯定|果然|实际上|到时候)+")
BAN_COND = re.compile(r"什么|怎么|为什么|哪|吗|呢|怎么办|[？?]")
BAN_ACTION = re.compile(r"什么|怎么|为什么|哪|吗|呢|怎么办|[？?]")
LEAD_ACTION = re.compile(r"^(?:那么|那|就|便|则|也|还是)+")
PARTICLES = "呢吗呀啊嘛么吧 。.!！?？"


@dataclass(frozen=True)
class Leaf:
    time: str
    negative: bool
    core: str


@dataclass(frozen=True)
class Rule:
    condition: str
    action: str
    leaf: Leaf
    raw: str
    turn: int
    day: int

    @property
    def source(self):
        return self.turn


@dataclass(frozen=True)
class ConditionState:
    rows: tuple[Rule, ...] = ()


@dataclass(frozen=True)
class Reading:
    text: str
    sources: tuple
    details: dict
    state: object = None

    def report(self):
        return self.details


def _trim(value):
    return value.strip().strip(PARTICLES).strip()


def leaf(text):
    clean = _trim(text)
    clock = TIME_RE.match(clean)
    time = clock.group(0) if clock else ""
    rest = clean[clock.end():] if clock else clean
    rest = ADVERBS.sub("", rest)
    markers = list(re.finditer(r"[不没未别]", rest))
    negative = len(markers) % 2 == 1
    core = re.sub(r"[不没未别]", "", rest)
    core = re.sub(r"\s+", "", _trim(core))
    return Leaf(time, negative, core)


def _action(value):
    value = _trim(value)
    value = LEAD_ACTION.sub("", value)
    value = re.sub(r"^(?:我|我们)(?=会|就|要|将|能|去|带|不|想|把|有|在|看|写|买|做)", "", value)
    return LEAD_ACTION.sub("", value).strip()


def _normal(value):
    value = _trim(value)
    value = re.sub(r"^(?:那|那么|所以|到时候)?", "", value)
    value = re.sub(r"^(?:我|我们|你|他|她)(?:会|就|能|要)?", "", value)
    value = re.sub(r"^(?:会|就|能|要)+", "", value)
    return value.strip()


def _statement(clean):
    marker = next((word for word in MARKERS if clean.startswith(word)), None)
    if marker is None:
        return None
    parts = re.split(r"[，,]", clean, maxsplit=1)
    if len(parts) == 2:
        condition = _trim(parts[0][len(marker):].removesuffix("的话"))
        action = _action(parts[1])
    else:
        rest = clean[len(marker):]
        found = re.search(r"(?:的话)?(?:那么|那|我就|我们就|你就|他就|她就|它就|就|便|则)(?P<action>.+)$", rest)
        if found is None:
            return None
        condition = _trim(rest[: found.start()].removesuffix("的话"))
        action = _action(found["action"])
    if not condition or not action or BAN_COND.search(condition) or BAN_ACTION.search(action):
        return None
    if re.search(r"(?:记错|听错|看错|说错|搞错|理解错)", condition):
        return None
    parsed = leaf(condition)
    if not parsed.core:
        return None
    return condition, action, parsed


def _alternative(clean):
    if re.search(r"[，,]|(?:那么|就|便|则)", clean):
        return None
    if clean.startswith("那么"):
        clean = clean[2:]
    elif clean.startswith("那"):
        clean = clean[1:]
    clean = _trim(clean)
    for suffix in ("怎么办", "会如何", "会怎样", "怎么样", "怎样", "如何"):
        if clean.endswith(suffix):
            clean = clean[:-len(suffix)].strip()
    if clean.endswith("的话"):
        clean = clean[:-2].strip()
    marker = next((word for word in MARKERS if clean.startswith(word)), None)
    if marker is None:
        return None
    condition = _trim(clean[len(marker):])
    if not condition or BAN_COND.search(condition):
        return None
    return condition, leaf(condition)


def _certainty(clean):
    value = clean.strip(" 。.!！?？")
    if value.startswith("那么"):
        value = value[2:]
    elif value.startswith("那"):
        value = value[1:]
    if not value.endswith(("吗", "么")):
        return None
    found = re.search(r"(?:一定|肯定|必然|保证|总会|总是)(?:会|就能|能|要)?(?P<action>.+?)[吗么]$", value)
    return found["action"].strip() if found else None


def _bare_condition(clean):
    value = _trim(clean)
    if value.startswith("那么"):
        value = value[2:]
    elif value.startswith("那"):
        value = value[1:]
    if value.endswith("的话"):
        value = value[:-2].strip()
    if value.endswith("的时候") or value.endswith("时"):
        value = re.sub(r"(?:的时候|时)$", "", value).strip()
    if not value or re.search(r"[，,]|(?:如果|要是|假如|倘若|万一|那么|就|便|则)", value):
        return None
    parsed = leaf(value)
    return (value, parsed) if parsed.core else None


def _conditional_question(clean):
    """Parse "if C, question?" without treating the question as a new rule."""
    value = clean.strip(" 。.!！?？")
    if value.startswith("那么"):
        value = value[2:].strip()
    elif value.startswith("那"):
        value = value[1:].strip()
    parts = re.split(r"[，,]", value, maxsplit=1)
    if len(parts) != 2:
        return None
    left, question = parts[0].strip(), parts[1].strip()
    marker = next((word for word in MARKERS if left.startswith(word)), None)
    if marker is not None:
        condition = left[len(marker):].strip()
    elif left.endswith("的话"):
        condition = left[:-2].strip()
    else:
        return None
    condition = _trim(condition.removesuffix("的话").removesuffix("的时候").removesuffix("时"))
    if not condition or not question or BAN_COND.search(condition):
        return None
    if not re.search(r"哪|什么|啥|谁|怎么|怎样|干嘛|做什么|去哪儿|去哪里|吗", question):
        return None
    parsed = leaf(condition)
    if not parsed.core:
        return None
    return condition, question, parsed


def _close(a, b):
    left, right = _normal(a), _normal(b)
    return bool(left and right and (left == right or left in right or right in left))


def step(state, text, day, turn, variant=0):
    state = ConditionState() if state is None else state
    if not isinstance(text, str) or not text.strip():
        return state, None
    clean = text.strip()
    v = int(variant) % 4
    live = tuple(row for row in state.rows if day - row.day <= 2 and 0 <= turn - row.turn <= 8)
    state = replace(state, rows=live)

    if live:
        certainty = _certainty(clean)
        if certainty is not None:
            row = next((item for item in reversed(live) if _close(certainty, item.action)), None)
            if row is None:
                options = (
                    "刚才的条件关系没有给出这个结论。不能把未说到的行动当成一定发生。",
                    f"原话只说「如果{live[-1].condition}」时有一项行动，并没有保证你问的「{certainty}」。",
                    "我不能推出“一定”。刚才保存的是条件关系，不是无条件发生的承诺。",
                    "这一点原文没有保证。把条件语句里的行动说成必然发生，会改变原意。",
                )
                return state, Reading(options[v], (live[-1].turn,),
                    dict(event="condition", action="not_implied", asked=certainty, condition=live[-1].condition,
                         action_original=live[-1].action, certainty=False, written=False, confidence=0.97), None)
            options = (
                f"不一定。刚才原话是：如果「{row.condition}」，就「{row.action}」。它只在该条件下成立，并不是无条件保证。",
                f"不能答成一定。你提到的是条件规则「{row.condition}」→「{row.action}」，缺少前提时不能推出结果。",
                f"原文把「{row.action}」放在「{row.condition}」这个条件后面。只有前提成立时才能这样理解。",
                f"要分两层看：条件是「{row.condition}」，行动是「{row.action}」。这不是“无论怎样都如此”。",
            )
            return state, Reading(options[v], (row.turn,),
                dict(event="condition", action="conditional_not_certain", condition=row.condition, action_original=row.action,
                     certainty=False, written=False, confidence=0.99), None)

        asked_sentence = clean.strip(" 。.!！?？")
        if asked_sentence.endswith(("吗", "么")):
            row = next((item for item in reversed(live) if _close(asked_sentence, item.action)), None)
            if row is not None:
                options = (
                    f"原话只把「{row.action}」和「{row.condition}」这个条件连在一起，没有说条件外也一定会这样。",
                    f"这要看条件。你刚才说的是「{row.condition}」→「{row.action}」，不是无条件的结论。",
                    f"我不能只凭刚才那句保证一定发生。「{row.condition}」成立时，原话才对应「{row.action}」。",
                    f"这里保存的是条件关系。满足「{row.condition}」时可以按原话理解；其他情况仍没有规定。",
                )
                return state, Reading(options[v], (row.turn,),
                    dict(event="condition", action="conditional_query", condition=row.condition,
                         action_original=row.action, certainty=False, written=False, confidence=0.98), None)

        conditional_q = _conditional_question(clean)
        if conditional_q is not None:
            asked, question, parsed = conditional_q
            matching = next((item for item in reversed(live) if item.leaf.core == parsed.core and
                              (not parsed.time or not item.leaf.time or parsed.time == item.leaf.time)), None)
            if matching is not None and matching.leaf.negative == parsed.negative:
                qtext = re.sub(r"^(?:我们|我|你|他|她|他们|她们)?(?:还|也|都|真的|到底)?", "", _trim(question))
                q_leaf = leaf(_action(qtext))
                a_leaf = leaf(matching.action)
                if q_leaf.core and q_leaf.core == a_leaf.core:
                    same = q_leaf.negative == a_leaf.negative
                    options = (
                        f"按刚才的原话，条件是「{matching.condition}」时「{matching.action}」。你问的「{question}」与这个行动一致。" if same else
                        f"原话说的是「{matching.condition}」时「{matching.action}」，不是相反的那件事。",
                        f"能核对的是「{matching.condition}」→「{matching.action}」；不能只凭条件变化成别的行动。" if same else
                        f"这里保存的是「{matching.condition}」→「{matching.action}」。你问的方向和它相反，不能把原话改写成相反行动。",
                        f"这与刚才记下的条件一致：{matching.condition} → {matching.action}。" if same else
                        f"原话的极性是「{matching.action}」，所以不能把它理解成相反行动。",
                        f"回查原话可知，满足「{matching.condition}」时对应的是「{matching.action}」。" if same else
                        f"条件相同，但原话的行动是「{matching.action}」，不是相反问法。",
                    )
                    return state, Reading(options[v], (matching.turn,), dict(
                        event="condition", action="same_condition_checked", condition=asked,
                        matched_condition=matching.condition, action_original=matching.action,
                        question=question, relation="same_polarity" if same else "opposite_action",
                        certainty=False, written=False, confidence=0.98), None)
                options = (
                    f"原话只规定了「{matching.condition}」时「{matching.action}」，没有说{question}。不能额外补出目的地或行动。",
                    f"这句话保存的是「{matching.condition}」→「{matching.action}」。对于「{question}」，原话没有给出答案。",
                    f"条件能对上，但「{question}」是原文未规定的行动。不能把「{matching.action}」改成新安排。",
                    f"我能确认「{matching.condition}」时「{matching.action}」，却不能回答{question}；那部分原文缺口仍然存在。",
                )
                return state, Reading(options[v], (matching.turn,), dict(
                    event="condition", action="action_unspecified", condition=asked,
                    matched_condition=matching.condition, action_original=matching.action,
                    question=question, relation="same_condition_unknown_action",
                    inferred=None, written=False, confidence=0.98), None)
            if matching is not None:
                prior = matching
                options = (
                    f"原话只规定了「{prior.condition}」时「{prior.action}」。「{asked}」是相反条件，原话没有说那时怎么办。",
                    f"不能把刚才的规则反过来用。它说的是「{prior.condition}」→「{prior.action}」，不适用于「{asked}」。",
                    f"这里缺一条反向规则：如果「{asked}」会怎样，刚才没有说，只能确认「{prior.condition}」对应「{prior.action}」。",
                    f"「{asked}」和原条件「{prior.condition}」的成立方向相反，不能推断「{question}」的答案。",
                )
                return state, Reading(options[v], (prior.turn,), dict(
                    event="condition", action="opposite_not_specified", condition=asked,
                    matched_condition=prior.condition, action_original=prior.action,
                    question=question, relation="opposite_polarity", inferred=None,
                    written=False, confidence=0.98), None)
            prior = live[-1]
            options = (
                f"原话条件只在「{prior.condition}」时给了「{prior.action}」这个行动。「{asked}」不是同一条件，不能推断「{question}」。",
                f"刚才没有保存「{asked}」对应的规则；能回查的只有「{prior.condition}」→「{prior.action}」。",
                f"你问的「{asked}」超出了原条件，不能把原行动无条件搬过去回答「{question}」。",
                f"需要新的规则：原话只说明「{prior.condition}」时「{prior.action}」，没有说明「{asked}」时如何。",
            )
            return state, Reading(options[v], (prior.turn,), dict(
                event="condition", action="unrelated_condition", condition=asked,
                matched_condition=prior.condition, question=question,
                relation="different_core", inferred=None, written=False, confidence=0.98), None)

        alternative = _alternative(clean)
        if alternative is None:
            alternative = _bare_condition(clean)
            if alternative is not None and not any(item.leaf.core == alternative[1].core for item in live):
                alternative = None
        if alternative is not None:
            asked, parsed = alternative
            matching = next((item for item in reversed(live) if item.leaf.core == parsed.core and
                              (not parsed.time or not item.leaf.time or parsed.time == item.leaf.time)), None)
            if matching is not None:
                if matching.leaf.negative == parsed.negative:
                    options = (
                        f"按你刚才的条件，在「{matching.condition}」时，会「{matching.action}」。",
                        f"如果条件写成「{matching.condition}」，原话对应的行动是「{matching.action}」。",
                        f"这与你刚才说的条件一致：{matching.condition} → {matching.action}。",
                        f"可以回查刚才的原话，这个条件对应的是「{matching.action}」。",
                    )
                    details = dict(event="condition", action="same_condition", condition=asked,
                                   matched_condition=matching.condition, action_original=matching.action,
                                   relation="same_polarity", written=False, confidence=0.98)
                else:
                    options = (
                        f"原话只规定了「{matching.condition}」时「{matching.action}」。「{asked}」是相反条件，原话没有说那时怎么办。",
                        f"不能把刚才的规则反过来用。它说的是「{matching.condition}」→「{matching.action}」；你问的「{asked}」不在这个前提下。",
                        f"这里缺一条反向规则：如果「{asked}」会怎样，刚才没有说，只能确认「{matching.condition}」对应「{matching.action}」。",
                        f"「{asked}」和原条件「{matching.condition}」的成立方向相反，所以既不能推出仍会「{matching.action}」，也不能推出一定不会。",
                    )
                    details = dict(event="condition", action="opposite_not_specified", condition=asked,
                                   matched_condition=matching.condition, action_original=matching.action,
                                   relation="opposite_polarity", inferred=None, written=False, confidence=0.99)
                return state, Reading(options[v], (matching.turn,), details, None)
            if any(item.leaf.core == parsed.core for item in live):
                prior = next(item for item in reversed(live) if item.leaf.core == parsed.core)
                options = (
                    f"你问的「{asked}」与刚才保存的条件不是同一个完整前提。原话只有「{prior.condition}」→「{prior.action}」，不能直接套用。",
                    f"刚才记下的是「{prior.condition}」这个条件。你换成「{asked}」后，原话没有给出对应行动。",
                    f"这里只能确认原条件「{prior.condition}」对应「{prior.action}」。新的限定条件会改变前提，不能当成同一条规则。",
                    f"「{asked}」比原条件多了或换了限定。原文没有说这个改写后的情况会怎样。",
                )
                return state, Reading(options[v], (prior.turn,),
                    dict(event="condition", action="different_condition", condition=asked,
                         matched_condition=prior.condition, relation="different_scope", inferred=None,
                         written=False, confidence=0.97), None)
            prior = live[-1]
            options = (
                f"原话条件只在「{prior.condition}」时给了「{prior.action}」这个行动。「{asked}」不是同一条件，不能推断结果。",
                f"刚才没有保存「{asked}」对应的规则；能回查的只有「{prior.condition}」→「{prior.action}」。",
                f"你换成「{asked}」后已经超出原条件。我不能把「{prior.action}」无条件搬过去。",
                f"这里需要新的规则。原话只说明「{prior.condition}」时「{prior.action}」，没有说明「{asked}」。",
            )
            return state, Reading(options[v], (prior.turn,),
                dict(event="condition", action="unrelated_condition", condition=asked,
                     matched_condition=prior.condition, relation="different_core", inferred=None,
                     written=False, confidence=0.98), None)

    parsed = _statement(clean)
    if parsed is None:
        return state, None
    condition, action, condition_leaf = parsed
    row = Rule(condition, action, condition_leaf, clean, int(turn), int(day))
    rows = tuple(item for item in live if not (item.leaf.core == row.leaf.core and item.leaf.time == row.leaf.time
                                               and item.leaf.negative == row.leaf.negative))
    rows = (*rows, row)[-6:]
    options = (
        f"我把它理解为条件关系：只有当「{condition}」成立时，才对应「{action}」。这不是说它在所有情况下都会发生。",
        f"这句话保存的是「{condition}」→「{action}」。条件之外会怎样，原文还没有规定。",
        f"我听见的是：前提「{condition}」，后果或行动「{action}」。先记住这层依赖，不把它当无条件事实。",
        f"这里有两部分，条件「{condition}」和行动「{action}」。它们连在一起，但不能从行动倒推出条件。",
    )
    return ConditionState(rows), Reading(
        options[v], (int(turn),),
        dict(event="condition", action="store", condition=condition, action_original=action, negative=condition_leaf.negative,
             conditional=True, certainty=False, written=False, confidence=0.98), ConditionState(rows))
