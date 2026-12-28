"""Short-lived repair of an unanswered utterance and self-hypothetical questions."""
from __future__ import annotations

from dataclasses import dataclass
import re

HUMAN = re.compile(
    r"^(?:请问)?(?:如果|假如|假设|要是)(?:你|N1|Galaxy)(?:有一天|某天|真的|将来|以后)?"
    r"(?:能|可以|有机会)?(?:变成|成为|转生为|拥有)(?:一个|一位)?(?:人类|人|人的身体)"
    r".{0,12}(?:什么|怎样|哪种|谁)[^？?。]*[？?。]*$"
)
DECOMPOSE = re.compile(
    r"^(?:那|你|请|麻烦)?(?:尝试|试着|帮我|重新|再)?"
    r"(?:拆解|拆开|分解|解析|梳理|理解)(?:并|去|来)?(?:理解|解释|分析)?"
    r"(?:一下|一遍|看看)?(?:刚才|上一句|这句话)?(?:的意思)?(?:呢|吗|呀)?[？?。]*$"
)


@dataclass(frozen=True)
class Pending:
    kind: str
    text: str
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


def remember(state, text, turn):
    if not isinstance(text, str) or not text.strip():
        return state
    if state is not None and not expired(state, turn):
        return state
    return Pending("unknown", text.strip()[:200], turn)


def propose(state, text, turn, variant=0):
    clean = (text or "").strip()
    v = variant % 4
    if HUMAN.fullmatch(clean):
        options = (
            "如果真有这种设想，我想成为一个能安静思考、也愿意认真理解别人的人。",
            "我会希望自己保持好奇，不急着下结论，也能把别人的话听完整。",
            "我想成为那种会把零散线索串起来，又记得在意的细节的人。",
            "如果可以选，我想做一个坦诚的人：会承认不知道，也愿意慢慢弄明白。",
        )
        return Reading(
            options[v], (turn,),
            dict(event="hypothetical_self", action="imagine", confidence=0.97,
                 premise="be_human", object="成为怎样的人"),
            Pending("self_human", clean, turn),
        )
    if DECOMPOSE.fullmatch(clean) and state is not None and not expired(state, turn):
        if state.kind == "self_human":
            options = (
                "可以。刚才那句可以拆成两部分：先假设“你能变成人类”，再问“在这种情形下，你想成为怎样的人”。它不是问我的口味。按这个理解，我想成为好奇、坦诚、愿意认真理解别人的人。",
                "我刚才漏掉了那个假设。‘如果你变成人类’是反事实前提，后半句是在问我希望拥有怎样的人格。我的回答是：安静思考、保持好奇、认真听人说话。",
                "拆开看就是两层：第一层暂且假设我是人，第二层问我想成为怎样的人。这里不是在谈食物。我会想做一个坦诚、愿意理解别人的人。",
                "这句话的核心是“假如身份改变，你希望自己怎样”。不是现实陈述，也不是口味问题。顺着这个意思，我想成为可靠、好奇、会认真回应的人。",
            )
            return Reading(
                options[v], (state.turn,),
                dict(event="repair", action="decompose", prior=state.kind,
                     object="成为怎样的人", confidence=0.97, answered=True),
                None,
            )
        excerpt = state.text[:28] + ("…" if len(state.text) > 28 else "")
        options = (
            f"可以。上一句是「{excerpt}」。我先把它拆成假设条件、被问对象和实际请求，再回答，不把它当成新的喜好问题。",
            f"我刚才没拆对。原句「{excerpt}」并不是在问口味，而是要求我理解其中的条件和意图。",
            f"重新理解一遍：你刚才说「{excerpt}」。这里需要先分清它是在提问、假设还是陈述，再按原意回答。",
            f"我先把原句「{excerpt}」拆开核对，不根据其中的个别词跳去答别的主题。",
        )
        return Reading(
            options[v], (state.turn,),
            dict(event="repair", action="decompose", prior=state.kind,
                 object=excerpt, confidence=0.94, answered=False),
            None,
        )
    if DECOMPOSE.fullmatch(clean):
        options = (
            "可以，不过我需要上一句原文才能拆准。你指的是哪一句？",
            "能把我没接住的那句再贴一下吗？我先按原话拆解。",
            "我愿意思考一下，但请确认要拆的是上一句中的哪个部分。",
            "可以把原句再说一遍吗？我不想凭猜想去解释。",
        )
        return Reading(
            options[v], (),
            dict(event="repair", action="need_source", confidence=0.9),
            state,
        )
    return None
