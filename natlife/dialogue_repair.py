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
            "我理解你在问：假如我能变成人类，我想成为怎样的人。前半句是反事实假设，后半句是在询问一种开放的人格设想。",
            "这句话先假设“我能变成人类”，再问我希望成为怎样的人。它是开放设想，没有预设的性格、立场或唯一答案。",
            "我先只确认语义：你把“我能变成人类”作为假设，问我想成为怎样的人。这里涉及人格或生活方向，不是事实陈述。",
            "我拆出两层意思：第一，假设我能成为人类；第二，问我怎样设想自己会成为一个怎样的人。这是一个开放的自我设想问题。",
        )
        return Reading(
            options[v], (turn,),
            dict(event="hypothetical_self", action="clarify", confidence=0.97,
                 premise="be_human", object="成为怎样的人", answered=False,
                 fixed_persona=False),
            Pending("self_human", clean, turn),
        )
    if DECOMPOSE.fullmatch(clean) and state is not None and not expired(state, turn):
        if state.kind == "comparison":
            from .comparison_dialogue import parse as parse_comparison

            parsed = parse_comparison(state.text)
            if parsed is None:
                return None
            left, right = parsed["left"], parsed["right"]
            options = (
                f"可以。上一句是在比较「{left}」和「{right}」，要确认的是它们的关系或差异，不是让我凭喜好选边。",
                f"我再拆一次：对象是「{left}」与「{right}」，动作是比较，问题涉及它们的相同点或不同点。先理解结构，不编造材料。",
                f"原句把「{left}」和「{right}」放在一起，询问比较关系。刚才我不该把它当成零散经历记下。",
                f"上一句的核心结构是：比较对象「{left}」和「{right}」，再问两者的关系。这里先确认语义，不能把缺少知识说成已经答出。",
            )
            return Reading(
                options[v], (state.turn,),
                dict(event="repair", action="decompose", prior="comparison", left=left, right=right,
                     relation=parsed["relation"], confidence=0.97, answered=False, written=False),
                None,
            )
        if state.kind == "self_human":
            options = (
                "可以。刚才那句拆成两层：第一，假设“我能变成人类”；第二，在这种假设下问“我想成为怎样的人”。它是在征询开放的自我设想，不是食物或事实问题。",
                "我刚才漏掉了那个假设。“如果你变成人类”是反事实前提，后半句是在问一种开放的人格设想。这里只先确认语义，没有替模型选定性格或答案。",
                "拆开看是两层：第一层暂且假设我是人，第二层问我想成为怎样的人。这是开放设想问题，不预设性格、身份立场或答案。",
                "这句话的核心是“假如身份改变，我希望自己成为一个怎样的人”。先把它理解为一种开放的人格设想，不把任何具体答案当成既定前提。",
            )
            return Reading(
                options[v], (state.turn,),
                dict(event="repair", action="decompose", prior=state.kind,
                     object="成为怎样的人", confidence=0.97, answered=False, fixed_persona=False),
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
