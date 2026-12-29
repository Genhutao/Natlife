"""Compare the two most recent user utterances within one live session.

The buffer is ephemeral and bounded to two turns. This module recognises explicit
questions about those two utterances and reports only verifiable surface and
semantic relations. It never invents causality or writes a memory row.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

PAIR_CORE = (
    r"(?:这两句(?:话)?|那两句(?:话)?|这两段话?|刚才两句(?:话)?|上面两句(?:话)?|"
    r"前面两句(?:话)?|它们)"
)
ASK_LINK = re.compile(
    r"^(?:请问|你知道|你明白|你觉得)?"
    + PAIR_CORE
    + r"(?:的)?(?:之间|俩之间|两个之间)?(?:的)?(?:到底|究竟)?"
    r"(?:有什么|有啥|是什么|有|存在)?"
    r"(?P<aspect>联系和区别|区别和联系|联系|关系|关联|共同点|共同之处)"
    r"(?:呢|吗|嘛|呀|啊)?[？?。!！]*$"
)
ELABORATE = re.compile(
    r"^(?:我就是想说|就是想说|就是说|就是|我是说|我的意思是|意思是|我想问|"
    r"我想知道|换句话说|也就是|准确地说|其实我是想问|我是想问|我问的是)"
)
FEELINGS = ("疲惫", "累", "难过", "伤心", "开心", "高兴", "失望", "焦虑", "担心", "害怕", "生气", "委屈", "烦")
IDENTITY = re.compile(r"名字|叫什么|叫.{0,6}|N1|Galaxy|由来|来源|身份")
STOP = set(
    "的了呢吗呀啊吧嘛我你他她它这那和与跟同是在有没不都也还就个一到会能要很太"
    "什么怎么为什么请问答说讲想要让给把被为于之其而且又再还只才已经过"
)
PUNCT = re.compile(r"[\s，,。.!！？?：:；;、~～…—\-]+")
QUESTION = re.compile(r"[？?]|吗|呢|为什么|为何|怎么|什么|哪|谁|是否|是不是|能不能|会不会")


@dataclass(frozen=True)
class Reading:
    text: str
    sources: tuple
    details: dict
    state: object = None

    def report(self):
        return self.details


def is_link_question(text):
    return isinstance(text, str) and ASK_LINK.fullmatch(text.strip()) is not None


def _segments(text):
    out, buf = [], []
    for char in PUNCT.sub(" ", text):
        if char == " " or char in STOP:
            if buf:
                out.append("".join(buf))
                buf = []
        else:
            buf.append(char)
    if buf:
        out.append("".join(buf))
    return [x for x in out if x]


def _tokens(text):
    tokens = set()
    for seg in _segments(text):
        if len(seg) >= 2:
            tokens.add(seg)
            for i in range(len(seg) - 1):
                tokens.add(seg[i : i + 2])
    return tokens


def _excerpt(text, limit=18):
    clean = " ".join((text or "").split())
    return clean if len(clean) <= limit else clean[:limit] + "…"


def _topic(first, second):
    if IDENTITY.search(first) and IDENTITY.search(second):
        return "名字或身份来源", ("名字", "来源")
    f1 = [word for word in FEELINGS if word in first]
    f2 = [word for word in FEELINGS if word in second]
    shared_feel = [word for word in f1 if word in f2]
    if shared_feel:
        return "、".join(dict.fromkeys(shared_feel)) + "的感受", tuple(dict.fromkeys(shared_feel))
    shared = sorted(_tokens(first) & _tokens(second), key=lambda x: (-len(x), x))
    if shared:
        terms = tuple(shared[:3])
        return "「" + "」「".join(terms) + "」", terms
    return "", ()


def _pick(options, variant):
    return options[int(variant) % len(options)]


def propose(text, recent, turn, variant=0):
    if not is_link_question(text):
        return None
    usable = [
        (int(number), str(value))
        for number, value in (recent or ())
        if isinstance(number, int) and isinstance(value, str) and value.strip()
    ]
    if len(usable) < 2:
        options = (
            "你问的是两句话之间的联系，但我现在只保留到不足两句原文。能告诉我具体指哪两句吗？",
            "我还没凑齐你指的那两句。可以把它们分别再说一遍，我先确认对象再比较。",
            "要判断句间联系，我需要知道你在指哪两句话。请把那两句贴出来或说明轮次。",
            "我听见你在问两句话的关系，但当前缺少完整的两句原文，不能凭猜测回答。",
        )
        return Reading(
            _pick(options, variant), (),
            dict(event="utterance_link", action="need_pair", answered=False, written=False,
                 confidence=0.94),
            None,
        )
    (first_turn, first), (second_turn, second) = usable[-2:]
    topic, terms = _topic(first, second)
    elaborated = bool(ELABORATE.match(second.strip()))
    first_is_question = bool(QUESTION.search(first))
    second_is_question = bool(QUESTION.search(second))
    if topic and elaborated:
        options = (
            f"你指的是第 {first_turn} 轮的「{_excerpt(first)}」和第 {second_turn} 轮的「{_excerpt(second)}」。第二句是在解释或改写第一句，两处都指向{topic}；我只确认这层语义联系，不补造额外原因。",
            f"这两句的关联在{topic}上。前一句是「{_excerpt(first)}」，后一句「{_excerpt(second)}」把同一个意思说得更直接，属于补充或改写。",
            f"我核对到第 {first_turn}、{second_turn} 轮：它们都在谈{topic}，而后一句是对前一句的澄清式重述，不是另一个无关话题。",
            f"可以确认的联系是，第一句提出关于{topic}的问题，第二句又在解释它。两句共享的线索是「{'」「'.join(terms)}」。",
        )
        relation = "elaboration"
        confidence = 0.96
    elif topic and first_is_question and second_is_question:
        options = (
            f"第 {first_turn} 轮和第 {second_turn} 轮都在问{topic}，像是同一问题的不同说法。我能确认主题相近，不能确认更多事实。",
            f"这两句都围绕{topic}发问，共享线索是「{'」「'.join(terms)}」。这是同题追问或改写，不是新的独立主题。",
            f"我把第 {first_turn}、{second_turn} 轮放在一起看：共同点是{topic}，两句都保留着疑问，没有事实陈述可以写进记忆。",
            f"能对上的部分是{topic}，对应「{_excerpt(first)}」与「{_excerpt(second)}」；至于是不是完全同一意思，还需要你确认。",
        )
        relation = "same_question_topic"
        confidence = 0.93
    elif topic:
        options = (
            f"第 {first_turn} 轮和第 {second_turn} 轮都提到{topic}，共享线索是「{'」「'.join(terms)}」。这能说明它们主题相近，不能单独证明因果。",
            f"这两句的共同主题是{topic}。前一句是「{_excerpt(first)}」，后一句是「{_excerpt(second)}」，它们更像是在同一主题上的补充。",
            f"我找到的联系是{topic}，两句共享「{'」「'.join(terms)}」。这属于主题关联，不能再硬说成前后因果。",
            f"从字面看，它们围绕{topic}相连，线索是「{'」「'.join(terms)}」；我只确认共同点，不把推测写成事实。",
        )
        relation = "same_topic"
        confidence = 0.92
    else:
        options = (
            f"我核对到第 {first_turn} 轮的「{_excerpt(first)}」和第 {second_turn} 轮的「{_excerpt(second)}」，但字面上没有可靠的共同主题或改写关系，不能为了回答而硬编联系。",
            f"这两句确实是相邻的原话，不过我没有找到能确认的共同关键词或同题追问，所以目前只能说无法确认联系。",
            f"第 {first_turn}、{second_turn} 轮我都找到了，可现有线索不足以判断它们有关系。需要你补充想比较的是哪层联系。",
            f"我没能从这两句中核实共同主题或因果，先保留“无法确认”，不把并排出现误当成它们必然有关。",
        )
        relation = "unclear"
        confidence = 0.9
    return Reading(
        _pick(options, variant), (first_turn, second_turn),
        dict(event="utterance_link", action="compare", relation=relation, topic=topic,
             shared_terms=list(terms), answered=False, written=False,
             prior_turns=[first_turn, second_turn], confidence=confidence),
        None,
    )
