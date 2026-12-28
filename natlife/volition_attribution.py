"""Separate a requester's wish from the actor's own motivation.

A request says who wants an action to happen and who is asked to perform it.
It does not establish that the actor independently wants, agrees, or has
already performed the action. Explicit denials are recorded as denials.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import re

NAME = r"[一-鿿A-Za-z]{1,6}"
REQUEST = re.compile(r"^(?:是)?(?P<requester>我|我们|" + NAME + r")(?:现在|刚才|真的)?(?:想|希望|要|打算)(?:让|叫|请|要求)(?P<tail>.+)$")
HELPER = r"帮我|替我|替他|替她|替我们|帮忙|给帮"
WITH_HELPER = re.compile(rf"^(?P<actor>.+?)(?P<helper>{HELPER})(?P<action>.+)$")
VERB = r"拿|提|搬|带|送|借|还|买|倒|关|开|锁|收|找|修|洗|做|写|读|陪|照看|照顾|处理|完成|检查|装|放|移动|换|清理"
DIRECT = re.compile(rf"^(?P<actor>.+?)(?P<action>(?:{VERB}).+)$")
DENIAL = re.compile(rf"^(?:也)?(?:并)?不是(?P<actor>.+?)(?:他|她)?(?:自己)?(?:想|愿意|主动想|主动要|要)(?P<action>.+)$")
BANNED = re.compile(r"如果|假如|假设|要是|可能|也许|据说|听说|翻译|举例|[“”\"「」]|扮演|假装|学.{0,4}叫")


@dataclass(frozen=True)
class Attribution:
    requester: str
    actor: str
    action: str
    actor_desire: bool | None
    text: str
    turn: int
    day: int

    @property
    def source(self):
        return self.turn


@dataclass(frozen=True)
class VolitionState:
    rows: tuple[Attribution, ...] = ()


@dataclass(frozen=True)
class Reading:
    text: str
    sources: tuple
    details: dict
    state: object = None

    def report(self):
        return self.details


def _action(value):
    text = value.strip().strip("，,。；;！!？? ")
    text = re.sub(r"^(?:帮我把|替我?把|帮我把|帮忙把|帮我|替我把|替我)", "", text)
    text = re.sub(r"^(?:自己|主动|去|来)+", "", text)
    return text.strip()


def _request(clause):
    found = REQUEST.fullmatch(clause.strip())
    if found is None or BANNED.search(clause):
        return None
    requester, tail = found["requester"], found["tail"].strip()
    helper = WITH_HELPER.fullmatch(tail)
    if helper is not None:
        actor, action = helper["actor"].strip(), _action(helper["action"])
    else:
        direct = DIRECT.fullmatch(tail)
        if direct is None:
            return None
        actor, action = direct["actor"].strip(), _action(direct["action"])
    if not actor or not action or actor in ("自己", "他自己", "她自己") or len(actor) > 8:
        return None
    if BANNED.search(actor) or re.search(r"扮演|假装|变成|成为|陪伴聊天|聊天", action):
        return None
    return requester, actor, action


def _denial(clause):
    found = DENIAL.fullmatch(clause.strip())
    if found is None:
        return None
    return found["actor"].strip(), _action(found["action"])


def _same_action(left, right):
    left, right = _action(left), _action(right)
    return bool(left and right and (left == right or left in right or right in left))


def step(state, text, day, turn, variant=0):
    state = VolitionState() if state is None else state
    if not isinstance(text, str) or not text.strip():
        return state, None
    clean = text.strip()
    live = tuple(row for row in state.rows if day - row.day <= 2 and 0 <= turn - row.turn <= 8)
    state = replace(state, rows=live)
    v = int(variant) % 4

    # Explicit external request plus explicit denial of an actor-owned desire.
    if not BANNED.search(clean) and re.search(r"[，,]", clean):
        clauses = [part.strip() for part in re.split(r"[，,。；;]+", clean) if part.strip()]
        pair = None
        for i, clause in enumerate(clauses):
            request = _request(clause)
            if request is None:
                continue
            for other in clauses[:i] + clauses[i + 1:]:
                denied = _denial(other)
                if denied and denied[0] == request[1] and _same_action(denied[1], request[2]):
                    pair = (request, denied)
                    break
            if pair is not None:
                break
        if pair is not None:
            (requester, actor, action), _ = pair
            row = Attribution(requester, actor, action, False, clean, int(turn), int(day))
            rows = (*tuple(x for x in live if not (x.requester == requester and x.actor == actor
                                                   and x.action == action)), row)[-8:]
            options = (
                f"我听到两层：想让「{action}」的是{requester}，被要求执行的是{actor}；你同时明确否认这是{actor}自己的愿望。请求本身不等于{actor}愿意，也没有执行回执。",
                f"这里分开的是请求者和执行者。请求来自{requester}，动作由{actor}被请求去完成。关于{actor}自己的意愿，你明确说了“不是”，不是我的猜测。",
                f"这句话不是把愿望安到{actor}身上。{requester}想让{actor}做「{action}」，但{actor}本人是否有主动意愿已被你否定；动作是否发生仍未知。",
                f"我理解为：{requester}提出请求，{actor}是动作执行者，而{actor}自己的愿望被明确否定。不能把“被要求做”改写成“自己想做”，也不能改写成已经做。",
            )
            details = dict(event="volition", action="attribute_with_explicit_denial", requester=requester,
                           actor=actor, action_original=action, performer=actor, desire_holder=requester,
                           actor_own_desire=False, actor_desire_explicit=False, request_present=True,
                           executed=False, written=False, fixed_persona=False, confidence=0.99)
            return VolitionState(rows), Reading(options[v], (int(turn),), details, VolitionState(rows))

    # A plain request licenses requester/actor attribution, not actor motivation.
    if not BANNED.search(clean) and not re.search(r"[，,]", clean):
        request = _request(clean)
        if request is not None:
            requester, actor, action = request
            row = Attribution(requester, actor, action, None, clean, int(turn), int(day))
            rows = (*live, row)[-8:]
            options = (
                f"我理解为请求：{requester}想让{actor}执行「{action}」。这能说明谁提出请求、谁被要求做，不能推出{actor}自己是否愿意，也不代表已经做了。",
                f"请求者是{requester}，被要求的人是{actor}，动作是「{action}」。{actor}自己的动机目前未被说明。",
                f"我听见的是“希望{actor}来做”，不是“{actor}自己想做”。我也只保存请求归属，不宣称动作已执行。",
                f"这句话把要求指向{actor}，提出的人是{requester}。执行者身份与自己的意愿是两件事，后者仍未知。",
            )
            details = dict(event="volition", action="attribute_request", requester=requester, actor=actor,
                           action_original=action, performer=actor, desire_holder=requester, actor_own_desire=None,
                           actor_desire_explicit=False, request_present=True, executed=False, written=False,
                           fixed_persona=False, confidence=0.98)
            return VolitionState(rows), Reading(options[v], (int(turn),), details, VolitionState(rows))

    if not live:
        return state, None
    row = live[-1]
    if re.fullmatch(r"^(?:那|这)?(?:到底)?是?谁的(?:意愿|愿望|想法|请求|主意)[呀啊呢吗？?。!！]*$", clean):
        options = (
            f"这份请求来自{row.requester}。{row.actor}只是被要求的执行者，不能据此说动作是{row.actor}自己想要的。",
            f"愿望或请求的主体是{row.requester}，不是自动归给执行者{row.actor}。" + ("你此前还明确否认了后者自己的愿望。" if row.actor_desire is False else "执行者自己的愿望目前未知。"),
            f"问谁的意愿，答案是{row.requester}。{row.actor}负责动作，但“谁想做”和“谁被要求做”不能混为一谈。",
            f"请求者是{row.requester}。如果要问{row.actor}本人愿不愿意，需要另给{row.actor}自己的表述，不能从请求里推出。",
        )
        return state, Reading(options[v], (row.turn,),
            dict(event="volition", action="resolve_desire_holder", desire_holder=row.requester, requester=row.requester,
                 actor=row.actor, performer=row.actor, action_original=row.action, actor_own_desire=row.actor_desire,
                 executed=False, written=False, confidence=0.99), state)

    if re.fullmatch(r"^(?:那|到底|究竟)?谁(?:来|去|应该|会|负责)?(?:做|执行|完成).*(?:动作|事情|任务)?[呀啊呢吗？?。!！]*$", clean) and re.search(r"做|执行|完成", clean):
        options = (
            f"被要求做「{row.action}」的是{row.actor}。这是执行者归属；是否愿意以及是否已经做仍要分开。",
            f"动作执行者指向{row.actor}，但请求来自{row.requester}。{row.actor}自己的主动意愿" + ("已被明确否定。" if row.actor_desire is False else "还没有说明。"),
            f"按原话，{row.actor}被指定来执行「{row.action}」。被指定不等于主动想，也不等于已经完成。",
            f"谁做这个动作：{row.actor}。为什么做：请求由{row.requester}提出；此行没有把两者混成一个人的愿望。",
        )
        return state, Reading(options[v], (row.turn,),
            dict(event="volition", action="resolve_performer", performer=row.actor, actor=row.actor,
                 requester=row.requester, action_original=row.action, actor_own_desire=row.actor_desire,
                 executed=False, written=False, confidence=0.99), state)

    own = re.fullmatch(rf"^(?P<who>我|你|他|她|[一-鿿A-Za-z]{{1,6}}?)(?:自己)?(?:到底|真的)?(?:是)?(?:想|愿意|主动想|主动要)(?P<action>.*?)(?:吗|么|不|没有|是否)[呀啊呢？?。!！]*$", clean)
    if own is not None:
        who = own["who"]
        if who in ("他", "她"):
            who = row.actor
        if who not in (row.requester, row.actor):
            return state, None
        questioned_action = _action(own["action"])
        if questioned_action and not _same_action(questioned_action, row.action):
            return state, None
        if who == row.actor:
            motive = row.actor_desire
        elif who == row.requester:
            motive = True
        else:
            motive = None
        if motive is True:
            answer = f"{who}确实是请求的提出者。但这仍不等于{row.actor}自己愿意。"
            action_name = "requester_desire_present"
        elif motive is False:
            answer = f"不是。原话明确否认{row.actor}自己想做「{row.action}」；想做这件事的是请求者{row.requester}。"
            action_name = "actor_desire_explicit_exclusion"
        else:
            answer = f"目前不能确认{row.actor}自己是否愿意。{row.requester}提出请求只说明被要求，没有报告{row.actor}自己的动机。"
            action_name = "actor_desire_unknown"
        return state, Reading(answer, (row.turn,),
            dict(event="volition", action=action_name, asked=who, requester=row.requester, actor=row.actor,
                 action_original=row.action, actor_own_desire=row.actor_desire, executed=False,
                 written=False, confidence=0.98), state)
    return state, None
