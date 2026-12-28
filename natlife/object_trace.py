"""Short-lived reported tracks for an object left or forgotten at a place.

This stores what the speaker last reported, not a verbatim transcript and not
a verified current-world location. Deictic questions can resolve an object
by descriptor or noun class; a later location remains uncertain without a
new observation.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import re

LEAVE = re.compile(
    r"(?:^|[，,；;。])(?:[^，,；;。！？?]{0,16}?)?把(?P<object>[^，,；;。！？?]{1,28}?)"
    r"(?:落在|忘在|丢在|留在)(?P<place>[^，,；;。！？?]{1,20})"
    r"[。.!！]*$"
)
BANNED = re.compile(r"如果|假如|假设|要是|可能|也许|据说|听说|传闻|翻译|改成|这句话|[“”\"]")
QUERY = re.compile(r"(?:在哪|哪儿|哪里|什么地方|落哪|丢哪|忘哪|还在.*吗|是不是.*还在)")
MEASURE = re.compile(r"^(?:那|这|哪|一|两|几)?(?:本|把|个|只|部|张|件|份|支|块|串|盒|瓶)")
CLOCKS = ("现在", "目前", "刚才", "后来", "今天", "昨天", "明天")


@dataclass(frozen=True)
class Track:
    object: str
    place: str
    turn: int
    day: int

    @property
    def source(self):
        return self.turn


@dataclass(frozen=True)
class ObjectState:
    rows: tuple[Track, ...] = ()


@dataclass(frozen=True)
class Reading:
    text: str
    sources: tuple
    details: dict
    state: object = None

    def report(self):
        return self.details


def normalize_object(value):
    text = value.strip(" 的，,。.!！?？")
    text = re.sub(r"^(?:我的|你的|他的|她的|我们的|刚才那|那|这|一)", "", text)
    text = MEASURE.sub("", text)
    return text.strip() or text


def normalize_place(value):
    text = value.strip(" 的，,。.!！?？")
    text = re.sub(r"(?:上面|上|了)+$", "", text)
    return text.strip() or value.strip()


def _drop(text):
    if not isinstance(text, str) or not text.strip() or BANNED.search(text):
        return None
    found = LEAVE.fullmatch(text.strip())
    if found is None:
        return None
    obj = normalize_object(found["object"])
    place = normalize_place(found["place"])
    if not obj or not place or len(obj) > 24 or len(place) > 18:
        return None
    return obj, place


def _reference(clean, live):
    # Prefer the most specific descriptor present in the question.
    for row in reversed(live):
        core = normalize_object(row.object)
        if core and core in clean:
            return row
    # Resolve a deictic demonstrative by the grammatical head noun when unique.
    probe = re.sub(r"^(?:那|这|它|我|你|刚才的|那个)", "", clean)
    probe = re.sub(r"(?:现在|目前|刚才|后来|还|在|放|落|丢|忘|了|呢|吗|哪儿|哪里|什么地方|[？?。])+", " ", probe).strip()
    if probe:
        for row in reversed(live):
            if row.object.endswith(probe[-1:]) or probe.endswith(row.object) or row.object in probe:
                return row
    if len(live) == 1 and re.search(r"(?:它|那本|那把|那个|那件|那只|那部|那张|那个东西)", clean):
        return live[0]
    return None


def _asked_place(clean):
    if re.search(r"哪|什么地方", clean):
        return None
    found = re.search(r"(?:还在|在|放在|落在)(?P<place>[^，,。！？?]{1,16}?)(?:吗|[？?]|呢|$)", clean)
    if found is None:
        return None
    value = normalize_place(found["place"])
    if value in ("哪", "哪儿", "哪里", "什么地方", "什么", "我", "它", "那", "这"):
        return None
    return value


def step(state, text, day, turn, variant=0):
    state = ObjectState() if state is None else state
    if not isinstance(text, str) or not text.strip():
        return state, None
    clean = text.strip()
    live = tuple(row for row in state.rows if day - row.day <= 2 and 0 <= turn - row.turn <= 10)
    state = replace(state, rows=live)
    v = int(variant) % 4

    dropped = _drop(clean)
    if dropped is not None:
        obj, place = dropped
        row = Track(obj, place, int(turn), int(day))
        rows = tuple(item for item in live if item.object != obj)[-6:] + (row,)
        rows = rows[-6:]
        options = (
            f"我记下你最后说的这条经历：你把「{obj}」落在「{place}」了。这是你的报告，不等于我核实过它现在还在这里。",
            f"按你的原话，「{obj}」最后被你留在「{place}」。我保存最后已知位置，不把可能移动或被人捡走的情况当成确定事实。",
            f"你刚说把「{obj}」忘在「{place}」。这里记的是你说出的经历；现在是否仍在原处还需要新的观察。",
            f"这条线索是「{obj}」→最后报告位置「{place}」。我会保留来源，但不会声称已经亲眼确认。",
        )
        return ObjectState(rows), Reading(
            options[v], (int(turn),),
            dict(event="object_trace", action="remember_last_seen", object=obj, place=place,
                 epistemic="reported_last_known", current_verified=False, written=False, confidence=0.98),
            ObjectState(rows),
        )

    if live and QUERY.search(clean):
        row = _reference(clean, live)
        if row is not None:
            asked = _asked_place(clean)
            if asked and asked not in ("", row.object):
                same = asked in row.place or row.place in asked
                options = (
                    f"不能确认现在一定在「{asked}」。你最后报告的是「{row.place}」；之后它有没有移动或被归还，还没有核实。",
                    f"最后已知位置是「{row.place}」。你现在问「{asked}」，但中间缺少新的观察，所以只能说可能，不能说仍在。",
                    f"你此前说把「{row.object}」落在「{row.place}」，那只是最后报告。没有后续依据，不能保证它现在仍在「{asked}」。",
                    f"我只能回查来源：最后位置「{row.place}」，不是当前已核实事实。「{asked}」是否后来变化，目前未知。",
                )
                details = dict(event="object_trace", action="current_location_uncertain", object=row.object,
                               last_known=row.place, asked=asked, same_report=bool(same),
                               current_verified=False, confidence=0.98)
            else:
                options = (
                    f"你最后说过把「{row.object}」落在「{row.place}」。这是最后已知位置；现在是否还在那里没有核实。",
                    f"按你刚才提供的经历，「{row.object}」最后在「{row.place}」。中间若有人移动、捡走或归还，现在的去向会变。",
                    f"能确定的只是你报告过「{row.place}」这个位置，而且是最后已知位置。现在我无法确认「{row.object}」仍在那里。",
                    f"这条位置线索指向「{row.place}」，来源是你把它落下的那轮。它说明最后报告，不证明此刻实物就在那里。",
                )
                details = dict(event="object_trace", action="recall_last_known", object=row.object,
                               last_known=row.place, current_verified=False, confidence=0.98)
            return state, Reading(options[v], (row.turn,), details, None)
    return state, None
