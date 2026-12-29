"""Recognize translation requests so quoted source text never becomes a fact."""
from __future__ import annotations

from dataclasses import dataclass
import re

LANG = r"(?:中文|汉语|普通话|英文|英语|日文|日语|法文|法语|德文|德语|西班牙语|韩语|俄语|意大利语)"
QUOTED = r"(?:「[^」]{1,96}」|“[^”]{1,96}”|\"[^\"]{1,96}\"|‘[^’]{1,96}’|'[^']{1,96}')"
BRING = re.compile(
    rf"^(?:请|帮我|麻烦你?|你能|你可以)?(?:把)?(?P<source>.+?)(?:翻译|译)(?:成|为)(?P<language>{LANG})(?:一下|一遍)?(?:吗|呢|吧)?[。！!？?]*$"
)
USE = re.compile(
    rf"^(?:请问|那)?(?P<source>.+?)用(?P<language>{LANG})(?:怎么|如何)(?:说|表达|讲)(?:呢|吗|呀)?[。！!？?]*$"
)
LEAD_LANG = re.compile(
    rf"^(?:请|帮我|麻烦你?)?翻译(?:成|为)(?P<language>{LANG})[：:，,]?\s*(?P<source>.{{1,96}}?)[。！!？?]*$"
)
LEAD_PLAIN = re.compile(
    r"^(?:请|帮我|麻烦你?)?翻译(?:一下|一遍)?[：:，,]\s*(?P<source>.{1,96})$"
)
BANNED = re.compile(r"^(?:她说|他说|她说的是|我听说|假如|如果|举个例子|比如|不是把)")


@dataclass(frozen=True)
class Reading:
    text: str
    sources: tuple
    details: dict
    state: object = None

    def report(self):
        return self.details


def _clean(text):
    value = (text or "").strip(" ，,。")
    for left, right in (("「", "」"), ("“", "”"), ("\"", "\""), ("‘", "’"), ("'", "'")):
        if value.startswith(left) and value.endswith(right):
            return value[len(left) : -len(right)].strip()
    return value


def parse(text):
    if not isinstance(text, str):
        return None
    clean = text.strip()
    if not clean or len(clean) > 192 or BANNED.search(clean):
        return None
    found = (LEAD_LANG.fullmatch(clean) or LEAD_PLAIN.fullmatch(clean)
             or USE.fullmatch(clean) or BRING.fullmatch(clean))
    if found is None:
        return None
    language = found.groupdict().get("language") or "另一种语言"
    source = _clean(found["source"])
    if not source or len(source) > 96 or source == clean:
        return None
    # Require an explicit translation cue in all branches.
    if not re.search(r"翻译|译成|译为|怎么说|如何表达|用.{1,6}语", clean):
        return None
    return dict(source=source, language=language)


def propose(text, turn, variant=0):
    parsed = parse(text)
    if parsed is None:
        return None
    source, language = parsed["source"], parsed["language"]
    excerpt = source if len(source) <= 28 else source[:28] + "…"
    options = (
        f"你是在让我把「{excerpt}」翻译成{language}。这是翻译请求，不是事实陈述，我不会把引号里的内容写进位置或经历记忆。",
        f"我理解这是{language}翻译任务，原句只在引号里。它不是位置、偏好或经历，所以我先不把它记成事实。",
        f"这句话要求翻译，不是在报告某事。我能确认请求本身；目前不假装已经给出可靠译文，也不会改写已有记忆。",
        f"引号内的「{excerpt}」是待翻译文本，不是当前事实。我只先确认这层引用边界，不污染已有记忆。",
    )
    return Reading(
        options[int(variant) % len(options)], (int(turn),),
        dict(event="translation_request", action="clarify", source=source,
             target_language=language, quoted_like=True, answered=False,
             written=False, confidence=0.96), None,
    )
