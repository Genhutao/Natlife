"""Short textual imitations. Referents are transient concepts, not reply strings."""

from time import monotonic
import re

from .imitation import ACTS, SOUNDS
from .neural_dialogue import restore
from .occasion_dialogue import Recall
from .role_goal_plan import VARIANTS, Speller

NAME = "n1_imitation_voice"
SCHEMA = (ACTS[1:], SOUNDS[1:-1], VARIANTS)


class Voice(Speller):
    @classmethod
    def load(cls, name=NAME):
        data = restore(name)
        if data["schema"] != SCHEMA:
            raise ValueError("changed imitation voice")
        model = cls(SCHEMA, *data["dictionary"])
        model.load_state_dict(data["model"])
        return model.eval()



COMPOUND = re.compile(
    r"^(?:那|请|你|现在)?(?:先)?(?P<sound>喵|汪|嘎)(?P<count>一声|两声|三声|一下)?"
    r"[，,;；\s]*(?:然后|再|并且|并|顺便)(?:来)?(?:问我一句|问问我|问我|对我说|跟我说|问问)"
    r"(?P<question>[^？?。！!]{1,50})(?P<end>[？?。！!]?)$"
)
SOUNDS = {"喵": "meow", "汪": "bark", "嘎": "quack"}
COUNTS = {"一声": "once", "一下": "once", "两声": "twice", "三声": "thrice", None: "once"}


def compound(text):
    found = COMPOUND.fullmatch((text or "").strip())
    if not found:
        return None
    question = found["question"].strip("，, 　")
    if not question:
        return None
    return COUNTS[found["count"]], SOUNDS[found["sound"]], question.rstrip("。.!！?？") + "？"


def respond(c, reader, voice, text, day, variant, now=None):
    if c.delayed or c.simulation is not None or c.suspended or c.floor_action not in ("pass", "single"):
        return
    cue = reader.read(text)
    parsed = None
    if not cue:
        parsed = compound(text)
        if parsed is None:
            return
    if now is None:
        now = monotonic()
    turn = c.turn + 1
    source = turn
    refs = []
    sound = parsed[1] if cue is None else cue.sound
    if sound == "previous":
        from .joint_session import available

        rows = available(c.live_flow, day, c.turn, c.active_role, now)
        if not rows or rows[-1].turn != c.turn or getattr(c.live_flow, "sends", 0):
            return
        last = rows[-1]
        sound = last.sound
        if sound not in SCHEMA[1]:
            return
        root = next((row for row in rows if row.turn == last.origin and row.sound == sound), None)
        if not root or not 0 < turn - root.turn <= 4 or not 0 <= now - root.created < 150:
            return
        source = root.turn
        refs.extend((source, last.turn))
    if cue is None:
        action, sound, question = parsed
    else:
        action, question = cue.action, None
    if sound not in SCHEMA[1] or action not in SCHEMA[0]:
        return
    line = voice.spell((action, sound, VARIANTS[variant % len(VARIANTS)]))
    if not line:
        return
    if question:
        line = line.rstrip("。.!！")
        line += ("" if line.endswith(("～", "~")) else "。") + question
    if c.active_role != "none":
        refs.append(c._origin("actor"))
    refs.append(turn)
    performed = action != "stop"
    return Recall(
        line,
        tuple(dict.fromkeys(i for i in refs if i)),
        dict(
            event="imitation",
            intent=action,
            sound=sound,
            origin=source,
            linked=source != turn,
            performed=performed,
            confidence=round(cue.confidence if cue is not None else 0.96, 6),
            question=bool(question),
        ),
    )


def describe(op, checks):
    subject = dict(meow="猫", bark="狗", quack="鸭子")[op["sound"]]
    if op.get("example_turn"):
        checks.append(f"第{op['example_turn']}轮是复述的声音示例，本轮才实际模仿。")
    if op["linked"]:
        checks.append(f"沿用第{op['origin']}轮的叫声。")
    if not op["performed"]:
        return f"你希望我停下，不再学{subject}叫。"
    number = dict(once="一", twice="两", thrice="三")[op["intent"]]
    return f"你想让我用文字模仿{number}声{subject}叫。"
