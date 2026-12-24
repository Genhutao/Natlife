"""Short textual imitations. Referents are transient concepts, not reply strings."""

from time import monotonic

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


def respond(c, reader, voice, text, day, variant, now=None):
    if c.delayed or c.simulation is not None or c.suspended or c.floor_action not in ("pass", "single"):
        return
    cue = reader.read(text)
    if not cue:
        return
    if now is None:
        now = monotonic()
    turn = c.turn + 1
    source = turn
    refs = []
    sound = cue.sound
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
    if sound not in SCHEMA[1] or cue.action not in SCHEMA[0]:
        return
    line = voice.spell((cue.action, sound, VARIANTS[variant % len(VARIANTS)]))
    if not line:
        return
    if c.active_role != "none":
        refs.append(c._origin("actor"))
    refs.append(turn)
    performed = cue.action != "stop"
    return Recall(
        line,
        tuple(dict.fromkeys(i for i in refs if i)),
        dict(
            event="imitation",
            intent=cue.action,
            sound=sound,
            origin=source,
            linked=source != turn,
            performed=performed,
            confidence=round(cue.confidence, 6),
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
