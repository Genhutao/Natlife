"""Web-only scene state. Keep the actor's previous line, reset on a cast change."""

import re

from .roles import Role, current

STAGE = re.compile(r"反派|魔王|暴君|宿敌|大魔头|黑暗女王|反面角色|恶人|坏人|恶棍")
NAME = r"[\u3400-\u9fffA-Za-z·]{1,12}"


def scene_role(messages):
    role, started = current(messages)
    if not role or not STAGE.search(role.detail or role.cue):
        return role, started
    if not started and role.name and not STAGE.search(role.name):
        return role, started
    cue = role.cue
    title = STAGE.search(role.detail or cue)[0]
    name = role.name
    detail = role.detail
    if not name or STAGE.search(name):
        pattern = r"(?:名字叫|名叫|叫做|你叫|叫|名为)(" + NAME + r")(?=的|[，,。？！!? ]|$)"
        match = re.search(pattern, cue)
        suffix = re.search(
            re.escape(title) + r"[「『“ ]*(" + NAME + r")[」』”]?(?:[，,。！!?？]|$)", cue
        )
        name = match[1] if match else suffix[1] if suffix else ""
        if name in {"角色", "好", "反派", "吧", "吗", "呀", "好不好", "嘛", "啦"}:
            name = ""
        # Assign a stage name only when the scene has no named actor.
        name = name or "无名"
    if not detail:
        detail = "你是" + title + "。"
    return Role(name[:32], detail[:150], cue), started


def dramatic(role):
    return bool(role and STAGE.search(role.detail or role.cue))


def scene_messages(messages):
    actor, started = scene_role(messages)
    dialog = [m for m in messages if m["role"] != "system"]
    return [dict(role="system", content=actor.system()), *dialog[-1 if started else -3 :]]
