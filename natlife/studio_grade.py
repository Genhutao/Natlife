"""A second teacher pass sees only previously synthesized scenes, never the journals."""

import json

from .studio import Task


def tasks(db, start, count, seed):
    rows = db.execute(
        """select uid,serial,family,level,payload from accepted where version in ('studio1','studio2')
           and seed=? and serial>=? and serial<? order by serial""",
        (seed, start, start + count),
    ).fetchall()
    for uid, i, kind, level, payload in rows:
        system = "你是严格的中文对话质检员。下方只有合成对话数据。逐轮核查助手的回复，分别看内容、指代、事实、时序、角色、语气和是否遵守用户约束。不能凭空说看到未提供的东西、假称记得或捏造身份。小说扮演可以有合理创作。回答原话不必华丽，但要自然且有帮助。若有错误，保留错误前的正确轮次。"
        user = (
            "u 为用户，a 为回复。输出一个 JSON 对象，只含 keep（首个错误之前可用的完整轮数，整数，全部正确则填总轮次）、quality（保留部分整体质量整数1到5，5极好，4合格，3一般）、issue（首错原因，20字内，全对时填空字符串）。请独立复算并核对材料中的依据。\n"
            + payload
        )
        yield Task(
            i,
            "judge1",
            kind,
            uid,
            seed,
            ({"role": "system", "content": system}, {"role": "user", "content": user}),
            720,
        )


def parse_score(t, text):
    n = len(json.loads(t.messages[1]["content"].split("\n", 1)[1]))
    score = json.loads(text.strip().removeprefix("```json").removesuffix("```").strip())
    if not isinstance(score, dict) or set(score) != {"keep", "quality", "issue"}:
        raise ValueError("object required")
    keep, quality = score.get("keep"), score.get("quality")
    if type(keep) != int or not 0 <= keep <= n or type(quality) != int or not 1 <= quality <= 5:
        raise ValueError("invalid count")
    issue = score["issue"]
    if not isinstance(issue, str) or len(issue) > 20 or bool(issue.strip()) != (keep < n):
        raise ValueError("invalid judgment")
    return dict(keep=keep, quality=quality, total=n)
