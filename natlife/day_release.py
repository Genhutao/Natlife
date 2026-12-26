"""Train acknowledgement of a withdrawal without repeating the withdrawn claim."""

import json
import re

from .resonance_teacher import ACTIONS, SOUNDS, TOPICS, condition, opening
from .studio import Task

VERSION = "release_voice1"
REVIEW = "judge_release_voice2"
ELIGIBLE = tuple(i for i in range(108) if condition(i)[2] == 3)


def serial_for(i):
    return ELIGIBLE[i % len(ELIGIBLE)]


def form_task(serial, seed):
    key = serial_for(serial)
    k, _, m, t = condition(key)
    initial = opening(key)
    variation = (
        "自然极简。",
        "肯定对方可以改变说法。",
        "说清楚今后不要据此作判断。",
        "允许短语气词，但别说教。",
    )[serial // len(ELIGIBLE) % 4]
    system = "为中文日常聊天写八种独立回复，每行一个短句，仅用JSON字符串数组返回，不附加说明。"
    text = (
        f"朋友刚才说『{initial}』。朋友要求撤回自己说过的内容。{SOUNDS[t]}{variation}"
        "你是听到请求的朋友，仅仅接纳对方的撤回。用自然简短口语，不复述撤回内容，不提姓名或事情细节，不要标记，不要再下判断。"
        "别追问，别填具体事例，别让说话者自己收回。不能承诺永久删除或假装忘记所有事。每条七到二十字。"
    )
    return Task(
        serial,
        VERSION,
        TOPICS[k],
        ACTIONS[m],
        seed,
        ({"role": "system", "content": system}, {"role": "user", "content": text}),
        458,
    )


def array(text):
    raw = text.strip()
    if raw.startswith("```") and raw.endswith("```"):
        raw = raw.partition("\n")[2][:-3].strip()
    rows = json.loads(raw)
    if type(rows) is not list or not 2 <= len(rows) <= 12 or not all(type(x) is str for x in rows):
        raise ValueError("bad array")
    return rows


def extract(task, text):
    if task.version != VERSION:
        raise ValueError("wrong release family")
    rows = []
    for x in array(text):
        x = x.strip()
        if not 6 <= len(x) <= 27 or re.search(
            r"[^\u4e00-\u9fff。！呀啊啦，~～、]|忘光|永远|以后都|永久|删掉了|当作没发生|当没发生|解压|会吃|吃|合口味|压力|省力|轻松|地点|找[到回]|收回我|我收回|记忆库|系统|模型|\d",
            x,
        ):
            continue
        if x not in rows:
            rows.append(x)
    if len(rows) < 2:
        raise ValueError("too few")
    return rows


def review_task(serial, seed, rows):
    k, _, m, _ = condition(serial_for(serial))
    initial = opening(serial_for(serial))
    rubric = (
        f"对方说『{initial}』，请审核这些彼此独立的候选回复。只回复JSON整数数组，数组中只列出合格的编号，从1开始。没有任何合格项时返回空数组。"
        "必须认同对方撤回原说法，不假装能永久删除数据，不重新断言旧事实或其反面，不指责不追问。排除僵硬、颠倒人称、冒犯和暗示不相信对方的表达。"
    )
    return Task(
        serial,
        REVIEW,
        TOPICS[k],
        ACTIONS[m],
        seed,
        (
            {"role": "system", "content": rubric},
            {"role": "user", "content": json.dumps(dict(enumerate(rows, 1)), ensure_ascii=False)},
        ),
        220,
    )


def reviews(db, start, count, seed):
    for i, uid, p in db.execute(
        "select serial,uid,payload from accepted where version=? and seed=? and serial>=? and serial<? order by serial",
        (VERSION, seed, start, start + count),
    ):
        if form_task(i, seed).uid != uid:
            raise ValueError("changed source")
        yield review_task(i, seed, json.loads(p))


def parse_review(task, text):
    answers = json.loads(text.strip().removeprefix("```json").removesuffix("```").strip())
    count = len(json.loads(task.messages[1]["content"]))
    if (
        task.version != REVIEW
        or type(answers) is not list
        or not all(type(k) is int and 1 <= k <= count for k in answers)
        or len(set(answers)) != len(answers)
    ):
        raise ValueError("bad review")
    return ["好" if i + 1 in answers else "差" for i in range(count)]


def accepted(db, seed, limit):
    for i, uid, rid, p, q in db.execute(
        "select a.serial,a.uid,b.uid,a.payload,b.payload from accepted a join accepted b on a.serial=b.serial and a.seed=b.seed and a.model=b.model where a.version=? and b.version=? and a.seed=? and a.serial>=0 and a.serial<? order by a.serial",
        (VERSION, REVIEW, seed, limit),
    ):
        rows = json.loads(p)
        if uid != form_task(i, seed).uid or rid != review_task(i, seed, rows).uid:
            raise ValueError("source mismatch")
        for reply, quality in zip(rows, json.loads(q), strict=True):
            if quality == "好":
                yield serial_for(i), reply
