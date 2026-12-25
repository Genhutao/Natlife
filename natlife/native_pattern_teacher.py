"""Make independent, lexically transferable lessons with a language teacher.

Only abstract placeholders and a writing brief are sent. Surface fillers,
dates and repetitions are bound locally after the teacher has finished. The
teacher does not see any evaluation wording, chat logs, or selected answers.
"""

from __future__ import annotations

import json
import re
from random import Random

from .studio import Task

VERSION = "surface1"
TOPICS = ("comfort", "flavor", "effort", "place", "listener")
RELATIONS = (
    "活动【甲】让【人】心理上松了口气或减压，不是身体省力。甲是动宾短语。",
    "【人】喜欢吃【甲】，合口味的食物是甲。甲是食物名。",
    "【人】做【甲】身体上不累、省力，不是心理减压。甲是动宾短语。",
    "【人】确实在【甲】找到了自己的【物】。甲是地点名，物是小物品名。允许用合适的方位后缀。",
    "【甲】这个人确实耐心听我把话讲完了。甲是人名，倾诉者固定为第一人称我。",
)
QUESTIONS = (
    "做什么事能让【人】放松心情、减压",
    "【人】喜欢吃什么食物",
    "做什么事让【人】身体省力、不累",
    "【人】在哪里找到【物】",
    "谁肯耐心听我把话说完",
)
STYLES = (
    "朋友聊天，随口提一句",
    "极简备忘录，主谓明确",
    "写日记，带生活细节",
    "同事闲聊，语气轻松",
    "口头转述，适度用语气词",
    "家人晚饭时聊天",
    "聊天群里发短句，偶有感叹",
    "平实书面叙述",
    "句式灵活，允许先说结果",
    "自然口语，别反复说‘说’‘觉得’",
)
ANGLES = (
    "从事情发生的结果说起",
    "尽可能把主语放在句子中间",
    "起头直接切入重点",
    "避免固定开头，让语序各异",
    "用一点修饰，但不要影响答案边界",
    "偶尔用前置宾语",
    "用提问或回应别人时的自然口吻",
    "简单直白，不要多余套话",
    "结合刚刚发生的小事",
    "更换动词和连接词，避免文绉绉",
)
SETTINGS = (
    "家里",
    "下班路上",
    "周末",
    "刚才",
    "等车时",
    "午后",
    "随口回忆",
    "拍照后",
    "休息间隙",
    "聚会",
    "约好见面时",
    "聊天刚开始",
    "睡前",
    "记录安排时",
    "聊天聊到一半",
    "发完消息后",
)
NEGATIVES = (
    "仅仅提起一件东西或活动",
    "说天气、路上风景、场所变化",
    "准备去做但没有实际结果",
    "只是听说，明确未核实",
    "假想或小说片段",
    "约定见面或打个招呼",
    "物品摆放，没有任何人去寻找或找回",
    "不喜欢某食物，没有喜欢的食物",
    "一个人打断别人，没有耐心听完",
    "某人听的是另一个人的倾诉，不是我的",
    "动作让人更累或心理更难受",
    "谈其他事情，夹叙心情变化",
)


# Empty words can be filled by the teacher. Nonempty words must be reproduced
# once, verbatim, so local resampling cannot invalidate the slot alignment.
def roles(k):
    return "" if k == 4 else ("人物" if k == 3 else "人")


def spec(k):
    context = roles(k)
    return (
        ("positive", context + "甲"),
        ("positive", context + "甲"),
        ("positive", context + "甲"),
        ("positive", context + "甲"),
        ("contrast", context + "甲乙"),
        ("contrast", context + "甲乙"),
        ("habit", context),
        ("habit", context),
        ("latest", context),
        ("latest", context),
        ("skip", ""),
        ("skip", ""),
        ("skip", ""),
    )


def form_task(serial, seed):
    if type(serial) is not int or serial < 0:
        raise ValueError("serial")
    r = Random((seed << 32) + serial)
    k = serial % len(TOPICS)
    blocks = []
    for i, (kind, keys) in enumerate(spec(k)):
        if kind == "positive":
            target = "肯定叙述，" + RELATIONS[k]
        elif kind == "contrast":
            target = (
                "对比叙述，"
                + RELATIONS[k]
                + "【乙】是与甲同类的干扰项，不符合。"
                + ("先提乙。" if i % 2 else "先提甲。")
            )
        elif kind in ("habit", "latest"):
            which = (
                "明确问平日的习惯、反复出现的规律，别说最近一次。"
                if kind == "habit"
                else "明确只问最新一次，别问往常规律。"
            )
            target = f"问句，{QUESTIONS[k]}。{which}时间限定可在句中，不要用生硬的指令。"
        else:
            target = "无有效事实的闲聊，" + r.choice(NEGATIVES) + "，不用占位符，可虚构姓名。"
        if kind == "positive" and i == 1:
            target += "特别简短。"
        blocks.append(f"{i} {target}")
    system = (
        "独立创作简短自然的现代中文句子，用于训练理解不同说法。只输出标准JSON字符串数组，不附加标题、序号、代码块或解释。"
        "每项单独成句，严格按给定顺序。每个指定的【人】【甲】【乙】【物】占位符须在对应句中原样出现且只出现一次，未指定的不能出现。"
        "占位符稍后由我填充，勿擅自替换为具体内容。不要写日期、年月日或具体数字。问句不能自己回答。"
    )
    brief = f"共{len(blocks)}项，每句约10至28个字，无需铺垫。风格为{r.choice(STYLES)}，{r.choice(ANGLES)}。可选背景为{r.choice(SETTINGS)}，无需每句都写。\n"
    return Task(
        serial,
        VERSION,
        TOPICS[k],
        r.choice(("natural", "independent")),
        seed,
        ({"role": "system", "content": system}, {"role": "user", "content": brief + "\n".join(blocks)}),
        1152,
    )


def surface_ok(text, keys):
    if type(text) is not str or not 4 <= len(text) <= 58:
        return False
    pieces = re.findall(r"【([人甲乙物])】", text)
    residual = re.sub(r"【[人甲乙物]】", "", text)
    return (
        sorted(pieces) == sorted(keys)
        and len(residual.strip()) >= 2
        and not re.search(r"[【】{}<>\[\]0-9A-Za-z\x00-\x1f]", residual)
        and not re.match(r"^(肯定叙述|问句|对比叙述|无有效事实|闲聊|叙述)[：:]", residual)
    )


def extract(task, text):
    if task.version != VERSION:
        raise ValueError("unrecognized task")
    raw = text.strip()
    if raw.startswith("```") and raw.endswith("```"):
        raw = raw.partition("\n")[2][:-3].strip()
    items = json.loads(raw)
    layout = spec(TOPICS.index(task.family))
    if type(items) is not list or len(items) != len(layout):
        raise ValueError("wrong count")
    accepted = []
    seen = set()
    for index, ((kind, keys), s) in enumerate(zip(layout, items, strict=True)):
        if not surface_ok(s, keys) or s in seen:
            continue
        if kind == "contrast" and (s.index("【乙】") < s.index("【甲】")) != bool(index % 2):
            continue
        seen.add(s)
        accepted.append([index, s])
    if len(accepted) < 8:
        raise ValueError("not enough valid surfaces")
    return accepted
