"""Two independent teacher passes, finite spans, and explicit supporting evidence.

Only teacher-written synthetic documents are exposed to the second pass. The
second pass does not see proposed answers or citations. Storage is private.
"""

import json
import random
import re

from .studio import OBJECTS, SCENES, SPEAKERS, STYLES, Task

FORMATS = "手写日记 现场记录 熟人私聊 一段微小说 新闻短讯 工作交接表 通知与更正 家人语音转文字 失物招领 小组群聊 会后复盘 两封回信 小学生口述 散文 采访摘录 扮演游戏 购物笔记".split()
LESSONS = {
    "change": "去过和没去过的地方，多个对象分别被人移动，一次误记已纠正",
    "perspective": "手上谁拿着、谁受托代交、谁曾是物主、谁才是最终接收方",
    "preference": "几个人有不同的兴趣、厌恶或举动，喜好有变化，区分偏好和实际选择",
    "pronoun": "一人委托另一人传话，穿插不同人说话和引语，理解我你他与称呼",
    "testimony": "不止两层的转述、传闻、以为与实际来源，问发言人、内容和真正事实",
    "order": "时刻、先后、约定日期和改期，不按真实时间顺序叙述",
    "carry": "两件不同物品经过多级容器和交接，地点、人物不完全相同",
    "condition": "除非、即使、如果、计划和实际条件有差别，问实际结果和原本打算",
    "roles": "相似但不同的多人分工，更换负责人、有未通过的提议和真正确认的结果",
    "emotion": "不同的人嘴硬、委屈、口是心非或情绪转变，有可定位的具体起因",
    "concept": "虚构术语及例子，近义区别，阅读后提取术语、作用或符合条件的具体例子",
    "proof": "线索有冲突。有人说错或做假设，后文亲眼确认，区分未证实和查证过的事",
    "quantity": "单价和个数、时间和站点等明确数字，单位不同，只问原文出现的数字或数量",
    "names": "真实名字、绰号与代号的对应要多步推断，不能混淆属主",
    "dialogue": "多人短消息，先误解后澄清，问刚才被否认和后来被确认的不同细节",
    "reason": "几个事件的地点不同，表面巧合、具体起因和结果需区分，提取简单短语",
}


def form_task(serial, seed):
    r = random.Random(seed * 131072 + serial)
    family = list(LESSONS)[serial % len(LESSONS)]
    fmt = r.choice(FORMATS)
    n = r.choice([6, 7, 8, 9, 10, 11, 12])
    vibe = r.choice(STYLES)
    actors = "、".join(r.sample(SPEAKERS, 4))
    context = r.choice(SCENES)
    items = "、".join(r.sample(OBJECTS, 2))
    style = r.choice(
        [
            "日常追问，少用书面语",
            "简略口头问句，可以省略主体但含义要清楚",
            "偶尔反问或有错别字",
            "自然完整的问句，有一句较长限制条件",
            "多种问法，不要太标准",
        ]
    )
    system = "你为小模型创作原创中文阅读材料和有根据的简答题。只输出 JSON 对象，无注释。严格遵循格式，段号从 1 开始。"
    content = f"""请写一篇{fmt}，题材可参考{context}、{items}，取名参考{actors}，可自创新人名地名。语气{vibe}。主题为{LESSONS[family]}。不要解释写作要求。把细节写具体，含可混淆但答案明确的干扰项。
输出格式 {{"lines":["第一句。","第二句。"],"qa":[["问题","短答案",[1,2]],["缺少依据的问题","",[]]]}}。
lines 写{n}段，每段约12到35字，只写一句话，不要段号。qa 写6题，{style}。其中5题各问一个具体细节（人、物、时间、动作、地点、名称等），答案必须直接逐字复制自一段中的连续短语，1到8字，不要加标点或前缀。按每题的最小必要证据列出所有段号，既有单段直取也有至少两题需要串联多段。另1题看似相关却缺失信息，填空串和空列表。各题可单独作答，不能以其他问题或答案为前提。"""
    return Task(
        serial,
        "prose1",
        family,
        fmt,
        seed,
        ({"role": "system", "content": system}, {"role": "user", "content": content}),
        1650,
    )


def read_json(text):
    return json.loads(text.strip().removeprefix("```json").removesuffix("```").strip())


def validate(lines, q, a, refs):
    if not isinstance(q, str) or not 2 <= len(q) <= 70 or not q.strip():
        return False
    if not isinstance(a, str) or a.strip() != a or len(a) > 12 or re.search(r"[\n。？！，；]", a):
        return False
    if (
        not isinstance(refs, list)
        or not all(type(x) == int and 1 <= x <= len(lines) for x in refs)
        or len(refs) != len(set(refs))
    ):
        return False
    return (not a and not refs) or (bool(a) and any(a in lines[x - 1] for x in refs))


def parse_article(text):
    data = read_json(text)
    if not isinstance(data, dict) or set(data) != {"lines", "qa"}:
        raise ValueError("unexpected article")
    lines = data["lines"]
    if (
        not isinstance(lines, list)
        or not 4 <= len(lines) <= 20
        or any(not isinstance(x, str) or not 2 <= len(x.strip()) <= 88 or "\n" in x for x in lines)
        or len(set(lines)) != len(lines)
    ):
        raise ValueError("invalid paragraphs")
    qa = data["qa"]
    if not isinstance(qa, list) or not 4 <= len(qa) <= 9:
        raise ValueError("invalid questions")
    keep = {}
    for entry in qa:
        if isinstance(entry, list) and len(entry) == 3 and validate(lines, *entry):
            q, a, refs = entry
            if q in keep:
                raise ValueError("ambiguous duplicate")
            keep[q] = [q, a, sorted(refs)]
    if sum(bool(x[1]) for x in keep.values()) < 3:
        raise ValueError("insufficient grounded items")
    return dict(lines=lines, qa=list(keep.values()))


def reviews(db, start, count, seed):
    sql = """select uid,serial,family,payload from accepted where version='prose1' and seed=? and serial>=? and serial<? order by serial"""
    for uid, i, family, payload in db.execute(sql, (seed, start, start + count)):
        sample = json.loads(payload)
        body = dict(lines=sample["lines"], questions=[q for q, _, _ in sample["qa"]])
        instruction = '请独立解答阅读题。每题独立，选原文中最短且完整的连续短语，不加标点，不足以回答则用空字符串。写出必不可少的最少证据段号，第一句编号是1。只输出 JSON 数组，每题一个二元组，例如 [["名字",[1,2]],["",[]]]。不要给推理过程。'
        yield Task(
            i,
            "verify1",
            family,
            uid,
            seed,
            (
                {"role": "system", "content": instruction},
                {"role": "user", "content": json.dumps(body, ensure_ascii=False)},
            ),
            750,
        )


def parse_review(task, text):
    answers = read_json(text)
    sample = json.loads(task.messages[1]["content"])
    if not isinstance(answers, list) or len(answers) != len(sample["questions"]):
        raise ValueError("incomplete verification")
    kept = []
    for q, entry in zip(sample["questions"], answers, strict=True):
        if isinstance(entry, list) and len(entry) == 2 and validate(sample["lines"], q, *entry):
            kept.append([q, entry[0], sorted(entry[1])])
    if not kept:
        raise ValueError("no answers")
    return kept


def joint(db):
    query = """select x.uid,x.family,x.payload,g.payload from accepted x join accepted g on g.level=x.uid and g.version='verify1' where x.version='prose1' order by x.uid"""
    for uid, family, src, check in db.execute(query):
        raw = json.loads(src)
        grade = json.loads(check)
        items = [v for v in raw["qa"] if v in grade]
        if items:
            yield uid, family, raw["lines"], items
