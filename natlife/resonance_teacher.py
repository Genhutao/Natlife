"""Synthetic, delexicalized pairs for a memory-conditioned conversational decoder.

Only the teacher sees descriptions. The student gets an observed address,
confidence, accumulated support and voice features, never this prompt.
"""

import json
import random
import re

from .studio import Task

VERSION = "resonate2"
NARRATORS = ("我", "【人】")
TOPICS = ("comfort", "flavor", "effort", "place", "listener")
OBSERVED = (
    "某人靠【甲】放松了心情，精神上轻松了。甲是一个活动短语。",
    "某人爱吃【甲】，觉得它对胃口。甲是食物的名称。",
    "某人觉得做【甲】身体上省力，没那么累。甲是一个动作短语。",
    "某人确实在【甲】找到了【物】。甲是一个地点，物是件随身小东西。",
    "叫【甲】的人耐心听我讲完了话。倾诉的是我。甲是听众的名字。",
)
ACTIONS = ("first", "again", "correct", "retract")
EVENTS = (
    "首次提到这件事。只回应当前的分享，不得暗示曾经听过或习惯如此。",
    "隔天再次分享相同的真实经历。对方今天又碰上了，回应要注意到重复出现的线索，但别断言永远如此。",
    "对方说自己上次记错了，今天明确更正。所给的是更正后的新事实。回应要接受新说法。",
    "对方明确收回先前说的这件事，请你忘掉。回应要撤销这个看法，别再肯定它或许诺永久抹除。",
)
TONES = ("plain", "warm", "light")
SOUNDS = (
    "简短平实，像朋友面对面交流，接一句具体的话。",
    "亲近柔和，流露对细节的关心，别作心理诊断。",
    "稍微俏皮一点，亲切且有分寸。别取笑人，不要虚构自己的亲身经历。",
)
OPENINGS = (
    "直说细节",
    "从事情结果说起",
    "先感叹再点出细节",
    "家常口语",
    "轻松私聊",
    "少铺垫，偶尔用感叹句",
    "回应中转换语序",
    "避免反问，言简意赅",
)
CASES = tuple(
    (k, person, change, tone)
    for tone in range(3)
    for change in range(4)
    for person in range(2)
    for k in range(5)
    if k != 4 or person == 0
)


def condition(serial):
    return CASES[serial % len(CASES)]


def opening(serial):
    k, other, move, _ = condition(serial)
    assertion = (
        "某人靠【甲】松了口气，现在心里轻松多了",
        "某人很爱吃【甲】，挺合口味的",
        "某人觉得【甲】挺省体力，一点也不累",
        "某人在【甲】找到了【物】",
        "【甲】耐心听我把话讲完了",
    )[k].replace("某人", NARRATORS[other])
    return (
        "跟你说，{}。",
        "今天也是，{}。",
        "我刚才说错了，更正一下，{}。",
        "请你忘掉之前说的这件事，{}。",
    )[move].format(assertion)


def form_task(serial, seed):
    k, person, change, tone = condition(serial)
    variation = random.Random(seed + serial * 7123).choice(OPENINGS)
    initial = opening(serial)
    speaker = (
        "对方在说自己的事，回复里称对方为你。"
        if not person
        else "【人】是谈话双方以外的那个人。称呼时沿用【人】，别把第三人写成你。"
    )
    guide = (
        "贴近这件事，自然地接上一句话。第一次听到这件事。",
        "你在另一天听过同样的事，这次再听到，要从措辞中体现出又发生了。",
        "对方纠正了先前的说法，按这次的版本回应，体现听懂了纠正。说错的是对方，别说你自己记错了。",
        "对方撤回一件事，希望你别再当真。表明你会尊重，不能再确认原来的说法，别说你要收回自己的话。",
    )[change]
    system = "请为朋友最后一句话写八种独立回复，只返回由八个简体中文短句组成的JSON字符串数组。只撰写回复，不重复输入，不写分析。"
    prompt = (
        f"朋友说『{initial}』。{speaker}{guide}{SOUNDS[tone]}这批尽量{variation}。"
        f"{OBSERVED[k]}每条回复原封不动带上朋友消息里的全部【】标记各一次，不能漏，不另加标记。"
        "每句八到二十八字，按平时发消息的口气，自然、不生硬，避免复读或新编原因，不许捏造个人经历或约定。"
    )
    return Task(
        serial,
        VERSION,
        TOPICS[k],
        ACTIONS[change],
        seed,
        ({"role": "system", "content": system}, {"role": "user", "content": prompt}),
        685,
    )


def extract(task, text):
    if task.version != VERSION:
        raise ValueError("unexpected teacher batch")
    k, other, change, _ = condition(task.serial)
    keys = sorted(["甲"] + (["人"] if other else []) + (["物"] if k == 3 else []))
    raw = text.strip()
    if raw.startswith("```") and raw.endswith("```"):
        raw = raw.partition("\n")[2][:-3].strip()
    rows = json.loads(raw)
    if type(rows) is not list or not 4 <= len(rows) <= 12:
        raise ValueError("invalid row count")
    seen = set()

    def valid(s):
        if type(s) is not str or not 5 <= len(s) <= 42 or s in seen:
            return False
        pieces = re.findall("【([甲人物])】", s)
        residual = re.sub("【[甲人物]】", "", s)
        return (
            sorted(pieces) == keys
            and len(residual.strip()) >= 3
            and not re.search(
                r"[【】{}<>\[\]0-9A-Za-z\x00-\x1f]|系统|任务|数据库|模型|永久|线索", residual
            )
        )

    result = []
    first = opening(task.serial)
    for answer in rows:
        if not valid(answer):
            continue
        answer = answer.strip()
        if first == answer or answer in seen:
            continue
        seen.add(answer)
        result.append([first, answer])
    if len(result) < 3:
        raise ValueError("few usable pairs")
    return result


REVIEW = "judge_resonate2"
TAGS = ("松心", "爱吃", "省力", "找回", "倾听")
REACTIONS = ("接话", "又见", "纠正", "撤回")


def review_task(serial, seed, pairs):
    k, _, change, _ = condition(serial)
    rubric = (
        "逐条复核独立的中文对话，每组两句，前句为说话者的分享，后句为朋友的回应。标记【人】是另一个人，【甲】【物】分别代表现实里的具体词。"
        "只输出与输入等长的 JSON 字符串数组。每项写成 主题|对象|回应|质量。"
        "主题仅选 松心(精神放松)、爱吃(对胃口)、省力(身体省劲)、找回(在某处找到物件)、倾听(有人倾听说话者)、其他。"
        "对象仅选 本人(主角是说话者，倾听时说话者是倾诉者)、他人(主角是【人】)、不明。"
        "回应仅选 接话(正常接住新消息)、又见(明确认出重复的经历或偏好)、纠正(接纳说话者明确改口后的新事实)、撤回(听从撤销说法)、其他。"
        "质量仅选 好、差。日常口语自然贴切才算好。若人称反了、语义相反、搭配生硬、机械复述、虚构具体事实、反向肯定撤销事项、冒充亲历或不通顺都判差。"
        "如果第一句明确更正或要求撤销，第二句要相应回应。只要第二句注意到了经历重复就允许第一句没明说又一次。不要附加说明。"
    )
    return Task(
        serial,
        REVIEW,
        TOPICS[k],
        ACTIONS[change],
        seed,
        (
            {"role": "system", "content": rubric},
            {"role": "user", "content": json.dumps(pairs, ensure_ascii=False)},
        ),
        512,
    )


def reviews(db, start, count, seed):
    for serial, uid, payload in db.execute(
        "select serial,uid,payload from accepted where version=? and seed=? and serial>=? and serial<? order by serial",
        (VERSION, seed, start, start + count),
    ):
        if uid != form_task(serial, seed).uid:
            raise ValueError("unexpected generation fingerprint")
        yield review_task(serial, seed, json.loads(payload))


def parse_review(task, text):
    if task.version != REVIEW:
        raise ValueError("unexpected review type")
    raw = text.strip()
    if raw.startswith("```") and raw.endswith("```"):
        raw = raw.partition("\n")[2][:-3].strip()
    answers = json.loads(raw)
    if type(answers) is not list or len(answers) != len(json.loads(task.messages[1]["content"])):
        raise ValueError("judge count")
    if not all(type(s) is str and len(s) < 42 for s in answers):
        raise ValueError("judge format")
    return [s.replace("｜", "|").replace(" ", "").strip() for s in answers]


def expected(serial):
    k, other, action, _ = condition(serial)
    return "|".join((TAGS[k], "他人" if other else "本人", REACTIONS[action], "好"))


def accepted(db, seed, limit):
    rows = db.execute(
        "select a.serial,a.uid,b.uid,a.payload,b.payload from accepted a join accepted b "
        "on a.serial=b.serial and a.seed=b.seed and a.model=b.model "
        "where a.version=? and b.version=? and a.seed=? and a.serial>=0 and a.serial<? order by a.serial",
        (VERSION, REVIEW, seed, limit),
    )
    for i, uid, rid, p, q in rows:
        pairs, labels = json.loads(p), json.loads(q)
        if form_task(i, seed).uid != uid or review_task(i, seed, pairs).uid != rid:
            raise ValueError("inconsistent review provenance")
        for (first, reply), label in zip(pairs, labels, strict=True):
            if label == expected(i):
                yield i, first, reply
