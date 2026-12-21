"""Teacher paraphrases typed events, never sees actual conversations or test items.

First port the relation between two anonymous mentions. An independent
semantic pass later sees only the sentence, with no label or generation cue.
"""

import json
import random
import re

from .growth_language import EDGES, QUESTIONS
from .studio import SCENES, STYLES, Task

MEANING = dict(
    container="报告事实，甲这件东西目前装在乙这个容器的里面。乙是容器名，不是房间",
    located="报告事实，甲（一个人或者一件东西）现在所处的地点是乙。乙是地点名，不是容器",
    carrier="报告事实，甲（一件物品）的当前保管人是乙。乙是人名",
    type="报告事实，甲是乙类的一个实例。乙本身是完整的类别名",
    trait="报告事实，甲有乙这种特征。乙代表完整性质短语，例如闻起来像草莓",
    use="报告事实，甲的用途是乙。乙代表一个动宾短语，如检测光照",
    where="问应该去哪个地方能找到甲，想知道甲当前的所在地点",
    keeper="问甲当前由谁保管，甲是物品",
    original="问甲最早出现在哪里，问最初的历史位置",
    kind="问甲属于什么类别",
    property="问甲具有什么特点",
    purpose="问甲能干什么用",
    direct="问甲直接放在哪个容器里面，明确只问最贴身的那一层，不要最终地点",
    plain="与当下事实无关的提问、建议、比喻、计划、假如、否定或未确定的猜测，不能确认甲和乙的关系",
)
NAMES = (*EDGES, *QUESTIONS, "plain")
assert set(MEANING) == set(NAMES)


def form_task(serial, seed=27138):
    r = random.Random(seed * 10**7 + serial)
    seq = list(NAMES)
    random.Random(serial // len(seq) + seed).shuffle(seq)
    key = seq[serial % len(seq)]
    slots = "甲、乙各出现一次" if key not in QUESTIONS else "只出现甲一次，不出现乙"
    order = r.choice(
        [
            "有时把宾语放句首",
            "可以用些口头禅",
            "有些句子先插几句别的话再回到重点",
            "短句长句都有",
            "有些句子包含自我修正，最后的关系必须明确",
            "碎片化但关系明确",
            "写得像熟人私聊",
            "用口语化的方言表达",
            "稍微复杂的语法",
            "有一部分使用倒装",
            "带轻微情绪表达",
        ]
    )
    tone = r.choice(STYLES)
    prompt = (
        f"写8个意思相同、句法各不相同的中文聊天句子。语义为『{MEANING[key]}』。"
        f"每句{slots}，两字是必须保留的单字占位符，后续将替换成陌生词。"
        f"风格{tone}，{order}。可以想象场景是{r.choice(SCENES)}，但不要添加其它具体人名地名或新信息。"
        "只输出JSON字符串数组，不带编号，不附解释。每句3至48字，不能重复。"
    )
    return Task(serial, "clue1", key, tone, seed, ({"role": "user", "content": prompt},), 635)


def read_json(text):
    return json.loads(
        text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    )


def normalized(s):
    return re.sub(r"[\s。!！？?，,.、~～…]+", "", s)


def extract(task, raw):
    items = read_json(raw)
    if not isinstance(items, list) or not 4 <= len(items) <= 12:
        raise ValueError("invalid coverage")
    seen = set()
    result = []
    for s in items:
        if not isinstance(s, str) or s != s.strip() or not 3 <= len(s) <= 48 or "\n" in s or "\r" in s:
            continue
        if s.count("甲") != 1 or s.count("乙") != int(task.family not in QUESTIONS) or "丙" in s:
            continue
        if re.search(r"^[0-9.、]|占位|JSON|[{}<>]", s) or normalized(s) in seen:
            continue
        result.append(s)
        seen.add(normalized(s))
    if len(result) < 3:
        raise ValueError("insufficient distinct items")
    return result


def audits(db, start, count, seed):
    sql = "select uid,serial,payload,family from accepted where version='clue1' and seed=? and serial>=? and serial<? order by serial"
    # Mix in unrelated tasks and hide the proposed label and ordering.
    glossary = "。".join(f"{i} {MEANING[n]}" for i, n in enumerate(NAMES))
    for uid, i, raw, family in db.execute(sql, (seed, start, start + count)):
        examples = json.loads(raw)
        r = random.Random(int(uid[:16], 16))
        alt = [n for n in NAMES if n != family and (n in QUESTIONS) == (family in QUESTIONS)]
        r.shuffle(alt)
        tasks = [(v, j) for j, v in enumerate(examples)]
        for label in alt[:4]:
            if label == "plain":
                continue
            distractor = NEXT[label]
            tasks.append((distractor, -1))
        r.shuffle(tasks)
        prompt = (
            "独立阅读一组中文短句，甲乙是名称或短语的占位符。逐句判断唯一对应的含义编号，若不明确、只是设想或没有合适含义，选13。只返回一个JSON整数数组，与输入等长，无解释。"
            + glossary
            + "。\n"
            + json.dumps([v for v, j in tasks], ensure_ascii=False)
        )
        order = ",".join(str(j) for v, j in tasks)
        yield Task(i, "clue_test1", order, uid, seed, ({"role": "user", "content": prompt},), 300)


NEXT = dict(
    container="甲塞在乙里。",
    located="甲现在就在乙。",
    carrier="乙收着甲呢。",
    type="甲是乙中的一种。",
    use="甲能用来乙。",
    trait="甲有个特点叫乙。",
    where="我要上哪去找甲？",
    keeper="甲现在归谁管着？",
    original="甲最早是哪儿的？",
    kind="甲归在哪一类？",
    property="甲有啥特性呀？",
    purpose="甲能拿来干嘛？",
    direct="甲直接装在哪个容器里？",
)


def check(task, raw):
    labels = read_json(raw)
    order = list(map(int, task.family.split(",")))
    if (
        not isinstance(labels, list)
        or len(labels) != len(order)
        or any(type(n) != int or not 0 <= n < len(NAMES) for n in labels)
    ):
        raise ValueError("bad labels")
    return {str(j): NAMES[v] for j, v in zip(order, labels, strict=True) if j >= 0}


def joint(db):
    sql = """select x.uid,x.family,x.payload,g.payload from accepted x join accepted g
     on g.level=x.uid and g.version='clue_test1' where x.version='clue1' order by x.uid"""
    for uid, family, raw, check in db.execute(sql):
        grade = json.loads(check)
        for j, v in enumerate(json.loads(raw)):
            if grade.get(str(j)) == family:
                yield uid, family, v
