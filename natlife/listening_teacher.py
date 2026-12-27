"""Counterfactual private-conversation *fiction*. Never reads any real chat.

Both histories have the same investment and the same request. The reviewer
gets shuffled alternatives with no expected labels or original scenario brief.
No endpoint, credentials, or responses are embedded in this module.
"""

from __future__ import annotations

import json
import random
from hashlib import sha256

from .studio import Task

VERSION = "listen1"
REVIEW = "judge_listen1"

RULES = (
    ("replaced", "换掉", "自己用心准备的东西被人擅自换掉或弃用，没有先告知自己"),
    ("used", "采用", "自己用心准备的东西被照原意保留采用"),
    ("excluded", "越过", "明明与自己相关，别人却跳过自己，没等自己表达就擅自作了决定"),
    ("included", "商量", "别人特意停下来征求自己的看法，再一起作决定"),
    ("stolen", "抢功", "自己的真实贡献被别人抢了功或没被署名"),
    ("credited", "认可", "自己的真实贡献被当众肯定或明确署名"),
    ("lost", "落选", "自己期待的选拔或考核没有过，没得到这次机会"),
    ("won", "入选", "自己期待的选拔或考核通过了，得到了机会"),
    ("stood_up", "失约", "自己按约定等着，约好的那个人却失约没来"),
    ("showed_up", "赴约", "自己按约定等着，很怕人不来，那个人还是按约定来了"),
    ("blamed", "误会", "自己明明没做错却被冤枉或错误地指责"),
    ("believed", "信任", "本以为自己会被冤枉，但有人查清、相信自己并澄清了"),
    ("overload", "加码", "已经忙不过来还被塞来额外负担"),
    ("shared", "分担", "手头事情太多，终于有人主动接走一部分"),
    ("dismissed", "轻视", "自己认真表达心事，却被嘲笑或敷衍，说自己想太多"),
    ("heard", "接纳", "鼓起勇气说心事，有人认真听完而且接纳自己的感受"),
    ("alone", "冷落", "本来很想融入，其他人却唯独没有叫自己一起"),
    ("invited", "邀请", "本来怕被孤立，却有人主动邀请自己加入"),
    ("setback", "白忙", "花了很多精力却因意外前功尽弃，需要重头再做"),
    ("fixed", "补救", "原以为心血全白费了，后来成功补救挽回"),
)
REQUESTS = (
    ("hear", "陪伴", "说完了，想让朋友回应感受，只想被理解或有人陪，不要建议"),
    ("idea", "办法", "说完了，请朋友给个切实可行的下一步或一个建议"),
    ("why", "缘由", "说完了，问朋友听懂了自己在意的是什么、为什么自己有这种感受没有，需解释而非建议"),
    ("open", "接话", "自然交还话权，想听听朋友怎么想，没要求建议"),
)
SETTINGS = (
    "手工市集 舞台演出 中秋灯会 棋社 篮球队 宿舍日常 编辑部 工作室 志愿活动 "
    "亲戚间准备聚会 学校社团 大学实验室 县城小店 两个人合作的小项目 工作中的临时小组 同学之间 周末旅行 音乐节 "
    "自己组织的读书会 画室 短片拍摄 兴趣小组 业余乐队 租房生活 老同事之间 户外活动 朋友间一起做的小事 "
    "摄影展 线下比赛 面试培训 后勤工作 设计小组 店员之间 读研生活 姐妹之间 剧场后台 远距离友谊"
).split()
STYLES = (
    "简短直接",
    "口语随意，允许省略",
    "语气很平静",
    "犹豫着说，有些停顿",
    "消息像平时在群里打字",
    "用细节暗示情绪",
    "有点自嘲但别挖苦人",
    "前半句话带转折",
    "多用动词短句",
)
LABELS = tuple(v[1] for v in RULES)
ASKS = tuple(v[1] for v in REQUESTS)
WIDTH = len(RULES) // 2


def plan(serial, seed):
    rng = random.Random((seed << 32) + serial)
    i = 2 * (serial % WIDTH)
    a, b = (i, i + 1) if rng.randrange(2) else (i + 1, i)
    return a, b, serial // WIDTH % len(REQUESTS), rng.choice(SETTINGS), rng.choice(STYLES)


def form_task(serial, seed):
    a, b, j, scene, style = plan(serial, seed)
    prompt = (
        f"原创简体中文私聊。参考背景为{scene}，不合适就换相近场景。风格{style}。"
        "同一个人讲自己的事，朋友先听完再回应。两段对话除了结果和回复，其余完全一样。"
        "输出 JSON 字符串数组，严格八项 [先请朋友听完再回应, 我在做什么, 我为此付出了什么或有多期待, "
        "结果甲, 结果乙, 共同的末句, 朋友给甲的回应, 朋友给乙的回应]。前六项都是同一位倾诉者的话。"
        f"甲为{RULES[a][2]}。乙为{RULES[b][2]}。共同末句表示{REQUESTS[j][2]}。"
        "一次只发生一个结果，不能在共同句中透露哪个结果。别把朋友写成故事主角。"
        "每条用户消息5到34字，结果用具体事实表达，不写甲乙编号。"
        "朋友每条回复18到52字，接住具体投入和结果，自然口语，称对方为你，符合末句要求。"
        "不要编造细节、讲大道理或自报身份。两条回复都要独立成立。"
    )
    return Task(
        serial,
        VERSION,
        RULES[a][0],
        REQUESTS[j][0],
        seed,
        (
            dict(role="system", content="只创作虚构对话，按指定顺序输出 JSON 数组，不写分析。"),
            dict(role="user", content=prompt),
        ),
        560,
    )


def parse(text):
    x = text.strip()
    if x.startswith("```") and x.endswith("```"):
        x = x.partition("\n")[2][:-3].strip()
    return json.loads(x)


def read(task, text):
    if task.version != VERSION:
        raise ValueError("unknown generation")
    raw = parse(text)
    if not isinstance(raw, list) or len(raw) != 8:
        raise ValueError("eight fields required")
    for j, x in enumerate(raw):
        if (
            not isinstance(x, str)
            or len(x.strip()) < (3 if j < 6 else 8)
            or len(x) > (64 if j < 6 else 95)
        ):
            raise ValueError("invalid length")
        if any(ord(c) < 32 or c in "<>{}" for c in x) or "结果甲" in x or "结果乙" in x:
            raise ValueError("invalid surface")
    result = [x.strip() for x in raw]
    if len(set(result)) != len(raw):
        raise ValueError("unpaired generation")
    return result


def order(uid):
    return (1, 0) if int(sha256(uid.encode()).hexdigest(), 16) % 2 else (0, 1)


def judge(t, record):
    h, c, e, u, v, q, a, b = record
    presentation = list(order(t.uid))
    turns = [[h, c, e, (u, v)[n], q, (a, b)[n]] for n in presentation]
    guide = (
        "复核两组互相独立的虚构私聊。每组前五条是同一用户发的，最后一条是朋友回复。逐组判断事实、末句意图和回复质量。"
        "事实仅选一项，按实际发生的结果归类，别被预期或假设误导。"
        + "，".join(label + "=" + desc for _, label, desc in RULES)
        + "。末句意图仅选 陪伴(明确只想听或陪伴，不求建议)、办法(要求建议)、缘由(问对方听懂了原因或在意点吗)、接话(一般交还话权)。"
        "回复自然、符合意图、能从投入和结果理解情绪，且人物关系、因果正确，才算好。"
        "没有明确要求先听完、情节矛盾、编造事实、用户不求建议却教训用户、只泛泛鼓励而不结合经历都判差。"
        "仅返回按顺序排列的两项 JSON 字符串数组，每项写成 事实|意图|好 或 事实|意图|差。无法归类写 其他。"
    )
    return Task(
        t.serial,
        REVIEW,
        t.family,
        t.uid,
        t.seed,
        (
            dict(role="system", content=guide),
            dict(role="user", content=json.dumps(turns, ensure_ascii=False)),
        ),
        125,
    )


def grade(t, text):
    if t.version != REVIEW:
        raise ValueError("unknown judge")
    v = parse(text)
    if not isinstance(v, list) or len(v) != 2:
        raise ValueError("two judgments required")
    parsed = [None, None]
    for idx, item in zip(order(t.level), v, strict=True):
        s, j, k = [p.strip() for p in item.split("|")]
        if s not in (*LABELS, "其他") or j not in (*ASKS, "其他") or k not in ("好", "差"):
            raise ValueError("invalid judgment")
        parsed[idx] = [s, j, k]
    return parsed


def accepted(serial, seed, review):
    a, b, j, _, _ = plan(serial, seed)
    return tuple(review[k] == [LABELS[actual], ASKS[j], "好"] for k, actual in enumerate((a, b)))


def reviews(db, start, count, seed):
    sql = "select uid,serial,payload from accepted where version=? and seed=? and serial>=? and serial<? order by serial"
    for uid, i, payload in db.execute(sql, (VERSION, seed, start, start + count)):
        task = form_task(i, seed)
        if task.uid != uid:
            raise ValueError("generation changed")
        yield judge(task, json.loads(payload))
