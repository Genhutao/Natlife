"""Narrative paraphrases and adversarial controls from synthetic propositions.

This module runs in the collector; do not import any model runtimes here.
Every person, possession and activity is fictional. Authoring and independent
review use separate requests with no conversation history. Only trusted local
templates are used for slot assignments, never the reviewer's words.
"""

import json
import re
from hashlib import sha256
from random import Random

from .native_pattern_teacher import (
    ANGLES,
    NEGATIVES,
    SETTINGS,
    STYLES,
    TOPICS,
    spec,
    surface_ok,
)
from .studio import Task

VERSION = "narrative2"
REVIEW = "judge_narrative3"

PEOPLE = "明嘉 许竹 方知 何川 小侯 泉叔 柳絮 涵予 丽莎 杜康 清欢 闻晴 尹秋 小松 梅姐 乔丽 东青 沈枫 周弦 白帆 江洋 章宁 宋雪 曲铮 佑安 长歌 阿夏 梁博 月楠 诗诗 文竹 张岩 阿晨 陈南 远航 夏岚 慕言 陶然 小瑾 楚宁 毛毛 圆圆 方米 乐言 田甜 杨杰 苏春 小伍 许泓 阿鹿 晓峰 林谦".split()
THINGS = "琴谱 名片夹 印章 袖套 相册 铜章 漫画 钢笔 帽子 票根 雨伞 短靴 课本 车票 日历 太阳镜 记事簿 相片 充电线 照片 证件 邮票 工牌 手套 钱包 水壶 耳塞 工具箱 项链".split()
VALUES = (
    "写诗 画画 听歌 园艺 踢球 冥想 练字 快走 追剧 溜冰 钓鱼 打牌 爬山 拼图 读书 慢跑 看电影 弹琴 聊天 运动 逛书店 养花 喝茶 烘焙 游泳 滑雪 摄影 刺绣 练瑜伽 弹吉他 弹钢琴 打台球",
    "米粉 水饺 蒸饺 烤红薯 小馄饨 寿司 桂花糕 米糕 柠檬派 芝麻糊 鸡蛋羹 烤鸡 果冻 海带汤 鱼丸 红烧肉 蒸鱼 红豆包 拉面 三明治 烤面筋 茶叶蛋 披萨 香梨 蔬菜粥 抹茶卷 土豆饼 莲藕 虾仁粥 椰子糖 酸梅汤",
    "慢走 散步 上楼 跳舞 扫地 做操 擦桌子 叠被子 整理书 叠衣服 打球 跑步 骑单车 买菜 游泳 抬椅子 打车 坐船 散步 下楼 骑行 拉伸 走小路 坐公交 洗衣服 开车 慢跑 骑马 收拾屋子 熨衣服 走平路",
    "厨房 草坪 办公室 餐厅 车库 阳台 展厅 前台 书店 教室 后院 食堂 休息室 车站 图书馆 茶水间 宿舍 值班室 会客厅 阅览室 公园 店门口 车厢 储藏间 楼道 客房 学校 排练厅 琴房 实验室 客厅",
    " ".join(PEOPLE),
)
REL = (
    "心理解压、情绪舒缓；人名是体验者，甲为真正起效的活动，乙是无效的对照。不要谈体力。",
    "个人饮食喜好；人名是品尝者，甲是合胃口的食物，乙是不喜欢的。",
    "体力或精力消耗；人名是体验者，甲是省力的活动，乙让人累。不谈解压。",
    "找回失物；人名是物主，甲是实际找到该物件的地点，乙是没有找到的地点，只写找回不可写放置。",
    "第一人称的倾诉体验；甲是乐意听我讲到最后的人，乙是没耐心听我说完的人。只写我本人倾诉。",
)
HABIT = (
    "一般规律",
    "一贯情况",
    "多次得到相同结果",
    "经常如此",
    "不同日子里反复发生",
    "平常的情况",
    "通常如此",
    "至少两天才算，同日不重复计",
    "依据平日的印象",
    "习惯，排除偶然",
    "至少两次跨日观察",
)
LAST = (
    "仅最近一次",
    "看最新记录",
    "上回的结果",
    "最后一回",
    "以最后那天为准",
    "最新一次发生的事情",
    "最近那一回",
    "最近那一笔记录",
    "只问刚刚那次",
)
ORDER = (
    "主语在前",
    "开头用原因或过程",
    "语序倒装",
    "第三人称转述",
    "结果放前面",
    "用代词衔接前后分句",
    "一口气讲完",
    "有指向明确的代称",
    "稍带感情色彩",
    "稍有惊讶",
    "像是短信",
    "加个很短的插入语",
    "陈述中偶有停顿",
    "一句简短的话",
    "强调性口吻",
)
OTHER = (
    "午休时遇到熟人",
    "普通寒暄",
    "问候或感叹",
    "路过某个景点",
    "生活小事，毫无特殊感情色彩",
    "今天的通知",
    "听到的声音或看到的风景",
    "约会结束，没提结果",
    "半句话，比如稍后再说",
    "讲工作进度",
    "只在问别人有没有空",
)


def variables(serial, seed):
    r = Random((seed << 30) + serial)
    k = serial % 5
    a, b = r.sample(sorted(set(VALUES[k].split())), 2)
    p = r.choice([n for n in PEOPLE if n not in (a, b)])
    return dict(人=p, 物=r.choice(THINGS), 甲=a, 乙=b)


def form_task(serial, seed):
    r = Random((seed << 27) + serial)
    k = serial % 5
    fields = variables(serial, seed)
    descriptions = []
    for i, (mode, keys) in enumerate(spec(k)):
        if mode == "positive":
            desc = "肯定句，只有正例。" + r.choice(ORDER)
        elif mode == "contrast":
            desc = "对比，先乙后甲" if i % 2 else "对比，先甲后乙"
        elif mode in ("habit", "latest"):
            when = r.choice(HABIT if mode == "habit" else LAST)
            desc = "口语问句，问甲所代表的未知内容。时间范围要清楚，" + when + "。" + r.choice(ORDER)
        else:
            desc = "无关闲聊，" + r.choice(NEGATIVES if i != 10 else OTHER) + "。自拟内容。"
        substitutions = " ".join(f"{c}={fields[c]}" for c in keys)
        descriptions.append(f"{i + 1}. {desc}。{substitutions}")
    system = (
        "独立创作简短中文聊天语料。只返回一个标准JSON数组，恰好13个字符串，不要解释、代码框或编号。"
        "每条都是独立的自然中文，避免套用一样的句型，不要写日期。给出的变量要直接写等号右边的原词，每个原词恰好出现一次，未给的词不能出现。"
        "不要写变量名、括号、引号或等号。问句要说清在问什么但绝不能含答案，听我说话的场景始终以我为倾诉者。"
    )
    brief = f"主题是{REL[k]} 风格为{r.choice(STYLES)}，{r.choice(ANGLES)}，可选场景为{r.choice(SETTINGS)}。每句大约8至25字。\n"
    return Task(
        serial,
        VERSION,
        TOPICS[k],
        "natural",
        seed,
        (
            {"role": "system", "content": system},
            {"role": "user", "content": brief + "\n".join(descriptions)},
        ),
        1024,
    )


def unpack(text):
    raw = text.strip()
    if raw.startswith("```") and raw.endswith("```"):
        raw = raw.partition("\n")[2][:-3].strip()
    items = json.loads(raw)
    if type(items) is not list:
        raise ValueError("not an array")
    return items


def extract(task, text):
    if task.version != VERSION:
        raise ValueError("wrong version")
    rows = unpack(text)
    layout = spec(TOPICS.index(task.family))
    if len(rows) != len(layout):
        raise ValueError("wrong length")
    fields = variables(task.serial, task.seed)
    seen = set()
    accepted = []
    for i, ((kind, keys), raw) in enumerate(zip(layout, rows, strict=True)):
        if type(raw) is not str or re.search(r"[【】=]", raw):
            continue
        s = raw.strip()
        for name, term in fields.items():
            s = s.replace(term, "【" + name + "】")
        if not surface_ok(s, keys) or s in seen:
            continue
        if kind == "contrast" and (s.index("【乙】") < s.index("【甲】")) != bool(i % 2):
            continue
        if kind in ("habit", "latest") and not re.search("[?？吗呀呢啥谁哪几怎]", s):
            continue
        seen.add(s)
        accepted.append([i, s])
    if len(accepted) < 7:
        raise ValueError("too few usable items")
    return accepted


def render(s, fields):
    return re.sub(r"【([人甲乙物])】", lambda m: fields[m[1]], s)


def mixed(serial, seed, payload):
    """Hide order and rebind entities for the independent interpretation check."""
    fields = variables(serial + 5 * 937, seed + 37)
    ordered = sorted(payload, key=lambda row: sha256(f"{seed}:{serial}:{row[0]}".encode()).digest())
    return [(i, render(s, fields)) for i, s in ordered], fields


def review_task(serial, seed, payload):
    pairs, _ = mixed(serial, seed, payload)
    prompt = (
        "请逐条独立理解中文原句，只返回同顺序的标准JSON字符串数组。判断时不可参考其他句子。每条只能选一种格式。"
        "有明确事实就返回 主题|当事人|物品|肯定的结果 ，槽位必须是原文的连续片段。主题只能是 解压、饮食、省力、寻物、倾听。"
        "解压结果是让人放松的活动，饮食是喜欢的食物，省力是不费体力的活动，寻物是物主找到物品的地点，倾听是肯让我说完话的那个人。"
        "只有寻物填物品名，其他物品留空。倾听仅限第一人称我倾诉，当事人留空。人名、物品和结果去掉助词、方位后缀。"
        "如果是在问以上结果，返回 主题|当事人|物品|常 或 主题|当事人|物品|近 ，常指平日习惯多次出现，近指只问最近一次。"
        "无关、否定、未经证实、没有发生、不含任何上述肯定事实均只返回 无 。语义不通、指代不明或问句时间不清一律只返回 疑 。只输出字符串数组。"
        "示例。阿晨拿起报纸后心情舒坦多了 → 解压|阿晨||拿起报纸。小邓觉得面包比馒头好吃 → 饮食|小邓||面包。"
        "阿荣散步不累 → 省力|阿荣||散步。小魏在桌上找到皮套 → 寻物|小魏|皮套|桌。"
        "小贺肯听我把话说完 → 倾听|||小贺。小魏一般在哪儿找回皮套 → 寻物|小魏|皮套|常。"
        "谁最近那回听完了我的抱怨 → 倾听|||近。天气冷了 → 无。实际输出不要箭头、序号、句号和原句。"
    )
    return Task(
        serial,
        REVIEW,
        TOPICS[serial % 5],
        "interpret",
        seed,
        (
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps([t for _, t in pairs], ensure_ascii=False)},
        ),
        850,
    )


def reviews(db, start, count, seed):
    for serial, uid, payload in db.execute(
        "select serial,uid,payload from accepted where seed=? and version=? and serial>=? and serial<? order by serial",
        (seed, VERSION, start, start + count),
    ):
        if form_task(serial, seed).uid != uid:
            raise ValueError("generation task drift")
        yield review_task(serial, seed, json.loads(payload))


def parse_review(task, text):
    if task.version != REVIEW:
        raise ValueError("unexpected task")
    rows = unpack(text)
    if len(rows) != len(json.loads(task.messages[1]["content"])) or not all(
        type(s) is str and len(s) <= 68 for s in rows
    ):
        raise ValueError("bad predictions")
    return [s.strip().replace("｜", "|").replace(" ", "") for s in rows]


def expected(serial, i, fields):
    k = serial % 5
    topic = ("解压", "饮食", "省力", "寻物", "倾听")[k]
    kind = spec(k)[i][0]
    if kind == "skip":
        return "无"
    label = {"habit": "常", "latest": "近"}.get(kind, fields["甲"])
    return "|".join((topic, fields["人"] if k != 4 else "", fields["物"] if k == 3 else "", label))


def accepted_rows(serial, seed, payload, decisions):
    pairs, fields = mixed(serial, seed, payload)
    source = dict(payload)
    return [
        (i, source[i])
        for (i, _), guess in zip(pairs, decisions, strict=True)
        if expected(serial, i, fields) == guess
    ]
