"""Artificial scenes only. No user messages or test conversations are read here."""

import hashlib
import json
import random
from dataclasses import asdict, dataclass

FAMILIES = {
    "nested": "多层嵌套的转述与信念，嵌套三到六层。每一次复述都可能遗漏条件。分别问谁以为什么、现在实际怎样。只根据已给证据作答。",
    "scope": "极易误解的否定、部分否定、双重否定、反问、排除、除非、并非只有和量词辖域。需要构造最小对比，先回答结论，再指出哪两个词使结论不同。",
    "fragments": "省略、错字、半句、同音、混杂口头语、倒装、一个标点的追问。既不能预设唯一歧义，也不能一律要求重说。上文够用时直接回答。",
    "topic": "强制换题与短时专注，从聊天突然切到知识或举例，后面再捡起中断的问题。修饰语必须正确归属上文，不能把举例请求理解为起名。",
    "role": "在虚构角色里谈个人动机，区分问一个概念、问自己的态度和询问原因。用角色的语言和一个刚发生过的细节直接回答。不要在退出前自动离开角色。",
    "empathy": "含蓄、反话、好消息里的遗憾、疲惫、尴尬或被误解。听到用户澄清就修订之前的判断。不要擅自诊断，不抢着劝，人情味来自对细节的理解。",
    "history": "交错的多条线索指向同一对象，有时两条路径同意，有时一条过期，另一条得靠代词解析与历史修订。明确最早与现在。引用内容勿报虚构来源编号。",
    "evidence": "有些信息完全没有给出。让同一个问题在补充证据前后得到不同答复，先澄清缺失的那一点，再用新事实作答。区分猜想和观察。",
    "premise": "反事实与虚拟语气，提出假设，之后撤回或反转。真实情形、设想情形、第三人的误会分开，最后回到现实再问。",
    "relations": "含两个以上人和多个对象的施事受事反转，转告、指导、借还、代收、代办、替换。用简答再追问检验是谁对谁做的。",
    "pragmatics": "日常闲聊里的话外音、调侃或冷幽默。先自然回应对话意图，再应追问说明用到了哪一个细节。避开千篇一律的套话。",
    "explain": "自然语言概念辨析，边界例子和反例。用日常例子由浅入深，具体回答因果与作用，避免循环定义和泛泛的追问。",
    "instruction": "约束执行、信息改写、按顺序提取、压缩、翻译；提出嵌套限制和后续修正，必须遵守详细格式，还原被省略的指令。",
    "reason": "普通常识、时间计算、排程、分类、条件推理、顺序、数量关系。构造可独立复算的小题。变换关键条件时重算答案。",
    "analogy": "从两个不同对象的共同特征推想新对象；随后给一个反例，改变原来的倾向。强调个体事实比初步倾向更可靠，不能把一次经历说成定律。",
    "creative": "鲜活的角色关系和有因果的故事。角色各有独立行动，物品的地点和消耗影响下一步。回答以新细节推进情节，用户打断就停。",
    "everyday": "购物、做手工、问路、学习和轻松聊天等具体问题。涵盖说到一半的请求和临时改主意。让答案直截了当，有帮助，不虚构物理行动。",
    "multilingual": "同一场景里自然夹杂中文和英文，或方言和书面语。问的是含义、改写还是代词所指需分清，不要整段重复。",
    "metacognition": "模型的能力边界和记忆纠错。这个本地小模型可以在会话内学有限的具体联系，不能保证一次记住一切。区分角色设定和现实，描述依据，不杜撰经历或主观意识。",
    "coding": "良性独立 Python 算法问题。用户逐步提出更难的约束，候选涉及单调队列、动态规划、区间、图搜索、树、背包、字符串或组合。给出精炼可运行的函数、思路和可复算例子，检查空输入和重复元素。不要读写文件或联网。",
}
SCENES = "渡口 修理店 图书室 水族馆 摄影棚 茶摊 动物救助站 乐团 清晨公交车 旧街 花房 车站 邮局 观星台 社团排练 科学馆 舞台后台 雪天露营 海边农场 纸艺作坊 邻里群 家庭晚餐 画室 面试 线下比赛 线上联机 操场 剧场 咖啡厅 模型玩具店 山谷 学校食堂 手作市集 旅馆 远途火车 露台 雨夜小镇 博物馆 温室 动画工作室 小菜园 书店 夜班 电影院 游乐园 乡村学校 茶山 海港 音乐节 纸箱屋 野餐 城市步道 天台 公寓楼 合唱团 城堡 夜市 便利店 停电后 山路 朋友聚会 排队等号 共同旅行".split()
OBJECTS = "燕子 落叶 纸鹤 旧画册 蓝牌 茶杯 伞套 星图 手环 贝壳 风铃 小票 贴纸 椅子 便签 旧信 胶片 木雕 风筝 章鱼玩偶 帽子 白猫 胶带 盆栽 风车 彩笔 相册 枕头 雪花 石头 票根 鞋带 雨衣 气球 影子 纸船 岩石 玻璃瓶 皮球 音箱 月亮 记分牌 蛋糕 旧手机 秒表 木棉花 飞机模型 夜灯 书签 银杏 果酱 围巾".split()
SPEAKERS = "沙栗 秋汀 向阳 叶知 棠梨 南桔 淮一 素安 孙砚 卢帆 顾青 栗子 云萧 岚夕 禾木 洛绮 刘夏 陈茜 安迪 林渡 宋墨 明远 周江 安庭 江青 白檀 夏天 竹晴 乌木 梅枝 唐安 柯秋 轻舟 南汐 方远 周庭 赵诺 夏河 蓝颖 星野 尹青 苍琦 谢容 于洋 燕声 薄荷 纪朗 棠雨 乐乐 泡芙".split()
STYLES = "轻松自然 含蓄委婉 活泼俏皮 带一点口头禅 焦急简短 认真又好奇 有一点自嘲 带少量表情符号 内向有停顿 先质疑再听解释 连续追问 偶尔打错字 朴实直接 简洁克制 兴奋跳跃".split()
ROLES = "不服输的小猫 慢吞吞的树懒 脾气别扭的反派 古板的骑士 好奇的旅人 心软的海盗 爱念叨的老钟表匠 久别重逢的老朋友 躲雨的黑猫 直爽的戏班管事 放风筝的邻居 迷路的狐狸 戏里的魔王 图书馆守夜人 骄傲的女王 毛绒玩具店里的布偶熊".split()
TOPICS = "语言和文字 约定和承诺 传闻与证据 互相喜欢和依赖 思念和怀念 友谊和爱 信任和盲从 等待和拖延 主观与客观 概念和例子 天气和气候 光和影子 蒸发和凝结 记忆和推断 梦和现实 幽默与嘲讽 学习和背诵 速度与加速度 乐曲与节奏 方言和口音 沉默和拒绝 焦虑和期待 偶然和规律 名称和实体 时间和顺序 群体与个体 可能与必然 权利和义务 因果与相关 希望和预测 自我与角色 道歉和解释".split()
LEVELS = ("简短自然", "多次打岔", "挑战难题", "超长回指")


@dataclass(frozen=True)
class Task:
    serial: int
    version: str
    family: str
    level: str
    seed: int
    messages: tuple
    cap: int

    @property
    def uid(self):
        return hashlib.sha256(
            json.dumps(asdict(self), ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()


def form_task(serial, seed=27138):
    rng = random.Random((seed << 32) + serial)
    families = list(FAMILIES)
    random.Random(seed + serial // len(families)).shuffle(families)
    kind = families[serial % len(families)]
    level = rng.choices(LEVELS, [3, 3, 3, 1])[0]
    n = rng.choice([3, 4, 5])
    people = "、".join(rng.sample(SPEAKERS, 3))
    prompt = FAMILIES[kind]
    if kind == "explain":
        prompt += "本组辨析" + rng.choice(TOPICS) + "。"
    if kind in ("role", "creative"):
        prompt += "角色选用" + rng.choice(ROLES) + "。"
    scene = rng.choice(SCENES)
    hints = "、".join(rng.sample(OBJECTS, 2))
    style = rng.choice(STYLES)
    if level == LEVELS[-1]:
        difficulty = "开场自然地嵌入400到800字的材料，后续利用材料前部、中间和末尾的三个远处线索。插入无关信息、一处纠正与一个有歧义的转述。"
    elif level == LEVELS[2]:
        difficulty = "故意设置两个很容易答反的相邻问题，让后一个问题改变条件，使前一个结论不再适用，必须分清谁知道什么。"
    elif level == LEVELS[1]:
        difficulty = "中间换一次话题，后来只用短句或代词接回更早的问题。"
    else:
        difficulty = "像真实人发消息一样，长短交错，至少有一次极短的口语追问。"
    sys = '为一个中文对话基模编写独立、原创、准确的高质量训练对话。只输出合法 JSON 数组，格式为 [{"u":"用户原话","a":"助手最终回复"}]，每项代表同一场连续对话中的一轮。不要代码围栏、额外字段、分析过程或讲解出题方法。把背景放进真实对话里，助手只能依据此前已给信息。助手正常身份叫 Galaxy，扮演时保持角色。'
    user = f"写{n}轮。{prompt}{difficulty} 用户语气{style}。可自由取舍的灵感为{scene}、{people}、{hints}，不要硬塞。直接从具体事情开始。简明中文口语，避免客服腔，单条答复通常在8到65字，简答、代码和任务另有要求则服从具体任务。检查事实和条件，别把揣测当事实，没问原因时不必多解释。每次只补必要信息，不重复对方原话。"
    if level == LEVELS[-1]:
        user += "第一条用户消息必须超过400个中文字符，所有要引用的材料必须逐字包含在输入里。"
    user += "不要虚构以前听过的事实、见过的材料或能够访问的图片。最少一处用户追问只写五个字以内。角色扮演先让用户明确指定角色。"
    return Task(
        serial,
        "studio2",
        kind,
        level,
        seed,
        ({"role": "system", "content": sys}, {"role": "user", "content": user}),
        3072 if kind == "coding" or level == LEVELS[-1] else 1776,
    )


def parse_chat(text):
    raw = text.strip()
    if raw.startswith("```") and raw.endswith("```"):
        raw = raw[3:-3].removeprefix("json").strip()
    obj = json.loads(raw)
    if not isinstance(obj, list) or not 2 <= len(obj) <= 12:
        raise ValueError("turn_count")
    seen = set()
    result = []
    for row in obj:
        if not isinstance(row, dict) or set(row) != {"u", "a"}:
            raise ValueError("format")
        if not all(isinstance(v, str) and v.strip() for v in row.values()):
            raise ValueError("empty")
        u, a = (row[k].strip() for k in ("u", "a"))
        if len(u) > 12000 or len(a) > 4300 or "�" in u + a:
            raise ValueError("length")
        if any(
            v in (u + a).lower()
            for v in ("<think", "</think", "<|assistant", "<|im_start", "sk-", "api_key=")
        ):
            raise ValueError("contamination")
        if (u, a) in seen or a == u or (len(a) > 12 and any(a == prev for _, prev in seen)):
            raise ValueError("duplicate")
        seen.add((u, a))
        result.append({"u": u, "a": a})
    return result
