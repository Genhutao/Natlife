"""Constructible contrast worlds with verifiable truth at two points in time.

The teacher sees only the article and the user's questions. Multi-hop paths,
wrong alternatives and corrected spans are retained locally for acceptance,
interventions, and source supervision. The public API receives synthetic text only.
"""

import json
import random
import re

from .studio import OBJECTS, SCENES, SPEAKERS, Task

ADJ = "旧 新 亮蓝 浅蓝 墨绿 雾白 朱红 镶边 小 亮黄 银色 灰色 木制 金色 竹制 纸质 深红 陶制 常用 深绿 玻璃 备用 青色 橘红 粉色 小号 大号 镀银 带花纹 小巧 透明".split()
BINS = "木箱 布袋 纸盒 铁盒 收纳袋 储物柜 口袋 挎包 背包 抽屉 手提包 竹篮 工具箱 文件袋 塑料箱 储物箱 行李箱 帆布包 书包 皮箱".split()
SITES = "竹庭 青港 北苑 南塔 山屋 西仓 东院 旧阁 桃园 海岛 松林 林场 渔村 餐厅 礼堂 钟楼 北馆 画房 织坊 灯塔 长廊 前厅 塔楼 后山 西苑 茶楼 南仓 知行楼 江湾 滨河路 日光厅 南广场 老展馆 明月楼 东枫园 橙花巷".split()
TRACES = "route belief scope counterfactual revision".split()


def build(serial, seed, *, include_noise=False):
    r = random.Random((seed * 99991 + serial) * 1289)

    def pick(s):
        return r.choice(s.split("|"))

    level = serial % 5
    variant = (serial // 5) % 5
    family = TRACES[variant]
    n = r.choice([(4, 8), (18, 36), (70, 115), (210, 380), (670, 990)][level])
    n = r.randint(max(3, int(n * 0.78)), n)
    alphabet = r.sample(SPEAKERS, 12)
    older, newer, middle, decoy, imagined = r.sample(SITES, 5)
    person = alphabet[0]
    obj = r.choice(ADJ) + r.choice(OBJECTS)
    pool = r.sample(BINS, 5)
    chest = r.choice(ADJ) + pool[0]
    bag = r.choice(ADJ) + pool[1]
    sources = []

    items = []
    queries = []

    def question(q, a, refs, other):
        queries.append(dict(q=q, expected=a, refs=refs, other=other))

    def fact(line):
        items.append(line)

    if family == "route":
        fact(
            pick("收好后，我把X放进了Y里|我后来把X装进Y|X现在就收在Y里|我顺手将X藏进了Y里")
            .replace("X", obj)
            .replace("Y", bag)
        )
        fact(
            pick("X装进Y了|X后来收进Y里了|我把X塞到了Y里|X被我放进了Y")
            .replace("X", bag)
            .replace("Y", chest)
        )
        fact(
            pick("Y负责保管X|我把X交给了Y保管|Y带着X出发了|X先由Y照看")
            .replace("X", chest)
            .replace("Y", person)
        )
        fact(f"{person}带着这些东西先到了{older}")
        fact(f"{alphabet[1]}以为{person}去了{decoy}，这其实是个误会")
        fact(f"最后核对，{person}连同手上的行李都到了{newer}")
        question(f"如果我要取回{obj}，按最后确认的记录得去哪儿找？", newer, (0, 1, 2, 5), (older, decoy))
        question("保管这件东西的人是谁？", person, (0, 1, 2), (alphabet[1],))
        question("那人最先带着它去了什么地方？", older, (0, 1, 2, 3), (newer, decoy))
    elif family == "belief":
        chain = r.randint(2, min(9, level + 5))
        quoted = f"{alphabet[chain]}一直以为{obj}还在{older}"
        for j in reversed(range(chain)):
            quoted = (
                f"{alphabet[j]}"
                + pick("说|提到|转述道|在便条上写道|向我透露|在信里讲")
                + f"「{quoted}」"
            )
        fact(quoted)
        fact(f"{alphabet[chain + 1]}听别人说{obj}也许在{decoy}，这条线索没得到证实")
        fact(f"管理员亲自核查后更正，实物{obj}现放在{newer}")
        question(
            "层层转述中，最后被描述为持有那个想法的人是谁？只给人名。",
            alphabet[chain],
            (0,),
            tuple(alphabet[:chain]),
        )
        question(f"只说那个人原本相信{obj}在哪，别混入查证的结果。", older, (0,), (decoy, newer))
        question("那实际核实的地点呢？", newer, (2,), (older, decoy))
    elif family == "scope":
        a, b, c, d = alphabet[:4]
        fact(f"一开始，{a}借给{b}一件{obj}")
        fact(f"{c}请{b}把这件{obj}转借给{d}，但后者始终没来取")
        fact(f"后来{b}归还了{obj}，由原主人亲手签收")
        fact(f"{c}并非没有问过{a}能否再借，只是始终没借到")
        question("最先把东西借出去的人是谁？", a, (0,), (b, c, d))
        question("真正借到它、又把它还回去的人是谁？", b, (0, 2), (a, c, d))
        question("最后提到的那次，到底是谁提出请求却没借成？", c, (3,), (a, b, d))
    elif family == "counterfactual":
        fact(f"{obj}本来寄放在{older}")
        fact(f"如果明天下雨，{person}就会把{obj}带到{imagined}。这只是预案")
        fact(f"后来天气晴朗，并未执行雨天的计划。{person}其实把{obj}送到了{newer}")
        fact(f"有人记错了，把另一件东西的目的地{decoy}当成了{obj}的去向")
        question(f"假如雨天计划按原样执行，{obj}应该送到哪里？", imagined, (1,), (newer, older, decoy))
        question("放下假设，实际送到了哪？", newer, (2,), (older, imagined, decoy))
        question("天气改变之前最初寄放处在哪？", older, (0,), (newer, imagined, decoy))
    else:
        fact(f"我记得{obj}最初放在{older}")
        fact(f"第一次更新，{obj}从原处搬到了{middle}")
        fact(f"有人把{obj}的地点写成了{decoy}，随后确认笔误，划掉了这一条")
        fact(f"第二次确实搬动了{obj}，改放到{newer}")
        fact(f"我们聊过以后或许可以搬回{older}，但还没有人动手")
        question(f"{obj}第一次真的挪动之后停在哪里？", middle, (1,), (older, newer, decoy))
        question("只按已经发生的变动，最后在哪儿？", newer, (3,), (older, middle, decoy))
        question("既然有人写错了，那条被作废的记录写的是哪个地点？", decoy, (2,), (older, middle, newer))
    locations = r.sample(
        [w for w in SCENES + SITES if w not in (older, newer, middle, decoy, imagined)], 21
    )
    actors = [w for w in SPEAKERS if w not in alphabet]
    objects = [w for w in OBJECTS if w not in obj]
    relevant = set(r.sample(range(n + len(items)), len(items)))
    full = []
    for i in range(n + len(items)):
        if i in relevant:
            sources.append(i)
            text = items[len(sources) - 1]
        else:
            who = r.choice(actors)
            site = r.choice(locations)
            thing = r.choice(ADJ) + r.choice(objects)
            template = pick(
                "X在Y看到了Z|X到Y前先归还了Z|Y正在布置下周的展览，X登记了Z|X告诉我，Z还在Y|大家商量下个周末去Y|X问能不能用Z当礼物|我跟X核过了，Y的Z没有动|X说，前天从Y取回的Z是朋友的|若有空，X会带Z去Y|X听说Y来了新朋友，打算带上Z|X没说过要把Z放在Y|Y那边借走的Z已经还回来了|X那组只整理了Z|注意，Y的开放时间提前了半小时|同一天下午，X去Y取了Z|X说有人误以为Z已经送到Y了|说到Z，X刚从Y回来"
            )
            text = template.replace("X", who).replace("Y", site).replace("Z", thing)
        full.append(text + "。")
    for q in queries:
        q["sources"] = [sources[i] for i in q.pop("refs")]
    scene = dict(serial=serial, seed=seed, kind=family, level=level, lines=full, questions=queries)
    if include_noise:
        scene["noise"] = [v for i, v in enumerate(full) if i not in relevant]
    return scene


def form_task(serial, seed=831018):
    s = build(serial, seed)
    body = "".join(s["lines"])
    asks = "\n".join(q["q"] for q in s["questions"])
    system = '你是中文阅读教师。根据材料和连续追问，输出 JSON 字符串数组，严格三项，逐项给出自然的最终回复。仅回答被问到的人或地点，每条限15字内，不要解释、编号或列举其他可能。代词承接前面的问题。必须用双引号包裹数组中的字符串，输出形如 ["名字","地点","地点"]，不得省略方括号和引号。'
    return Task(
        serial,
        "long2",
        s["kind"],
        str(s["level"]),
        seed,
        (
            {"role": "system", "content": system},
            {"role": "user", "content": body + "\n\n问题依次为\n" + asks},
        ),
        820,
    )


def parse_grounded(task, text):
    expected = form_task(task.serial, task.seed)
    if (
        task.messages != expected.messages
        or task.family != expected.family
        or task.version != expected.version
    ):
        raise ValueError("unverifiable task")
    s = build(task.serial, task.seed)
    literal = text.strip().removeprefix("```json").removesuffix("```").strip()
    try:
        a = json.loads(literal)
    except json.JSONDecodeError:
        # Some teachers follow the bare-words instruction instead of the JSON wrapper.
        a = re.split(r"[，、,\n]+", literal)
        if len(a) != 3 or any(
            s.strip(" 。") != q["expected"] for s, q in zip(a, s["questions"], strict=True)
        ):
            raise
    if not isinstance(a, list) or len(a) != 3:
        raise ValueError("number of answers")
    pairs = []
    for i, (out, q) in enumerate(zip(a, s["questions"], strict=True)):
        if (
            not isinstance(out, str)
            or len(out) > 15
            or not re.fullmatch(
                r"(?:在|是|在于|去|叫|放在|送到|送到了|到了|位于|存放在|答案是)?"
                + re.escape(q["expected"])
                + r"[。！.!]?",
                out.strip(),
            )
        ):
            raise ValueError("teacher disagrees")
        pairs.append({"u": ("".join(s["lines"]) + "\n" if not i else "") + q["q"], "a": out.strip()})
    return pairs
