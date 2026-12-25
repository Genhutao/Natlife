"""Fit the coupled listener on crossed cues, near-misses and synthetic value spans."""

import argparse
import json
from random import Random

import torch
from torch.nn import functional as F

from .continual import digest
from .turn_link import (
    ACTIONS,
    NAME,
    ROOT,
    SCHEMA,
    VARIANTS,
    VOICE,
    WIDTH,
    Link,
    Speller,
    batch,
    vector,
)

WORDS = {
    "missing": (
        "我还不知道你最爱吃什么呢。",
        "我还没听你确认过自己的口味。",
        "你自己喜欢哪种，我还没把握。",
    ),
    "share": (
        "◇听起来不错，要是能尝尝就好了。",
        "想尝尝◇呀，它是什么口感？",
        "有点好奇◇的味道，你给我形容一下？",
    ),
    "celebrate": (
        "替你呀，刚听你说自己赢了。",
        "你呀！你刚才说拿了好成绩。",
        "是在为你高兴，刚才你报喜了呀。",
    ),
    "loss": (
        "这次没赢啊。你现在是什么感受？",
        "没拿到想要的名次，心里有点不好受吗？",
        "听到了，没赢。你想说说那会儿的事吗？",
    ),
    "close": (
        "就差一点呀，确实有点可惜。",
        "离赢那么近，你是不是有点不甘心？",
        "差一点就拿到了啊。那一刻你在想什么？",
    ),
    "like": ("你喜欢吃◇呀，最爱哪种做法？", "原来你爱吃◇呀。", "◇！你是从什么时候开始喜欢吃的？"),
    "avoid": ("原来你不爱吃◇。", "好，那就不选◇了。", "你不太喜欢◇，我听到了。"),
    "change": ("哦，原来是◇。", "是◇呀，我刚刚会错意了。", "明白了，你说的是◇。"),
    "erase": ("那我就不沿用刚才说的口味了。", "好，先把那个口味放下。", "嗯，先前说的口味不算了。"),
    "recall": ("你说你爱吃◇。", "我记得你提过喜欢吃◇。", "你刚才说的是◇呀。"),
    "ask": (
        "你说过不爱吃◇，喜欢吃的还没告诉我呢。",
        "我只记得你不爱吃◇。",
        "你说的是不喜欢◇，喜欢的我还不清楚。",
    ),
    "comfort": (
        "我刚才是想陪陪你，没想催你说。",
        "刚才多说了一句，是有点惦记你的心情。",
        "我想让你知道，我还在听。刚刚是不是我说多了？",
    ),
    "surprise": (
        "我还在为刚才那件事高兴，就多说了一句。",
        "刚才想跟你一起乐一下。",
        "我是想再替你高兴一下呀。",
    ),
    "aside": (
        "我指的是刚才补的那句。是不是有点突然？",
        "刚才是我自己又接了一句，没催你回答。",
        "你是说我刚才多说的那句话吗？",
    ),
    "play": ("我想再跟你玩一会儿呀。", "刚才想凑过来陪你一下。", "我在等你理我呢。"),
    "faster": ("让你等久了，我说重点。", "嗯，我尽量简短些。", "抱歉，刚才让你等了。"),
    "slower": ("好，我放慢一点。", "那我慢一点，一句一句来。", "嗯，咱们慢慢聊。"),
    "fast": ("快", "快", "快"),
    "slow": ("慢", "慢", "慢"),
    "joy": (
        "真替你高兴！你最想把这消息告诉谁？",
        "太棒啦！听你这么说我也想跟着庆祝。",
        "恭喜你呀！这一刻肯定很难忘。",
    ),
}


def voice_data():
    for k, lines in WORDS.items():
        for role in VOICE[1]:
            for i, v in enumerate(VARIANTS):
                s = lines[i]
                if role == "cat" and k not in ("fast", "slow"):
                    s = ("喵，", "喵呜～", "（轻轻蹭了蹭你）")[i] + s
                yield (k, role, v), s


def voice_fit():
    labels, lines = zip(*voice_data(), strict=True)
    vocab = ("", *sorted(set("".join(lines))))
    width = max(map(len, lines)) + 1
    gold = torch.tensor([[vocab.index(c) for c in s] + [0] * (width - len(s)) for s in lines])
    x = vector(labels, VOICE)
    m = Speller(VOICE, width, vocab)
    opt = torch.optim.AdamW(m.parameters(), lr=0.005)
    for j in range(850):
        loss = F.cross_entropy(m(x).transpose(1, 2), gold)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if j % 30 == 0 and float(loss.detach()) < 0.0015:
            break
    if not all(m.spell(k) == s for k, s in voice_data()):
        raise ValueError("unfinished voice")
    return m, (width, vocab)


def cases(seed, n):
    r = Random(seed)
    food = "玉米 苹果 小面 热干面 烤面包 双皮奶 黑糖珍珠 奶酪饼 沙拉 炖牛肉 白粥 猕猴桃 姜撞奶 绿豆糕 马蹄糕 牛肉馅水饺 火腿肠 茉莉花茶 蘑菇 脆皮五花肉 酸辣粉 鱼片粥 红豆烧 咖喱饭 清蒸鲈鱼 蒸南瓜 猫耳朵 酸菜鱼 火锅 冰粉 冰淇淋 小饼干 炸鸡 草莓蛋糕 担担面 奶糖 豆花 冻梨 可乐鸡翅 包子 汤圆 紫菜包饭".split()
    for j in range(n):
        s, p, t, result = state = tuple(map(r.choice, SCHEMA))
        x = (
            r.choice(food)
            if r.random() < 0.31
            else "".join(chr(r.randint(0x4E00, 0x9FA5)) for _ in range(r.randint(1, 10)))
        )
        y = r.choice(food)
        word = r.choice(["喜欢", "爱", "偏爱", "钟爱"])
        pref = r.choice(
            [
                "我",
                "我最",
                "我超",
                "我特别",
                "我挺",
                "我很",
                "其实我",
                "我还是",
                "我一直",
                "我也",
                "我可",
                "我比较",
                "我最近",
            ]
        )
        tail = r.choice(["", "", "", "啦", "的", "啊", "呀", "呢", "噢", "哎", "哦", "哒"]) + r.choice(
            ["", "", "。", "！", "~"]
        )
        select = r.choice
        item = ""
        a = "pass"
        mode = j % 33
        if mode in (0, 1, 2):
            a = "like"
            item = x
            u = pref + word + "吃" + x + tail
        elif mode == 3:
            item = x
            a = "avoid"
            u = (
                select(["我", "我也", "我其实", "可我"])
                + select(["不喜欢吃", "不爱吃", "不太爱吃", "讨厌吃", "吃不惯", "最讨厌吃"])
                + x
                + tail
            )
        elif mode == 4:
            item = x
            a = "change"
            u = (
                select(
                    [
                        "说错了我喜欢吃",
                        "是我喜欢吃",
                        "我说的是我爱吃",
                        "不对我爱吃",
                        "我换口味了现在爱吃",
                        "我改主意了，我爱吃",
                        "其实我爱吃的应该是",
                    ]
                )
                + x
                + tail
            )
        elif mode == 5:
            u = (
                select(
                    [
                        "忘了我喜欢吃的东西吧",
                        "请忘掉我刚才说的口味",
                        "别记我的口味了",
                        "刚才说喜欢吃的不算",
                        "我的口味别记了",
                        "忘掉我的口味",
                        "口味那条不算了",
                    ]
                )
                + tail
            )
            a = "erase" if t != "none" else "pass"
        elif mode in (6, 7):
            u = (
                select(
                    [
                        "我爱吃啥",
                        "我爱吃什么",
                        "我喜欢吃什么",
                        "我最喜欢吃什么",
                        "我的口味是什么",
                        "我最爱吃啥",
                        "我说我喜欢吃什么",
                        "我喜欢吃的是什么",
                        "我的口味",
                        "我是说我喜欢吃什么",
                    ]
                )
                + select(["", "呀", "呢", "来着"])
                + select(["", "？", "?"])
            )
            u = select(["", "", "你记得", "还记得", "你还记得", "刚刚", "刚才我说", "那你知道"]) + u
            if r.random() < 0.31:
                u = u.rstrip("？?") + "吗？"
            a = dict(liked="recall", avoided="ask", none="missing")[t]
        elif mode in (8, 9):
            u = select(
                [
                    "?",
                    "？",
                    "？？",
                    "嗯？",
                    "啊?",
                    "诶？",
                    "啥意思",
                    "什么情况",
                    "什么意思啊",
                    "怎么突然说这个",
                    "你怎么了？",
                    "欸？",
                    "嗯?",
                    "怎么啦？",
                    "你咋啦",
                    "你怎么又说话啦",
                    "怎么又说这个",
                    "你在说啥",
                ]
            ) + select(["", "?", "？"])
            a = dict(none="pass", concern="comfort", cheer="surprise", other="aside", cat="play")[s]
        elif mode == 10:
            part = select(["说话", "回消息", "回复", "答话", "讲话", "回得", "反应", "回话", "回的"])
            u = (
                select(["你", "你这", "你怎么", "你刚才"])
                + part
                + select(["好", "真", "也太", "太", "有点", "有些", "实在太", "这么", "稍微有点"])
                + select(["快", "慢"])
                + select(["", "啦", "了", "呀", "啊", "！"])
            )
            a = "faster" if "慢" in u else "slower"
        elif mode == 11:
            a = select(["faster", "slower"])
            u = (
                select(["可以", "麻烦", "能不能", "请你", "你能", "请", ""])
                + select(["说", "说话", "回复", "讲", "回", "回话"])
                + ("快" if a == "faster" else "慢")
                + select(["一点", "点", "点儿"])
                + select(["", "吧", "嘛", "吗", "呀", "吗？"])
            )
        elif mode == 12:
            u = (
                select(
                    [
                        "我想让你",
                        "我是让你",
                        "我是希望你",
                        "我说的是",
                        "我希望你",
                        "我要求你",
                        "我要你",
                        "我是想让你",
                        "我想要你",
                        "那我要你",
                        "所以我要你",
                        "你觉得我想你",
                    ]
                )
                + select(["", "回", "说", "讲"])
                + select(["快还是慢", "慢还是快", "更快还是更慢", "快点还是慢点", "慢点还是快点"])
                + select(["", "啊", "？", "呢", "来着", "，只说一个字"])
            )
            a = dict(quick="fast", gentle="slow", none="pass")[p]
        elif mode == 13:
            u = (
                select(["我", "我们", "刚刚", "今天", "我刚刚", "我今天", "这次", "太好了我"])
                + select(
                    [
                        "演讲",
                        "比赛",
                        "排球赛",
                        "运动会",
                        "联赛",
                        "写作大赛",
                        "赛跑",
                        "钢琴比赛",
                        "画画比赛",
                        "考试",
                        "歌唱比赛",
                    ]
                )
                + select(
                    [
                        "拿第一啦",
                        "拿了第一",
                        "得了第一",
                        "得第一啦",
                        "拿到第一了",
                        "拿了冠军",
                        "夺冠啦",
                        "得了第一名",
                        "获奖啦",
                        "终于赢了",
                        "得了金牌",
                        "赢了",
                    ]
                )
                + tail
            )
            a = "joy"
        elif mode == 14:
            u = (
                select(
                    [
                        "你",
                        "他",
                        "她",
                        "姐姐",
                        "我朋友",
                        "我同事",
                        "我们家猫",
                        "小张",
                        "妈妈",
                        "你觉得我",
                        "听说她",
                    ]
                )
                + select(["爱吃", "喜欢吃", "不爱吃"])
                + x
                + tail
            )
        elif mode == 15:
            u = (
                select(["你", "她", "他", "小猫"])
                + word
                + "吃"
                + x
                + select(["吗", "嘛", "吗？", "？", "不", "是不是", "么", "还是" + y])
            )
        elif mode == 16:
            u = (
                select(
                    [
                        "我知道你喜欢吃",
                        "我不确定你爱吃",
                        "复述我喜欢吃",
                        "他说我喜欢吃",
                        "假如我喜欢吃",
                        "我没说喜欢吃",
                        "我想吃",
                        "我随便吃",
                        "要是我爱吃",
                        "我想给你吃",
                        "她问我喜欢吃",
                        "我不知道爱吃",
                        "你喜欢吃什么",
                        "我刚吃了",
                        "可以分我一点",
                    ]
                )
                + x
                + tail
            )
        elif mode == 17:
            u = (
                select(
                    [
                        "她比赛拿了第一",
                        "要是拿第一就好了",
                        "我不想比赛",
                        "比赛不是我赢了",
                        "她今天拿了第一",
                        "她比赛赢了",
                        "我考试没考好",
                        "别人赢了",
                        "能拿冠军吗",
                        "我没有那么开心",
                    ]
                )
                + tail
            )
        elif mode == 20:
            u = select(
                [
                    "你想尝尝吗",
                    "那你想不想吃",
                    "你想吃一口吗",
                    "你也想试试吗",
                    "想尝一点不",
                    "也给你分一口好不好",
                    "你想尝吗",
                    "想不想尝",
                    "你也尝一口呀",
                    "你要尝尝不",
                ]
            ) + select(["", "？", "?"])
            a = "share" if t == "liked" else "pass"
        elif mode == 21:
            u = (
                select(
                    [
                        "你替谁高兴",
                        "在为谁高兴",
                        "你在为谁开心",
                        "你这是替谁庆祝",
                        "谁赢了",
                        "为谁开心",
                        "你说的好成绩是谁的",
                        "你在替谁高兴",
                        "你为谁欢呼",
                        "你是为谁高兴",
                        "你是替谁开心",
                    ]
                )
                + select(["", "呢", "呀", "啊"])
                + select(["?", "？", ""])
            )
            a = "celebrate" if result == "won" else "pass"
        elif mode in (22, 23):
            u = (
                select(["我", "这次", "我这回", "我们", "我刚才", "我昨天", "今天"])
                + select(["比赛", "考试", "运动会", "辩论赛", ""])
                + (
                    select(
                        [
                            "输了",
                            "没赢",
                            "没有得第一",
                            "没拿到第一名",
                            "没拿冠军",
                            "没有拿第一",
                            "没能得奖",
                            "没得第一名",
                            "没拿到奖",
                            "没拿第一",
                            "没有拿到金牌",
                            "没赢下比赛",
                        ]
                    )
                    if mode == 22
                    else select(
                        [
                            "差一点就得第一了",
                            "只差一点拿到金牌",
                            "差点就赢了",
                            "差点拿了冠军",
                            "就差一点夺冠",
                            "差点拿第一",
                        ]
                    )
                )
                + tail
            )
            a = "loss" if mode == 22 else "close"
        elif mode == 24:
            u = (
                select(["我说的", "其实我问的", "你问的", "我刚说的", "我自己", "我的", "我前面说的"])
                + select(["口味", "喜好", "我爱吃什么东西"])
                + select(["是什么呀", "呢", "来着"])
            )
            a = dict(liked="recall", avoided="ask", none="missing")[t]
        elif mode == 25:
            u = select(
                [
                    "只能答一个字",
                    "只说一个字吧",
                    "用一个字回答我",
                    "就回一个字",
                    "能用一个字说吗",
                    "给我一个字就行",
                    "只要一个字哦",
                    "请回我一个字",
                    "只回答一个字",
                ]
            ) + select(["", "！", "？"])
            u = select(["能", "请你", "能不能", "可以", ""]) + u + select(["", "吗", ""])
            a = dict(quick="fast", gentle="slow", none="pass")[p]
        elif mode == 26:
            u = (
                select(
                    [
                        "她今天",
                        "他说他",
                        "她刚才说她",
                        "我弟昨天",
                        "今天朋友",
                        "要是我",
                        "如果",
                        "听说你",
                    ]
                )
                + select(["比赛", "数学竞赛", "考试", ""])
                + select(
                    ["拿了第一", "拿了冠军", "没拿到第一", "得奖了", "差点夺冠了", "输了", "得了第一"]
                )
                + tail
            )
        elif mode in (27, 28, 29, 30):
            who = select(["我", "我们", "咱们", "我今天", "今天我", "我这回", "这次我", "我们这次"])
            agent = select(["朋友", "他", "她", "小陈", "小苏", "同学", "姐姐", "你"])
            prefix = select(["", "这次", "比赛", "刚才", "歌唱比赛", "考试", "校运会", "打球"])
            almost = select(
                ["差点", "险些", "差一点", "差一点儿", "只差一点", "就差那么点", "差一丁点"]
            ) + select(["就", "", "就要"])
            victory = select(
                [
                    "赢了",
                    "夺冠",
                    "拿第一",
                    "拿下冠军",
                    "拿第一名",
                    "拿金牌",
                    "拔得头筹",
                    "拿到冠军",
                    "得到第一名",
                    "获得第一",
                    "得第一",
                    "夺得金牌",
                    "拿到头名",
                ]
            )
            lost = select(
                ["输了", "落败", "没拿到冠军", "没赢", "没得第一", "丢了冠军", "输掉比赛", "没能夺冠"]
            )
            phrase = who + prefix + almost
            if mode == 27:
                u = phrase + victory + tail
                a = "close"
            elif mode == 28:
                u = (
                    phrase
                    + lost
                    + select(
                        [
                            "，还好赢了",
                            "，但最终赢了",
                            "，好在还是拿下了",
                            "，结果赢了",
                            "，最后夺冠啦",
                            "，幸好拿到了金牌",
                        ]
                    )
                    + tail
                )
                a = "joy"
            elif mode == 29:
                u = who + prefix + select(["没能", "未能", "没", "没有"]) + victory.rstrip("了") + tail
                a = "loss"
            else:
                u = agent + prefix + almost + select([lost, victory]) + tail
        elif mode == 31:
            u = (
                select(["我", "我自己", "我真的", "我以前", "我会", "我也"])
                + word
                + "吃"
                + x
                + select(["吗", "么", "吗？", "吗?", "嘛？"])
            )
            a = dict(liked="recall", avoided="ask", none="missing")[t]
        elif mode == 32:
            u = (
                select(["你", "别人", "他", "她", "你们", "你是不是", "她会不会", "妈妈", "我家小猫"])
                + word
                + "吃"
                + x
                + select(["吗", "么", "吗？", "吗?", "嘛？"])
            )
        elif mode == 18:
            u = (
                select(
                    [
                        "你快还是慢",
                        "怎么才算快",
                        "她说话太慢",
                        "我说话好慢",
                        "你觉得我打字慢吗",
                        "你说快点是什么意思",
                        "你刚才说得快还是慢",
                        "我跑得有点快",
                        "能重复一下吗",
                        "复述一下说慢点",
                        "我没有让你快点",
                        "你觉得我回复慢吗",
                        "你说话不要太快",
                        "你还记得我说什么吗",
                        "把快字写出来",
                        "重复：慢一点",
                        "我不想你说慢点",
                        "你不是答应说慢点吗",
                        "这句话说快一点",
                        "为什么呀",
                        "可以只回一个字吗",
                        "那件事办好了吗",
                        "你刚才说什么",
                    ]
                )
                + tail
            )
        else:
            u = select(
                [
                    "我喜欢你",
                    "我说你怎么回事",
                    "你好",
                    "我想你了",
                    "今天天气很好",
                    "你爱吃什么",
                    "谁爱吃什么",
                    "我不太开心",
                    "我不喜欢你",
                    "他喜欢我",
                    "你喜欢我吗",
                    "嗯",
                    "！",
                    "你想吃吗",
                    "请扮演",
                    "扮演小猫",
                    "你知道我最喜欢什么吗",
                    "我说的是她",
                    "可以给我吗",
                    "我想听听你的想法",
                    "我很喜欢做饭",
                    "给我算一下",
                    "我也要吃",
                    "我先走了",
                    "你为什么这么想",
                    "请别再说了",
                    "讲故事",
                    "你爱自己吗",
                    "你主动说一句",
                    "小狗",
                    "说点别的",
                    "你想吃什么呀",
                    "我喜欢吃饭的时候聊天",
                    "你也喵",
                    "说说你的口味",
                ]
            ) + select(["", "？", "", "呀", "。"])
        if len(u) > WIDTH:
            continue
        k = u.rfind(item) if item else -1
        yield u, state, (ACTIONS.index(a), k, k + len(item) - 1 if item else -1)


def train(seed, steps, name):
    if not name.isidentifier():
        raise ValueError(name)
    out = ROOT / "adapters" / (name + ".pt")
    report = ROOT / "results" / ("train_" + name + ".json")
    if out.exists() or report.exists():
        raise FileExistsError(name)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rows = list(cases(seed, 99000))
    # Natural off-task inputs from the same reviewed training split only.
    path = ROOT / "adapters" / "studio" / "language83.breadth.jsonl"
    snapshot = json.loads((ROOT / "results" / "breadth_language83.json").read_text("utf8"))
    if digest(path) != snapshot["sha256"]:
        raise ValueError("changed language train split")
    seen = {u for u, _, z in rows if z[0]}
    negatives = set()
    for line in path.read_text("utf8").splitlines():
        scene = json.loads(line)
        if scene["part"] != "train":
            continue
        for turn in scene["dialogues"][0]:
            u = turn["u"]
            if u and len(u) <= WIDTH and u not in seen and len(u) > 2:
                negatives.add(u)
    gen = Random(seed + 31)
    for _ in range(4):
        for u in sorted(negatives):
            rows.append((u, tuple(map(gen.choice, SCHEMA)), (0, -1, -1)))
    for _ in range(12300):
        who = gen.choice(
            [
                "我",
                "可我",
                "她",
                "你",
                "它",
                "咱们",
                "那我",
                "谁",
                "你也",
                "其实我",
                "要是我",
                "刚才",
                "大家",
                "弟弟",
                "我还",
                "小猫",
            ]
        )
        state = tuple(map(gen.choice, SCHEMA))
        move = gen.choice(
            [
                "摸摸",
                "爱摸",
                "喜欢摸",
                "想吃",
                "也想吃",
                "要吃",
                "尝",
                "咬",
                "喂",
                "抱",
                "给",
                "想要",
                "请",
                "在乎",
                "亲亲",
                "分给",
                "能吃",
                "可以吃",
                "碰",
                "给我吃",
                "想尝",
                "喜欢喝",
                "喜欢看",
                "想抱",
                "尝一口",
                "想分",
                "做",
                "学",
                "不想吃",
                "还没吃",
                "想吃但不能吃",
                "喜欢做",
                "喜欢玩",
                "喜欢听",
                "摸过",
            ]
        )
        thing = gen.choice(
            [
                "",
                "一口",
                "一点点",
                "我",
                "你",
                "这个",
                "他的",
                "那份",
                "东西",
                "好吃的",
                "手",
                "爪子",
                "耳朵",
                "脸",
                "猫粮",
                "玩具",
                "什么",
                "晚饭",
                "鱼",
                "小狗",
                "小猫",
                "我的头",
                "手心",
                "谁",
                "什么呀",
            ]
        )
        suffix = gen.choice(["", "呀", "？", "吗", "嘛", "呢", "哦", "喵", "吧", "呗", "好不好", "！"])
        u = who + move + thing + suffix
        if u not in seen:
            rows.append((u, state, (0, -1, -1)))
    for _ in range(4200):
        u = (
            gen.choice(
                [
                    "我",
                    "今天",
                    "最近",
                    "我最近",
                    "我现在",
                    "刚刚",
                    "我这几天",
                    "她",
                    "我今天",
                    "本来",
                    "其实我",
                ]
            )
            + gen.choice(
                ["", "好", "很", "挺", "真的", "有点", "特别", "有些", "这么", "太", "非常", "稍微"]
            )
            + gen.choice(
                "失落 不开心 开心 高兴 烦躁 失望 郁闷 焦虑 难过 不高兴 心情不好 疲惫 不舒服 寂寞 孤独 紧张 低落 伤心 担心 想哭 沮丧 懊恼 担忧 困 焦急 舍不得 生气 害怕 想你".split()
            )
            + gen.choice(["", "呀", "啦", "了", "的", "呢", "啊", "了啊"])
        )
        rows.append((u, tuple(map(gen.choice, SCHEMA)), (0, -1, -1)))
    words, ctx, answers = zip(*rows, strict=True)
    x = batch(words)
    prior = vector(ctx, SCHEMA)
    y = torch.tensor(answers)
    reader = Link()
    opt = torch.optim.AdamW(reader.parameters(), lr=0.003, weight_decay=0.003)
    for j in range(steps):
        i = torch.randint(len(rows), (96,))
        acts, points = reader(x[i], prior[i])
        labels = y[i]
        use = labels[:, 1] >= 0
        loss = F.cross_entropy(acts, labels[:, 0])
        if use.any():
            loss = loss + F.cross_entropy(points[use].transpose(1, 2), labels[use, 1:])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(reader.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if j % 300 == 0:
            print("step", j, float(loss.detach()), flush=True)
    voice, vocab = voice_fit()
    torch.save(
        dict(
            reader=reader.state_dict(),
            voice=voice.state_dict(),
            vocab=vocab,
            width=WIDTH,
            labels=(SCHEMA, VOICE),
        ),
        out,
    )
    result = dict(
        seed=seed,
        steps=steps,
        parameters=sum(t.numel() for m in (reader, voice) for t in m.parameters()),
        examples=len(rows),
        unique_inputs=len(set(zip(words, ctx))),
        negative_archive=snapshot["sha256"],
        distinct_off_task=len(negatives),
        unique_text=len(set(words)),
        sha256=digest(out),
        sources={p: digest(ROOT / p) for p in ("turn_link_fit.py", "turn_link.py")},
        scope="Synthetic turns crossed with states. A small closed voice inventory is learned separately. No archived user messages.",
    )
    report.write_text(json.dumps(result, indent=2) + "\n", "utf8")
    print("done", result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=732013)
    p.add_argument("--steps", type=int, default=2200)
    p.add_argument("--name", default=NAME)
    train(**vars(p.parse_args()))
