"""New unseen observation and conversation families for joint admission tests.

Training imports this file only through exclusion hashes. A question is evaluated
after every preceding user turn has reached the same memory interface.
"""

from .occasion_model import PERIODS, WEATHER, Reading
from .trace_context_open import Line
from .trace_context_repair_transfer import Example
from .trace_context_shared_cases import Observation

WORLDS = (
    ("薄荷", "温成", "芦塘街", "水仙埠", "蜜橘莲藕片", "玫瑰面窝"),
    ("岑采", "廖心", "听泉榭", "金楠院", "花生巧克力饼", "蔬菜肉卷"),
    ("柳纪", "徐尔", "张湾港", "黑松巷", "香芋桃酥", "蒸红薯丸"),
    ("余慕", "鲍临", "小河闸", "青枫岭", "什锦藕粉", "油麦菜团子"),
    ("汤黎", "裴玉", "北蝉街", "留芳坡", "橄榄牛肉锅", "胡桃布丁"),
    ("陶弈", "连醒", "兰心里", "茶花岭", "芋圆糖水", "玉米烙饼"),
    ("魏香", "蒋见", "林泉里", "上元村", "鱼片蒸糕", "糯香山药包"),
    ("汪照", "沈士", "火船桥", "莲子庵", "椰浆红豆饭", "燕麦奶酪"),
)


def statements():
    for n, (who, friend, where, other, food, alt) in enumerate(WORLDS):
        for i in range(8):
            day, period, sky = i % 3, (n+i) % 5 + 1, (n*5+i) % 8 + 1
            since = ("今天", "昨天", "前天")[day]
            t, w = PERIODS[period], WEATHER[sky]
            dish = food if i % 2 == 0 else alt
            key = Reading("record", "none", day, period, sky, (who, where, dish, "", ""), 1., ())
            positives = (
                f"{since}外头一直{w}，到了{t}，我和{who}在{where}吃了{dish}。",
                f"跟你提一嘴，{since}{t}我约上{who}去了{where}，吃的是{dish}，外边{w}。",
                f"{since}{t}我跟{who}在{where}点的是{dish}。刚好碰上{w}。",
                f"{since}{t}，我在{where}和{who}一同吃了份{dish}，当时外面{w}。",
                f"说到{since}，那会儿{w}。{t}我和{who}在{where}吃的{dish}。",
            )
            for k, phrase in enumerate(positives):
                yield Observation(f"positive_{k}", phrase, key)
            phrase = positives[(n+i) % len(positives)]
            negatives = (
                ("stage", "试戏的时候，台本里有这么一段话，" + phrase),
                ("exercise", phrase + "把我上面这一整句转写成对白。"),
                ("subordinate", f"{friend}在短信里这么写的：{phrase}"),
                ("doubt", phrase + "不对，我只是乱猜的，这个说不准。"),
                ("counterfactual", "想象一下，假如" + phrase[:-1] + "，会有什么不同呢？"),
                ("denial", f"并不是{since}{t}我跟{who}在{where}吃了{dish}，那天我没出门。"),
                ("new_query", f"{since}{t}我到底和谁一起在{where}吃过{dish}？"),
                ("remote_update", f"半年前那一顿得纠正，地点是{other}，跟眼前这件没关系。"),
            )
            for k, phrase in negatives:
                yield Observation(k, phrase, None)


def changes():
    for k, old, wrong, new, label in (
        ("food", "核桃鸡柳", "竹香糕", "松子酱鸭", "我那份餐点"),
        ("person", "秦多", "姚枫", "许菲", "跟我一道的那位"),
        ("place", "梦竹苑", "仙草街", "跃马桥", "我们汇合的地点"),
        ("feeling", "发愁", "害怕", "欣慰", "我那会儿的感受"),
    ):
        for before, other in ((old, wrong), (wrong, old)):
            for phrase in (
                f"我想起是怎么回事了，刚刚写反了，{label}其实是{new}。",
                f"前一条记错啦，{label}并非{before}，应是{new}。",
                f"稍等一下，{label}应当是{new}，先前误写成了{before}。",
                f"那句有个词没讲准。{label}是{new}才对。",
            ):
                yield Example("edit", phrase, k, before, new)
            for group, phrase in (
                ("unmatched", f"前一条记错啦，{label}并非{other}，应是{new}。"),
                ("unmatched", f"就是我刚才讲岔了。{label}是{new}，不是{other}。"),
                ("different", f"上周那个我记反了，{label}其实是{new}。"),
                ("different", f"电话里她像是这么说的：我搞错了，{label}明明是{new}。"),
                ("different", f"想到前年的另一件小事，{label}记错了，应该是{new}。"),
                ("nested", f"我搞错了，{label}要换成{new}。请挑出上一句的两个动词。"),
                ("nested", f"模仿我朋友的口吻，‘不对，{label}应该是{new}’。"),
                ("nested", f"我试着举个反例。刚才记错了，{label}是{new}。"),
                ("uncertain", f"我是不是说岔了？{label}会不会是{new}呀？"),
                ("uncertain", f"我可能搞错了。{label}要么是{new}，要么是{before}。"),
                ("uncertain", f"刚才说错了，{label}其实是{new}。等等，还是先别改。"),
            ):
                yield Example(group, phrase, k, before)


def sessions():
    x = Line
    for i, (a, b, p, q, m, n) in enumerate(WORLDS):
        for arm, (food, other) in enumerate(((m, n), (n, m))):
            yield f"return_{i}_{arm}", (
                x(0, f"我下午跟{a}在{p}吃了{food}，外头下雨。"),
                x(1, f"今天早上我在{q}和{a}吃了{other}，当时晴天。"),
                x(1, f"回头想想，昨天和{a}在一起，我吃的是哪样？", "answer", "food", food, (1,)),
                x(1, f"今天在{q}那一顿，我点的是什么？", "answer", "food", other, (2,)),
                x(1, f"昨天在{q}，是和谁吃的呀？", "missing", "person"),
            )
            yield f"habit_{i}_{arm}", (
                x(0, f"我夜里跟{b}在{q}吃了{food}。"),
                x(2, f"早上我和{b}在{q}点了{food}。"),
                x(6, f"我下午在{q}跟{b}吃了{food}。"),
                x(7, f"今天中午我跟{b}在{p}吃了{other}。"),
                x(7, f"我和{b}一起出去那几回，一般都吃什么来着？", "answer", "food", food, (1, 2, 3), True),
                x(7, f"我不问平常，就说今天中午跟{b}吃的那顿，吃的什么？", "answer", "food", other, (4,)),
                x(31, f"从前和{b}一块，我往往会点什么吃的？", "answer", "food", food, (1, 2, 3), True),
            )
            yield f"edit_{i}_{arm}", (
                x(0, f"昨天下午我跟{a}在{p}吃了{food}。"),
                x(0, f"啊，上一句我记反了，吃的不是{food}，是{other}。", "amend"),
                x(0, f"昨儿跟{a}在{p}，我最后吃的是什么？", "answer", "food", other, (1, 2)),
                x(0, f"昨天在{p}吃饭的同伴是谁呀？", "answer", "person", a, (1,)),
            )
            yield f"scene_{i}_{arm}", (
                x(0, f"我早上和{a}在{p}吃的是{food}。"),
                x(0, f"‘我早上和{a}在{p}吃了{other}。’这句话要改成间接引语。", "defer"),
                x(0, f"那你记得我今天早上在{p}吃的到底是啥不？", "answer", "food", food, (1,)),
                x(0, f"我跟{b}说的是昨天的那件事，别混在一起。", "defer"),
            )
