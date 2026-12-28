"""Wider synthetic food boundaries without reusing the frozen held-out list."""
from .stage_food_span_fit import FOODS, HELD, NEG, PERSON, SAY, WANT, p
from .verbatim import encode

SHAPES = "饼糕酥糖卷包饺丸条片块球筒塔脯丝丁羹粥饮汁汤面饭".split()
BODIES = "米面豆瓜果梨桃梅枣栗菜肉鱼虾蟹蛋奶".split()
PREPS = "烧卤煎炸蒸煮烤炒拌焖炖烘拌".split()
EXTRA = "烧卖 馄饨 云吞 抄手 麻花 米粉 米线 拉面 刀削面 烩面 焖面 凉面 汤面 炒粉 肠粉 凉皮 肉夹馍 夹馍 煎包 灌汤包 生煎包 豆沙包 叉烧包 奶黄包 蒸糕 发糕 绿豆糕 桂花糕 红豆糕 年糕 米糕 面包 吐司 贝果 司康 松饼 华夫饼 铜锣烧 糖饼 馅饼 韭菜盒子 鸡蛋灌饼 卷饼 煎饼果子 麻花 馓子 油茶 豆花 豆浆 豆腐脑 米酒 甜酒 果茶 奶茶 酸奶 奶酪 布丁 果冻 冰淇淋 雪糕 糖水 汤圆 元宵 粽子 糯米鸡 烤肠 火腿 叉烧 排骨 鸡翅 鸡块 卤味 肉松 肉干 牛肉干 豆腐干 素鸡 素烧鹅 海带 紫菜 木耳 蘑菇 金针菇 香菇 青菜 白菜 菠菜 生菜 空心菜 茄子 南瓜 冬瓜 黄瓜 玉米 红薯 土豆 山药 莲藕 竹笋 豆芽 豆角 豌豆 绿豆 红豆 黑豆 花生 瓜子 核桃 开心果 杏仁 腰果 葡萄干 芒果干 香蕉片 苹果干 草莓酱".split()

def generated(r):
    if r.random() < .46:
        return p(r, EXTRA)
    n = r.randint(2, 4)
    parts = []
    for _ in range(n):
        k = r.random()
        parts.append(p(r, PREPS) if k < .24 else p(r, BODIES) if k < .70 else p(r, SHAPES))
    word = "".join(parts)
    if len(set(word)) == 1:
        word = word[0] + p(r, BODIES)
    return word

def food(r):
    while True:
        word = generated(r)
        if word not in HELD and 2 <= len(word) <= 4 and word.isalnum():
            return word

def actor(r):
    if r.random() < .62:
        return p(r, PERSON)
    chars = "小阿老大小晓宁安然清禾明月雪"
    name = "".join(r.choice(chars) for _ in range(r.choice((1, 2, 2, 3))))
    return p(r, "小|阿|老|大|||") + name

def row(r):
    who = actor(r)
    food_name = food(r)
    amount = r.choice(("", "", "一口", "一点", "一份", "半块", "两口", "一小份", "一大口"))
    reporter = actor(r)
    kind = r.random()
    if kind < .42:
        verb = p(r, WANT)
        core = f"{reporter}{p(r, SAY)}{who}{verb}{amount}{food_name}"
    elif kind < .67:
        verb = p(r, NEG)
        core = f"{reporter}{p(r, SAY)}{who}{verb}{amount}{food_name}"
    elif kind < .86:
        core = f"我替{who}{p(r, ('要', '留', '分', '拿'))}{amount}{food_name}"
    else:
        core = p(r, ("我喜欢" + food_name, "昨天买了" + food_name, "今天天气不错",
                     f"她说她想吃一点{food_name}", "我不太确定"))
    lead = p(r, ("", "", "", "刚才", "其实", "听说", "对了", "而且", "后来", "我记得", "她说"))
    tail = p(r, ("", "。", "呀", "呢", "啊", "！", "吗？"))
    text = lead + core + tail
    pos = text.find(food_name) if kind < .86 else -1
    return text, (pos + 1, pos + len(food_name)) if pos >= 0 else (0, 0)

def sample(r, n):
    rows = []
    while len(rows) < n:
        text, (a, b) = row(r)
        if 0 < len(text) <= 94 and a <= b + 1:
            rows.append((text, a, b))
    return rows
