"""Local, generated supervision only. These templates and names never ship in the reader."""

import re
from dataclasses import dataclass, replace

from .referent_share import ACT, CAP, COUNT, ORDER, TAGS, VOICE, Event, Row

# The held-out roots, people and syntactic combinations have no training occurrence.
BASE = "豆沙 红豆 绿豆 玫瑰 酸奶 南瓜 葡萄 蓝莓 枣泥 白桃 糯米 莲蓉 果仁 玉米 香草 海盐 黄油 花生 生椰 杏仁 芝麻 香芋 山药 柚子 菠萝 可可 香橙 抹茶 樱桃 鲜肉 香葱 豆乳 蘑菇 萝卜 菠菜 紫米 苹果 芋泥 腰果 蜜桃 原味 奶油 奶香 蜂蜜 焦糖 牛乳 黄桃 黄豆 椰蓉 花生酱 巧克力 肉松 松露 鲜奶 香椰 蜜糖 奶酪 葱香 大虾 葱油 豆腐 红糖 鸡蛋 草莓".split()
TEST = "栗香 榛果 桂圆 茉莉 乌梅 柠香 流心 杨梅 蜜柚 龙眼 芒果 麦芽 斑斓 松仁 茶香 酸枣".split()
ENDS = "包 馒头 酥 饼 团子 饼干 卷 汤圆 糕 派 布丁 糕点 蛋糕 面包 曲奇 茶 馅饼 点心 冻 糖 蛋挞 花卷 烧卖 三明治 饺子".split()
SIMPLE = "水 甜汤 饭团 牛奶 咖啡 豆浆 面条 面 肉包 饼 豆腐 鸡蛋 芝士蛋糕 草莓 马卡龙 橙汁 柠檬水 茶 巧克力 可乐 饺子 烧饼 水果 汤 蛋挞 苹果 饼干 馒头 烧麦 面包 红糖饼".split()
NAMES = "小羽 小禾 小林 小南 小高 阿飞 阿兰 小杜 小陈 小陈姐 阿雅 阿光 棠棠 李悦 张晨 田欣 校长 舅舅 哥哥 妹妹 室友 爸爸 表哥 同事 同桌 朋友 小熊 妈妈 小星 小静".split()
UNSEEN = "阿澈 小池 小葵 小秦 阿雪 小田 小陆 依依 林舟 唐安 余洋 姑姑 邻居 堂姐".split()
UNITS = ("只", "块", "杯", "碗", "片", "串", "颗", "盒", "根", "袋", "盘", "笼", "枚", "瓶", "条")
LOOSE = ("份", "个", "点", "些", "小份", "小口", "口")
DIGITS = "零一二三四五六七八九"
# Whole user utterances from the motivating probe are excluded even if a
# template could compose one of them. They are never counted as blind tests.
# Contrastive examples share subjects, verbs, counts and units with the
# positives. Only the irrealis/quotation context or object class changes.
GOODS = "手表 衣服 围巾 帽子 袜子 靴子 耳罩 背包 手袋 挎包 手提包 挎肩包 皮包 钱包 荷包 红包 鼠标 电脑 纸箱 相机 照片 剪刀 条幅 海报 游戏 雨伞 台灯 电池 玩具 毛线球 玩具球 玩具鱼 小球 纸船 铁盒 椅子 铅笔 橡皮 石头 小猫 猫咪 猫崽 小熊 玩偶 娃娃 布偶 小兔 宠物 小鸟 猫 狗 狐狸 小鸡 金鱼 电话 地址 座位 位子 位置 票 消息 机会 名额 报纸 订单 书本 书 飞机票 演出票 植物 花朵 玫瑰 画 文章 合同 图纸 文件 身份证 书签 任务 程序 问题 答案 故事 笑话 建议 拥抱 动作 歌 故事书 丝巾 花盆 纸巾 鞋子 包裹 快递 箱子".split()
EXTRA = "包子 豆包 糕团 月饼 蛋卷 面包片 小笼包 甜甜圈 蛋糕卷 发糕 曲奇饼 泡芙 小饼干 米饭 饮料 果茶 奶茶 果汁 烧麦 汤包 饭团 馄饨 粽子 饼子 冰淇淋 布蕾 牛角包 面包卷 鸡翅 甜品 冰棍 牛排 麻薯 桃子 西瓜 葡萄 香蕉 薯片 披萨 汉堡 寿司 热狗 布丁 糖果 蛋黄酥 薄饼 肉夹馍 桃酥 甜点 菠萝包 果冻 白粥 饭菜 烧烤 炒饭 酸奶 糖葫芦 凉面 甜汤 坚果 棒棒糖 水饺 水果糖 叉烧包 鸡腿 苹果派 奶油蛋糕 棉花糖 汤圆 鸡肉卷 肉饼 肉丸 干果 茶叶蛋".split()
RESERVED = {"刚蒸了两只奶黄包", "留一只给我好不好", "我还没吃早饭呢", "你怎么一听饿就着急呀"}
TOKEN = re.compile(r"\{([a-z]+)\}")


@dataclass(frozen=True)
class Example:
    text: str
    value: object
    tags: tuple


def choose(r, s):
    return r.choice(s.split("|"))


def make(template, event, number, loose=""):
    parts, tags = [], []
    prev = 0
    for match in TOKEN.finditer(template):
        before = template[prev : match.start()]
        parts.append(before)
        tags.extend([0] * len(before))
        role = match[1]
        word = number if role == "count" else getattr(event, role)
        if role == "unit" and not word:
            word = loose
        parts.append(word)
        tags.extend(
            [TAGS.index(role) if role in TAGS and not (role == "unit" and loose) else 0] * len(word)
        )
        prev = match.end()
    parts.append(template[prev:])
    tags.extend([0] * len(template[prev:]))
    text = "".join(parts)
    if "{item}" in template and event.item not in text:
        raise ValueError("lost noun")
    return Example(text, event, tuple(tags))


def contrast(r, item, name, number, unit, intro, end):
    """Minimal perturbations that cancel an otherwise plausible stock or request."""
    who = r.choice(("", "", "我", "你", "他", "她", name))
    when = choose(r, "|||刚|刚刚|刚才|今天|早上|特意|一早|才")
    buy = choose(
        r,
        "做了|刚做好|买了|买了|买回了|带来了|收到了|拿来了|有|有|准备了|带了|还有|准备好了|刚拿了|新买了",
    )
    cook = choose(r, "蒸了|煮了|烤了|烤好了|做好了|包了|弄了|带来了|炸了|端来了")
    order = choose(
        r,
        "我要|我也要|我想要|给我|给我留|帮我留|留给我|我给你留|给你|帮我拿|分给我|能不能给我|给我来|给我分|我给你拿|我也要吃",
    )
    quant = number + r.choice([unit, unit, "个", "份", "只", "块", "双", "条"])
    stock = who + when + r.choice([buy, cook]) + r.choice([quant, quant, ""]) + item
    request = order + r.choice([quant, quant + item, "一个", "一份"])
    variant = r.randrange(10)
    if variant < 4:
        obj = r.choice(GOODS)
        if r.random() < 0.28:
            obj = (
                choose(
                    r, "新|大|小|新的|红色|蓝色的|旧|漂亮的|白|黑色|毛绒|手工|金属|塑料|刚买的|可爱的"
                )
                + obj
            )
        if r.random() < 0.15:
            obj = "".join(chr(r.randrange(0x4E10, 0x94FF)) for _ in range(r.randint(1, 4))) + r.choice(
                ["", "", "盒", "球", "纸", "套", "线", "带", "玩具", "娃娃"]
            )
        verb = r.choice([buy, buy, buy, cook, "养了", "捡了", "看见", "画了", "带了", "做了"])
        raw = (
            r.choice([who + when + verb, when + verb, order, "家里有", "这儿有", "桌上有"]) + quant + obj
        )
    elif variant < 6:
        pre = choose(
            r,
            "假如|假设|比如|假如说|假定|要是|如果|如果说|倘若|万一|设想|想象|想象一下|幻想|我猜|你猜|我看到书里写|我在想要是|我梦到|我昨晚梦见|做梦梦到|梦里|你就当|好像|也许|听说|据说|听别人说|我不知道是不是|故事里|设定成|你说要是",
        )
        raw = (
            pre
            + choose(r, "||||，")
            + stock
            + choose(r, "||||呢|的话|就好了|会怎么样|多好啊|该怎么办|，你会开心吗")
        )
    elif variant < 8:
        pre = choose(
            r,
            "请读|我想让你说|请你复述|我说的是|转述|重复|重复一遍|读一下|再念一遍|翻译|把这句话改写一下|他让你说|你刚才说|你能再说|造句|比如说|这是例子|假装|这句话是什么意思|这不是说|我没有说|你念|你能不能重复",
        )
        content = r.choice([request, stock])
        wrapped = r.choice([content, "“" + content + "”", "「" + content + "」"])
        raw = pre + choose(r, "||：|:|，") + wrapped
    elif variant < 9:
        change = choose(
            r,
            "打算|真想|想|想要|以后想|明天去|不想|不准备|不打算|还没|没有|没|从没|不会|要不要|要|准备去|说想|决定|正准备|计划|不准备再",
        )
        raw = who + change + choose(r, "蒸|买|做|带|拿|煮|烤|吃|尝尝|分") + r.choice([quant, ""]) + item
    else:
        raw = r.choice(
            [
                who
                + when
                + choose(r, "吃了|刚吃完|尝过|扔掉了|丢掉了|喝掉了|不吃|吃掉了|没做|没买到")
                + quant
                + item,
                stock + choose(r, "吗|吗？|没有|对吗|是不是真的|，其实没有|，开玩笑的|才怪|吗你说"),
                choose(r, "别|不要|不准|谁让你|为什么要|我没让你|我没有让你|不用|先别|不能|不必")
                + request,
            ]
        )
    text = intro + raw + end
    return Example(text, Event("pass"), (0,) * len(text))


def sample(r, hold=False, fixed=None):
    what = fixed or r.choices(ACT, (49, 26, 16, 7, 9, 7, 22, 13, 9, 9))[0]
    people = UNSEEN if hold else NAMES
    a, b, h = r.sample(people, 3)
    if not hold:

        def varied(s):
            if r.random() < 0.47:
                return s
            prefix = choose(r, "小|阿|老|大|张|周|李|王|孙|叶|我|同|||||")
            tail = "".join(
                chr(r.randrange(0x4E10, 0x96FF)) for _ in range(1 if prefix and r.random() < 0.84 else 2)
            )
            name = prefix + tail
            return name if name not in UNSEEN else s

        a, b, h = varied(a), varied(b), varied(h)
    if r.random() < 0.11:
        a = r.choice(("我", "你"))
    item = r.choice(TEST if hold else BASE) + r.choice(ENDS)
    if not hold and r.random() < 0.19:
        item = r.choice(SIMPLE + EXTRA)
    elif not hold and r.random() < 0.30:
        # Force a copy boundary without teaching an enumerable noun inventory.
        item = "".join(chr(r.randrange(0x4E10, 0x94FF)) for _ in range(r.randint(1, 4))) + r.choice(
            ENDS + EXTRA[:17] + ["包", "饼", "糕", "面", "饼干"]
        )
    n = r.choice((1, 1, 1, 2, 2, 2, 3, 3, 4, 5, 6, 7, 8, 9))
    number = str(n) if r.random() < 0.16 else "两" if n == 2 and r.random() < 0.8 else DIGITS[n]
    unit = r.choice(UNITS)
    loose = r.choice(LOOSE[:2]) if r.random() < 0.21 else ""
    intro = choose(
        r,
        "|||||||||嗯，|你看，|今天|刚才|对了，|嘿，|猫猫，|小猫，|其实|刚刚|早上|这次|那|厨房里|昨晚|这回",
    )
    end = choose(r, "|||||||||哦|呀|啊|呢|了|。|！|啦！|～|呢。|，真香|，还热着|，闻着挺香|，好香啊")
    question = choose(
        r, "||||||呀|吧|可以吗|行吗|嘛|好不好|行不行|好吗|呀？|呢？|好嘛|啦|呗|？|？喵|一下|尝尝|尝一尝"
    )
    simple = r.random() < 0.40
    if simple:
        intro, end = "", choose(r, "||||||。|！")
        question = choose(r, "||||||。|？|好吗|好不好|可以吗")
    if not hold:
        if r.random() < 0.26:
            unit = r.choice(("只", "只", "块", "杯", "碗", "片", "根"))
        if r.random() < 0.23:
            item = r.choice(
                SIMPLE
                + EXTRA
                + [r.choice(BASE) + r.choice(["包", "蛋糕", "蛋挞", "奶茶", "饼干", "面", "茶", "饼"])]
            )
        if r.random() < 0.33:
            question = choose(
                r,
                "吗|吗？|吗喵|嘛|好么|吧！|！|！|啊！|吧？|行不行|呀|呀！|好不好|可以么|呢|呢？|嘛！|能行吗",
            )
    order = "any"
    if what == "split":
        left = sample(r, hold, "reported" if not hold and r.random() < 0.24 else "stock")
        right = sample(r, hold, r.choice(("stock", "stock", "reported")))
        if len(left.text) + len(right.text) >= 64:
            return sample(r, hold, fixed)
        text = left.text + choose(r, "，|；|。|、|,|;") + right.text
        return Example(text, len(left.text), left.tags + (TAGS.index("cut"),) + right.tags)
    if what == "pass":
        if not hold and r.random() < 0.21:
            phrase = choose(
                r,
                "收到了|吃到了|吃完了|我拿到了|好啦，我收到了|我还没拿到|我吃饱了|吃饱了|你自己吃吧|我已经收到了|我没有拿到|我还没吃到|别给我了|不要了|我也不吃了|收到|我刚刚没吃早饭|还没吃午饭|我饿了|你饿了吗|我好饿|我也饿了|吃饱了吗|吃饭了吗|我还没吃|问你个问题|我们一起吃饭吗|味道怎么样|为什么不给我吃|到底给我了吗|为什么没有给我|我已经吃过了|不喜欢吃|为什么|好吧|好|知道了|行|可以|可以吗|明白了|真的啊|你觉得呢|你吃了没|你自己呢|你好|小猫|你喜欢我吗|你喜欢什么|我有点担心|我还有问题|我说的是假设|这个不是真的|猫猫来|先别说话|我刚才想什么|我啥时候说的|我不会做饭|我们聊别的|你说的什么|别瞎猜|你猜猜|能不能说人话|我只有这些|你在做什么|我昨晚做了一个梦|我不知道啊|我也不清楚|今天吃了什么|昨天吃的什么|我昨天中午吃了什么|我做了一个梦|我有个好主意|其他的呢|没了吧|你问的哪份|不对|怎么回事|算了吧|别闹|别着急|你自己想想|不要玩具|我想摸摸你|喵呜|能|嗯|你在吗|好的|给我唱歌|我没有呢|你太慢了|我也可以吗|我也能参加吗|不行|我没让你给我|我们玩个游戏",
            )
            if r.random() < 0.42:
                phrase = (
                    choose(
                        r,
                        "哪儿有卖|哪儿卖|哪一家卖|哪家卖|哪个店卖|哪家店有|哪儿可以买到|哪里能买到|哪个店里能买|有谁会做|谁在卖|谁会做|谁带来了|谁做了|怎么做|谁会烤|你觉得呢，谁喜欢|昨天谁吃了|我忘了有没有|你听说过|你喜欢不喜欢|谁爱吃|哪儿的好吃，|帮我介绍一下|你还记得有没有|怎么没有|你能做|要不要去买|有人吃过|谁喜欢|你有没有|我还没吃到|明天有|你吃了吗，|为啥是|问你一下，谁有",
                    )
                    + r.choice(["", "", number + unit])
                    + item
                    + choose(r, "|||呢|？|啊|吗")
                )
            text = intro + phrase + r.choice(["", "", "。", "？", "啊", "！", "呢", "呀"])
            return Example(text, Event("pass"), (0,) * len(text))
        if not hold and r.random() < 0.79:
            return contrast(r, item, a, number, unit, intro, end)
        negative = r.choice(
            (
                "我没有蒸{count}{unit}{item}",
                "{owner}没买{item}",
                "不打算做{item}",
                "假如我买了{count}{unit}{item}",
                "等我有空再蒸{item}",
                "想吃{item}，可惜没买到",
                "要不要去买{item}",
                "我喜欢吃{item}",
                "你喜欢{item}吗",
                "你最喜欢吃什么",
                "你还记得我最爱什么吗",
                "要是有{item}就好了",
                "教我怎么做{item}",
                "你会烤{item}吗",
                "帮我复述一下给我留一份",
                "她问能不能给她留一份",
                "别给我留{count}{unit}{item}",
                "我看见{count}只小鸟",
                "买了{count}只相机包",
                "买了{count}块手表",
                "买了{count}只玩具熊",
                "桌上有{count}只杯子",
                "我养了{count}只仓鼠",
                "刚蒸了{count}件衣服",
                "我买了{count}份报纸",
                "打印了{count}份合同",
                "我预订了{count}个房间",
                "相机包放在哪里",
                "她说包已经拿走了",
                "不要说话",
                "先别出声",
                "你扮小猫吧",
                "我没有吃早餐",
                "不太开心",
                "别为我着急",
                "我还饿着",
                "帮我念一下这句话",
                "听我说",
                "吃完了吗",
                "你吃到了吗",
                "你分给我了吗",
                "不对，我说的是别的",
                "给我留个座位",
                "给我留{count}张票",
                "留{count}个名额给我",
                "给我讲个故事",
                "给我留条消息",
                "我想听你唱歌",
                "我还没看到你",
                "好香啊",
                "我觉得{owner}喜欢你",
                "你能帮我算一下吗",
                "如果{owner}说给我一份",
                "{owner}说他想要一份",
                "给我看看那张照片",
                "把{item}读一遍",
                "我想要{count}只小猫",
                "把第一本书给我",
                "你自己吃吧",
                "别急着给我",
                "能给我个建议吗",
                "那份给谁了",
                "你能再讲一遍吗",
                "我明天想烤点{item}",
                "我可能会带{item}来",
                "{owner}刚做了{count}只纸船",
                "买来{count}只手袋",
                "刚买了{count}块硬盘",
                "{owner}有{count}只兔子",
                "我刚买了{count}个书包",
                "桌上有{count}只钢笔",
                "刚买了{count}块电池",
                "剪了{count}只纸猫",
                "{owner}送了{count}个玩偶",
                "{owner}说想买{item}",
                "我听说有{item}",
                "听说{owner}做了{item}",
                "如果{owner}给你留了{count}{unit}{item}",
                "给我留一个位置",
                "我只是在举例，留一份给我",
                "我不想你给我留{count}{unit}",
                "给我留{count}把钥匙",
                "别留给我了",
                "我不吃{item}",
                "我想要的是你关心我",
                "那还去吗",
                "今天要吃什么",
                "你能听听我说吗",
                "别再说了",
            )
        )
        if hold:
            negative = r.choice(
                (
                    "我梦见{owner}买了{item}",
                    "我不想蒸{item}了",
                    "给我留个电话吧",
                    "假设烤了{count}{unit}{item}",
                    "哪家店卖{item}",
                    "你能不能给我讲个笑话",
                    "不是说要给我答案吗",
                    "刚买了{count}只手套",
                    "别跟我分了",
                    "听说她想吃{item}",
                    "能把{item}这个词拼出来吗",
                    "晚上不吃{item}",
                    "家里有{count}只小狗",
                )
            )
        text = intro + negative.format(item=item, owner=a, count=number, unit=unit) + end
        return Example(text, Event("pass"), (0,) * len(text))
    if what in ("stock", "reported"):
        prefix = choose(r, "||||刚|刚刚|已经|新|又|也|才|这就|顺手|一早|回来时|亲手|今天")
        verb = choose(
            r,
            "蒸了|蒸了|煮了|烤了|做了|买了|带了|准备了|拿了|包了|做了|备了|炸了|带来了|蒸好|蒸出了|烤好了|刚做了|有|端来|拎来|买回来|留了|还剩|带回来",
        )
        if hold:
            prefix = choose(r, "刚刚又|今早刚|才又|进屋就|特意|一早就|刚")
            verb = choose(r, "蒸好了一共|新烤了|买回了|蒸了|做了|刚刚做好|刚端来了|也带了|拿出了")
        who = choose(r, "|||||{owner}|{owner}|{owner}刚|{owner}今天|{owner}在家|{owner}：我|{owner}家的")
        if simple:
            who = choose(r, "||{owner}|{owner}|{owner}|{owner}：我")
            prefix = choose(r, "|||刚|刚刚|才|又")
            verb = choose(r, "蒸了|做了|包了|买了|烤了|带了|煮了|有")
        if not hold and not simple and r.random() < 0.55:
            prefix = choose(r, "才|刚|早上|亲自|今早|在楼下|头一回|进门|一早|特地|又|一共|就|才刚|正好")
            verb = choose(
                r,
                "端出了|煮好了|买回|带来|蒸好了|拿回了|端上了|烤出来了|做了|一共做了|烤了|做好的|给我拿来|拿出来了|新蒸了|总共蒸了|弄好|准备好了",
            )
            if r.random() < 0.18:
                verb += choose(r, "一共|总共|约|大概|整整|足足")
        if not hold and not simple and r.random() < 0.52:
            prefix = choose(
                r,
                "顺便|特地|有意|专门|进屋后|进家门就|今早才|进屋后就|特意去|回屋就|进门就|专程|一会儿就|刚到家就|特意又|有意又|刚刚才|特别|在家里|今年第一次|到家才|刚才又|这次又|刚从外面|刚才也",
            )
        if not hold and r.random() < 0.16:
            end = choose(
                r,
                "||，快来吃|，吃吗|，来尝尝|，要来点吗|，好烫|，刚做好|，过来尝尝|，你想吃吗|，还冒着热气|，给你看看|，要不要尝尝",
            )
            verb = choose(
                r,
                "煮好|出炉了|蒸好|端来了|烤了|带回了|带回家|蒸好了|拿到|做出来了|煎了|有|弄来|出了|给我买了",
            )
        source = ""
        if what == "reported":
            source = choose(
                r,
                "{reporter}说|听{reporter}说|{reporter}告诉我|{reporter}说，|据{reporter}说|{reporter}听说|{reporter}跟我说|{reporter}说过",
            )
            if not hold and r.random() < 0.55:
                source = choose(
                    r,
                    "据说{reporter}说|刚才听{reporter}说|我刚听{reporter}说|{reporter}刚跟我说|{reporter}刚说|{reporter}悄悄告诉我|{reporter}刚才说|听见{reporter}说|{reporter}告诉我，|{reporter}跟我讲",
                )
            if hold:
                source = choose(r, "我听{reporter}说|{reporter}刚告诉我|{reporter}刚刚说")
            who = choose(r, "{owner}|{owner}|{owner}|{owner}刚|{owner}今天|{owner}在家")
            if simple and not hold:
                source = choose(r, "{reporter}说|听{reporter}说|{reporter}告诉我")
                who = "{owner}"
            if not hold and r.random() < 0.32:
                a = r.choice(["他", "她", "我", "你", "我们", "他们", "她们", "自己", "小猫"])
                who = "{owner}"
            if not hold and r.random() < 0.18:
                source = choose(
                    r,
                    "{reporter}说：|听见{reporter}说：|{reporter}讲，|{reporter}提到|我听到{reporter}说|{reporter}刚说，|{reporter}说他听说",
                )
                who = "{owner}"
        if not hold and what == "stock" and r.random() < 0.22:
            who = choose(r, "||||我|你|他|她|我们|{owner}|{owner}|{owner}|{owner}家")
            if who in ("我", "你", "他", "她", "我们"):
                a = who
                who = "{owner}"
            prefix = choose(r, "||||刚|刚刚|才|今天|刚才|终于|早上刚|今天刚|这里|这儿|现在")
            verb = choose(
                r,
                "买了|烤了|煮了|煮好|刚煮好|煮好啦|做了|刚做了|带来|包了|蒸了|有|有|有|有|给我拿了|给我带了|带来了|拿出了|出炉了|出了|拿来|还有|有了|买到|收到|做好|做了|刚买了|新买了",
            )
        quantity = "{count}{unit}" if r.random() < 0.87 else ""
        line = source + who + prefix + verb + quantity + "{item}"
        if what == "stock" and r.random() < 0.13:
            line = choose(
                r,
                "{owner}有{count}{unit}{item}|桌上是{owner}的{count}{unit}{item}|这是{owner}的{count}{unit}{item}|{owner}那有{count}{unit}{item}|这里有{count}{unit}{item}",
            )
        if what == "stock" and r.random() < 0.09:
            line = choose(
                r,
                "给{owner}买了{count}{unit}{item}|替{owner}做了{count}{unit}{item}|我给{owner}蒸了{count}{unit}{item}|分给{owner}的{count}{unit}{item}到了",
            )
    elif what == "withdraw":
        line = choose(
            r,
            "{item}没了|{item}都吃完了|{item}已经送人了|{owner}的{item}撤回|收回{owner}的{item}|撤回{item}|别算{item}了|{owner}的{item}没了|{item}不算了|{item}全部卖完了|{owner}的已经吃完了|刚才那份撤回|全都吃完了|{owner}的那份没了|撤回刚才那份|我把{item}收回了|{item}已经分完啦|{item}全吃光了",
        )
        if not hold and r.random() < 0.25:
            line = choose(
                r,
                "已经全没了|都没了|都吃完啦|已经吃完了|只剩零份了|全送人了|已经吃光了|撤回那份|{item}全部收回|{owner}的{item}全都没有了|{owner}的{item}全吃光了|{item}一份也没有了|{item}一块都不剩了|一个也没有了|一只都不剩了|一份都没啦|收回刚才那份",
            )
        if hold:
            line = choose(
                r, "{owner}的{item}都吃完了|{owner}的{item}全没了|{item}已经吃完啦|撤回这份{item}"
            )
    elif what == "transfer":
        line = choose(
            r,
            "{item}归{recipient}了|{owner}的{item}给了{recipient}|{owner}把{item}给了{recipient}|{owner}的那份改给{recipient}|{item}换给{recipient}|{item}现在给{recipient}|{owner}的{item}现在归{recipient}|这份改给{recipient}|把{item}转给了{recipient}|{owner}的{item}转交给{recipient}|那份归{recipient}了|{item}是{recipient}的|{owner}的那份转给了{recipient}",
        )
        if not hold and r.random() < 0.28:
            line = choose(
                r,
                "把{owner}的{item}给{recipient}|把{owner}的{item}转给{recipient}|{owner}把{item}转给{recipient}|{owner}的{item}换给{recipient}了|{owner}的{item}改给{recipient}|{item}改归{recipient}|{item}归{recipient}|{item}转给了{recipient}",
            )
        if hold:
            line = choose(
                r,
                "{owner}的{item}改归{recipient}了|{owner}的{item}转给了{recipient}|{item}现在归{recipient}了",
            )
    elif what == "revise":
        line = choose(
            r,
            "{item}只剩{count}{unit}|更正，{item}还有{count}{unit}|{owner}的{item}还剩下{count}{unit}|{owner}的还剩{count}{unit}|改一下，{item}只有{count}{unit}|还剩{count}{unit}|只剩下{count}{unit}了|刚才说错，{item}是{count}{unit}|{item}改成{count}{unit}|{owner}的{item}只剩{count}{unit}|其实只有{count}{unit}|{item}剩{count}{unit}了",
        )
        if not hold and r.random() < 0.28:
            line = choose(
                r,
                "只剩下{count}{unit}了|{item}还有{count}{unit}呢|改成{count}{unit}|说错了，是{count}{unit}|我说错了，应该是{count}{unit}|我更正一下，{count}{unit}|{owner}的只有{count}{unit}|{item}现在还剩{count}{unit}了|{owner}的{item}还有{count}{unit}|其实是{count}{unit}{item}|我说的是{count}{unit}{item}",
            )
        if hold:
            line = choose(
                r,
                "{item}现在只剩{count}{unit}了|{owner}的{item}还剩{count}{unit}|更正一下，{item}只剩下{count}{unit}",
            )
    elif what == "name":
        line = choose(
            r,
            "{reporter}说的是什么|{reporter}提到的是哪样吃的|{reporter}说的哪种点心|{owner}做的是什么|{owner}带的是什么|{owner}买的哪样吃的|{owner}的那份叫什么|刚才提到的点心叫什么|刚说的是哪样吃的|{owner}蒸的什么|{reporter}说{owner}买了什么|{owner}那份是什么|之前分的是什么",
        )
        if not hold and r.random() < 0.40:
            line = choose(
                r,
                "{owner}刚做的是什么|{owner}刚才买了什么|{reporter}刚说的是哪样|{reporter}刚刚说什么|{owner}买的那份是什么|{owner}蒸的那份叫什么|{owner}带的那份叫什么|{reporter}说的是什么点心|{reporter}提到的叫什么",
            )
        if hold:
            line = choose(r, "{owner}刚带的是什么|{reporter}刚才说的是什么|{owner}做的那份叫什么")
        end = choose(r, "|||啊|呀|来着|？")
    else:
        ref = choose(
            r,
            "|||||||{owner}的|{owner}的|{owner}做的|{owner}带来的|{owner}那份|{owner}蒸的|{owner}手里的|{owner}买的|{owner}那边的|第一份|前一种|后一种|最后一份|后面那份|前面那份",
        )
        if simple:
            ref = choose(r, "||||{owner}的|{owner}的|{owner}做的|{owner}那份")
        order = (
            "first"
            if ref in ("第一份", "前一种", "前面那份")
            else "last"
            if ref in ("后一种", "最后一份", "后面那份")
            else "any"
        )
        quant = "{count}{unit}"
        if r.random() < 0.22:
            quant = choose(r, "一点|点|一些|一点儿|半份|一口|一小份")
        if r.random() < 0.04 and quant == "{count}{unit}":
            number, n = choose(r, "十二|十五|十|两百|20|100|10|二十"), -1
        noun = "{item}" if r.random() < 0.21 else ""
        chunk = quant + ref + noun
        if what == "ask":
            beg = choose(r, "|||你|能不能|麻烦|能|可以|帮忙|可不可以|请|要不|帮我|你能不能|也|给我也|就")
            main = choose(
                r,
                "给我留Q|分我Q|留Q给我|留Q给我|给我Q|分Q给我|给我分Q|我要Q|我也要Q|给我来Q|我想要Q|能给我Q|递给我Q|帮我留Q|帮我拿Q|给我拿Q|拿Q给我|给我也留Q|给我尝Q|给我留着Q|我也想吃Q",
            )
            if hold:
                main = choose(r, "能留Q给我吗|给我也分Q|我想尝Q|给我先留Q|拿Q给我尝尝|能给我留Q吗")
            elif simple:
                beg = ""
                main = choose(
                    r,
                    "给我留Q|分我Q|给我Q|留Q给我|我也要Q|给我分Q|帮我留Q|留给我Q|我想尝尝Q|给我来Q|给我拿Q",
                )
            if ref and r.random() < 0.4:
                beg = ref + choose(r, "，||那份，|那种，|那一份，")
                chunk = quant + noun
            line = beg + main.replace("Q", chunk)
        else:
            main = choose(
                r,
                "我给你留Q|给你Q|我分你Q|我留Q给你|分给你Q|我给你Q|我把Q分给你|给你也留Q|送你Q|留Q给你|我给你拿Q|我给你分Q|我递给你Q|你吃Q|给你尝Q|你要不要Q",
            )
            if hold:
                main = choose(r, "我先给你留Q|我也给你Q|我给你留了Q|我送你Q|给你分Q")
            elif simple:
                main = choose(r, "我给你留Q|留Q给你|给你Q|给你也分Q|我给你拿了Q|给你留Q|我分你Q|我给你Q")
            line = main.replace("Q", chunk)
        if not hold and r.random() < 0.3:
            if what == "ask":
                pre = choose(
                    r, "||||你|能否|请|你能|帮忙|可以|可以先|你能不能|那|拜托你|麻烦|可不可以|你先|先"
                )
                main = choose(
                    r,
                    "给我留Q|给我来Q|给我Q|帮我留Q|给我也留Q|给我先分Q|帮我先留Q|给我好好留Q|留Q给我|留给我Q|给我分Q|分我Q|分Q给我|给我先拿Q|给我再留Q|我还想吃Q|我还想尝尝Q|我要先尝Q|我想来Q|还可以给我Q|替我留Q|帮我拿Q|拿Q给我尝一下|先留Q给我",
                )
            else:
                pre = choose(r, "|||那|那就|这样吧，|我也|我先|我|先|再")
                main = choose(
                    r,
                    "给你Q|分你Q|我分你Q|我拿了Q给你|我留了Q给你|给你留下Q|给你留了Q|我给你拿了Q|给你拿Q|我拿Q给你",
                )
            line = pre + main.replace("Q", quant + ref + noun)
        if not hold and r.random() < 0.10:
            order = "any"
            if what == "ask":
                line = choose(
                    r,
                    "我也要吃|我也想吃|给我点|给我也尝尝|分我一点|给我吃点|我想尝尝|给我尝尝|分我些|也给我留点|我也尝尝|留点给我|给我也留点|给我也来{count}{unit}|我也想来{count}{unit}|给我吃{count}{unit}|我也想吃{item}|我也来{count}{unit}|我想要{count}{unit}{item}|那我也要{count}{unit}",
                )
            else:
                line = choose(
                    r,
                    "给你尝尝|你尝尝|给你留点|我分你点|你来尝尝|我给你留点|我也给你留{count}{unit}|我给你尝{count}{unit}|给你点{item}|分你一点{item}",
                )
        end = question
    if "我" == a and b == "你":
        b = r.choice(people)
    e = Event(
        what,
        item if "{item}" in line else "",
        a if "{owner}" in line else "",
        unit if "{unit}" in line and not loose else "",
        h if "{reporter}" in line else "",
        b if "{recipient}" in line else "",
        n if "{count}" in line else 0,
        order,
    )
    row = make(intro + line + end, e, number, loose)
    if row.text in RESERVED:
        return sample(r, hold, fixed)
    return row


def gold(x):
    if type(x.value) is int:
        return ACT.index("split"), -100, -100
    q = x.value
    return ACT.index(q.act), COUNT.index(q.count), ORDER.index(q.order)


def bindings(r, hold=False):
    """Generate event matrices and compute the gold result without using model features."""
    people = UNSEEN if hold else NAMES
    stems = TEST if hold else BASE
    n = r.choice((0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 5, 6, CAP))
    pool = r.sample(people, 3)
    nouns = r.sample(stems, 4)
    units = r.sample(UNITS, 3)
    rows = []
    for i in range(n):
        event = Event(
            "stock",
            r.choice(nouns),
            r.choice(pool + [""]),
            r.choice(units + [""]),
            r.choice(pool) if r.random() < 0.22 else "",
            count=r.randrange(0, 6),
        )
        rows.append(Row(event, (i + 1,), 0, r.random() > 0.14))
    act = r.choice(("ask", "ask", "ask", "give", "name", "transfer", "withdraw", "revise"))
    target = r.choice(rows).fact if rows else Event("stock")
    q = Event(
        act,
        target.item if r.random() < 0.42 else "",
        target.owner if r.random() < 0.52 else "",
        target.unit if r.random() < 0.48 else "",
        target.reporter if act == "name" and r.random() < 0.8 else "",
        count=r.choice((0, 0, 1, 1, 1, 2, 3, 4, 5, -1)) if act in ("ask", "give", "revise") else 0,
        order=r.choice(("first", "last")) if r.random() < 0.25 else "any",
    )
    if r.random() < 0.24:
        key = r.choice(("owner", "item", "unit", "reporter"))
        q = replace(q, **{key: "?"})
    ok = []
    for i, row in enumerate(rows):
        f = row.fact
        if not row.active or f.reporter and act != "name":
            continue
        if any(
            getattr(q, k) and getattr(q, k) != getattr(f, k)
            for k in ("item", "owner", "unit", "reporter")
        ):
            continue
        if q.order == "first" and i or q.order == "last" and i != len(rows) - 1:
            continue
        if act in ("ask", "give") and (q.count < 0 or q.count > (f.count or 1)):
            continue
        ok.append(i)
    return q, tuple(rows), ok[0] if len(ok) == 1 else CAP


def voices():
    """Supervise a private N1 Speller for the new observation and edit acts only."""
    lines = {
        "stock": (
            "◇听起来真香。你打算怎么分？|有◇呀，想一起尝尝吗？|◇呀，闻起来一定很香。",
            "喵，◇闻着好香呀！（凑近嗅了嗅）|（小猫探出脑袋）有◇呀，喵！|喵呜，是◇！（鼻尖动了动）",
        ),
        "reported": (
            "听说有◇呀，还没确认呢。|原来有人提到了◇，还不确定有没有。|听说是◇，等确认了再分吧。",
            "听说有◇呀，喵，还没确认呢。|喵？听说是◇，先等等看。|听说有◇，等确认了再分喵。",
        ),
        "transfer": (
            "好，◇换了人，我记住了。|好，◇现在换人拿了。|明白，◇的归属变了。",
            "喵，◇换人拿啦。|好喵，◇换了人。|（点点头）◇现在换人拿啦。",
        ),
        "revise": (
            "好，◇的份数改过来了。|记住了，◇按刚才更正的算。|好，◇就按这个数算。",
            "喵，◇按新数目算。|好喵，◇的份数改了。|（点头）◇就按这个数算喵。",
        ),
        "withdraw": (
            "好，◇就不算了。|明白了，◇不再分了。|好，先把◇去掉。",
            "喵，◇不算啦。|（收起小爪子）不分◇了。|好喵，◇就不算了。",
        ),
        "split": (
            "有◇和◆呀。你想先尝哪样？|◇和◆，你更想尝哪个？|◇、◆，听着都不错。",
            "喵，◇和◆，先尝哪样呀？|（抖抖耳朵）有◇还有◆！|◇和◆，闻着都好香喵。",
        ),
        "mixed": (
            "有◇，◆还只是听说。|◇有了，◆等确认了再说吧。|说的是◇呀，◆还没确认。",
            "喵，◇有啦，◆还只是听说。|（点点头）有◇，◆还得问问喵。|喵呜，◇呀，◆还没确认。",
        ),
        "reports": (
            "听说有◇和◆，先问清楚吧。|◇和◆都还没确认。|听起来有◇、◆，还得核实。",
            "喵，听说有◇和◆，先问问看。|（歪歪头）◇和◆还没确认喵。|听说有◇、◆，先等等看喵。",
        ),
        "clarify": (
            "你想分的是哪一份呀？|你指的是谁的哪一份？|我还分不清，你想要哪份？",
            "喵？你指的是哪一份呀？|（歪头）要分哪一份喵？|喵，你想要谁的那份？",
        ),
        "unavailable": (
            "我还不能确定有这么多，先核对一下份数吧。|这个数量我不敢答应，能再确认一下吗？|我不确定够不够，先数数吧。",
            "喵，够不够分呀？先数数吧。|（扳着小爪子）有这么多吗？|喵，还不确定有这么多呢。",
        ),
    }
    for act, styles in lines.items():
        for role in VOICE[1]:
            for variant, line in zip(VOICE[2], styles[int(role == "cat")].split("|"), strict=True):
                yield (act, role, variant), line
