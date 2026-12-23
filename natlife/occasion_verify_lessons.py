"""Synthetic utterances only. No event, answer or other turn enters a sample."""

from .occasion_verify_model import ACTS, DAYS, FIELDS, FOODS, TAGS

LETTERS = "璐澄桐岚婉瑾钰南西晨晓晚风晴雨云冰雪露霜阳夏彤宁溪亭萌梅星月小荷龙霞曦宁逸岚琴斌林舟俊姣莹艺茶禾子萍春墨宸尧冬萧方珊山羽涵冰淼丽明军然月明安平芳雪城风花璇云语清熙星桃苏汀彬若茗阳松森玥亮天"
SURNAMES = "杜姚陈吴张王郑钟陆钱徐宋陶赵刘汤高凌程曹商章陈杨方顾孔林"
SITE = "水竹清石山柳源湖秋春长文梅西风雨雪晴松小江高燕夜亭北东南月星兰兴环坊南锦溪滨湾大青雨晨杏榕兰桐花槐柳木桥石桃霜枫露滩龙凉河石灯霞池桃潮海荔西"
SKY = (
    "",
    "雨天 下雨 下着雨 下了雨 下小雨 正下雨 下大雨 正在下雨 小雨 有雨 在下雨 下过雨 大雨 下雨了",
    "雪天 下雪 下着雪 下了雪 在下雪 大雪 下小雪 正在下雪 正下雪 飘雪 下雪了",
    "晴天 大晴天 晴朗 天晴 放晴 阳光明媚 晴 晴着 出太阳 出了太阳 晴空万里",
    "刮风 风很大 起风 起风了 大风 刮大风 刮着风 刮了风 有风",
    "阴天 阴沉沉的 阴着天 阴 阴沉 天阴 阴着 阴的",
    "起雾 大雾 有雾 起了雾 雾天 有大雾 雾很大 起大雾",
    "很热 热 特别热 好热 挺热 炎热 太热 酷热",
    "很冷 好冷 冷 太冷 挺冷 特别冷 冷得很 寒冷",
)
DATES = (
    "今天 今儿", "昨天 昨儿 昨日", "前天 前儿", "大前天 三天前",
    "四天前", "五天前", "六天前", "七天前 一周前",
)
TIMES = ("", "早上 上午 清晨 早晨", "中午 正午", "下午 午后", "晚上 夜里 傍晚", "半夜 深夜")
FOOD_TYPES = {
    "soup": ("汤", "汤 鸡汤 鱼汤 汤 鸭汤 牛肉汤 蛋花汤 汤 汤 肉汤 菜汤 汤"),
    "porridge": ("粥 稀饭", "粥 米粥 麦片粥 杂粮粥 粥 粥 燕麦粥"),
    "noodles": ("面 面条", "面 面 汤面 面 拌面 凉面 拉面 面 炒面"),
    "rice": ("米饭", "炒饭 米饭 饭 盖饭 煲仔饭 糯米饭 烩饭"),
    "dumpling": ("饺子 饺", "水饺 蒸饺 饺子 煎饺"),
    "bread": ("面包", "面包 吐司 可颂 面包"),
    "bun": ("包子", "包 肉包 包子 生煎包 小笼包"),
    "cake": ("蛋糕", "蛋糕 奶油蛋糕 戚风蛋糕"),
    "fruit": ("水果", "草莓 香蕉 苹果 水蜜桃 蓝莓 车厘子 樱桃 柚子 葡萄 荔枝 芒果"),
    "other": ("", "叉烧 鱼丸 凉粉 年糕 鲜虾 云吞 馄饨 蛋挞 粉丝 糕点 烤鱼 馒头 煎饼 皮蛋 糯米团 糍粑 香肠 冰粉 凉皮 米粉"),
}
INGREDIENTS = "红枣 枸杞 紫菜 冬瓜 海带 花生 菌菇 小米 红薯 菠菜 皮蛋 瘦肉 胡椒 酸辣 辣椒 鱼片 鸡蛋 鲫鱼 萝卜 鲜虾 羊肉 竹荪 浓香 海鲜 牛腩 生菜 木耳 白菜 土豆 虾仁 粟米 蛤蜊 椰子 南瓜 青菜 甜 玉米 番茄 洋葱 燕麦 莲子 紫米 红豆 山药 红烧 三鲜 杂菌 丝瓜 干贝 海苔 肉末 白果 藕片 笋干"
PAST = "那天|当时|上次|那次|那回|那顿|那一回|上回|那会儿|那天|那时候|刚才说的那次|那趟|那顿饭|那一次|那一顿|那时候|之前说的那回"


def mark(name, text):
    return chr(TAGS.index(name)) + text + chr(0)


def render(pattern, act="pass", target="none", negative=False, food="none", sky=0, day=-1, period=0):
    """Strip generator markup while retaining one supervision role per character."""
    state = mask = 0
    letters, tags = [], []
    for c in pattern:
        if ord(c) < len(TAGS):
            state = ord(c)
            if state:
                mask |= 1 << (state - 1)
        else:
            letters.append(c)
            tags.append(state)
    if act in ("block", "pass"):
        tags = [0] * len(tags)
        mask = 0
    y = (ACTS.index(act), FIELDS.index(target), int(negative), FOODS.index(food),
         sky, DAYS.index(day), period, mask)
    return "".join(letters), y, tags


def people(r):
    lead = r.choice(("阿", "小", "老", "", "", "", "", r.choice(SURNAMES), r.choice(SURNAMES)))
    body = r.choice(LETTERS)
    if not lead or r.random() < 0.28:
        body += r.choice(LETTERS) if r.random() < 0.78 else body[-1]
    if r.random() < 0.12:
        body += r.choice("老师 姐 哥 同学 阿姨 叔 师傅".split())
    return mark("person", lead + body)


def place(r):
    base = "".join(r.choices(SITE, k=r.choice((1, 2, 2, 2, 2, 2, 3))))
    return mark("place", base + r.choice(
        "园 小院 巷 巷口 苑 寨 书屋 桥 码头 镇 餐厅 亭 门 门口 渡口 台 里 路 路口 街 胡同 湖边 店 路边 酒家 食堂 市场 村 岸 塔 广场 饭店 店里 河边 湾 港 坡 角 轩 车站 茶楼".split()
    ))


def meal(r):
    kind = r.choices(tuple(FOOD_TYPES), weights=(30, 21, 11, 6, 5, 4, 5, 3, 4, 11))[0]
    general, variants = FOOD_TYPES[kind]
    broad = general and r.random() < 0.48
    if broad:
        word = r.choice(general.split())
    else:
        word = r.choice(variants.split())
        if kind not in ("other", "fruit") and (word in general.split() or r.random() < 0.69):
            word = r.choice(INGREDIENTS.split()) + word
    verb = r.choice(
        "喝 喝 喝 喝 吃 吃 尝 点 喝 喝 喝 喝".split()
        if kind in ("soup", "porridge") else "吃 吃 吃 吃 吃 吃 尝 点".split()
    )
    return mark("food", word), kind if broad else "exact", verb


def clock(r, target):
    if target == "day":
        day = r.choice([0, 1, 1, 2, 3, *range(4, 8)])
        return mark("time", r.choice(DATES[day].split())), day, 0
    if target == "period":
        period = r.randint(1, 5)
        return mark("time", r.choice(TIMES[period].split())), -1, period
    if r.random() < 0.22:
        return r.choice([
            (mark("time", name), a, b)
            for name, a, b in (("昨晚", 1, 4), ("昨夜", 1, 4), ("今早", 0, 1),
                               ("昨早", 1, 1), ("今晚", 0, 4), ("前晚", 2, 4))
        ])
    day = r.choice((-1, -1, 0, 1, 1, 1, 2, 2, 3, r.randint(4, 7)))
    period = r.choice((1, 2, 3, 4, 4, 5)) if day < 0 or r.random() < 0.42 else 0
    when = (r.choice(DATES[day].split()) if day >= 0 else "")
    when += r.choice(TIMES[period].split()) if period else ""
    return mark("time", when), day, period


def sample(r):
    def p(values):
        return r.choice(values.split("|"))

    who, where = people(r), place(r)
    dish, food, verb = meal(r)
    sky = r.choice((1, 1, 2, 3, 3, 4, 5, 6, 7, 8))
    weather = mark("weather", r.choice(SKY[sky].split()))
    eat = verb + p("|||的|了|过|的|的|了|过一次|了碗|的那碗|了点|的那份|了一碗|的一份|了份") + dish
    partner = p("和|跟|跟|同|与|和|跟") + who + p("|||一起|一块儿|一道|一同|")
    site = p("在|在|到|去|在|在|去了|在") + where
    act = r.choices(("pass", "block", "ask", "check", "claim"), weights=(20, 14, 28, 30, 8))[0]
    if act in ("pass", "block"):
        date, _, _ = clock(r, "")
        scene = r.choice((date + "我", "我" + date, "我", date + weather + "，我", "我"))
        story = scene + r.choice((partner + site, site + partner, partner, site, partner + site)) + eat
        if act == "pass":
            v = r.choice([
                story, story, story, story, story, story + "，那天" + weather,
                p("我改一下，|我补充一句，|说错了，|我记错了，|我漏说了，|更正一下，")
                + p(PAST) + r.choice(("是" + weather, "跟" + who + "一起的", "地点是" + where,
                                      "我吃的是" + dish, "我是在" + where)),
                p("我|昨天我|上周我") + partner + site + p("散步|拍了照|看书|听了歌|喝了咖啡|看了电影|骑了车|喝了茶|唱了歌"),
                p("跟谁|我和谁|我去哪|我在哪儿|谁和我一起|跟我") + p("拍照|看电影|读书|唱歌|喝茶|听歌|喝果汁|喝水|喝咖啡|喝奶茶|喝拿铁") + p("啊？|呢？|了？|来着？|的？"),
                p("平常我|每次我|我经常|我平时|平时我都") + p("去哪吃|跟谁吃|和谁一起喝") + dish + "？",
                p("想听听你的意见|计算一下这么多钱对吗|我是不是说错了|你刚才为什么这么说|我算得对吗|现在几点了|你能告诉我吗|那个人喜欢我吗|我今天有点难过|能等我一会吗|你还记得我吗|你是谁呀|你觉得我傻吗|我讲过这个吗|这是开心吗|你刚才想说什么|那天怎么了|小猫在吗|你会算数吗|你知道我是谁吗|我很惊讶|茶几上的书是谁的|这是什么|我想聊一聊|你常吃什么|多久能好|我说的对不对|有点想你了"),
            ])
            return render(v + p("|||。|！|呀|哦|。"))
        v = r.choice([
            p("她|你|他|朋友|别人|室友|同学|你们|同事|小明") + p("和谁|跟谁|在哪|到哪里|和谁一起") + eat + "？",
            p("你|他|她|阿姨|大哥") + p("昨天|那天|今天|之前") + p("是不是|是|不是") + site + eat + "吗？",
            p("我明天|若是我|要是我|假如我|我打算|我没有|我没|我不想|我准备|如果我|我想去|我下周|我不记得有没有")
            + partner + site + eat,
            p("明天我|以后我|你想|我明天要|你应该|我周末想|我从没|我没有|我没|我不该|我明天该")
            + p("跟谁|和谁|去哪里|在哪儿|和谁一起") + eat + "？",
            p("假如|如果|希望|听说明天|明天|后天|你那里|现在外面|今天这边|明天会不会|下周|窗外|你那边")
            + p("是|会|会不会|是不是|不是|要|要是") + weather + p("？|吗？|吧|了|的话呢|就好了"),
            p("你说的是|他问|她问我|听他说|在梦里|如果你问|我朋友问|重复一下|请复述|翻译这句话|猜猜你|她说的是")
            + p("那天|那时|昨天") + p("是|不是|是不是") + r.choice((who, weather, where, dish)) + "吗？",
            p("你想吃|你爱喝|哪种更好|想喝|不喜欢喝|你会做|我能不能吃|怎么做|你想尝尝|你要不要吃") + dish + "吗？",
            p("你来猜猜|她说|假如|如果|转述|我可没说过|我问别人|她跟我打听|帮我翻译|请复述") + story,
            p("我说的天气没有提到|你不要替我猜|并没有说天气|没提过天气|你为什么会觉得那天是晴天|你又记错了|我说过吗|这是谁的名字|你知道那个人是谁吗|她是不是生气了|这是谁的汤|这汤好喝吗|你为什么想知道我吃了什么|那天他在吗|我猜是晴天|我也不知道那天下没下雨|那天要下雨怎么办"),
        ])
        return render(v, "block")

    target = r.choices(("person", "place", "food", "weather", "day", "period"),
                       weights=(27, 21, 15, 27, 5, 5))[0]
    date, day, period = clock(r, target)
    if target not in ("day", "period") and r.random() > (0.32 if act == "ask" else 0.18):
        date, day, period = "", -1, 0
    if target != "weather" and r.random() > (0.14 if act == "ask" else 0.07):
        weather, sky = "", 0
    past = p(PAST)
    cue = p("||||||刚才说的|当时|还记得|你还记得|你记得|记得|你说|之前|上次|等等，|对了，|你记不记得|我想问问|咦，|我记得|我想确认一下，")
    lead = r.choice(("我", "我", "我是", "", "我", ""))
    if target != "person" and r.random() > (0.42 if act == "ask" else 0.21):
        partner = ""
    if target != "place" and r.random() > (0.39 if act == "ask" else 0.19):
        site = ""
    if target != "food" and r.random() > (0.89 if act == "ask" else 0.45):
        eat, food = "", "none"
    if target == "person":
        partner = ""
    elif target == "place":
        site = ""
    elif target == "food":
        eat = ""
    date_prefix = "" if target in ("day", "period") else date
    sky_prefix = "" if target == "weather" or not weather else weather + p("那天|的时候|那回|时|，")
    subject = r.choice((lead + date_prefix, date_prefix + lead)) if not sky_prefix else date_prefix + sky_prefix + lead
    scene = r.choice((partner + site, partner + site, site + partner)) + eat
    if act == "ask":
        ending = p("|？|？|？|啊|呢|啊？|来着|来着？|呀？|的？|呢？|了？|的呀|呢|呀")
        if target == "food":
            food = "none"
        if target == "weather":
            sky = 0
        if target in ("day", "period"):
            day, period = -1, 0
        q = p({
            "person": "跟谁|和谁|跟谁|和谁|跟谁一起|同谁|和谁一起|跟谁一块儿|跟哪位|跟什么人|和哪个人|跟哪个朋友|陪谁|跟谁一道",
            "place": "在哪里|在哪儿|在哪|去哪儿|去哪|去哪里|在哪个地方|在什么地方|在何处|在哪家店|跑到哪里|在哪边",
            "food": "我吃了什么|吃的啥|我喝的是什么|喝了什么|喝的啥|吃了什么|我点的是啥|吃的什么|我喝了啥|我吃的啥|喝的什么|我点了啥|我吃的是啥|吃的是哪道菜",
            "weather": "天气如何|是什么天气|天气怎么样|天气怎样|天气呢|啥天气|什么天气|天气是什么样的|天怎么样|天气咋样|那天气候如何|外面什么天气",
            "day": "是几天前|是哪一天|是哪天|几天前的事|是啥时候的事|是哪天的事",
            "period": "在一天里的什么时候|是哪个时段|是什么时段|大概什么时间|在什么时段",
        }[target])
        if target in ("person", "place") and eat:
            if target == "person":
                variants = [
                    subject + q + site + eat, subject + q + site + eat, subject + site + q + eat,
                    date_prefix + sky_prefix + p("跟我|和我|跟我一起|陪我|和我一起|陪着我") + site + eat + p("的是谁|的人是谁|的是哪位|的那个人是谁"),
                    subject + scene + p("时谁在我身边|那回有谁一起|的时候和谁一起|那天和谁一起|时跟谁一起|是和谁一起|是跟谁|和谁一起的"),
                    date_prefix + sky_prefix + site + dish + p("是我跟谁|是谁和我|是谁跟我一起|我和谁") + verb + "的",
                ]
            else:
                variants = [
                    subject + partner + q + eat, subject + partner + q + eat, subject + q + partner + eat,
                    subject + scene + p("的时候我在哪|的地方叫什么|时在哪儿|那回去哪了|那次在哪里|时在什么地方"),
                    date_prefix + sky_prefix + partner + dish + p("是在哪|是在哪里|我在哪儿") + verb + "的",
                ]
            pattern = r.choice(variants)
        else:
            if target == "person":
                q = p("和谁一起的|同伴是谁|跟谁一块儿|跟谁一起|同行的人是谁|谁陪我的|一起的是谁")
            if scene or date_prefix or sky_prefix:
                pattern = subject + scene + p("|||那次，|那天|的时候|那回，|那顿|的时候，|时，|，") + q
            else:
                pattern = r.choice((past, past, past, "")) + q
        return render(cue + pattern + ending, act, target, False, food, sky, day, period)

    negative = r.random() < 0.29
    is_question = act == "check"
    join = p("不是|并不是|不是|可不是") if negative else p("是|是|是|就是|是")
    if is_question and r.random() < 0.34:
        join = p("难道不是|莫非不是|不就是|不是") if negative else p("是不是|会不会是|是不是|是|真是|难道是")
    end = p("？|吗|吗？|吗？|吧？|嘛|对吗？|，是不是？|对不对？|，对吧|吧|呀？|来着？|么？|吗|是不是|没错吧？") if is_question else p("。|。||的。|呀。|呢。")
    if not scene and not date_prefix and not sky_prefix:
        subject = r.choice((past, past, past, "", "当时", past + "我", "我那次")) if is_question else past
        pre = subject
    else:
        pre = subject + scene + p("时，|那天|那回，|那次|的时候|那天，|那一回，|的那次|那顿，")
    if target == "weather":
        pattern = pre + p("|||||天气|当时|那时|外面|天气|那天|天气") + join + weather
        if r.random() < 0.27:
            pattern = pre + p("||当时|外面|天气") + (p("没有|没|不是") if negative else p("|||有|当时")) + weather
    elif target == "food":
        pattern = pre + p("我|我||") + verb + p("的|的东西|的|的那份|的|的那碗") + join + dish
        if r.random() < 0.30:
            pattern = pre + p("我||我") + join + verb + p("的|了||了碗|过|的那碗") + dish
        elif r.random() < 0.26:
            pattern = pre + p("那碗|那道菜|那顿饭|那份||") + join + dish
    elif target == "person":
        pattern = pre + p("一起的|同行的|同伴|和我一起的人|陪我的|跟我一起的|陪我的人|那个人|同伴|那位|对方|那人|同行的人|") + join + who
        if r.random() < 0.41:
            pattern = subject + p("跟我|和我一起|陪我|跟我一起|和我") + site + (eat or "去") + p("的|的人|的那个人|的") + join + who
        elif r.random() < 0.53:
            pattern = subject + join + p("跟|和|同") + who + p("一起||一块儿|一起|") + site + (eat or "去的")
    elif target == "place":
        pattern = pre + p("地方|地点|地点|那家店|去的地方|位置|那地方|") + join + where
        if r.random() < 0.54:
            pattern = subject + partner + join + p("在|去|到|在") + where + (eat or p("的|那里|去的|"))
        elif r.random() < 0.40:
            pattern = pre + join + p("在|去的|在|到") + where
    elif target == "period":
        pattern = pre + p("|时间|时段|那会儿") + join + date
    else:
        pattern = pre + p("||日期|那天") + join + date
    return render(cue + pattern + end, act, target, negative, food, sky, day, period)
