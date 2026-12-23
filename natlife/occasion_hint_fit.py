"""Train the secondary index with compositional activity cues and contrast sets.

Recipes generate actions and lexical concepts, never a stored answer,
session, test transcript or the identity of a companion to be retrieved.
"""

import json
import random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .occasion_hint import FOOD_END, GROUPS, MODES, NAME, TARGETS, HintReader
from .occasion_lessons import clock, draw, pick, sample
from .reverie import LIMIT, encode

CLASSES = (
    (
        "noodles",
        "面 面条",
        "拉面 拌面 炸酱面 汤面 炒面 凉面 泡面 刀削面 荞麦面 阳春面 鸡丝面 小面 方便面 乌冬面 意面 热干面",
    ),
    ("bread", "面包", "法棍 吐司 可颂 全麦面包 牛角包 黄油面包 菠萝包 软面包 甜面包 红豆面包"),
    ("dumpling", "饺子 饺", "蒸饺 水饺 煎饺 虾饺 肉饺子 素饺 饺子拼盘"),
    ("porridge", "粥 稀饭", "皮蛋粥 白粥 燕麦粥 甜粥 小米粥 海鲜粥 八宝粥 青菜粥"),
    ("rice", "米饭", "白米饭 卤肉饭 盖饭 炒饭 糯米饭 拌饭 鸡肉饭 咖喱饭 寿司饭 蛋包饭"),
    (
        "fruit",
        "水果",
        "苹果 香蕉 鲜枣 芒果 西瓜 猕猴桃 猫山王 凤梨 葡萄 梨 草莓 桃子 橘子 柚子 火龙果 蓝莓 菠萝 李子 橙子",
    ),
    ("soup", "汤", "豆腐汤 排骨汤 鸭汤 菜汤 鱼汤 羊肉汤 肉汤 菌菇汤"),
    ("bun", "包子", "肉包 生煎包 包子拼盘 鲜肉包子 菜包 小笼包 蒸包 大肉包"),
    ("cake", "蛋糕", "芝士蛋糕 小蛋糕 巧克力蛋糕 水果蛋糕 乳酪蛋糕 奶油蛋糕 戚风蛋糕"),
    (
        "coffee",
        "喝咖啡 品咖啡 饮咖啡",
        "喝拿铁 喝美式 喝卡布奇诺 喝摩卡 喝浓缩 喝冷萃 喝冰咖啡 喝热咖啡 喝冰美式 喝生椰拿铁 喝焦糖玛奇朵 喝黑咖啡",
    ),
    (
        "tea",
        "喝茶 品茶 饮茶",
        "喝花茶 喝绿茶 喝红茶 喝乌龙茶 喝茶水 喝白茶 喝茉莉花茶 喝普洱 喝龙井 喝铁观音 喝冰茶",
    ),
    ("milk_tea", "喝奶茶", "喝珍珠奶茶 喝芋泥奶茶 喝椰果奶茶 喝布丁奶茶 喝红豆奶茶 喝鲜奶茶 喝芋圆奶茶"),
    (
        "music",
        "听歌 听音乐 听曲子 听歌曲 听曲",
        "听民谣 听摇滚 听流行歌 听古典乐 听老歌 听新歌 听情歌 听钢琴曲 听小提琴曲 听儿歌 听轻音乐",
    ),
    ("sing", "唱歌 唱曲 唱歌儿 唱歌曲", "唱儿歌 唱流行歌 唱老歌 唱民谣 唱山歌 唱校歌 唱新歌 唱摇滚"),
    (
        "read",
        "读书 看书 阅读",
        "读小说 看小说 看漫画 看课本 读散文 读诗集 读漫画 看童话 看散文 看绘本 读童话 读绘本 读传记",
    ),
    (
        "movies",
        "看电影 看影片 观影 看影片",
        "看喜剧片 看动作片 看科幻片 看新电影 看老电影 看爱情片 看恐怖片 看动画电影 看纪录片",
    ),
    ("walk", "散步 遛弯 遛弯儿 散心 走路 漫步 溜达", "散晚步 散早步 走山路 走夜路"),
    ("ride", "骑车 骑单车 骑自行车 骑行", "骑山地车 骑公路车 骑共享单车 骑折叠车"),
    (
        "photo",
        "拍照 摄影 照相 拍照片",
        "拍风景 拍合照 拍人像 拍鸟 拍全家福 拍花 拍夜景 拍日出 拍日落 拍相片",
    ),
    ("swim", "游泳 游水", "游蛙泳 游自由泳 游蝶泳 游仰泳 游冬泳"),
    ("hike", "爬山 登山", "爬雪山 爬泰山 爬黄山 登高山 爬大山 登华山"),
    ("ball", "打球 玩球", "打羽毛球 打篮球 打网球 打排球 打乒乓球 打桌球 踢足球 踢球"),
)
assert tuple(x[0] for x in CLASSES) == GROUPS[1:]
GARNISH = "黄瓜 西葫芦 茄子 肉片 香辣 麻辣 牛肉 海鲜 鲜虾 羊肉 酸辣 豆角 豌豆 猪肉 鸡蛋 红豆 青菜 紫薯 辣椒 鸡肉 排骨 土豆 菌菇 番茄 鲜肉 肉丝 菠菜 竹笋 干拌 海带 萝卜 鸭肉 生菜 黑椒 清汤 胡椒".split()
OTHERS = "吃饭 午饭 早饭 饭团 米粉 蒸蛋 面筋 面饼 洗脸 互相见面 见面 和面 喝水 买咖啡 买面包 煮面 唱戏 听演讲 听故事 听讲座 听见声音 喝果汁 买书 去书店 开会 看海 逛街 打电话 吃东西 泡茶 做面包 送书 踢毽子 拍电影 拍视频 修车 养鱼 玩游戏 骑马 买茶 打字 聊天 玩手机 做饭 画画 作业 上午 拍摄电影 咖啡店 主食 稀奇 小吃 看比赛 做蛋糕 看球 买水果 学唱歌".split()


def tagged(s):
    return "<" + s + ">"


def form(r, k, general):
    name, sets, specifics = CLASSES[k - 1]
    food = k < FOOD_END
    value = r.choice((sets if general else specifics).split())
    if (
        not general
        and name in ("noodles", "soup", "dumpling", "rice", "bun", "porridge")
        and r.random() < 0.63
    ):
        value = r.choice(GARNISH) + r.choice(specifics.split()[:5] + [sets.split()[0]] * 3)
    if food:
        return value, pick(r, "吃|吃|吃|吃|点|尝|吃|吃|点") + pick(
            r, "||的|了|了|的|过|了份|过一次|了一碗|了些|上一回|了点|的一份|了一份|的那份|的那碗"
        ) + tagged(value)
    cut = 2 if value.startswith("阅读") else 1
    mid = (
        pick(r, "||||||了|的|过|了|的|过一次|了会儿|了一次|了一下|的那次|了点")
        if len(value) > cut
        else ""
    )
    if value.startswith("喝") and r.random() < 0.4:
        mid = pick(r, "了杯|过一杯|的那杯|了点|了一杯|的那杯|了两杯|了一口")
    return value, tagged(value[:cut]) + mid + tagged(value[cut:])


def case(r):
    def p(s):
        return pick(r, s)

    k = r.randint(1, len(CLASSES))
    general = r.random() < 0.56
    value, phrase = form(r, k, general)
    x = r.random()
    if x < 0.15:
        if k in (10, 11, 12) and r.random() < 0.35:
            value = p("|杯|一杯") + value[1:]
        return tagged(value), "value", k, "none"
    day = clock(r, r.choice([-1, -1, -1, 0, 1, 2, 3, 6]), r.randrange(5)) if r.random() < 0.50 else ""
    who, where = draw(r, "person"), draw(r, "place")
    start = p(
        "||||||我记得，|对了|刚才说的|那回|之前|那个，|我忘了，|那时|上回|当时|那天|你还记不记得|你记得|还记得|你说|告诉我|对啦，|想知道|可不可以告诉我"
    )
    end = p("|||？|？|啊|吗|呀|来着|啊？|嘛？|啦|了|来着？|呢？|的|的呀|呀？|？")
    subj = p("我|我|我|我是|我|我|我|当时|是|")
    prefix = start + r.choice((day + subj, subj + day))
    partner = p("|||跟|和|同")
    partner = partner + who if partner else ""
    loc = p("||||去|在|在")
    loc = loc + where if loc else ""
    if x < 0.35:
        if r.random() < 0.60:
            return (
                r.choice(("我" + day, day + "我")) + partner + loc + phrase + p("||。|呀|呢|了|！"),
                "record",
                k,
                "none",
            )
        return (
            "我" + loc + p("准备|不想|打算|想|没有|没去|下周再|没|不爱|经常|不常") + phrase,
            "pass",
            0,
            "none",
        )
    target = r.choices(TARGETS[1:], weights=[45, 34, 8, 5, 4, 4])[0]
    if target == "person":
        ask = p(
            "跟谁|和谁|跟谁|同谁|跟哪个人|和哪个人|跟哪个朋友|和谁一起|跟谁一起|跟谁一块儿|和谁一同|约谁|约了谁|跟哪位|跟什么人|跟谁一道|约的谁"
        )
        s = r.choice(
            [prefix + ask + loc + phrase] * 4
            + [
                prefix + loc + ask + phrase,
                start
                + day
                + p("和我|跟我|陪我|同我|跟我一起|和我一起|陪着我")
                + loc
                + phrase
                + p("的人是谁|的是谁|的哪个人|的是谁啊|的那个人是谁"),
                start
                + day
                + "我"
                + loc
                + phrase
                + p("时跟谁一起|那回还有谁|时是跟谁|时身边有谁|的时候和谁在一起"),
            ]
        )
    elif target == "place":
        ask = p(
            "在哪|在哪儿|去哪|在哪里|去哪儿|去哪里|在哪个地方|在何处|在哪家店|在什么地方|到哪儿|跑哪儿|去哪家|到哪里|在哪边"
        )
        s = r.choice(
            [prefix + partner + ask + phrase] * 4
            + [
                start
                + day
                + partner
                + phrase
                + p("的时候我在哪|那次是在哪里|那回我在哪儿|那天我去了哪|的地方叫什么|是在什么地方")
            ]
        )
    else:
        ask = p(
            dict(
                day="那次是哪一天|是几天前|是哪天|那天是哪天",
                period="是什么时段|是早上还是晚上|是上午还是下午",
                feeling="那天我心情怎么样|时我是什么心情",
                weather="那回天气怎么样|那次是什么天气",
            )[target]
        )
        s = prefix + partner + loc + phrase + ask
    if x < 0.53:
        obj = r.choice(OTHERS)
        if r.random() < 0.38:
            return obj, "pass", 0, "none"
        return (
            r.choice(
                (
                    s.replace(phrase, obj),
                    s.replace("我", p("你|他|她|小王|舅舅|同学|小强|老师|朋友"))
                    .replace("<", "")
                    .replace(">", "")
                    if "我" in s
                    else "我明天要去" + obj,
                    p(
                        "你想跟谁|我明天要跟谁|我应该在哪儿|你和谁|明天要在哪|你要去哪|你最爱去哪里|我不能跟谁|我明天去哪儿|你去哪里|谁没去|我没跟谁|我没有在哪儿|建议我去哪|我经常去哪|我想和谁|如果我跟谁|你喜欢在哪"
                    )
                    + value,
                )
            )
            + end,
            "pass",
            0,
            "none",
        )
    return s + end, "general" if general else "specific", k, target


def batches(seed, count):
    rng = random.Random(seed)
    data = {}
    for _ in range(count):
        pattern, mode, k, target = case(rng)
        on = False
        line = ""
        tags = []
        for c in pattern:
            if c in "<>":
                on = c == "<"
            else:
                line += c
                tags.append(int(on))
        if len(line) <= LIMIT:
            data[line] = (
                MODES.index(mode),
                k,
                TARGETS.index(target),
                tags + [-100] * (LIMIT - len(tags)),
            )
    for _ in range(count // 10):
        line, (a, *_), _ = sample(rng)
        if a == 0 and len(line) <= LIMIT:
            data.setdefault(line, (0, 0, 0, [0] * len(line) + [-100] * (LIMIT - len(line))))
    rows = list(data.items())
    rng.shuffle(rows)
    x = encode([s for s, _ in rows])
    y = torch.tensor([a[:3] for _, a in rows])
    m = torch.tensor([a[3] for _, a in rows])
    return x, y, m


def fit(seed=930752, steps=3800, count=153000, version=NAME):
    path = ROOT / "adapters" / (version + ".pt")
    out = ROOT / "results" / ("train_" + version + ".json")
    if path.exists() or out.exists():
        raise FileExistsError(path)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    x, y, mask = batches(seed, count)
    size = 4096
    print(len(y), flush=True)
    net = HintReader()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0032)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00018)
    stats = []
    for i in range(1, steps + 1):
        idx = torch.randint(size, len(y), (96,))
        *labels, tags = net(x[idx])
        loss = sum(
            F.cross_entropy(logits, y[idx, j]) for j, logits in enumerate(labels)
        ) + 3.0 * F.cross_entropy(tags, mask[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        schedule.step()
        if i % 400 == 0 or i == steps:
            with torch.inference_mode():
                pred = [net.eval()(v) for v in x[:size].split(256)]
                *scores, sub = [torch.cat(t) for t in zip(*pred, strict=True)]
                exact = (sub.argmax(1).eq(mask[:size]) | mask[:size].eq(-100)).all(1)
                right = torch.stack(
                    [f.argmax(1).eq(y[:size, j]) for j, f in enumerate(scores)] + [exact], 1
                )
                row = dict(step=i, hits=right.sum(0).tolist(), joint=int(right.all(1).sum()))
                stats.append(row)
                print(row, flush=True)
                net.train()
    with path.open("xb") as f:
        torch.save(dict(model=net.state_dict(), schema=(MODES, GROUPS, TARGETS)), f)
    info = dict(
        seed=seed,
        training=len(x) - size,
        validation=size,
        parameters=sum(v.numel() for v in net.parameters()),
        stats=stats,
        sha256=digest(path),
        sources={
            z: digest(ROOT / z)
            for z in ("occasion_hint.py", "occasion_hint_fit.py", "occasion_lessons.py", "reverie.py")
        },
    )
    out.write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    fit()
