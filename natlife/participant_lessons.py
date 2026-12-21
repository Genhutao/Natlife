"""Who did what for whom, with exact source offsets and speaker perspective.

Only the question and user turns are inference inputs. A sender is the person
providing the gift, loan or information, even when the recipient is the
grammatical subject. For safekeeping it is the person entrusting the object.
"""

from dataclasses import dataclass
from random import Random

from .fact_exercises import Exercise
from .timeline import symbols


@dataclass(frozen=True)
class Participant(Exercise):
    answer_as: str


@dataclass(frozen=True)
class _Relation:
    domain: str
    objects: tuple[str, ...]
    facts: tuple[str, ...]
    sender: tuple[str, ...]
    receiver: tuple[str, ...]
    item: tuple[str, ...]


def _words(text):
    return tuple(text.split())


# Each mention of a participant is relative to the person speaking to the model.
# s = sender, r = receiver, o = object. No switches to a quoted speaker.
_RELATIONS = (
    _Relation(
        "gift",
        _words(
            "围巾 钥匙扣 明信片 插画集 水晶球 手账本 桌历 帆布袋 手链 木雕 水杯 抱枕 相框 纸灯 笔袋 书签 胸针 小夜灯 香包 口琴 发夹 折扇 毛绒玩偶"
        ),
        (
            "{s}送了{r}一份礼物，是{o}",
            "{r}收到的{o}是{s}送的",
            "{s}准备了{o}，已经送给{r}了",
            "{o}是{s}给{r}挑的礼物",
            "{s}把{o}当礼物送给了{r}",
            "{r}从{s}那里收到了{o}",
            "{s}给{r}的礼物是{o}",
            "{o}嘛，送礼的是{s}，收礼的是{r}",
            "{r}有份来自{s}的礼物，拆开是{o}",
            "{s}挑中的是{o}，送给了{r}",
        ),
        (
            "谁把{o}当礼物送给了{r}",
            "{r}收下的{o}是谁送的",
            "给{r}挑{o}做礼物的是哪位",
            "{o}是从谁那里送到{r}手上的",
            "说到{r}的{o}，送礼人叫什么",
            "{r}那份{o}是收了谁的礼物",
        ),
        (
            "{s}把{o}送给谁啦",
            "哪位收到了{s}送的{o}",
            "{o}是{s}给谁挑的礼物",
            "说到{s}送出的{o}，收礼人是谁",
            "谁从{s}那儿收到过{o}",
            "{s}选了{o}，这份礼物最后给了谁",
        ),
        (
            "{s}送给{r}的是什么礼物",
            "{r}收到{s}送的什么了",
            "给{r}那份礼物，{s}挑了什么",
            "{s}为{r}准备的礼物是哪样",
            "{r}从{s}那儿收下了什么",
            "礼物从{s}手里到了{r}手里，具体是什么",
        ),
    ),
    _Relation(
        "custody",
        _words(
            "门卡 雨伞 画筒 背包 滑板 头盔 票根 车钥匙 保温壶 眼镜盒 耳机 照相机 充电宝 望远镜 外套 文件袋 手提箱 网球拍 笛子 手表 围裙 帽子 夹克"
        ),
        (
            "{s}请{r}帮着保管{o}",
            "{r}替{s}收着{o}",
            "{o}由{r}保管，是{s}托付的",
            "{s}把{o}交给{r}看着",
            "{s}的{o}暂时放在{r}那儿保管",
            "{o}就放在{r}手里了，帮{s}收着的",
            "{r}帮{s}看管的是{o}",
            "{s}托{r}照看一下{o}",
            "{r}接下了{s}寄放的{o}",
        ),
        (
            "{r}替谁保管{o}",
            "{o}是谁寄放在{r}那里的",
            "谁把自己的{o}交给了{r}看管",
            "让{r}收好{o}的那个人是谁",
            "{r}拿着的{o}原本是哪个人托付的",
            "谁请{r}帮忙照看{o}",
        ),
        (
            "谁帮{s}收着{o}",
            "{s}让谁代管{o}",
            "{s}把{o}托付给了哪一位",
            "说起{s}寄存的{o}，现在谁看着",
            "替{s}保管{o}的人是谁",
            "{s}的{o}暂放在谁那里",
        ),
        (
            "{s}具体让{r}看着什么",
            "{r}帮{s}保管的是哪样东西",
            "寄放在{r}那儿的东西，哪样是{s}托付的",
            "{s}把什么交到{r}手里保管了",
            "替{s}收东西的{r}拿到的是什么",
            "{r}替{s}收着什么来着",
        ),
    ),
    _Relation(
        "forward",
        _words(
            "请柬 发票 讲义 门票 信封 贺卡 图纸 地图 入场券 节目单 书稿 纪念册 乐谱 成绩单 报名表 海报 参赛证 合影 样刊 通知单 试卷 名片 资料袋"
        ),
        (
            "{s}托人把{o}转交给了{r}",
            "{r}收到了{s}捎来的{o}",
            "{s}给{r}捎了一份{o}",
            "{o}是从{s}那儿转到{r}手里的",
            "{s}托同事给{r}带了{o}",
            "{r}拿到的{o}是{s}托人带去的",
            "{o}已经送到{r}那儿了，委托送件的是{s}",
            "{s}把{o}装好，托朋友捎给了{r}",
            "{r}从跑腿的人手里收到了{o}，是{s}托送的",
        ),
        (
            "谁托人把{o}带给了{r}",
            "{r}收到的{o}是谁捎过去的",
            "那份{o}送到了{r}手里，委托人是哪一位",
            "是谁请人给{r}送去了{o}",
            "转交给{r}的{o}来自谁",
            "谁给{r}捎了{o}",
        ),
        (
            "{s}捎去的{o}是谁拿到了",
            "{s}托人把{o}交给了哪位",
            "{o}是{s}托送的，最后进了谁的手",
            "谁收到了{s}捎来的{o}",
            "{s}让人给谁带了{o}",
            "说到{s}寄出的{o}，收件人是哪一位",
        ),
        (
            "{s}托人送去给{r}的是哪份东西",
            "{r}收到了{s}捎过去的什么",
            "从{s}那里转到{r}手上的是哪一样",
            "{s}请人往{r}那儿带了什么",
            "交到{r}手里的东西，{s}捎的是哪份",
            "托送人是{s}，收件人是{r}，捎的是什么",
        ),
    ),
    _Relation(
        "loan",
        _words(
            "剪刀 钉书机 雨衣 计算器 书包 电子琴 露营灯 吉他 三脚架 绘图板 油画笔 螺丝刀 打气筒 自行车 词典 水彩笔 画架 录音笔 笔记本电脑 台灯 扳手 延长线 行李箱"
        ),
        (
            "{s}把{o}借给了{r}",
            "{r}向{s}借来了{o}",
            "{r}借用的是{s}的{o}",
            "{s}的{o}被{r}借走了",
            "{o}是{r}从{s}手上借来的",
            "{s}把{o}借给{r}用了几天",
            "{s}借出去的{o}是{r}拿去用的",
            "{o}借出去了，出借的是{s}，借来用的是{r}",
            "{r}需要{o}，找{s}借到了",
        ),
        (
            "{r}从谁手里借来的{o}",
            "哪位把{o}借给{r}用了",
            "{r}借走的{o}是哪位的",
            "{o}是谁借给{r}用的",
            "{r}找谁借了{o}",
            "说起{r}借到的{o}，借出人是谁",
        ),
        (
            "{s}把{o}借给谁用了",
            "谁从{s}那里借到了{o}",
            "{s}的{o}叫谁借走了",
            "手里拿着从{s}那儿借的{o}的是哪位",
            "借用{s}的{o}的人是谁",
            "{s}出借的{o}给谁用了",
        ),
        (
            "{s}借给{r}用的是什么",
            "{r}跟{s}借走的是哪样东西",
            "{r}从{s}手里借来了什么",
            "从{s}那儿借东西的{r}借到了哪样",
            "{s}把什么借给了{r}",
            "出借人是{s}，借用人是{r}，具体借了什么",
        ),
    ),
    _Relation(
        "recommend",
        _words(
            "海边来信 星河入梦 小镇物语 林间小屋 月光邮局 沙洲笔记 纸飞机 微雨旅馆 木偶之城 白鹭岛 旧日时光 走过山海 黄昏书店 南方故事 夜航日记 蓝色车票 风筝季 溪水之声 末班地铁 归来的风"
        ),
        (
            "{s}向{r}推荐了《{o}》",
            "{r}是听了{s}的推荐才去看《{o}》的",
            "{s}跟{r}说《{o}》值得一看",
            "《{o}》是{s}安利给{r}的",
            "{r}收到了{s}的推荐，片名叫《{o}》",
            "{s}给{r}推荐的片子是《{o}》",
            "《{o}》这部片是{r}听{s}安利的",
            "{s}觉得《{o}》不错，推荐{r}也看看",
        ),
        (
            "哪位向{r}推荐了《{o}》",
            "《{o}》是谁安利给{r}的",
            "给{r}推荐《{o}》的人是谁",
            "{r}听谁说《{o}》值得看",
            "谁劝{r}去看《{o}》",
            "{r}是从谁那儿听到《{o}》这条推荐的",
        ),
        (
            "谁听了{s}对《{o}》的推荐",
            "{s}安利《{o}》给谁了",
            "《{o}》这部片，{s}建议谁看一看",
            "哪位收到{s}推荐的《{o}》",
            "{s}对谁说起过《{o}》值得一看",
            "说起《{o}》，{s}是向哪位推荐的",
        ),
        (
            "{s}安利了哪部片给{r}",
            "{r}听{s}推荐的片名是什么",
            "哪部作品被{s}推荐给了{r}",
            "{s}给{r}的那条推荐，说的是哪部片",
            "{s}说什么片子值得{r}看看",
            "{r}从{s}那里听到的推荐片名叫什么",
        ),
    ),
    _Relation(
        "share",
        _words(
            "合照 歌单 课程表 菜谱 登山路线 读书笔记 天气预报 出游攻略 旅行照片 手绘地图 会议纪要 训练视频 采访录音 演出片段 音频样本 书单 数据表 电子画册 剪辑教程 游戏截图 素材包 调色方案"
        ),
        (
            "{s}发了{o}给{r}",
            "{r}收到了{s}分享的{o}",
            "{o}是{s}私发给{r}的",
            "{r}那儿的{o}是{s}传过去的",
            "{s}跟{r}分享了{o}",
            "{s}把{o}传给了{r}",
            "{o}已经从{s}那儿发到了{r}这边",
            "{r}在私信里看到了{s}发来的{o}",
            "{s}给{r}分享的内容是{o}",
        ),
        (
            "{r}收到的{o}是谁分享的",
            "往{r}那儿发{o}的人是哪位",
            "谁把{o}发给了{r}",
            "给{r}传{o}的是谁来着",
            "{r}看到了谁发来的{o}",
            "{o}是{r}从谁那儿收到的",
        ),
        (
            "{s}把{o}分享给谁啦",
            "谁收到了{s}发来的{o}",
            "{s}发出去的{o}是给谁的",
            "哪位看到了{s}传来的{o}",
            "聊到{o}，{s}具体是传给谁的",
            "收下{s}分享的{o}的是哪个人",
        ),
        (
            "{s}发给{r}的内容是什么",
            "{r}收到{s}传来的什么东西",
            "哪样东西是{s}分享给{r}的",
            "{s}跟{r}分享了什么来着",
            "{r}从{s}那儿收到的分享是什么",
            "发送人是{s}，接收人是{r}，那条消息分享的是什么",
        ),
    ),
    _Relation(
        "inform",
        _words(
            "临时调休 活动延期 开会时间 换教室 考试地点 车次变动 校庆安排 社团招新 新店开业 提前放假 图书捐赠 演出取消 停水通知 球赛结果 集合地点 修路改道 场馆开放 比赛改期 物品认领 排练计划"
        ),
        (
            "{s}把{o}的消息告诉了{r}",
            "{r}从{s}那里听说了{o}的事",
            "关于{o}，是{s}通知的{r}",
            "{s}和{r}说了{o}这件事",
            "{r}听{s}提起过{o}",
            "{o}的消息由{s}转告给了{r}",
            "{s}跟{r}提到的是{o}",
            "{r}知道{o}这事，是因为{s}说了一声",
        ),
        (
            "谁跟{r}说了{o}的事",
            "{r}听谁提到了{o}",
            "{o}这事是{r}从谁那儿听来的",
            "是哪位把{o}的消息带给了{r}",
            "关于{o}，谁通知了{r}",
            "{r}知道{o}的消息，是谁说的",
        ),
        (
            "{s}向谁提过{o}",
            "谁是从{s}那里听说{o}的",
            "关于{o}，{s}把这事告诉了哪位",
            "{s}通知了谁{o}的事",
            "听{s}提起{o}的人是谁啊",
            "{o}的消息由{s}转告给谁了",
        ),
        (
            "{s}告诉{r}的是哪件事",
            "{r}从{s}那里听到了什么消息",
            "{s}跟{r}说的消息具体是什么",
            "什么事是{s}转告给{r}的",
            "{r}听{s}提起的是哪个话题",
            "从{s}传到{r}耳朵里的消息是关于什么的",
        ),
    ),
    _Relation(
        "teach",
        _words(
            "打鼓 速写 折纸 骑车 游泳 摄影 剪辑 修图 画水彩 编手绳 做蛋糕 跳舞 弹吉他 拉小提琴 泡茶 修自行车 搭帐篷 写毛笔字 缝扣子 下围棋 滑冰 烤面包 打乒乓球"
        ),
        (
            "{s}教{r}怎么{o}",
            "{r}跟着{s}学{o}",
            "{o}是{r}跟{s}学的",
            "{s}带着{r}练习{o}",
            "{r}学{o}，教的人是{s}",
            "{s}给{r}上了一堂课，教的是{o}",
            "轮到{o}这一项，由{s}教{r}",
            "{s}把{o}的技巧教给了{r}",
        ),
        (
            "谁在教{r}{o}",
            "{r}是跟谁学的{o}",
            "教{r}{o}的老师是哪位",
            "说到{o}，{r}向谁请教的",
            "{o}这项技能是谁教给{r}的",
            "带{r}练习{o}的是谁",
        ),
        (
            "谁在跟{s}学{o}",
            "{s}教哪位{o}",
            "说到{o}，跟着{s}练的人是谁",
            "{s}把{o}的技巧教给了谁",
            "哪位学{o}时请{s}来教",
            "上{o}课时，谁是{s}的学生",
        ),
        (
            "{s}教了{r}什么",
            "{r}向{s}学的是哪门本事",
            "什么技能是{r}跟着{s}学的",
            "轮到{s}给{r}上课，教的是什么",
            "{s}具体带{r}练了什么",
            "{r}找{s}学的是什么来着",
        ),
    ),
    _Relation(
        "invite",
        _words(
            "音乐节 摄影展 读书会 手作课 烧烤会 同学聚餐 生日会 讲座 招新会 歌友会 体验课 签售会 新年晚会 开放日 义卖会 公益跑 交流会 分享会 露营活动 篝火晚会 联欢会"
        ),
        (
            "{s}邀请{r}去参加{o}",
            "{r}收到了{s}发来的{o}邀请",
            "{s}问{r}愿不愿意一起去{o}",
            "{o}这场活动是{s}约{r}去的",
            "{r}被{s}邀去参加{o}",
            "{s}给{r}发了{o}的邀请",
            "{s}想去{o}，就约了{r}",
            "说到{o}，发出邀请的是{s}，受邀的是{r}",
        ),
        (
            "是谁约{r}去{o}的",
            "请{r}去参加{o}的人是哪位",
            "{r}收到谁的{o}邀请了",
            "关于{o}，{r}是被谁邀请的",
            "谁想带上{r}一起去{o}",
            "{o}这场活动，向{r}发邀请的是谁",
        ),
        (
            "{s}邀了谁去{o}",
            "哪个人收到过{s}的{o}邀请",
            "{o}这场活动，{s}约的谁",
            "谁被{s}请去参加{o}",
            "{s}找谁一起去{o}",
            "收到{s}发的{o}邀请的人是谁",
        ),
        (
            "{s}约{r}去的是哪个活动",
            "{r}收到{s}发来的邀请，去参加什么",
            "{s}请{r}参加什么活动来着",
            "哪场活动是{s}主动邀请{r}的",
            "{r}被{s}约去参加了什么活动",
            "{s}约上{r}打算去的是什么活动",
        ),
    ),
)

_NAMES = _words(
    "陈晓 叶欣 阿严 小陆 杜川 宋言 佳宁 阿敏 小慧 小孟 时瑶 冬青 阿诺 安安 齐乐 小谢 小莫 小康 周扬 马琳 "
    "许露 阿竹 刘宛 林雪 季春 安琪 小亮 小方 陆和 乔森 梅子 杨宇 菲菲 彭飞 阿响 吴波 曹悦 沈仪 江浩 佳禾 "
    "罗念 魏晴 阿正 宁静 可可 苏航 小佟 小蒋 晓芸 笑笑 潘晨 魏宁 宋清 阿远 大志 小侯 李南 方圆 小顾 老丁 "
    "何海燕 黄佳宜 徐明远 裴朗月 董晓玲 姚静怡 于亚东 高晓风 曹子昂 邵宇航 罗嘉伟 章梦婷 孟思雨 王冉冉 "
    "麦麦 小皮蛋 圆圆 阿东 阿聪 柚子 小石头 小团子 一帆 阿山 南风 小满 小桐 小渔 阿澄 大鹏 丹丹 果果"
)
_BEFORE = (
    "",
    "",
    "",
    "",
    "还有，",
    "接着说，",
    "另外，",
    "对了，",
    "嗯，",
    "还有一件事，",
    "顺带提一句，",
    "接下来这条，",
    "顺便说下，",
    "再说一个，",
    "也记一下，",
)
_FIRST = ("", "", "", "今天有这么个事，", "先说一件，", "先记一下，", "说起来，", "跟你说个事，")
_REPLACE = (
    "更正刚才那条，",
    "刚才那件事说错了，应该是",
    "上一条不准确，实际是",
    "等一下，前面这条不对，正确的是",
    "上一条作废，改成",
    "不对，刚说的弄错了，其实是",
    "刚刚这件事重新说一遍，准确说是",
    "等等，前一句有误，说准点，",
    "刚才那条改一下，是",
)
_TOPIC = (
    "下面说的是{}。",
    "再聊一下{}吧。",
    "说回{}。",
    "还有个朋友叫{}。",
    "提一下{}的事。",
    "接着说说{}。",
    "还有一件事跟{}有关。",
    "再说一位，叫{}。",
    "对了，关于{}。",
)
_OPEN = (
    "",
    "",
    "",
    "",
    "还记得吗，",
    "对了，",
    "问个事，",
    "考考你，",
    "想一下，",
    "那",
    "所以",
    "说说看，",
)
_END = ("？", "？", "？", "", "呀？", "呢？", "？简短点。", "？只报答案就好。")
_SLOTS = ("sender", "receiver", "item")
_KEYS = ("s", "r", "o")
_FAMILIES = {f"participant_{rel.domain}_{slot}" for rel in _RELATIONS for slot in _SLOTS}


def _people(rng):
    # Draw both dialogue participants as well as distinct people not in the chat.
    a, b, *others = rng.sample(_NAMES, 6)
    main = rng.choice(("我", "你", a, a))
    candidates = [x for x in ("我", "你", b, b) if x != main]
    partner = rng.choice(candidates)
    rest = [x for x in ("我", "你", a, b, *others) if x not in (main, partner)]
    return main, partner, *rng.sample(rest, 4)


def _facts(rng, relation, slot):
    # Construct before deciding if the requested event is present. Most negative
    # examples still contain every queried word, frequently with the roles reversed.
    a, b, x, y, z, spare = _people(rng)
    o, p, q, u, v, w = rng.sample(relation.objects, 6)
    if slot == 2:
        target = (a, b, o)
        former = (a, b, w)
        close = [(b, a, p), (a, x, q), (y, b, u)]
        other = [(x, y, o), (z, a, u), (b, z, v)]
    else:
        # Construct with the queried person as sender, then swap every edge
        # together when asking for a recipient.
        target = (a, b, o)
        former = (spare, b, o)
        close = [(b, x, o), (y, b, p)]
        other = [(x, z, o), (a, y, p), (z, y, q), (a, x, v)]
        if slot == 1:

            def flip(triple):
                s, r, item = triple
                return r, s, item

            target, former = flip(target), flip(former)
            close = list(map(flip, close))
            other = list(map(flip, other))
    rng.shuffle(close)
    rng.shuffle(other)
    return target, former, close + other


def _statement(rng, relation, fact, lead, marked=None):
    # Mark the actual grammatical occurrence, regardless of a prefix that
    # also contains "you" or "I". Offsets are character, not byte, positions.
    words = dict(zip(_KEYS, fact, strict=True))
    if marked is not None:
        key = _KEYS[marked]
        words[key] = "\0" + words[key]
    text = lead + rng.choice(relation.facts).format(**words) + rng.choice(("。", "。", ""))
    if marked is None:
        return text, None
    left = text.index("\0")
    return text.replace("\0", ""), (left, left + len(fact[marked]))


def _label(word):
    return {"我": "peer", "你": "self"}.get(word, "copy")


def sample(rng: Random) -> Participant:
    """Generate a relation query in the user's voice. All randomness belongs to rng."""
    rel = rng.choice(_RELATIONS)
    slot = rng.choice((0, 0, 1, 1, 2, 2, 0, 1))
    target, former, distractors = _facts(rng, rel, slot)
    visible = dict(zip(_KEYS, target, strict=True))
    del visible[_KEYS[slot]]
    q = rng.choice(getattr(rel, _SLOTS[slot])).format(**visible)
    question = rng.choice(_OPEN) + q + rng.choice(_END)
    family = f"participant_{rel.domain}_{_SLOTS[slot]}"
    missing = rng.random() < 0.16
    correct = not missing and rng.random() < 0.27
    names = [i for i in (0, 1) if target[i] not in ("我", "你")]
    refer = bool(names) and not (missing or correct) and rng.random() < 0.32
    n = rng.randint(2, 5 if refer else 6)
    distractors = distractors[: n - int(correct)]
    rng.shuffle(distractors)
    insert = rng.randint(0, len(distractors))
    turns = []
    answers = ()
    label = "missing"

    def prefix():
        return rng.choice(_BEFORE if turns else _FIRST)

    for pos in range(len(distractors) + 1):
        if pos == insert and not missing:
            key = target[slot]
            label = _label(key)
            fact = list(target)
            mark = slot
            if correct:
                turns.append(_statement(rng, rel, former, prefix())[0])
                lead = rng.choice(_REPLACE)
            elif refer:
                i = rng.choice(names)
                intro = rng.choice(_TOPIC).format(target[i])
                if i == slot:
                    left = intro.index(key)
                    answers = ((len(turns), left, left + len(key)),)
                    mark = None
                turns.append(intro)
                fact[i] = rng.choice(("这位朋友", "这位", "这位朋友"))
                lead = ""
            else:
                lead = prefix()
            text, span = _statement(rng, rel, fact, lead, mark)
            if span is not None:
                answers = ((len(turns), *span),)
            turns.append(text)
        if pos < len(distractors):
            turns.append(_statement(rng, rel, distractors[pos], prefix())[0])
    return Participant(family, tuple(turns), question, answers, label)


def audit(row: Participant) -> None:
    """Validate the supervised interface and symbol limits independently of the generator."""
    if row.family not in _FAMILIES or not 2 <= len(row.turns) <= 7:
        raise ValueError("invalid relation or turn count")
    if any(not text or len(list(symbols(text))) > 64 for text in (*row.turns, row.question)):
        raise ValueError("invalid prompt length")
    if row.answer_as == "missing":
        if row.answers:
            raise ValueError("missing answer carries evidence")
        return
    if len(row.answers) != 1:
        raise ValueError("one source span needed")
    t, l, r = row.answers[0]
    if not (0 <= t < len(row.turns) and 0 <= l < r <= len(row.turns[t])):
        raise ValueError("invalid character offset")
    word = row.turns[t][l:r]
    if len(list(symbols(word))) > 8 or _label(word) != row.answer_as:
        raise ValueError("invalid speaker or payload length")
    if word not in (*_NAMES, "我", "你") and word not in next(
        rel.objects for rel in _RELATIONS if row.family.startswith(f"participant_{rel.domain}_")
    ):
        raise ValueError("span is not a full person or item")
