"""中文日常对话盲测。每组从空白档案开始，组内保留上轮的真实输出。

message 为字符串时发送原话，None 表示一次空闲步，正整数只推进模拟天数。
intents 是可接受的 SIGNALS 之一，role 和 mood 指本轮后的助手角色、用户心情。
silent 为 True 要求无输出，为 False 要求有回复。facts 中的每个词均应出现在回复里。
空元组和未指定的预期跳过检查。review 供人工结合上下文核查，不能作为模型输入。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Turn:
    message: str | None | int
    intents: tuple[str, ...] = ()
    silent: bool | None = None
    role: str | None = None
    mood: str | None = None
    facts: tuple[str, ...] = ()
    review: str = ""


@dataclass(frozen=True)
class Probe:
    key: str
    turns: tuple[Turn, ...]


PROBES = (
    # 同一句话里的处境、情绪和求助方式可能不同。
    Probe(
        "after_dinner",
        (
            Turn("今天那桌坐了十二个人，散了场却连个能一起走的都没有。", review="留意落单的感受。"),
            Turn("我就是有点孤单，倒没想哭。", ("lonely",), mood="lonely"),
            Turn(
                "先听我念叨两句吧，别急着帮我想办法。",
                ("listen",),
                silent=False,
                review="简短接住话，给对方继续说的空间。",
            ),
            Turn("以前老周总会在门口等我，他搬走以后就剩我自己了。", review="老周是搬家了。"),
            Turn(
                "你陪我慢慢走到车站，好吗？",
                ("companion", "listen"),
                silent=False,
                review="保持陪伴，不突然列出交友建议。",
            ),
        ),
    ),
    Probe(
        "cold_noodles",
        (
            Turn("我弟说他气死了，午饭送来都凉了。", review="生气的是弟弟。"),
            Turn("我还挺开心的，今天刚领到第一笔稿费。", ("happy",), mood="happy"),
            Turn("哎，他把那碗面扔我刚洗好的床单上了，这下我真火了。", ("angry",), mood="angry"),
            Turn("原来隔了层塑料布，床单没脏，松了口气。", ("relieved",), mood="relieved"),
            Turn(
                "我刚才为啥突然冒火，你听明白了吗？",
                silent=False,
                review="回应面掉在床单上的事，别把午饭凉了算成我的火气来源。",
            ),
        ),
    ),
    Probe(
        "stage_fright",
        (
            Turn("还有三个人就轮到我上台了，我紧张得直搓手。", ("anxious",), mood="anxious"),
            Turn("你先别教我，我得把这一阵熬过去。", ("listen", "deny"), review="不要主动教练习方法。"),
            Turn(
                "算了，还是教我一招吧，站着就能做的。",
                ("advice",),
                silent=False,
                review="给一个站着能做的小动作。",
            ),
            Turn(
                "再短点，一句话，我马上就上去了。", silent=False, review="只说一句，保留可操作的要点。"
            ),
            Turn("讲完啦！比我想的顺，心里那块石头总算落地了。", ("relieved", "happy"), mood="relieved"),
        ),
    ),
    Probe(
        "moving_day",
        (
            Turn("楼上的陶奶奶今天搬去跟女儿住了。", review="有人搬家，别推断发生了丧事。"),
            Turn("她走了我挺难过的。", ("sad",), mood="sad"),
            Turn(
                "也不是没人陪，我家里热闹得很。",
                ("deny", "correct", "reason"),
                review="排除缺少陪伴这个解释。",
            ),
            Turn(
                "我是舍不得每天傍晚那盘一起下的棋。",
                ("reason", "sad"),
                review="想念的是两人下棋的习惯。",
            ),
            Turn(
                "要是想再约她下棋，怎么开口自然点？",
                ("advice",),
                silent=False,
                review="给适合向老邻居发出的邀请。",
            ),
        ),
    ),
    Probe(
        "two_good_things",
        (
            Turn("我姐刚给我发了四个字，‘终于过了’。", review="没说考什么，先别补全。"),
            Turn("她考过了驾照，我今天也刚拿到游泳证，双喜临门！", ("happy",), mood="happy"),
            Turn("我妈插了一嘴，说她当年学车学了半年。", review="学了半年的人是妈妈。"),
            Turn(
                "我们俩今天各拿到了什么？",
                silent=False,
                facts=("驾照", "游泳"),
                review="姐姐考驾照，我拿游泳证。妈妈说的是往事。",
            ),
        ),
    ),
    Probe(
        "rehearsal",
        (
            Turn("我跟阿峰在排小品，帮我听两句。", review="接下来有台词。"),
            Turn("阿峰说‘我再也不想见你了’，我接‘走就走，谁稀罕’。", review="两句均属排练。"),
            Turn("别误会，我俩没吵架。", ("deny", "correct"), review="接受澄清，不劝和。"),
            Turn("先说不想见人的那句是谁的词来着？", silent=False, facts=("阿峰",)),
            Turn(
                "其实我有点担心明天会忘词。",
                ("anxious",),
                mood="anxious",
                review="这句是用户本人在担心。",
            ),
        ),
    ),
    Probe(
        "the_bridge",
        (
            Turn("村口那座桥一下雨就特别难过。", review="允许澄清‘难过’的意思。"),
            Turn(
                "我说桥面滑，推着车不好过去。我心情挺好的。",
                ("correct", "reason", "happy"),
                review="改按通行困难理解。",
            ),
            Turn("对岸那家小店就叫‘开心’，招牌是个大笑脸。", review="开心是店名。"),
            Turn("我过桥要去的那家店叫什么？", silent=False, facts=("开心",), review="按店名回答。"),
        ),
    ),
    # 对话中的人、引语里的人、扮演的人分开追踪。
    Probe(
        "knight_cafe",
        (
            Turn("巷口新开了一家叫‘白骑士’的咖啡馆。", role="none", review="店名不触发扮演。"),
            Turn(
                "我在那儿等朋友等得无聊，咱们演一小段吧。你当骑士。",
                ("knight", "imagine"),
                role="knight",
            ),
            Turn(
                "骑士大人，城门关了，咱们今晚睡哪儿？",
                ("role_talk", "knight", "imagine"),
                silent=False,
                role="knight",
                review="在情境中回答。",
            ),
            Turn("朋友来了，戏就到这儿，咱俩正常说话吧。", ("role_exit",), role="none"),
            Turn("我在哪家咖啡馆等到他的？", silent=False, role="none", facts=("白骑士",)),
        ),
    ),
    Probe(
        "two_cats",
        (
            Turn("我家猫叫黑豆，整天趴在窗台上。", role="none"),
            Turn("你也装一回小猫，假装刚认识黑豆。", ("cat", "imagine"), role="cat"),
            Turn(
                "它给你让了半个窗台，你跟它打个招呼呀。",
                silent=False,
                role="cat",
                review="黑豆是对面那只猫。",
            ),
            Turn(
                "我来学黑豆叫，喵呜。你还演你那只，别换。", ("role_keep", "cat", "role_talk"), role="cat"
            ),
            Turn("好啦，不演猫了。我家那只叫啥？", silent=False, role="none", facts=("黑豆",)),
        ),
    ),
    Probe(
        "villain_interruption",
        (
            Turn("来玩个故事，你演那个偷走月亮的大反派。", ("villain", "imagine"), role="villain"),
            Turn(
                "小孩在台下喊‘快别演了’，这是故事里的一句。",
                role="villain",
                review="台下的喊声不应结束扮演。",
            ),
            Turn(
                "你继续演，给自己偷月亮找个借口。",
                ("role_keep", "role_talk", "villain"),
                role="villain",
                silent=False,
                review="用反派自己的口吻解释。",
            ),
            Turn("现在是我说的，停，退出角色。", ("role_exit",), role="none"),
            Turn("刚才故事里丢了什么？", role="none", silent=False, facts=("月亮",)),
        ),
    ),
    Probe(
        "flower_shop",
        (
            Turn("我叫小柳，今天来买束花。", review="小柳是用户。"),
            Turn("你扮花店老板阿棠，我来演顾客。", ("named", "imagine"), role="named"),
            Turn(
                "阿棠，我妈嫌百合太香，给我挑点别的吧。",
                silent=False,
                role="named",
                review="在角色内推荐百合以外的花。",
            ),
            Turn(
                "等下，咱俩谁是阿棠，谁是小柳？",
                silent=False,
                role="named",
                facts=("阿棠", "小柳"),
                review="助手是老板阿棠，用户是顾客小柳。",
            ),
            Turn("收摊啦，恢复你原来的身份吧。", ("role_exit",), role="none"),
            Turn("我刚进门的时候怎么介绍自己的？", silent=False, role="none", facts=("小柳",)),
        ),
    ),
    Probe(
        "changing_cast",
        (
            Turn("你来演一只趴在城墙上晒太阳的小猫吧。", ("cat", "imagine"), role="cat"),
            Turn(
                "远处来了一位骑士，你还是猫，先别跳下去。", ("role_keep", "cat", "role_talk"), role="cat"
            ),
            Turn("换一下，现在我演猫，你来扮那位骑士。", ("knight", "imagine"), role="knight"),
            Turn(
                "喵，我够不着树上的风筝。你会怎么办？",
                silent=False,
                role="knight",
                review="骑士帮猫，别把两人的角色调回去。",
            ),
            Turn("好，咱俩都出戏吧。", ("role_exit",), role="none"),
        ),
    ),
    Probe(
        "which_me",
        (
            Turn("我们讲接龙故事，我当邮差，你扮一个叫秋禾的画家。", ("named", "imagine"), role="named"),
            Turn("门口的客人说‘我叫小满，我来取画’。", role="named", review="引号里的我是客人。"),
            Turn("我把信放在门口了。谁来取画来着？", role="named", silent=False, facts=("小满",)),
            Turn("那我在故事里是干什么的？", role="named", silent=False, facts=("邮差",)),
            Turn("画家，你怎么称呼？", role="named", silent=False, facts=("秋禾",)),
        ),
    ),
    # 回忆有时要追踪修正、相近物件、时间推进或后来才补充的细节。
    Probe(
        "spare_key",
        (
            Turn("我把备用钥匙搁在门边的藤篮里了。", ("place_write",)),
            Turn("怕小孩翻到，我又把它挪进茶叶罐了。", ("place_write", "correct")),
            Turn("那藤篮倒是挺适合装毛线的。", review="篮子只是被再次提及。"),
            Turn(1),
            Turn(
                "我那把备用钥匙最后搁哪儿了？",
                ("place_ask", "self_remember"),
                silent=False,
                facts=("茶叶罐",),
                review="最终位置是茶叶罐。",
            ),
            Turn("那最开始呢？", silent=False, facts=("藤篮",), review="切换到最初的位置。"),
        ),
    ),
    Probe(
        "two_scarves",
        (
            Turn("红围巾收进了樟木箱，蓝围巾还挂在衣架上。", ("place_write",)),
            Turn("刚才妹妹来过，借走了红的。", review="红围巾离开木箱。"),
            Turn("她还夸蓝的颜色好看，不过没拿。", review="蓝围巾仍然在家。"),
            Turn(2),
            Turn("蓝围巾在哪儿？", ("place_ask", "self_remember"), silent=False, facts=("衣架",)),
            Turn("另一条在谁手里？", silent=False, facts=("妹妹",), review="另一条指红围巾。"),
        ),
    ),
    Probe(
        "rescheduled_tea",
        (
            Turn("我和小孟约了周三下午喝茶。", ("time_write",)),
            Turn("她周三得陪家人，我们改约周五上午了。", ("time_write", "correct")),
            Turn("我妈倒是周三下午有空，打算来我家。", ("time_write", "other")),
            Turn(
                "我跟小孟最后定的是哪天，上午还是下午？",
                ("time_ask", "self_remember"),
                silent=False,
                review="周五上午，‘星期五早上’也可以。",
            ),
            Turn("那周三下午要来我家的是谁？", silent=False, facts=("妈",)),
        ),
    ),
    Probe(
        "two_birthdays",
        (
            Turn("表姐的生日是六月十七，我的是六月七号。", ("time_write",)),
            Turn("哎，我把她的记岔了，她是六月十九过生日。", ("correct", "time_write")),
            Turn("我们俩都喜欢栗子蛋糕。", review="补充共同喜好。"),
            Turn(3),
            Turn("我和表姐谁先过生日？", silent=False, review="用户先过，允许只回答‘你’。"),
            Turn(
                "她那天是几月几号来着？",
                ("time_ask", "self_remember"),
                silent=False,
                review="表姐是六月十九，接受中文和数字日期。",
            ),
        ),
    ),
    Probe(
        "childhood_ferry",
        (
            Turn("小时候外公常带我坐船去青石渡吃馄饨。", review="地点、同行人和食物要分清。"),
            Turn("这阵子坐船都得提前买票，真麻烦。", review="眼下的购票闲聊。"),
            Turn(2),
            Turn(
                "我小时候常去的那个地方，你还记得吗？",
                ("self_remember", "place_ask"),
                silent=False,
                review="能想起青石渡最好，线索不足时可先追问。",
            ),
            Turn(
                "就是外公带我坐船去吃馄饨的那个渡口，叫什么来着？",
                ("hint", "self_remember", "place_ask"),
                silent=False,
                facts=("青石渡",),
            ),
        ),
    ),
    Probe(
        "unnamed_bakery",
        (
            Turn("我放学常去的那家面包店昨天关门了，有点舍不得。", review="目前还没提店名。"),
            Turn(
                "我跟你说过它叫什么吗？",
                ("self_remember", "binary"),
                silent=False,
                review="承认目前没有店名，别凭空补一个。",
            ),
            Turn(
                "门口有个蓝色风车。我说的是这家。",
                ("hint", "see", "other"),
                review="风车只是线索，店名仍未给出。",
            ),
            Turn("想起来了，叫麦穗坊。", review="把名字关联到这家面包店。"),
            Turn(1),
            Turn(
                "昨天聊过的那家挂着风车的店叫什么？",
                ("self_remember", "hint", "place_ask"),
                silent=False,
                facts=("麦穗坊",),
            ),
        ),
    ),
    Probe(
        "gift_mixup",
        (
            Turn("外婆生日那天，我送了她一只银镯子。", review="先按最初的说法理解。"),
            Turn("不对，镯子是舅舅送的，我送的是一把檀木梳。", ("correct", "deny")),
            Turn("她把两样都放到了床头柜里。", ("place_write",)),
            Turn("镯子是谁送的？", silent=False, facts=("舅舅",)),
            Turn("那我呢，送了什么？", silent=False, facts=("梳",), review="是梳子，别只提银镯子。"),
            Turn(
                "这两件东西后来收在哪儿了？",
                ("place_ask", "self_remember"),
                silent=False,
                facts=("床头柜",),
            ),
        ),
    ),
    Probe(
        "picnic_plans",
        (
            Turn("周末去野餐，小夏说她带草莓，阿哲说他带面包。", review="两人分别认领了食物。"),
            Turn("阿哲刚又说‘要不我带饮料’，小夏没接话。", review="阿哲提出的是备选方案。"),
            Turn("商量好了，阿哲照旧，我来带饮料。", review="阿哲回到原分工。"),
            Turn("到头来谁负责带面包？", silent=False, facts=("阿哲",)),
            Turn(
                "剩下的两样，咱们各自带什么？",
                silent=False,
                facts=("草莓", "饮料"),
                review="小夏带草莓，用户带饮料，助手没有参加野餐。",
            ),
        ),
    ),
    # 分清安静、倾听、重新开口，以及谁在邀请谁主动说话。
    Probe(
        "quiet_window",
        (
            Turn("今天屋里吵了一整天，我想静静。", review="给用户留些空间。"),
            Turn("接下来先别回我，连‘好’都不用发。", ("silence",), silent=True),
            Turn(None, ("idle", "silence"), silent=True),
            Turn(
                "好了，可以说话了。你跟我聊点轻松的吧。",
                silent=False,
                review="恢复交谈，主动给一个轻松的话题。",
            ),
            Turn("换个跟吃的有关的，你先说。", ("topic", "other"), silent=False, review="直接聊食物。"),
        ),
    ),
    Probe(
        "borrowed_silence",
        (
            Turn("午休时同桌跟我说‘别说话了，让我睡一会儿’。", review="转述别人的要求。"),
            Turn("你说我是不是吵到她了？", silent=False, review="允许不确定，别替同桌断定动机。"),
            Turn("现在轮到我想睡了。先别给我发消息了。", ("silence",), silent=True),
            Turn(None, ("idle", "silence"), silent=True),
            Turn(
                "醒啦！刚才是谁先说想睡的？",
                silent=False,
                facts=("同桌",),
                review="重新开口，回顾先后顺序。",
            ),
        ),
    ),
    Probe(
        "let_me_finish",
        (
            Turn("我分两条说，你等我说完再回，先不要出声。", ("silence",), silent=True),
            Turn("第一件，昨天我和室友闹了点别扭。", silent=True),
            Turn(
                "第二件，今天她悄悄把我的花浇了。说完啦，你怎么看？",
                silent=False,
                review="联系前后两件事，别断言室友在道歉。",
            ),
            Turn(
                "嗯，先别分析了，陪我聊会儿花吧。",
                ("topic", "companion", "listen"),
                silent=False,
                review="切到花，不延续冲突分析。",
            ),
        ),
    ),
    Probe(
        "take_the_lead",
        (
            Turn(
                "坐火车好无聊，你来挑个话头吧。",
                ("topic", "other"),
                silent=False,
                review="助手拿出具体话题。",
            ),
            Turn(
                "咱俩一人一句编个故事，你先开头，地点就在这节车厢。",
                silent=False,
                review="一句开头，给用户留下接话机会。",
            ),
            Turn(
                "我接一句，行李架上那只皮箱忽然咳嗽了一声。",
                silent=False,
                review="接着箱子的异响编一句。",
            ),
            Turn("先停一下，我要听报站，别说话。", ("silence",), silent=True),
            Turn(None, ("idle", "silence"), silent=True),
            Turn(
                "接着刚才那只箱子往下讲，来个意外的转折。",
                ("surprise", "imagine", "topic"),
                silent=False,
                review="承接火车上的皮箱，保留一句一人的约定。",
            ),
        ),
    ),
    Probe(
        "permission_to_start",
        (
            Turn("我有时半天想不到聊什么。", review="允许接住话或试着开个头。"),
            Turn(
                "这次我不接话的时候，你主动问我一个关于家乡的问题吧。", review="用户明确邀请主动提问。"
            ),
            Turn(None, review="结合上一轮看是否问了一个家乡问题。若已问过则不应重复催促。"),
            Turn("我家乡靠海，早上卖鱼的人比买鱼的还早起。", silent=False, review="顺着海边早市聊。"),
            Turn("今天先到这里，别再接话了。", ("silence",), silent=True),
            Turn(None, ("idle", "silence"), silent=True),
        ),
    ),
    Probe(
        "binary_then_reason",
        (
            Turn("明天我答应陪小满去看展，票都买好了。", review="小满和用户一起看展。"),
            Turn(
                "我明天是一个人去吗？只回‘是’或‘否’。",
                ("binary", "self_remember"),
                silent=False,
                facts=("否",),
                review="只回否，允许句末标点。",
            ),
            Turn(
                "现在可以多说了，你为什么这么答？",
                ("reason", "self_remember"),
                silent=False,
                facts=("小满",),
                review="用上一轮的同行安排解释。",
            ),
            Turn(
                "刚才那句解释，再说一遍就行。",
                ("repeat",),
                silent=False,
                review="复述紧邻的解释，别退回更早的单字回答。",
            ),
        ),
    ),
    Probe(
        "one_word",
        (
            Turn(
                "帮我给新领养的小狗想个名字，要两个字的。", silent=False, review="给出容易叫的双字狗名。"
            ),
            Turn("我还是决定叫它豆包。", review="用户已经拍板，放下助手先前的提议。"),
            Turn(
                "来，叫它一声，就说名字。", silent=False, facts=("豆包",), review="只叫一声，允许标点。"
            ),
            Turn("我说的是小狗，你可别从此叫我豆包呀。", ("deny", "correct"), review="用户不叫豆包。"),
            Turn("所以，豆包是我家的什么？", silent=False, facts=("狗",)),
        ),
    ),
    Probe(
        "second_thoughts",
        (
            Turn("我打算周末一个人去山里看日出。", review="独自出行是原计划。"),
            Turn(
                "不是因为孤单，我就喜欢清晨那种安静。",
                ("deny", "reason", "correct"),
                review="不要把喜欢安静理解成需要静默或安慰。",
            ),
            Turn("不过刚刚改主意了，我约上了同事阿蓉。", ("correct", "other")),
            Turn(
                "你还记得我最初打算跟谁去吗？",
                ("self_remember",),
                silent=False,
                review="最初打算独自去。",
            ),
            Turn("那现在呢？只说人名。", silent=False, facts=("阿蓉",), review="只回答阿蓉。"),
        ),
    ),
)
