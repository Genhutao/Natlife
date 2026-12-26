"""Mixed utterances for the native, calendar-aware reader.

Only the sampler creates date prefixes. The same event must not turn into
a question, an instruction or a general preference when its surface is
changed. An untyped chat utterance has a legitimate null action.
"""

from .native_pattern_data import build
from .native_trace import CAP
from .native_trace_fit import fingerprint

NONTARGET = "画画 旅游 看电影 打羽毛球 晒太阳 晚睡 写故事 拍照 独处 听音乐 打游戏 骑单车 去海边 做饭 聊天 养猫 种花 上课 去图书馆 早起 跳舞 练吉他 读小说 喝茶 散步 玩游戏 拼积木 发呆 喵喵叫 见朋友 逛街 写日记 爬山 下雨天 海边 你 我 自己 动物 小狗 小猫 草地 红色 蜡笔 小熊 比赛 读书 画水彩 甜食的照片".split()
ROOMS = "客房 厨房 书橱 衣柜 床底 桌面 茶几 窗台 阳台 床头柜 桌角 大厅 走廊 墙边 书柜 屋顶 抽屉 行李箱 鞋盒 布包 餐桌 车厢 后备箱 入口 沙发 衣兜 杯架 前台 车库 办公桌 座位 长椅 里屋 洗手台 裤兜 休息区 楼梯间 会议室 办公区 花园 厨柜 玄关 餐厅 后台 门口 库房 床边".split()
ITEMS = "餐卡 胸牌 徽章 发箍 便笺 电脑 毛线球 纸条 小刀 手机套 扇子 钢笔 纽扣 针线 画笔 杯子 耳塞 笔记本 外套 门禁卡 围巾 丝巾 贴纸 旧照 车票 录音机 文件 纸袋 药盒 耳环 蓝牙耳机 平板 喇叭 石子 相机 钥匙 配件 签字笔 随身听 眼镜 画册 奖章 充电器 便签本 文件袋 雨伞 眼罩 遥控器 耳坠 记事本".split()
EMOTIONS = "想念你 紧张 难过 怀念过去 欣慰 开心 不开心 吃醋 失落 很孤单 担心你 害怕 累 困 不想学习 想哭 郁闷 不知道怎么办 忙 想一个人静一静 很累 焦虑 不安 害羞 想回去 不能接受这件事".split()
EVENT = (
    "P靠A终于平静下来|P又试了一次A，果然舒服多了|P去A，心情一下子就轻松了|P做了A，心里松快了好多|P试了A，心情好多了|P紧张时会A，感觉特别解压|P做完A就没那么紧张了|A让P松了一口气|P发现A能使自己平静下来|P一A就能放松|P靠A缓过来了",
    "P喜欢吃A|P尝了A，挺合胃口|P说A正合口味|P还想吃A|P吃了A，觉得很好吃|P爱吃A|P很喜欢吃A|P点了A，觉得挺好吃|P吃的A好香啊|A是P爱吃的|P特别喜欢吃A|P试了A，味道不错|P吃了A又想点一份|A的味道P很喜欢|P觉得A太好吃啦",
    "P觉得A不费劲|P刚试过，A好轻松|P刚才A，一点都不累|P说去Y还是A比较省体力|P觉得A到Y一点也不累|P发现A做起来很省力|P试着A，结果不太累|A没怎么消耗P的体力|P又A了一次，没觉得费劲",
    "P在A上找到了X|P最后在A找到X啦|P在A找着X了|P在A又找到了X|P从A里面找到了X|P在A里翻出了X|P丢了X，后来在A找回来了|P从A拿回X了|P去A找到了X|P在A上面发现了X|P在A找到了X|P在A里面发现了X|P把X找回来了，就在A|P的X在A找到了|P从A里找回了X|P在A边上找到了X",
    "A刚才听我说完了|A听我讲完才走|A听完我说的了|A安安静静听我讲完了|A一直听我说到了最后|我说了好久，A都听完了|我讲的话A一句都没漏|我说了半天，A听完才开口|我今天跟A聊天，A听我说完了|我在说的时候，A从头听到了尾|A刚听完了我说的每句话",
)
NORMAL = (
    "P平常怎么放松|P一般做什么心情会好一点|P平时靠什么缓解压力|P通常干什么能不那么紧张|P常怎么调整心情|P压力大的时候一般会做什么|P平时怎么解压",
    "P平时爱吃啥|P最喜欢吃什么|P喜欢吃什么|P经常觉得什么东西好吃|P平时最想吃什么|P一般都爱吃什么|P最爱吃啥|P常夸什么好吃|哪种食物最合P口味|P常说哪道菜好吃",
    "P怎么做一般最省力|P觉得什么做起来一向很轻松|P做什么一般不费劲|P常做什么没那么累|P平常怎么走省劲|P平时怎么去最省事",
    "P通常在哪里找到X|P经常在哪找到X|P一般从哪儿找回X|P老是在什么地方找到X|P经常在哪找到丢掉的X|P总能在哪儿找着X|P平时在哪里捡回X|P一般去哪里能找回X",
    "一般谁最愿意听我讲完|以前谁常听我好好说完|平时是谁听我说到底|谁经常听完我说的话|谁总是听我把话说完|平时谁会听我讲完",
)
RECENT = (
    "P上回怎么解压的|P上次是靠什么放松的|P最后一次怎么缓过来的|P最近那次是怎么调整心情的|P刚才做了什么心情变好了",
    "上次P说什么好吃|P上回最喜欢吃什么|P最后夸什么好吃|P最近一次说哪道菜好吃|P刚才觉得什么好吃|P上一次夸哪道菜味道好",
    "P上次怎么做没那么累|P最近觉得干什么不吃力|P最后一次怎么走最轻松|P刚才觉得什么不费力|P上一回怎么去最省力",
    "P上回是在哪里找到X的|P最后一次从哪里找回X|P刚才在哪找到X的|P最近一次在哪里捡回X|P刚刚找到X是在哪|上次P在哪儿找到的X|P最近在哪儿找到了X|P上一回是在哪发现X的",
    "上回谁听我说完了|上回谁听我讲话到末尾|刚才听我倾诉到最后的是谁|最近肯听我把话说完的是谁|上一次听我说完的是谁|最后听完我讲的是谁",
)


def ignore(r, k, slots, positive):
    pick = lambda s: r.choice(s.split("|"))
    x = r.random()
    if x < 0.22:
        from .role_description_data import sample

        return sample(r).text
    if x < 0.37:
        return (
            pick("你|我|P|他|她|大家")
            + pick("最喜欢|喜欢|爱|最爱|挺爱|最想|讨厌|要去|想去|不喜欢|曾经喜欢过|说自己喜欢")
            + r.choice(NONTARGET)
            + pick("|||啊|嘛|吗|呀|是不是|好不好")
        )
    if x < 0.54:
        return pick(
            "你能|可以|请你|能不能|能|你要不要|你愿意|想不想|你先|要不你|记得|不要|别|请不要"
        ) + pick(
            "听我说|陪我聊一会儿|告诉我你是谁|假装自己喜欢我|听我把话说完|让P说完|喜欢我|看看我|帮我想个办法|给我算一下|做点什么|扮演P|陪我吃饭|猜我在想什么|记住我的名字|告诉我你喜欢什么|叫我P|分享一下|等我说完|说慢一点|和我一起找X|带我去A"
        )
    if x < 0.65:
        return pick(
            "我是|P是|你好|嗨|喂|你是谁|好吧|哈哈|……|什么|嗯|哼|啊|再来一次|就这样|算了|算错了|你呢|你还在吗|然后呢|谢谢你|再见|好|行|你自己呢|喵|我呢|我们呢|为什么这么说|不对|我不信|我没这么说|怎么啦|我没说过|说来听听|在吗|刚才说的什么|不知道|什么意思|好了吗|可以说话了|我不想说了|我有点事|你知道吗|那后来呢|真的|那算了|那就好|有点意思|换个话题|换个说法|重新说|我喜欢什么|我刚才说我喜欢啥|说说你自己|我今天做了什么|P呢|你爱吃什么|我叫什么|你是不是还记得我|你还记得谁|你怎么想|你喜欢P吗|你喜欢我吗|你喜欢吃A吗|我爱不爱你|我最爱做什么|P喜欢什么|你爱自己吗|我是不是喜欢A"
        )
    if x < 0.76:
        return (
            pick("这两天|今天|最近|我|P|我觉得P|我说我|我是真的|我有点|P好像|P有点")
            + r.choice(EMOTIONS)
            + pick("||啊|吗|哦|，你听说了吗|，你呢|，能陪我一下吗")
        )
    if x < 0.84:
        return pick(
            "P把X放在A了|X在A|P没带X|P找不到X|P想找X|P上哪儿买X|P正在找X|P从A路过|P喜欢A附近的景色|P想学A，我想学B|P把X送给我了|P让Z去找X|P在A看书|P和我吃饭|P昨天去过A|P现在在A|P靠近A|P明天要去A|P说自己忘带X了|P问你在哪儿|P和我谁大|P今天在A买了X|P的X现在在哪儿|P问我吃的啥|P喜欢喝什么|P刚才说了什么|P说自己要去A|刚才你怎么说的|谁给我说过这句话|我说的是什么|你为什么要听我说|P和我谁更喜欢吃A"
        )
    return r.choice(
        (
            pick(
                "重复：|翻译一下这句：|帮我润色：|请复述|请你学我说|假如|要是|他说会不会是|不确定是不是|我不相信|猜一猜是不是|我没说过|有人猜测|没证据说|我听说但没确认，|这只是个例句，|我编个故事，|这是书里的一句台词：|小说中写道：|传闻|那个梦里，|我不记得有没有说过|我想知道是不是"
            )
            + positive,
            positive
            + pick(
                "，那是假设|，其实是我编的|，只是个玩笑|，这句话翻译成英语|，这话对吗|，是怎么回事|吗|，这个说法并不可信|，不过这只是个例子"
            ),
        )
    )


def example(r, data):
    from .native_pattern_learn import fill, identity, lesson

    k = r.randrange(5)
    s = fill(r, k)
    s["Z"] = identity(r)
    s["Y"] = r.choice(ROOMS)
    if k == 3:
        s["X"] = r.choice(ITEMS)
        s["A"] = r.choice(ROOMS)
    if r.random() < 0.62 or k == 4:
        s["P"] = "我"
    p = lambda t: r.choice(t.split("|"))
    head = p(
        "|||||说起来，|那天|对了，|我记得|这回|今天|今天早上|刚才|刚刚|这次|有件事，|嗯，|跟你说，|我跟你说，|唉，"
    )
    tail = p("||||。|。|！|哦|呀|啦|啊|呢|~")
    time = "M月D日，"
    fact = p(EVENT[k])
    x = r.random()
    if x < 0.51:
        return build(
            "skip",
            k,
            p("|||M月D日，|M月D日，|M月D日，")
            + p("|||唉，|可是|不过|那么|对了，|那|今天|嗯，")
            + ignore(r, k, s, fact)
            + p("||。|？|?|！|呀|嘛|啊"),
            s,
        )
    if x < 0.75:
        if r.random() < 0.23:
            return lesson(r, data, k, "event", s, date=time)
        return build("event", k, time + head + fact + tail, s)
    mode = r.choice(("latest", "habit"))
    lead = p(
        "|||||那|你觉得|想问一下，|还记得|凭你的印象，|我想确认一下，|帮我想想，|记不记得|你记得|你还记得|你知道|说一下|考考你，"
    )
    question = p(RECENT[k] if mode == "latest" else NORMAL[k])
    return build(mode, k, lead + question + p("||？|？|呀|呢|来着|来着？|吗？|吗|呢？|啊|啊？|?"), s)


def mixed_dialogue(r, data, protected, width):
    """Preserve the old pair losses, including actual teacher nulls and corrections."""
    from .native_pattern_learn import lesson
    from .native_pattern_rehearse import draw_rehearsal

    if width < 32 or width % 16:
        raise ValueError("expected multiples of 16 above 31")
    rows, groups = draw_rehearsal(r, data, protected, width)
    offset = groups * 4
    end = width - 4 * (width // 8)
    # Replay half the old middle examples, including competing and non-events.
    # The initial dialogue-only experiment replaced all of them.
    indices = r.sample(range(offset, end), (end - offset) // 2)
    for pos, i in enumerate(indices):
        for _ in range(256):
            row = lesson(r, data, -1, "skip") if pos == 0 else example(r, data)
            if 0 < len(row.text) < CAP and fingerprint(row.text) not in protected:
                rows[i] = row
                break
        else:
            raise RuntimeError("no admissible dialogue draw")
    return rows, groups


def sample_dialogue(r, data, protected, width):
    from .native_pattern_rehearse import draw_rehearsal

    if width < 32 or width % 16:
        raise ValueError("dialogue rehearsal expects multiples of 16 above 31")
    rows, groups = draw_rehearsal(r, data, protected, width)
    offset = 4 * groups
    end = width - 4 * (width // 8)
    # First group(s) and final tuples have a specific contrastive loss.
    # Keep them intact. The middle gets independently sampled dialogue.
    for i in range(offset, end):
        for _ in range(300):
            row = example(r, data)
            if 0 < len(row.text) < CAP and fingerprint(row.text) not in protected:
                rows[i] = row
                break
        else:
            raise RuntimeError("exhausted utterance draws")
    return rows, groups
