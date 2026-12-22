"""Counterfactual conversations. Used only for constructing student lessons.

Each pair shares a world and the question schedule. Vary a decision, assignment or past event.
The training stream is ordinary user/assistant messages. No intent, answer
address, simulator state or assistant instruction is injected at inference.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .studio import SPEAKERS
from .synthetic_long import SITES

# Two options for the same goal. The description states the only relevant
# resource for each one. A loss of one resource leaves exactly one option.
DECISIONS = (
    ("把海报立起来", "装展示架", "支架", "贴到展板上", "双面胶"),
    ("把样品运走", "装进推车", "推车", "背在身上", "背篓"),
    ("给图稿上色", "用颜料画", "调色盘", "给线稿填色", "彩铅"),
    ("做纸质纪念卡", "盖章", "印泥", "手绘", "画笔"),
    ("听一段录音", "用音箱外放", "音箱", "戴耳机听", "耳机"),
    ("进休息室", "刷卡", "门卡", "找值班员开门", "值班员"),
    ("告诉大家时间", "在群里发消息", "网络", "写到黑板上", "粉笔"),
    ("让客人看照片", "投到屏幕上", "投影仪", "翻相册", "相册"),
    ("把文件交出去", "当面递给接收人", "接收人", "交到代收点", "代收点"),
    ("收好易碎品", "塞进小盒", "小盒", "用软布包好", "软布"),
    ("包礼物", "用丝带系好", "丝带", "贴封口签", "封口签"),
    ("整理纸张", "用夹子夹好", "夹子", "订在一起", "订书机"),
    ("布置活动区", "摆盆花", "盆花", "挂彩旗", "彩旗"),
    ("记下这段旋律", "用机器录音", "录音笔", "手写谱子", "五线谱纸"),
    ("送去对岸", "坐船", "渡船", "步行过桥", "人行桥"),
    ("记录到场人数", "在纸上画正字", "表格", "点按计数", "计数器"),
    ("安排夜间照明", "打开落地灯", "插座", "点亮手电", "电池"),
    ("展示节目单", "贴纸质版", "打印机", "播放电子版", "显示屏"),
    ("标好路线", "摆箭头牌", "箭头牌", "拉引导绳", "引导绳"),
    ("处理多余的布料", "放回库房", "仓库钥匙", "装箱寄出", "邮寄箱"),
)
STORY = (
    ("船长", "登船", "灯塔", "船票", "上船吧，给你留了靠窗的位子", "船还得等一等，咱们先到岸边避避风"),
    ("茶馆老板", "喝茶", "窗边", "茶券", "趁热尝尝我新泡的这一壶", "先把壶温着，等你想喝了再倒"),
    ("画师", "看画", "画室", "画册", "我把最得意的一幅翻给你看", "那我先合上，等你点头再翻"),
    ("巡夜人", "看星星", "屋顶", "星图", "跟上我，屋顶的视野最好", "今夜就留在屋里，陪我等风停吧"),
    ("邮差", "收信", "门廊", "信封", "来，亲手交到你手里", "我收回邮包里，等你想看再来"),
    ("猫店长", "撸猫", "垫子", "小鱼干", "喵，给你摸一下下", "喵，那我自己在旁边打个盹"),
    ("山大王", "赴宴", "山寨", "请帖", "给客人添副碗筷，坐我身边来", "不勉强你，我把你的位子空着"),
    ("园丁", "赏花", "花园", "花笺", "来得正好，头一朵才开", "我先把门掩上，明天也能看"),
)
# Same event can have different interpretations. Changes of voice are explicit.
FEELINGS = (
    (
        "演出结束了",
        "舍不得散场",
        "终于能好好歇了",
        "落幕那一下，心里空了一块吧",
        "总算能把绷着的那根弦松开了",
    ),
    (
        "交完了作品",
        "怕别人看不上",
        "挺满意自己的作品",
        "交出去之后反倒开始担心别人怎么评价",
        "做好又交出去，值得为自己高兴一回",
    ),
    (
        "搬进新家",
        "有点想念老邻居",
        "盼着认识新朋友",
        "原先抬头就能见的人，一下子都不在身边了",
        "听起来你很期待和新邻居打招呼",
    ),
    (
        "比赛打完了",
        "为最后一球惋惜",
        "很享受比赛的过程",
        "最后那一下还在你脑子里回放吧",
        "能尽兴打完一场，真过瘾",
    ),
    (
        "第一次独自出门",
        "一路都挺慌",
        "感觉特别自由",
        "你一路都得自己拿主意，挺紧张的吧",
        "想往哪儿去就往哪儿去，真自在",
    ),
    (
        "店里今天没客人",
        "很担心生意",
        "正好想安静一天",
        "守着空店等人来，心里悬着呢",
        "难得清静，今天能按自己的节奏来",
    ),
    (
        "周末计划取消了",
        "有点失落",
        "如释重负",
        "原本那么期待，突然就没了着落",
        "不用赶行程了，总算可以喘口气",
    ),
    (
        "培训结束了",
        "不想和同学分开",
        "迫不及待想回家",
        "好不容易熟起来了，转眼就要分别",
        "终于能回到惦记了好久的家了",
    ),
)
TOKENS = "纸鹤 风铃 旧地图 折扇 相机 贝壳 印章 旧书 红绳 花环 小灯 围巾 书签 玻璃珠 笔记本 挂件 笛子 银扣 木牌 票夹 画笔 摆件 蝴蝶结 手套 软帽 布偶 明信片 邮票 手稿 彩带".split()
MOTIFS = "候鸟 晚潮 晨星 灯火 望舒 长风 轻雨 石榴 天河 月台 寒露 星河 月牙 松针 回声 赤松 长街 芦苇 飞雪 小巷 昨夜 云霞".split()
FAMILIES = (
    "resource",
    "reported",
    "feeling",
    "consent",
    "literal",
    "count",
    "association",
    "unknown",
    "interrupted",
    "voice",
    "habits",
    "repair",
)


@dataclass(frozen=True)
class Story:
    family: str
    turns: tuple[tuple[str, str], ...]
    # Substrings which should occur only in this version's corresponding answer.
    signatures: tuple[str, ...]

    def rows(self):
        return [dict(u=u, a=a) for u, a in self.turns]


def feasible(needs, missing):
    return tuple(i for i, resources in enumerate(needs) if not set(resources).intersection(missing))


def pair(serial, seed=71923):
    r = random.Random(seed * 100019 + serial)

    def pick(s):
        return r.choice(s.split("|"))

    who, other, third, fourth = r.sample(SPEAKERS, 4)
    loc, place, dest, away = r.sample(SITES, 4)
    obj, item = r.sample(TOKENS, 2)
    title, note = r.sample(MOTIFS, 2)
    family = FAMILIES[serial % len(FAMILIES)]
    index = r.randrange(2)
    state = r.getstate()

    def make(i):
        r.setstate(state)
        if family == "resource":
            goal, a, x, b, y = r.choice(DECISIONS)
            options = (a, b)
            needs = ((x,), (y,))
            missing = needs[i][0]
            (choice,) = feasible(needs, {missing})
            best = options[choice]
            fact = f"{who}想在{loc}{goal}。{a}得有{x}，{b}需要{y}。"
            fact += pick(
                f"只缺{missing}。|这儿唯独没有{missing}。|偏偏{missing}用不了，其他条件都满足。"
            )
            rule = pick("怎么办？|选哪条路？|你觉得哪种能行？|能给个可行的主意吗？")
            first = (
                fact + rule,
                pick(f"可以{best}。|建议{best}。|选{best}，需要的条件都在。|{best}就行。"),
            )
            why = (
                pick("另一个为什么不行？|为什么呀？|为啥这样选？"),
                f"{options[i]}得用到{missing}，眼下这个条件不满足。",
            )
            change = (
                pick(
                    f"现在反过来，只缺{needs[choice][0]}呢？|刚才我说错了，缺的是{needs[choice][0]}，别的都有。重新选。"
                ),
                f"那就{options[i]}。",
            )
            turns = (first, why, change)
            sig = (best, missing, options[i])
        elif family == "reported":
            belief, actual = (loc, place)[:: 1 - 2 * i]
            inside = f"{third}以为{obj}在{belief}"
            quote = f"{other}说：‘{inside}。’"
            story = f"{who}发来一句话：“{quote}”{fourth}去查了，{obj}其实在{actual}。"
            turns = (
                (story + pick("它究竟在哪？|查到的是哪个地方？|我要去拿它，去哪？"), actual),
                (pick("最里面说的是谁的看法？|谁猜错了？|哪一个人对位置有误解？"), third),
                (pick(f"{third}原以为在哪儿？|最里面的人当时想的是哪儿？"), belief),
                (pick("把内层引号里的字照写，不要标点。|只要最里面那句，去掉句号和引号。"), inside),
            )
            sig = (actual, "", belief, belief)
        elif family == "feeling":
            event, *more = r.choice(FEELINGS)
            a, b = more[:2][:: 1 - 2 * i]
            v, w = more[2:][:: 1 - 2 * i]
            phrase = pick(f"说实话我{a}|{who}问我的感受，我说我{a}|我跟{who}提过，我{a}")
            turns = (
                (
                    f"{loc}那边，{event}。{phrase}。" + pick("听我说说吧。|不想听大道理。|你能懂吗？"),
                    v + "。",
                ),
                (pick("我说的是哪种感受？|用我的原话形容我的心情。|刚才我是怎么说的？"), a),
                (pick(f"现在不一样了，我{b}。|过了一会儿，我倒是{b}。"), w + "。"),
            )
            sig = (v, a, w)
        elif family == "consent":
            role, act, scene, prop, yes, no = r.choice(STORY)
            agree, decline = (
                pick("我想|我很乐意|我正想|我当然愿意"),
                pick("我今天不想|等等，我暂时不想|算了，我不打算"),
            )
            first, second = (agree, decline)[:: 1 - 2 * i]
            v, w = (yes, no)[:: 1 - 2 * i]
            prompt = pick(f"咱们演一段，你是{role}，我是{who}。|接戏，你来当{role}，我演{who}。")
            turns = (
                (prompt + f"（我在{scene}朝你摆摆手）{first}{act}。", v + "。"),
                (pick("还记得我叫什么吗？|先叫我一声名字。"), who + "。"),
                (pick(f"我改主意了，{second}{act}。|（看了一眼{prop}）{second}{act}。"), w + "。"),
                (pick("出戏吧，你刚在演什么？|停，刚才你的角色是谁？"), f"我演的是{role}。"),
            )
            sig = (v, "", w, "")
        elif family == "literal":
            one, two = (f"{who}给{other}送了{obj}", f"{third}把{item}借给{fourth}")[:: 1 - 2 * i]
            left, right = (obj, item)[:: 1 - 2 * i]
            prompt = pick(
                f"两句台词是「{one}」「{two}」。|剧本有两行，头一行写“{one}”，第二行写“{two}”。"
            )
            turns = (
                (
                    prompt
                    + pick("只复述第一句，别加引号。|照写前一句，不加解释。|原样重复排在前面的那行。"),
                    one,
                ),
                (pick("换后一句。|再来第二句。|现在只取另一句。"), two),
                (pick("把第一句里提到的东西单独写出来。|头一句讲到了什么物件？"), left),
            )
            sig = (left, right, left)
        elif family == "count":
            k = r.randrange(4, 38)
            delta = r.randint(1, min(k - 1, 14))
            add, remove = pick("又收到|又拿到|又领到"), pick("送出去|用掉|分出去")
            change = (add, remove)[i]
            count = k + delta * (1 - 2 * i)
            turns = (
                (
                    f"{loc}的{who}有{k}张{obj}图案的贴画，{change}{delta}张。"
                    + pick("现有几张？|总数变成了多少？|还剩下几张呢？"),
                    f"{count}张。",
                ),
                (pick("算式呢？|给我列一下式子。|只写算式。"), f"{k}{'+-'[i]}{delta}={count}"),
                (pick("后来又领了一张呢？|再添一张会有几张？"), f"{count + 1}张。"),
            )
            sig = (str(count), "+-"[i], str(count + 1))
        elif family == "association":
            p, q = (obj, item)[:: 1 - 2 * i]
            u, v = (loc, place)
            x, y = (title, note)
            story = pick(
                f"上周去{u}时，{who}把{p}交给我，给这件东西取名“{x}”。到{v}时，{other}给了我{q}，取名“{y}”。|我在{u}收下了{who}的{p}，小名叫{x}。叫{y}的{q}则是{other}在{v}送的。"
            )
            turns = (
                (story + pick(f"你知道{x}是什么吗？|{x}指的是哪个物件？"), p),
                (pick(f"顺便问下，{other}是在哪给的？|另一件是在哪儿收到的？"), v),
                (pick(f"那{q}有个什么别称？|{q}的名字还记得吗？"), y),
                (pick(f"要还{p}该找谁？|{p}来自哪位？"), who),
            )
            sig = (p, "", "", "")
        elif family == "interrupted":
            goal, a, x, b, y = r.choice(DECISIONS)
            prop, _ = (x, y)[:: 1 - 2 * i]
            _, best = (a, b)[:: 1 - 2 * i]
            intro = f"{who}打算{goal}，可以{a}，也可以{b}。前者需要{x}，后者得有{y}。"
            ask = pick("你先听我说，还有下文。|别急着选。|先记一下，条件我接着说。")
            distractor = pick(
                f"岔个话，{third}在{loc}，{other}在{away}。谁在{away}？|顺便，{other}住{away}，而{fourth}住{dest}，谁住{away}？"
            )
            turns = (
                (
                    intro + pick(f"现在没法用{prop}，其余都可以。|现在一切齐全，就少了{prop}。") + ask,
                    pick("嗯，你接着说。|好，我先听着。|好。"),
                ),
                (distractor, other),
                (
                    pick(
                        f"回到{who}的问题，你会选哪个办法？|接着刚才那事。怎么选？|扯远了，刚才那两种你建议哪种？"
                    ),
                    f"可以{best}。",
                ),
                (pick("刚才说了哪条限制？|当时什么条件不满足？"), f"用不了{prop}。"),
            )
            sig = ("", "", best, prop)
        elif family == "voice":
            recipient, source = (who, other)[:: 1 - 2 * i]
            message = pick(f"我到了{loc}，你在哪儿|我明天会去{loc}找你|你的{obj}在我这儿")
            pitch = pick(
                f"{source}请我转告{recipient}：“{message}。”|{source}对着{recipient}说：“{message}。”"
            )
            turns = (
                (pitch + pick("这里面的“我”是谁？|引号里第一人称说的是谁？"), source),
                (pick("听这句话的人呢？|里面的“你”说的是谁？"), recipient),
                (
                    pick("用说话人的身份把引号里的话再说一次。|只要原话，保留原来的人称。"),
                    message + "。",
                ),
                (
                    pick("里面这句话是你亲身经历的吗？|这是发生在你自己身上的事吗？"),
                    f"没有，这是{source}的话。",
                ),
            )
            sig = (source, recipient, "", source)
        elif family == "habits":
            first, last = (title, note)[:: 1 - 2 * i]
            which = pick("周一|星期二|月初|头一天")
            thing = pick("练琴|看书|复习|画画|写日记|值班")
            story = f"{who}在{loc}{thing}时，两个房间都能用，分别叫{title}和{note}。{which}去了{last}，之后一连五次都去{first}。"
            turns = (
                (story + pick("照这个习惯，下回更可能去哪？|只说比较常去的那个屋子的名字。"), first),
                (pick("第一回去的也是这个吗？|开始那次呢？"), f"第一回去的是{last}。"),
                (
                    pick("那能打包票说下次肯定去常去的屋子吗？|能确定明天就这么安排了吗？"),
                    pick("不能，过去的选择只能作参考。|不能，还没听说新的安排。"),
                ),
                (
                    pick(f"刚问过，下一次定在{last}，所以到底去哪？|现在确定下一回去{last}。新安排呢？"),
                    last,
                ),
            )
            sig = (first, last, "", last)
        elif family == "repair":
            owner, bystander = (who, other)[:: 1 - 2 * i]
            work = pick("唱歌|跳舞|跑步|做陶器|搭积木|学吉他|卷花纸|剪纸|钓鱼|看海|听故事")
            fail = pick("演砸了|没赶上|弄丢了门票|临时走了|一直没露面")
            story = f"{owner}喜欢{work}，{bystander}很少提这事。{third}说{bystander}上周{fail}。"
            turns = (
                (story + pick(f"谁爱{work}？|这段里提到谁的爱好？"), owner),
                (
                    pick("凭哪句话这么说？|你从哪听出来的？|解释一下理由。"),
                    f"你说过“{owner}喜欢{work}”。",
                ),
                (
                    pick(
                        f"既然这样，{bystander}肯定讨厌{work}？|那是不是可以认定{bystander}不喜欢{work}？"
                    ),
                    f"不能。很少提起{work}，也可能喜欢。",
                ),
                (
                    pick(
                        f"我刚问了，{bystander}其实也很喜欢。都有谁喜欢？|{bystander}告诉我自己也喜欢。两个人是谁？"
                    ),
                    f"{owner}和{bystander}。",
                ),
            )
            sig = (owner, owner, "", "")
        else:
            p, q = (loc, place)[:: 1 - 2 * i]
            claim = pick(f"{who}猜{obj}也许会留在{p}。|要是{obj}放在{p}就方便了，{who}也这么觉得。")
            turns = (
                (
                    claim + pick("就凭这句能确定实际在哪吗？|说说它真实的位置。"),
                    pick("还不能确定。|缺少实际位置的消息。|现在没有确切的地点。"),
                ),
                (pick("刚才设想的地点呢？|说的是哪儿？"), p),
                (
                    pick(
                        f"{other}找到了，在{q}，那现在呢？|刚收到{other}的消息，确认在{q}。有结论了吗？"
                    ),
                    f"在{q}。",
                ),
                (pick(f"那{item}呢？|顺带问下，{item}现在又在哪里？"), f"还没有{item}的位置线索。"),
            )
            sig = ("", p, q, "")
        return Story(family, turns, sig)

    return make(index), make(1 - index)
