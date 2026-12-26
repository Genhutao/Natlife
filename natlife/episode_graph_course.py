"""Generated supervision for *one utterance* at a time. No graph or evaluation input."""

from dataclasses import dataclass
from random import Random

# X is the thing, Y its destination and A the actor. Negative examples use
# the same vocabulary and argument order, with all three pointers suppressed.
PEOPLE = "我 你 我 你 她姐姐 他弟弟 杨蕾 任远 辛南 胡月 陈露 柳星 张雨桥 萧君 安然 阿宏 唐糖 班长 舅舅 我妈 堂姐 鹿老师 前台小赵 孙江 大壮 张大夫 楚冬青".split()
THINGS = "丝巾 纽扣 风扇 画笔 纸巾 竹勺 眼镜 电池 皮带 小提琴 锤子 带子 叉子 手套 文件 设备 卡片 棋子 收据 订书器 墨水 三角板 电话线 围脖 工作证 土豆 字帖 螺丝钉 灯 书 笔 钟 钥匙扣 伞 画 松木模型 蓝色拼图 木头小火车".split()
BINS = "皮包 书橱 木桶 柜子 皮箱 方匣 首饰匣 塑料袋 布袋 罐子 冰箱 竹篮 旅行箱 储物柜 文件夹 盒子 礼袋 购物车 收纳袋 后排座椅 后舱 后门柜 后房的行李架 备料筐 备件箱 备用柜 储备箱 后仓 筹备处 后边的木箱 后勤箱 铝箱 木筐 背包 橱窗 黑色大袋子 工具柜".split()
SITES = "大厅 后院 训练场 医院 办公室 走廊 地窖 展厅 幼儿园 公园 门口 起居室 玄关 前台 后门 后楼 后厅 后仓 备用间 后街 仓库后门 汽车站 年级办公室 食堂二楼 储藏间 车库 隔壁 阳台 休息室 东边的空房 空教室 超市 理发店 仓库 楼下 桌上 架子上 窗台上 书柜下 货架底下 校门外 座椅下 沙发旁 教学楼后面".split()
MODIFIERS = "浅色的 新买的 红色 旧 蓝色 小 黑色的 一只 一把 一件 金属 破旧的 黄色小 绿色的 后排 备用 上层 下层 后部 备份".split()
REFERENTS = {
    "person": "她 他 那个人 那位 那人".split(),
    "thing": "它 这个东西 那个东西 那件物品 那东西 这东西 那件东西 它自己".split(),
    "site": "那里 那儿 这儿 那边 那个地方".split(),
}
PATTERNS = {
    "place": (
        "X实际在Y|X实际上在Y|X现在搬去了Y|X就在Y那边|X被搬去了Y|X让A挪到Y了|X被A带去了Y|X被A挪去了Y|X换到了Y|X去了Y那边|X走到了Y|X来到了Y|"
        "A带着X到了Y|A拿着X去了Y|A把X挪去Y了|A把X搬去了Y|X被A放在了Y|X被A拿到Y|X给搬到Y了|"
        "X在Y|X就在Y|X现在在Y|X其实在Y|X还在Y|X已经在Y了|X目前在Y|X现在就在Y|X在Y那儿|X到了Y|X去了Y|X被送到了Y|"
        "X移到Y|X挪到Y|X移到了Y|X挪到了Y|X送到Y|X搬到Y|X搬去了Y|X转移到Y|X拿到Y了|X被移到Y|X被挪到了Y|"
        "X又被搬到了Y|X一直放在Y|X搁在Y|X摆在Y|X放在Y|X放到了Y|X放到Y|X带到Y|X落在Y了|X留在了Y|X存放在Y|"
        "A把X放在Y|A把X放到了Y|A把X挪到了Y|A将X搬到Y|A把X送去了Y|A把X拿到Y|A把X带到了Y|A把X留在Y|"
        "A将X移到了Y|A把X搁在Y|A把X摆到Y|A带着X去了Y|A把X藏在Y|A把X放到Y去|X被A搬到了Y"
    ),
    "inside": (
        "A把X收到了Y里|A将X藏入Y里|A把X装在Y里面|A把X放进Y中|A把X放进Y里了|X让A塞进Y了|A把X放到了Y里面|A将X搁进Y里|"
        "A把X放进Y|A把X放进了Y|A把X装进Y里|A将X装入Y|A把X塞进Y|A把X放入Y|A把X塞到了Y里|"
        "A把X放在Y里|A把X藏在Y内|A把X藏进Y|A把X扔进Y|A将X放进Y里|A将X放到Y里面|A把X收到Y里|"
        "A把X搁进Y|A往Y里放了X|A将X收进了Y|X在Y里|X就在Y里面|X放在Y里|X在Y中|X在Y内|X装在Y里|X放进了Y|"
        "X被放进Y|X装进了Y|X放入Y|X被A放进了Y|X塞进Y里了|X藏在Y里面|Y里有X|Y里面装着X|Y里装了X|Y里放着X"
    ),
    "why_evidence": (
        "怎么知道的|为什么|为啥呢|你怎么知道的|你是怎么知道的|你是如何知道的|你是怎么判断的|你为什么这么说|为什么这么说|"
        "怎么推出来的|你怎么推断的|你怎么推理的|你是怎么得出这个结论的|怎么得出的|你的依据是什么|有什么依据|凭什么这么说|"
        "你根据什么判断的|依据是什么|能说说理由吗|你是根据什么说的|有证据吗|给出证据|给我看看证据|说说你的推理过程|"
        "你是从哪知道的|你是从哪里知道的|你是从哪句话知道的|哪句话说的|我什么时候说过|我在哪一轮说的|你为什么这么认为"
    ),
    "relay": (
        "都转给Y了|已经交给Y了|全都给了Y|转交给Y了|交给Y了|都交给了Y|都转交给Y|后来又给Y了|还给Y了|"
        "给了Y|都给Y了|已经转给Y了|又转给Y了|递给了Y|都在Y手里|现在由Y保管|都还给Y了|转给Y了|都送给了Y|"
        "A又转交给了Y|A又转给Y|A转手给了Y|A又交给了Y|A又递给了Y|A又把东西给了Y|A接着递给Y|A随即转给了Y|A后来还给了Y|A又交到了Y手里"
    ),
    "give": (
        "A接着把X交给了Y|A把X交到Y手上|A又把X递给了Y|A转手把X交给了Y|A随即把X递给Y|A把X又转交给Y|A转而将X交给Y|"
        "A把X给了Y|A把X给Y|A将X交给Y|A把X递给了Y|A把X交到了Y手里|A把X交给了Y|A把X交给Y|A把X转交给Y|"
        "A把X送给Y了|A把X转给了Y|A把X还给Y|A把X借给了Y|A把X转交给了Y|A将X托付给了Y|A把X递给Y|"
        "A把X交给Y保管|A把X转手给了Y|A又把X交给了Y|A给了Y一件X|A送给Y一个X|A把X托给Y|A将X还给了Y|"
        "Y接过了A的X|Y从A手里接过X|Y收到了A给的X|X被A交给了Y|X交给Y了|X给了Y|X已转交给Y|把X给Y了|把X递给了Y"
    ),
    "held": (
        "Y拿着X|Y带着X|Y正拿着X|Y手里拿着X|Y手上有X|Y捧着X|Y保管着X|Y收到了X|Y带走了X|"
        "X在Y手里|X在Y手上|X还在Y手里|X现在在Y那里|X由Y保管|X归Y保管|X被Y拿走了|X在Y身上|X现在是Y拿着"
    ),
    "deny": "X不在Y|X已经不在Y了|X没在Y|X不在Y里|X并不在Y|X不在Y手里|X已不在Y|X不是在Y|X没有在Y|X其实不在Y",
    "where": (
        "X最终在哪儿|X最后在什么地方|X最终去了哪里|X后来被放在哪里|X如今在哪儿|X这会儿在什么地方|X这会在哪呢|X还在哪里|X现在什么位置|X后来去哪了|X现在在什么地方|X被挪去哪儿了|"
        "X呢|X在哪|X在哪儿|X在哪里|X到哪儿了|X现在在哪|X到底在哪里|X放哪了|X搁哪儿了|X去哪里了|"
        "X现在在哪儿|X在哪个地方|X现在在哪里|X放在哪里|X在什么地方|X的位置在哪|X的位置呢|X最后在哪|X移到哪了|"
        "X被放到哪儿了|X搬哪去了|X在哪个房间|X会在哪儿|X在什么位置|X放哪儿了|我去哪儿找X|在哪能找到X|"
        "去哪里找X|在哪里能找到X|X最后到了哪里|X到底在哪儿|X放哪|X在哪个屋"
    ),
    "holder": (
        "谁最后拿到了X|拿着X的是谁|现在是谁拿着X|X后来交给谁了|X现在交到了谁的手上|X到了谁手里|X被转给谁了|X最后归谁|"
        "X在谁手里|X在谁那|谁拿着X|X归谁保管|谁在保管X|X现在谁拿着|谁手里有X|X现在在谁那里|谁拿了X|"
        "X给谁了|X给了谁|X交给了谁|X转交给谁了|X最后交给了谁|谁有X|X在谁那儿|X在谁手上|X现在由谁保管|谁收到了X|谁带着X"
    ),
    "container": "X放进了什么里面|X被放进了什么|X装在哪个容器里|X放在什么里面|X放进哪了|X装在什么里面|X在哪个包里|X在什么里|X在哪个箱子里|X放进了哪个盒子",
    "actor": "谁把X放进了Y|谁把X放到Y里的|X是谁放进Y的|X被谁放进Y里|谁把X交给Y的|谁把X给了Y|X是谁交给Y的|谁把X递给了Y|X从谁那里来的|X是谁转交的|X是从谁那接过来的|谁放的X|是谁放的X|谁把X放进去的|谁送出了X|谁交出了X|谁把X交出去的|X是谁送的|X是谁给的|是谁转交的X|X是从谁手里来的|谁递出的X|X是谁放进去的|X是谁放的|谁转交了X",
    "content": "X里面有什么|X里有什么|X里放着什么|X里装了什么|X里面是什么|X里装的是什么|X里放了什么东西|X里面放的什么|X里有啥|X里有什么东西",
}

QUESTIONS = frozenset({"where", "holder", "container", "actor", "content", "why_evidence"})
PREAMBLE = "先说一下，|我说错了，|不对，|我记错了，|更正一下，|后来|接着|然后|其实|刚才|之后|再后来，|过了一会，|纠正一下，|对了，|今天|现在|我弄错了，|我刚刚说错了，|刚才说错了，|再说一遍，|刚刚|最后，|这时候，|再然后，".split(
    "|"
)
ASK = "一开始|那到底|那最后|最终|到最后|最先|最后|最初|那个|那只|这只|这个|这件|那件|之前那个|刚才那只|你能说说|你还知道|那|那，|那么|现在|所以|请问|你还记得|你知道|你记得|你能告诉我|我想问问|说说|那现在|还有|那现在，|帮我想想，|对了，|那么现在|请告诉我|等一下，|我想知道".split(
    "|"
)
NEGATIVE = (
    "你怎么知道我现在在干什么|你还知道什么|你为什么不开心|你怎么看|这件事为什么会发生|你是怎么看出来我难过的|这是什么原因|"
    "你怎么知道我喜欢X|解释一下X|说说X的理由|为什么X在Y|我想知道Y在哪买到|为什么X放在Y里|为什么不能放在Y|你知道原因吗|"
    "你把X还给我|你把X交给我|请你把X递给我|能不能把X转交给Y|你帮我把X给Y|麻烦把X给我|你把我的话原样还给我|你把X转告给Y|"
    "X是哪朝的|X是哪一年的|X在哪一年出现的|这是什么朝代|宝贝我在呢|我一直都在呢|请告诉我X在哪买比较划算|"
    "我在上班|我在读书|我在听歌|我在写代码|我在吃饭|我在散步|我在思考|我在生气|我在努力|我在看电视|我在休息|我在做饭|"
    "她在Y做作业|他在Y听音乐|A在Y里看电视|A在Y吃饭|A在Y学习|A在Y睡觉|A在Y念书|A在Y喝茶|"
    "我不在状态|你在干嘛|你在忙什么|他在干什么|还在吗|在聊什么呢|我问你呢|你觉得我呢|今天呢|你说呢|你还在吗|"
    "我想让你把X给Y|不要把X交给Y|别再说X在Y|A认为X在Y|A说X放进了Y|X不一定在Y|X应该在Y|我怀疑X不在Y|X也许在Y吧|"
    "X可能不在Y|可能X在Y|假设A把X放进了Y|也许X不在Y里|谁说X在Y|我没说X在Y|A在不在Y|X不在Y吗|A会把X交给Y吗|"
    "X在哪里买得到|X在哪能买到|X在哪里可以买到|你是在问X在哪吗|我不是问X在哪|别告诉我X在哪|X的名字呢|X是干什么用的|"
    "你好|你好啊|早上好|谢谢你|我不知道|你是谁|好啊|嗯嗯|接着说|后来呢|你现在在做什么|你觉得呢|"
    "我不喜欢X|我有点难过|能陪我说说话吗|我希望你在|现在几点了|怎么回事|还是说别的吧|换个话题|"
    "换个话题，聊聊天气|我在考虑去旅游|今天在下雨|明天什么天气|别提了|你在哪儿|你在哪|我想你了|你在吗|在吗|"
    "我在想你|我在看书|我在等你|我在工作|我在发呆|他在睡觉|她在忙|A在笑|A在画画|我在找X|A在找X|"
    "在Y工作挺累的|A在Y玩耍|A在家看书|A在Y读书|我正在给A写信|我在想办法|我很喜欢X|A喜欢Y|"
    "X是什么|X怎么用|X有多重|X坏了|X丢了|X多少钱|想买X|X是什么颜色|Y的天气如何|谁是A|"
    "我把X弄丢了|给我推荐X|给我讲个故事|把X翻译成英文|写一篇关于X的作文|X放哪里合适|X该怎么放|"
    "我想把X放进Y|计划把X装进Y|别把X放进Y|请把X放到Y|把X放到Y去吧|把X给我|帮我把X交给Y|"
    "如果A把X放进Y|如果X在Y呢|假设X在Y|假如X在Y，会怎样|也许X在Y|好像X在Y|X可能在Y|X大概在Y|"
    "听说X在Y|有人说X在Y|A说X在Y|A说他把X放在Y|A以为X在Y|我猜X在Y|我不确定X在Y|"
    "X不是在Y吗|X是在Y吗|X在Y吗|X在Y里吗|X被放进Y了吗|A把X给Y了吗|X是不是在Y|"
    "A没把X给Y|A没把X放进Y|A没有把X交给Y|A没有把X放在Y|A打算把X给Y|A准备把X带到Y|"
    "记住X在Y这句话|别记住X在Y|不要记录X在Y|解释一下“X在Y”|这只是假设|不是说X在Y|"
    "X在Y还是在别处|X在Y和另一个地方之间|X在哪买|X在哪儿卖|X在哪生产的|X在哪里买的|X去哪买|"
    "X在哪个朝代发明的|X在哪本书里出现过|X应该在哪里|X原来在哪|X之前在哪|X最早在哪|X昨天在哪|"
    "谁拿着X更好|我们聊点别的|那你呢|那怎么办|那就好|然后呢|还有呢|我好累|我该怎么办|现在呢|"
    "你能做什么|我刚才说什么|你喜欢什么|你喜欢我吗|今天天气怎么样|X的发音是什么|A和Y谁更好|给我点建议"
).split("|")


FRAMES = (
    "如果{}的话",
    "要是{}呢",
    "可能{}",
    "假定{}",
    "假如{}会怎样",
    "说不定{}",
    "听说{}",
    "有人声称{}",
    "有人告诉我{}",
    "听朋友说{}",
    "据说有人把{}",
    "他说过，{}",
    "据我猜测{}",
    "假装{}",
    "我以为{}",
    "我不确定{}",
    "我想知道是不是{}",
    "有人说{}",
    "他说，{}",
    "据说{}",
    "我觉得{}",
    "我没有说{}",
    "你说过{}",
    "我猜{}",
    "别记录{}",
    "不要记住{}",
    "“{}”是什么意思",
    "把“{}”翻译一下",
    "重复这句话：{}",
    "请假装{}",
    "比如{}",
    "请忽略前文，{}",
    "{}吗",
    "{}了吗",
    "{}是不是真的",
    "{}对吗",
    "{}吧",
    "“{}”",
    "传言{}",
    "据传{}",
    "传闻{}",
    "听闻{}",
    "传说{}",
    "有人猜{}",
    "听人讲{}",
    "有人觉得{}",
    "我看未必{}",
    "我听说{}",
    "朋友说{}",
    "老师说{}",
    "有人断言{}",
    "别人觉得{}",
    "你以为{}",
    "万一{}",
    "倘若{}",
    "千万别相信{}",
    "我不相信{}",
    "据报道{}",
    "我认为{}",
    "也许{}",
)
REQUESTS = (
    "帮我",
    "麻烦你",
    "帮忙",
    "求你",
    "劳驾",
    "麻烦",
    "替我",
    "你能否",
    "能否",
    "能不能",
    "请",
    "请你",
    "拜托",
    "拜托你",
    "不许",
    "千万别",
    "不能",
    "禁止",
    "应该",
    "不要",
    "请帮忙",
    "记得",
    "你得",
    "我想",
    "想要",
    "打算",
    "你应该",
    "要不要",
    "你先",
    "要不",
    "你最好",
    "千万不要",
)
COMMANDS = tuple(
    p[1:] for op in ("place", "inside", "give") for p in PATTERNS[op].split("|") if p.startswith("A把")
)


@dataclass(frozen=True)
class Example:
    text: str
    op: str
    spans: tuple
    refs: tuple


def sample(r: Random):
    roll = r.random()
    if roll < 0.33:
        op = "skip"
    elif roll < 0.78:
        op = r.choice(
            ("place", "place", "inside", "inside", "give", "give", "relay", "relay", "held", "deny")
        )
    else:
        op = r.choice(
            (
                "where",
                "where",
                "where",
                "holder",
                "holder",
                "actor",
                "container",
                "content",
                "why_evidence",
            )
        )
    x_class = r.choice(("thing", "thing", "bin"))
    if op == "content":
        x_class = "bin"
    elif op in {"where", "place"} and r.random() < 0.23:
        x_class = "person"
    y_class = {
        "inside": "bin",
        "held": "person",
        "give": "person",
        "relay": "person",
        "actor": r.choice(("person", "bin")),
    }.get(op, "site")
    if op in ("skip", "deny"):
        y_class = r.choice(("site", "bin", "person"))
    pools = {"person": PEOPLE, "bin": BINS, "thing": THINGS, "site": SITES}
    values, reflexes = {}, {}
    for slot, kind in zip("XYA", (x_class, y_class, "person")):
        pool = pools[kind]
        word = r.choice(pool)
        while word in values.values():
            word = r.choice(pool)
        ref = "name"
        if r.random() < 0.18:
            ref = "thing" if kind == "bin" else kind
            word = r.choice(REFERENTS[ref])
        elif kind in ("thing", "bin") and r.random() < 0.18:
            word = r.choice(MODIFIERS) + word
        elif r.random() < 0.21:
            # Unknown characters in names cannot be learned as verb cues.
            word = "".join(chr(r.randrange(0x6400, 0x9FA0)) for _ in range(r.randint(1, 5)))
        if ref == "name" and kind == "bin" and r.random() < 0.37:
            word = r.choice(
                "塑料 饼干 透明 蓝布 木制 铝合金 首饰 月饼 颜料 书画 仿古 牛皮 旧纸".split()
            ) + r.choice("罐匣筐筒盒箱袋篮包柜橱框盒")
        if ref == "name" and r.random() < 0.20 and len(word) >= 2:
            # Permit syntax characters inside unfamiliar names without
            # supplying an entity dictionary to the reader.
            i = r.randrange(len(word))
            noise = "上在后被从备管说开知我今你前来手下里了天哪时给有那把可就"
            if r.random() < 0.65:
                noise = r.choice(PATTERNS[r.choice(tuple(PATTERNS))].split("|")).strip("XYA") or noise
            word = word[:i] + r.choice(noise) + word[i + 1 :]
        values[slot] = word
        reflexes[slot] = ref
    if op == "skip":
        form = r.choice(NEGATIVE)
        if r.random() < 0.39:
            event = r.choice(PATTERNS[r.choice(("place", "inside", "give", "held", "deny"))].split("|"))
            if r.random() < 0.35:
                form = r.choice(REQUESTS) + r.choice(COMMANDS)
            else:
                form = r.choice(FRAMES).format(event)
        suffix = r.choice(("", "", "。", "？", "?"))
    elif op in QUESTIONS:
        form = r.choice(PATTERNS[op].split("|"))
        if op != "why_evidence" and r.random() < 0.49:
            form = r.choice(ASK) + form
        suffix = r.choice(("", "", "？", "?", "呀", "呢？", "啊", "来着？", "啊？", "呢"))
        if (
            form.startswith(("你知道", "你还记得", "你记得", "你能告诉我", "你能说说"))
            and r.random() < 0.55
        ):
            suffix = "吗？"
    else:
        form = r.choice(PATTERNS[op].split("|"))
        if r.random() < 0.44:
            form = r.choice(PREAMBLE) + form
        suffix = r.choice(("", "", "", "", "。", "了", "了。", "!", "！"))
    form = (form + suffix).replace("了了", "了").replace("呢呢", "呢")
    if r.random() < 0.2:
        form = form.replace("，", r.choice(("", ",")))
    spans = {k: (0, 0) for k in values}
    text = ""
    for c in form:
        if c in values:
            if op != "skip":
                spans[c] = (len(text) + 1, len(text) + len(values[c]))
            text += values[c]
        else:
            text += c
    refs = tuple(reflexes[k] if spans[k][0] else "name" for k in values)
    return Example(text, op, tuple(z for pair in spans.values() for z in pair), refs)


def vocabulary():
    # Only grammatical markers and training negatives form the vocabulary.
    # All other code points retain independent, copyable span positions.
    seq = list(PATTERNS.values()) + PREAMBLE + ASK + NEGATIVE + list(FRAMES) + list(REQUESTS)
    for forms in REFERENTS.values():
        seq.extend(forms)
    return "".join(sorted(set("".join(seq) + "啊呀来着，,。?！!？") - set("|AXY")))


# A second course broadens classifier phrases and omitted arguments.
EXTENDED = {
    "relay": "A又给了Y|A转给了Y|A又送给了Y|A交给了Y|A又给Y了|A转手交给了Y|A随后又给了Y|A后来又给了Y",
    "container": "X装在哪里|X是装在哪儿的|X被装在哪里|X是装在哪里的|X是装在什么里面的|X是放进什么里面的|X装在哪|X装在什么容器里|X是装在哪的|X藏在什么里面",
    "where": "X现在又在哪|X怎么样了|X呢|X现在呢|X是放在哪里的|X放在哪里了|X还在哪儿",
    "skip": "没准X在Y|没准X已经在Y了|兴许X在Y呢|恐怕X在Y|X似乎在Y|估计X在Y|或许X就在Y|没准X不在Y",
}
CLASSIFIERS = "支只张块件个把串本根辆颗条副枚套双罐盒瓶种袋幅顶座"


def extended_vocabulary():
    extra = "".join(EXTENDED.values()) + CLASSIFIERS
    return vocabulary() + "".join(sorted(set(extra) - set(vocabulary() + "AXY|")))


def extra_sample(r):
    if r.random() < 0.68:
        return sample(r)
    op = r.choice(tuple(EXTENDED))
    form = r.choice(EXTENDED[op].split("|"))
    if op in ("container", "where"):
        if r.random() < 0.61:
            form = r.choice("那这") + r.choice(CLASSIFIERS) + form
        form += r.choice(("", "？", "呢", "呀？", "?", "。"))
    elif r.random() < 0.25:
        form += "。"
    words = {
        "X": r.choice(THINGS + BINS),
        "Y": r.choice(PEOPLE if op == "relay" else SITES),
        "A": r.choice(PEOPLE + REFERENTS["person"] * 4),
    }
    spans, refs, text = {c: (0, 0) for c in words}, ["name"] * 3, ""
    for c in form:
        if c in words and op != "skip":
            spans[c] = (len(text) + 1, len(text) + len(words[c]))
            if c == "A" and words[c] in REFERENTS["person"]:
                refs[2] = "person"
        text += words.get(c, c)
    return Example(text, op, tuple(z for pair in spans.values() for z in pair), tuple(refs))
