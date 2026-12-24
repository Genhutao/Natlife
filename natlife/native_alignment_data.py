"""Paired, synthetic Chinese observations for training the existing phase writer.

Build a proposition before choosing either surface. Keep the same words in
two unlike contexts, replace one part of its address, or substitute just the
answer while leaving the query identical. No probe supplies a word or frame.
"""

from .native_boundary_data import perturb
from .native_discourse_data import denials, pick, unreal
from .native_phase_data import unsupported
from .spoken_fit import SPEC, VOCAB, draw


KINDS = (*SPEC, "separate")
LOCATION = ("route", "update", "verify", "where", "separate")
OBJECTS = "标签纸 陶罐 便携灯 皮带 肩包 文件夹 软尺 鞋刷 隔热垫 卡套 修正带 铁夹 包装袋 水彩盒 烤盘 记事板 电池 贴画".split()
SPACES = "衣箱 药柜 洗衣机 小凳 靠椅 壁橱 木架 水槽 花盆 矮桌 长椅 纸篓 冰柜 地毯 枕头 书袋 书柜 工具台 书桌 置物架 折叠床".split()
RELATIVE = "旁 旁边 上方 下面 上 里 下 后头 那一侧 里头 上头 旁的架子上 背面 底下 外面 右边 手边 左侧 后面 正上方 边 边上".split()
TASKS = "画水彩 刷鞋 裁布 练球 打绳结 榨果汁 做饼干 学日语 绣花 烫衬衣 洗窗帘 骑行 翻杂志 写明信片 包馄饨 练笛子 踢毽子 插花 练书法".split()
PEOPLE = "小罗 周工 毛师傅 姚佳 季林 邵姐 艾晴 刘师傅 柯老师 陈昕 罗叔 黎阿姨 大江 苗苗 老贺 庄想 笑笑 何满 施琪 萱萱".split()
NOUNS = "旅人 候车员 侦探 快递员 旅馆老板 导演 修鞋匠 航海家 护士长 飞行员 讲解员 医生 记者 值班员 演员 诗人 管家 游客".split()


def term(r, slot, env, kind):
    """Reuse the teaching vocabulary and compose unfamiliar constituents."""
    for _ in range(64):
        if slot in "XY":
            w = r.choice(OBJECTS)
        elif slot in "LM":
            w = r.choice(SPACES) + r.choice(RELATIVE)
        elif slot in "JK":
            w = r.choice(OBJECTS if kind == "choice" and r.random() < 0.6 else TASKS)
        elif slot in "AB":
            w = r.choice(NOUNS if kind == "scene" else PEOPLE)
        else:
            w = r.choice(VOCAB[slot])
        if r.random() < 0.35:
            w = r.choice(VOCAB[slot])
        if all(not v or (w not in v and v not in w) for v in env.values()):
            return w
    raise ValueError("could not sample disjoint terms")


def frames(r, kind):
    """Compose clauses and questions independently of referents."""
    def p(s):
        return pick(r, s)

    gap = p("，|，|。|，|，|；|，然后|，至于|，另外|，而|，不过")

    def both(a, b):
        return a + gap + b if r.randrange(2) else b + gap + a

    who = p("谁|哪位|哪个人|谁呀|什么人|哪一个|哪位朋友")
    place = p("哪里|哪儿|什么地方|哪个地方|哪边|啥地方|哪个位置|哪一处")
    verb = p("搁|放|藏|收|留|摆|放回|寄存|塞|移|挪|放置")
    prep = p("在|在|到|到|去|")
    seek = p("找|取|拿|找回|取走|拿回|取出|拿走|取回|找到|拿到")
    q = p(
        f"X最后是{verb}在{place}的|{seek}X的话该去{place}|X要去{place}{seek}|"
        f"要{seek}X我就得跑到{place}去|我想把X拿回来，得去{place}|"
        f"去{place}{seek}X就行|我该上{place}去{seek}X|X这回在{place}|"
        f"那我去{seek}X，上{place}啊|这会儿X到底在哪|X现在是给{verb}到哪去了|"
        f"我上回说的X，最后在{place}来着|X给我说个准地方，我去拿|"
        f"再想想X是从{place}{seek}的|想用X要跑哪一趟|{place}能让我{seek}X"
    )
    if kind == "where":
        return p(
            f"我先去了一趟M，顺路把X{verb}{prep}L了|在M整理完东西，X给我{verb}{prep}L了|"
            f"记得去L{seek}X，我今早才放那|我看见X了，就在L|你问起的X我{verb}{prep}L啦|"
            f"X我给你{verb}{prep}L了，等会儿自己去拿|那件X，L就能{seek}|"
            f"我把X{verb}{prep}L，顺手把门锁上了|我今儿在L看到了X，就没去碰它|"
            f"L摆的就是X，可别往M跑呀|X在L，你等一下自己看"
        ), q
    if kind == "separate":
        a = p(f"X在L|X我{verb}{prep}L了|L是我放X的地方|X归在L|L有件X|我在L找到X了")
        b = p("Y在M|M放的是Y|Y就搁M|Y放在M没动|M才是放Y的地方|Y呢，我留在M了")
        return a + gap + b, q
    if kind == "route":
        a = p("X我跟Y放一块儿了|X和Y在一个地方|我把X挨着Y放|X我搁Y边上了|X也收在Y那儿|X就在Y旁边")
        b = p(f"Y还在L|Y我给{verb}{prep}L了|我刚去L看见Y了|L是我收Y的地方|Y就在L没动|Y在L")
        return both(a, b), q
    if kind in ("update", "verify"):
        q = p("||我说的是现在，|按最后那次，|重新看过以后，|照你知道的，|按我后面说的，") + q
        if kind == "update":
            a = p("昨天X还搁在M|我刚把X从M取走了|我上周把X留在M|X本来就在M|我去M拿了X|X我从M拿出来了")
            b = p(f"刚又{verb}{prep}L了|后来我把它{verb}{prep}L了|这会儿改{verb}{prep}L了|我给转到L去了|现在搬到L啦|最后一次是放在L")
            return a + "，" + b, q
        a = p("原先我记得X放在M|B说X在M|好几个人都说X放M了|我还当X在M呢|X原本以为在M|他们传话说M有X")
        b = p("结果我在L才找着|我在L亲自看见了|可我后来在L看到它了|核实下来是L|我自己去L看到了|后来才查清真的在L|我在L摸到了实物|我跑去看了，真正在L")
        return a + "，" + b, q
    if kind == "heard":
        cue = p(f"X{verb}{prep}L|X在L|L有个X|X就在L|X还没离开L|X到现在还留在L|X如今还在L")
        say = p("说|讲|提到|跟我说|和我说|告诉我|跟大伙讲|透露|提过|转告我|跟我提起")
        a = p(f"A{say}{cue}|{cue}，听A讲的|A{say}，{cue}|{cue}，是A跟我说的|关于{cue}这件事，消息是A传来的|{cue}这事A提过|我听A说过{cue}")
        b = p("B没插话|B只是路过|B没提这事|B什么都不清楚|B说自己没听见|B只在旁边")
        t = p(f"X{verb}{prep}L|X在L|L有个X|X还在L|X{verb}L了|X没离开L|L那儿放着X")
        question = p(
            f"{who}{say}{t}|{t}这话是{who}说的|{t}的事儿是从{who}那听来的|"
            f"{t}，提起这事的是{who}|我听{who}讲过{t}|{who}告诉我说{t}的|"
            f"{t}这个消息出自{who}|最早跟我提到{t}的人叫什么|"
            f"关于{t}的传闻我听{who}说的|说起{t}的是{who}|那句{t}最早是谁讲的"
        )
        return (both(a, b) if r.randrange(2) else a), question
    if kind == "parcel":
        a = p("X让A给领了|X是A替我接的|来签X的是A|X是A帮忙代签的|我托A去替我拿了X|X到了，A替我收下了|A替我签收了X|来拿X的那位叫A")
        return both(a, p("B光顾着打电话|B只是在旁边看着|B那天休息|B送来的|B那时不在家")), p(
            f"那件X最终由{who}接的|替我签了X的叫啥|我那份X让{who}拿着呢|"
            f"请{who}把X代领了来着|X我让{who}代收的|最后是{who}签收了X|我托{who}去领X了"
        )
    if kind == "emotion":
        a = p("A那阵子有点N|A整个人挺N|A听完觉得N|A反而说挺N的|A跟我说自己很N|A说心里N|A那天的反应是N|A其实蛮N的|A还挺N")
        b = p("我那会儿只觉得G|我倒是挺G|B有点儿G|B当时是G的|我自己说有些G|说到我，当时挺G的")
        mood = p("感受|情绪|心情|感觉|心里|心境|心态|心里头|精神头")
        return both(a, b), p(
            f"A听了以后{mood}如何|A那天{mood}怎么样|只看A呢，{mood}好吗|"
            f"要说A呢，当时是什么{mood}|A那会儿怎么形容自己的{mood}|"
            f"A当时的{mood}用个词说|先不管我，A那会儿是什么感受|"
            f"就A那时候的{mood}，说个词|A呢，听完这个啥反应|那A自己怎么说的，什么心情"
        )
    if kind == "intention":
        verb = p("想|考虑|准备|有意|打算|说想|计划|想试试|想去|盘算着|打算去|正琢磨着")
        a = p(f"A{verb}J|A只是{verb}J，还没动手|J只是A的打算|A说以后再J|还没开始J，A只是有这个念头|A有个J的计划|{verb}J的那个是A")
        b = p("B倒已经在K了|B都K好几天了|B已经动手K了|B说暂时不想K|B还没安排|B去K了")
        return both(a, b), p(
            f"是{who}{verb}J|{verb}J的人是{who}|说要J还没做的是{who}|"
            f"{who}刚说过{verb}J|J那件事还在{who}的计划里|J是{who}的主意|"
            f"{who}说将来要J|刚刚说{verb}J的是{who}|{who}光是想J还没开始"
        )
    if kind == "scene":
        a = p("A是给你的|A让你来演|你就负责演A|A给你演|你那部分是A|你当A|你演A|你演的那位叫A|A分给你来扮")
        b = p("我自己演B|B我来演|我来当B|B算我的|我负责B|B的戏份给我")
        return p("排练一下，|咱们分下角色，|这出戏里，|演的时候，|剧本分工，") + both(a, b) + p("||，先来一遍|，今天先演这段|，咱们开始"), p(
            "你拿到的戏份是哪个人|你的剧中身份是啥|你被安排演哪一个|分完角色你叫什么|该你演的人叫什么名字|刚才定好你演哪位了"
        )
    if kind == "choice":
        a = p("J用起来轻松|J上手不费劲|我试了J倒很省劲|J做起来省力|换成J就没那么累了|用J轻松多了")
        b = p("K太费劲了|K试完手都酸了|K用着费力|我试了K很累|K花的力气很大|K做起来真吃力")
        return p("||干活那会儿，|今天我都试过了，|收拾屋子时，|我比了两种办法，") + both(a, b), p(
            "我想省些力气，选哪个|要少费点劲儿你建议用什么|哪一个做起来不大累|我累了，给挑个省力的吧|按上回的体会哪个使着轻松"
        )
    if kind == "preference":
        a = p("我还是更喜欢J|我有空就爱J|我最乐意自己J|我更爱J|平常我蛮喜欢J的|J才是我真正的爱好")
        return both(a, p("K只是陪朋友|A才喜欢K|K我只是跟着去|K一般是跟A一块儿")), p(
            "自己歇着的时候我更爱干什么|我本人的爱好到底是啥|我自己真正喜欢做什么|说到我个人我更喜欢什么"
        )
    if kind == "meal":
        return p("T我叫了一份P，没剩|我T把P吃光了|我T那餐吃的是P|P我当T那顿吃了"), p("T那顿饭我吃了什么|我T吃的是哪道菜|我T吃了啥饭")
    raise KeyError(kind)


def variants(r, kind, mode):
    """Generate two examples. mode=replace varies only the bound answer."""
    forms = [frames(r, kind), frames(r, kind)]
    key, mod, value = SPEC["where" if kind == "separate" else kind]
    field = "where" if kind in LOCATION else kind
    env = draw(r, [s for pair in forms for s in pair])
    for k in sorted(set(env) - {""}):
        if r.random() < 0.72:
            env[k] = term(r, k, env, kind)

    def render(pattern, terms):
        return "".join(terms.get(c, c) for c in pattern)

    def make(form, terms):
        e, q = form
        head = pick(r, "|||||说起来，|说到这儿，|对了，|嗯，|还有啊，|我再补一句，|是这样，")
        ask = pick(r, "|||||等等，|那你说说，|我问一下，|帮我想想，|照我刚说的，|话说回来，")
        event = head + render(e, terms) + pick(r, "。|。|。|！|啊|呢|啦||")
        question = ask + render(q, terms) + pick(r, "？|？|？|呢？|来着？|啊|，记得不？|")
        facts = [(field, terms[key], terms[mod], terms[value])]
        if kind in ("route", "separate"):
            facts.append(("where", terms["Y"], "", terms["L" if kind == "route" else "M"]))
        return (event, tuple(facts)), (question, ((*facts[0][:3], ""),))

    first = make(forms[0], env)
    if mode == "rephrase":
        return first, make(forms[1], env)
    if mode == "replace":
        change = value
    elif mode == "recue" and key:
        change = r.choice([key, mod] if mod else [key])
    elif mode == "recue":
        return first, perturb(r, first)
    else:
        raise ValueError(mode)
    new = term(r, change, env, kind)
    old = env[change]
    # Regenerate labels as well as text. The query of a value twin is kept
    # byte-for-byte unchanged, including its punctuation and optional prefix.
    def replace(row):
        text, facts = row
        return text.replace(old, new), tuple(
            (rel, *(new if x == old else x for x in args)) for rel, *args in facts
        )
    sibling = tuple(replace(row) for row in first)
    if (mode == "replace" and sibling[1] != first[1]) or new in first[0][0] + first[1][0]:
        return variants(r, kind, mode)
    return first, sibling


def curriculum(r):
    kinds = list(r.sample(KINDS, 6))
    kinds += [r.choice(("heard", "heard", "intention", "emotion", "verify", "update", "route"))]
    rows = []
    for kind in kinds:
        rows.extend(variants(r, kind, r.choice(("rephrase", "rephrase", "replace", "recue"))))
    for x, y in r.sample(rows, 2):
        rows.append((unreal(r, x[0]), r.choice((unsupported, denials))(r)))
    return rows
