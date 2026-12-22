"""Compositional contrasts for new speakers, listeners, checks, plans and revisions."""

from .statement_source_course import (
    Example, MAX_DEPTH, PEOPLE_CHARS, QUOTES, VERBS, WRITERS, item, name, pick, sample, site,
)


def person(r):
    if r.random() < 0.18:
        return pick(r, "我|你|他|她|大家|他们|有人|同事|同学|朋友|邻居|老师|店员|小哥|张先生|马师傅|秦经理")
    if r.random() < 0.10:
        return r.choice("唐吕樊陈任韩肖李杜张叶许王") + r.choice(PEOPLE_CHARS) + r.choice(("姐", "哥", "叔", ""))
    return name(r)


def thing(r):
    if r.random() < 0.09:
        return person(r)
    if r.random() < 0.08:
        return r.choice("QKBH") + str(r.randrange(10, 999))
    return item(r).removeprefix("那件")


def relay(r):
    medium = pick(r, "纸条|消息|电话|便签|日记|信件|卡片|信|留言|笔记|便条|录音|邮件|短信|群聊")
    body = pick(r, "写道|提起|说过|说|讲|提到|告诉我|指出|留言说|写着|转述道|讲到")
    p = r.random()
    if p < 0.24:
        return "在" + medium + pick(r, "中|上|里") + body
    if p < 0.57:
        return pick(r, (
            "听说|转述说|转达说|复述道|转告|告诉我说|对我讲|讲道|转述给我|告诉别人|听别人讲|"
            "提醒大家|提醒我|解释说|私下跟我说|提过|透露|曾告诉我|转头说|说到|曾说|回信说|"
            "写信说|在纸条上写|悄悄告诉我|告诉我们|发消息说|说了一句|原话是|称|说的是"
        ))
    return pick(r, VERBS)


def introduce(r, ex, n, quoted):
    ends = []
    for _ in range(n):
        left, right = r.choice(QUOTES) if quoted else ("", "")
        ex.mark("source", person(r))
        ex.add(relay(r) + pick(r, "，|：|||||") + left)
        ends.append(right)
    return ends


def _position(r):
    return pick(r, (
        "在|还在|就放在|应该在|仍留在|一直在|留在|放在|被放到|现在在|如今在|存放在|"
        "还留在|藏在|仍然在|被送到|存于|已经到了|搁在|依然在|暂时在|目前在|寄放在|所在的地方是"
    ))


def _mind(r):
    time = pick(r, "当时|一直|那时|之前|过去|起先|原来|最初|一开始|前几天|还|本来|原先|先前|原本|至今|||")
    attitude = pick(r, (
        "坚信|认为|以为|以为|觉得|相信|误以为|认定|误认|错以为|误认为|猜测|"
        "误以为|总觉得|总以为|错误地以为|推测|断定|一口咬定|想当然地以为|错误地认为|觉得应该是"
    ))
    middle = pick(r, "，||||||") + pick(r, "|我的|那件|这个|那把|那个|那枚|我那件|他的|她的||||||||")
    return "H" + time + attitude + middle + "X" + _position(r) + "P"


def _verify(r, fixing, repeated):
    who = pick(r, "A|A|A|A|A|经A|由A|")
    qualifier = pick(r, "核实|查证|核查|查验|检查|核对|调查|实地查看|确认|核准|复核|查清|查明|验看")
    when = pick(r, "刚刚|后来|最后|已|当场|亲自|再次|实际|现场||")
    verb = pick(r, "订正|纠正|更正|改口|更正说|修正记录|纠正了说法") if fixing else pick(
        r, "确认|证实|发现|查明|查清|核实|已确认|核实过|确认无误|表示"
    )
    head = pick(r, (
        who + when + qualifier + "后" + verb + "，|" + who + when + verb + "，|"
        + "经过A" + qualifier + "，" + verb + "，|" + "A" + verb + "说，"
    ))
    if not fixing and r.random() < 0.4:
        head = pick(r, "A" + when + qualifier + "，|后来查明|核实结果是，|查过之后才知道，|事实是，|真相是|A亲自查过了，")
    subject = pick(r, "X|X|X|X|实物X|物品X|那件X|这件X|这次X")
    if repeated:
        subject = pick(r, "它|实物|那件东西|东西|该物件|")
    final = pick(r, (
        "其实在|实际在|真的在|现在放在|就在|原来在|确实放在|还在|已在|现放在|"
        "如今存放在|现存于|就在|在|位置是|明明在|已经被移到|实际上在|目前在|位于"
    ))
    return head + subject + final + "P"


def _report(r):
    return pick(r, (
        "H听讲X大概在P|H听别人讲X留在P|H听说X还在P|H听人讲X可能在P|H听朋友说X也许在P|"
        "H听人提到X也许在P|H听说X多半在P|H听说X在P|H听说X好像在P|H听到传闻说X在P|"
        "听说X也许在P|传言称X在P|据传X现在在P|据S所说，X在P|据S说，X在P|"
        "从S那儿听说X在P|传言X在P|消息说X在P|听说A把X放到了P|听说A把X带到了P|"
        "有消息说X可能在P|据称X收在P|感觉X像是在P|也有人说X兴许在P|听说X还在P"
    ))


def _conditional(r):
    cond = pick(r, "假如|若是|如果|假设|要是|倘若|只要|假使|万一")
    case = pick(r, "下雪|明天下雨|下起雨来|天气转坏|搬家|天气晴朗|有大风|来得及|下雨|时间够|明天有雪|停电")
    aux = pick(r, "会|就|就会|便会|将会|就要|可能会|打算")
    action = pick(r, "送到|搬到|带去|带到|移到|送往|放到|运到|拿到|转移至")
    return cond + case + pick(r, "，|，|，|") + "A" + aux + pick(r, "把|把|将") + "X" + action + "P"


def _make(r, status, *, implicit=False):
    if status == "belief":
        return _mind(r)
    if status == "hearsay":
        return _report(r)
    if status == "hypothetical":
        return _conditional(r)
    if status == "verified":
        return _verify(r, False, implicit)
    if status == "correction":
        return _verify(r, True, implicit)
    if status == "rejected":
        return pick(r, (
            "X并非在P|X根本没到P|X没放在P|查出X并不在P|有人把X的地址写成P，后来发现不对|"
            "A错误地把X登记在P|A把X记成在P，后来撤销了这条记录|X的地点被错记成了P|"
            "说X在P是一个误会|X在P的说法已作废|已经划掉X放在P的记录|X在P是记错了"
        ))
    return pick(r, (
        "X还在P|X存放于P|X被放在P|我的X在P|X在P|X搬至P|X也在P|X收在P|"
        "X还留在P|A把X留在P|A把X带到了P|A把X放到了P|A已把X转移到P|"
        "A把X停在P|X被A送到了P|X由A运到P|A把X交到了P|X的目的地是P"
    ))


def _negative(r, ex):
    place = site(r)
    verb = pick(r, "充电|走动|等人|休息|说话|工作|移动|播放|下雨|练习|睡觉|喝水|开会|拍照|发亮|运行|等着|等消息|看书")
    text = pick(r, (
        "A在P提到了X|A说想让X更好看|A没有提过X在P|A并没说过X在P|A不相信X在P|"
        "A不确定X是否在P|你觉得X在P吗|X在P这件事是真的吗|A问我X是否还在P|"
        "谁说X在P了|有人知道X究竟在哪儿吗|X在哪儿我不清楚|我在找X|我想问X放哪儿|"
        "如果我说X在P怎么办|请确认X是不是在P|A说X坏了|我没听说过X在P|"
        "X在哪里|A为什么觉得X在P|A相信我能找到X|X不在就算了|别再问X是不是在P了|"
        "X在P修好了|A在P见到了X|A在P给X拍照|A在P谈到X|A准备回家|A一直以为你会来|"
        "A说P这个名字很好听|A说他会考虑一下|A觉得X特别漂亮|A在P讨论X|X在" + verb
    ))
    ex.add(text.replace("A", person(r)).replace("P", place).replace("X", thing(r)))


def draw(r):
    z = r.random()
    if z < 0.41:
        return sample(r)
    ex = Example()
    if r.random() < 0.23:
        ex.add(pick(r, "后来，|刚才|据我所知，|我记得，|听着，|那时|当初|说起这件事，|之前|还有一条，"))
    if z < 0.49:
        _negative(r, ex)
        ex.add(pick(r, "。|？||呢。"))
        return ex
    x, p, h = thing(r), site(r), person(r)
    a = person(r) if r.random() < 0.55 else r.choice(WRITERS)
    if z < 0.72:
        listener = r.random() < 0.47
        n = r.randint(0, MAX_DEPTH-2) if listener else r.randint(1, MAX_DEPTH)
        ends = introduce(r, ex, n, quoted=r.random() < 0.72)
        if listener:
            ex.mark("source", person(r))
            if r.random() < 0.30:
                ex.add("听")
                ex.mark("source", person(r))
                ex.add(pick(r, "说|讲|提到|转告|说，"))
            else:
                ex.add(pick(r, "听说|听说|听到传言说|听人说|听朋友讲|听别人说|听说，|听到消息说|听别人讲"))
        ex.emit("belief", _mind(r), x=x, p=p, h=h)
        for tail in reversed(ends):
            ex.close(tail)
    elif z < 0.79:
        # A bare relay without independent confirmation reports hearsay.
        n = r.randint(1, 3)
        introduce_end = introduce(r, ex, n, quoted=r.random() < 0.5)
        ex.emit("hearsay", _make(r, "fact"), x=x, p=p, a=a)
        for tail in reversed(introduce_end):
            ex.close(tail)
    elif z < 0.90:
        status = r.choice(("belief", "hearsay", "hypothetical", "verified", "correction", "fact", "rejected"))
        ex.emit(status, _make(r, status), x=x, p=p, h=h, a=a, source=person(r))
        if status == "hearsay" and r.random() < 0.7:
            ex.add(pick(r, "，还未确认|，但消息未经核实|，尚未证实|，目前没人能证实|，只是听来的|，消息未必可靠"))
        if status == "hypothetical" and r.random() < 0.7:
            ex.add(pick(r, "，这只是个想法|。这仅是预案|。只是暂定的|，并没有实施|，但只是计划"))
    else:
        n = r.choice((0, 0, 1, 1, 2, 3))
        quoted = r.random() < 0.65
        ends = introduce(r, ex, n, quoted)
        first = r.choice(("belief", "belief", "belief", "hearsay", "rejected", "hypothetical"))
        form = _make(r, first)
        subject = ex.emit(first, form, x=x, p=p, h=h, a=a, source=person(r))
        for tail in reversed(ends):
            ex.close(tail)
        ex.separate(pick(r, "，但|，可后来|；|。然而|。|，后来|，结果|，不过"), reset=bool(ex.stack) or "S" in form)
        same = r.random() < 0.80
        implicit = same and r.random() < 0.35
        status = r.choice(("verified", "correction"))
        second = _make(r, status, implicit=implicit)
        ex.emit(status, second, x=x if same else thing(r), p=site(r), a=person(r), prior=subject if implicit else None)
    ex.add(pick(r, "。|。||啊。|呢。|！"))
    assert len(ex.tags) == len(ex.text)
    return ex

