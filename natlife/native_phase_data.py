"""Development curriculum for object boundaries and evidential scope.

These are generated observations, not reports about the user. Examples use
the original training vocabulary only. Evaluations supply exclusions only.
"""

from .spoken_fit import SPEC, draw, surface

PROSE = {
    "where": (
        "X我已经收进L了|跑一趟L就能拿着X|你的X我刚搁L啦|X就放L呢，你别到处找了|你要找的X让我搁到L了|我让人把X存L了|L能找得到X啊|X在L，去拿吧|L上面摆的就是X|L这儿还有个X|L有个X，我看见的|X挨着L放着|X嘛，搁L呢|我把X放L去了|L有X，记住啦|在L摆着的就是X|那个X我随手塞L了|问我X？我放L了",
        "找X我得跑到什么地方|我那X上哪儿拿呢|你记着X放哪了么|想用X的话到哪取|我要去哪里把X带回来|要取那个X先去什么地方|谁还记得我那个X在哪里|要去找X能往哪边去|是在哪里能拿到X呢|我那X让你收哪去了",
    ),
    "update": (
        "X原先放在M，这会儿收L了|我从M拿走X，收到了L|把X搬到了L，以后别跑M找了|X没在M了，刚挪到了L|X我给换地方了，现搁在L|你先前在M看见的X让我给拿到L去了|我把M那个X带走了，眼下在L|X归位啦，现放L",
        "后来把X移到哪里|换了地方的X现在究竟在哪|X新放的位置是哪|我这会儿该去哪里拿X|去哪里能把X带回来",
    ),
    "verify": (
        "之前传X在M，亲自去看才知道在L|都说M有X，我查了一遍，其实是在L|X在M是个误会，新核实的地方是L|X不在M，最后在L找到了|一开始我也听别人说X搁M，仔细一看在L啊|有人讲X在M，刚问清楚原来放L|传话说X在M，我跑过去确认，其实是L|X经核对在L，并不像他们说的在M",
        "X的位置核实下来在哪|说个准的，X究竟放在哪|亲眼看到的X在哪儿呢|后来证实X到底在哪里|查过之后X的位置是哪",
    ),
    "parcel": (
        "B忙，拜托A接了X|X刚刚送到，A去接的|代B领到X的就是A|快递里的X交到A手里了，B没去|拿到X的是A，B只是碰巧在场|A替B拿着X呢|B当时没空，来签X的人是A|X到了，A替我签的字|B只问了问，X实际由A接走了|X，送件师傅交给了A|送X的时候A帮我领了一下|B的X是由A帮忙接收的|X是我托A代收的|X转手了，现在给A拿着",
        "X被谁领了|帮忙接了X的是谁呀|签下X的那个人是谁|X是哪个人代拿的|来接收X的是谁|谁帮忙拿着X呀|我去问谁取X|X是交到了谁那里",
    ),
    "emotion": (
        "B挺G，A倒觉得N|A告诉我最近有点N，B说自己G|A说挺N的，我自己倒G|A心里N得很|我问起A的感受，A的原话是N|G的是B，A却很N|B觉得G，我问了A，A说N",
        "A的心情听起来怎么样|A自己怎么形容当时的心情|刚提的A是啥感受|当时A觉得怎样|A心里头是个什么滋味呢",
    ),
    "intention": (
        "A想去J，B已经在K了|B在忙着K，J还只是A的打算|打算J的是A，B已经着手K了|B做起了K，J这事儿还停留在A的计划里|B已经在K啦，至于J，A才刚起这个念头|A琢磨着以后J，B今天去K了|B开始K了，A只是想试试J",
        "谁还在打算J|动了J的念头的是谁|想要J的人是哪位|打算J的那位是谁啊|是谁提过有意J|准备去J的是谁",
    ),
    "preference": (
        "A喜欢K，我自己就爱J|我通常会J，纯粹因为喜欢，K那是A的爱好|别听他们的，我真正喜欢J|难得闲下来我爱J，A可喜欢K|真说我自己的兴趣啊，我就喜欢J|K是陪A去的，我其实最爱J|空闲时我更喜欢J，K不是我自己的兴趣|比起K我更喜欢J|我喜欢的是J，跟着去K是陪A",
        "抛开别人我自己喜欢啥|我有空会愿意做什么事|我是喜欢什么活动来着|我本人爱干的事是什么|说说我真正的爱好|我爱干嘛来着|我闲着时喜欢的是啥",
    ),
    "heard": (
        "是A跟我讲的，说X一直在L|X放在L，这事我是听A说的|说X在L的是A，B只是在旁边听着|A跟大家讲X在L，B没吭声|X放在L这事儿，是A和我聊起的",
        "讲过X在L的究竟是谁|谁说的那个X还在L啊|X放L这事听谁讲的|谁跟我说过L有X",
    ),
    "meal": (
        "T那顿我吃的P|我T买的P吃了|T和A一起吃了P，B没去|T吃的是P，我自己点的|T嘛，我吃了P|T肚子饿，买了份P填肚子",
        "我T点的哪样吃的|T那顿我吃的啥来着|我T吃了点啥东西|T一起吃饭我吃的是啥",
    ),
}


def lesson(r, kind):
    def choice(s):
        return r.choice(s.split("|"))

    if kind == "two":
        e = choice(
            "我把X收L了，Y还在M|X搁L，Y给我放M里了|Y放在M那头，X则在L|X在L，另外Y去了M|M那边的是Y，X放L呢|L收着X，M那边搁的是Y|我把X摆在L，把Y挪到M|Y我搁M了，至于X啊，放在L了"
        )
        q = choice(PROSE["where"][1])
        env = draw(r, [e, q])
        x, y, l, m = (env[k] for k in "XYLM")
        facts = (("where", x, "", l), ("where", y, "", m))
        if r.randrange(2):
            q = q.replace("X", "Y")
        return (
            (surface(r, e, env), facts),
            (surface(r, q, env, True), (("where", env["Y" if "Y" in q else "X"], "", ""),)),
        )
    e, q = (choice(s) for s in PROSE[kind])
    env = draw(r, [e, q])
    x, y, z = (env[t] for t in SPEC[kind])
    field = "where" if kind in ("update", "verify") else kind
    return ((surface(r, e, env), ((field, x, y, z),)), (surface(r, q, env, True), ((field, x, y, ""),)))


def unsupported(r):
    def pick(s):
        return r.choice(s.split("|"))

    t = pick(
        "X在L|X搁在L|A代我拿了X|T我吃了P|A喜欢J|我想J|我爱J|A把X交给B|A心里很N|X被放在L|A有点N|我最喜欢J|我从M拿走X|我把X放在L|A帮我收了X|A把X移到L|B接过了X|A想试试J|我T吃P|A签了X|A感觉N"
    )
    s = r.choice(
        [
            pick(
                "万一|如果|假使|要是|假若|只要|倘若|打比方说|比方说|设想一下|假设一下|想象一下|要真是|要是说|假定|哪怕|试想|要不就猜|想象"
            )
            + t
            + pick(
                "会怎么样|会怎样|就好啦|该多好|就好了|才好|这可能吗|的话呢|会是什么结果|怎么办|的话就方便了|你觉得呢|我也没办法|呢|才奇怪"
            ),
            pick(
                "听人猜|我可不敢说|我还没说过|是不是|难道|真以为|我怀疑|谁讲过|我也不知道是不是|你猜是不是|别以为|我没说过|不能断定|有人怀疑|还没查是不是|不知道|别把这当作事实|我随便猜的|说不准|你以为|我不能保证|我也不确定|谁知道是不是|不一定是|没人说过|我没表示过|假装"
            )
            + t
            + pick("|吗|啊|？|呢|吧|这话对吗"),
            t
            + pick(
                "？我也没弄清|？那是随口瞎猜的|吗，我说不准|？我也不知道|？我只是猜的|？你确定么|吗？我还没有证据|？只是猜想|？我乱猜的|这事我不能确定|？谁说过这种话|？想想而已|？凭什么这么猜|？只是个假设|只是我写的故事|并不是真的|这不是事实|这个说法不成立"
            ),
            pick(
                "请把|重复一下|请你复述|读出来|翻译一下|练习写字用|请改写|练习断句|用英语说|背一下|我要写的台词是|请你分析|例子是|这句台词是|重复|我说的例句是|举个例子|下一行是|提取动词|用作演示的是|朗读|复述|造句|仿写"
            )
            + pick('：|“|「|‘|『|：‘|："|')
            + t
            + pick('”|」|’|』|"|这句话|这句|这个例子|这几个字|'),
            pick(
                "你能不能|麻烦你|拜托|请你|回头记得|有空的话|别忘了|下次|过一会儿|快点|我要你|帮忙|记得|等会儿请|这回你来|请帮我|能否"
            )
            + pick(
                "把X移到L|把X放进L|把X拿去L|拿X给A|把X跟Y一起收好|将X给B|请A去J|问A是不是N|问问A想不想J|想象A在J|把X收起来|把X和Y放在L|叫A去拿X|把X从L带回来|用X和L造句"
            ),
            pick(
                "我没去J|我没把X放到L|我没有把X从L拿走|我没有把X从L移到M|我不记得X在L|X应该没在L|没人在L见过X|A并没拿到X|我没有说我喜欢J|我不曾表示过喜欢J|我没去过L|A没有去拿X|A说没收过X|我不认为A是N|我没打算J|我从没把X交给A|我没说过A喜欢J|我T没吃过P|A不是N|A没说过要J|A没有接过X|谁也没去过L|我不敢肯定X是不是真在L|提到J可不代表我喜欢J|X会不会在L呢|X到底在不在L|是不是该把X放在L"
            ),
        ]
    )
    env = draw(r, [s])
    return surface(r, s, env), ()


def additional(r):
    positive = [lesson(r, k) for k in ("where", "two", *r.sample(tuple(PROSE), 4))]
    return positive + [(unsupported(r), unsupported(r)) for _ in range(4)]
