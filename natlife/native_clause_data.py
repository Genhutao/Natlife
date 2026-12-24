"""Chinese grammatical contrasts for native cue writes.

The clause is assembled from roles. Surface order and speaker are independent
of character span, which prevents using first or last noun as a shortcut.
No evaluation vocabularies are used.
"""

from .native_phase_data import PROSE, lesson, unsupported
from .spoken_fit import SPEC, draw, surface

SCENES = {
    "heard": (
        "我刚问了A，原话是X还搁L呢|说L有个X的那位就是A|关于X在L这个消息，最先跟我说的是A|X在L是听A提到的，B什么也没说|我听A说X没拿走还在L|A和我说，X就放L|听A说的，X在L那边|B碰巧也在，但告诉我X在L的是A|有人说X在L，那话是A传给我的|A昨天提起，L里还有X|X在L？这是A的说法|是A亲口提了X在L的事|说到L那个X，传消息给我的是A|记得A说过，X被放到L了",
        "我听谁讲X没离开L|告诉我L放有X的是哪位|谁先提过X在L这件事情|X放L这消息是谁传的|L有X我从哪位那听来的|那句X在L是谁传过来的|X被搁L这件事我听谁说的|谁说过在L见到X|提到L里有X的人叫什么|X在L的消息来源是谁|谁和我聊到了L的X|说起X搁在L的是哪个人",
    ),
    "choice": (
        "J没怎么花力气，K就挺吃力了|J对我很容易，K我得花大力气|费劲的是K，J倒不怎么费力|比过以后发现K得使劲，J没那么累|同样做一会，J省力多了，K太吃力|我K累得够呛，J就还好|J和K相比，J是省劲那一个|没劲儿的时候我会J，K挺费体力|我试完觉得J容易些，K很累|K干完有点乏，J倒一点不累|我做J轻松些，至于K就得下功夫|K消耗大，J没什么负担|没力气也能J，K就吃不消了|要说省劲，我选J，K让我累",
        "要少花点力气的话你给我选哪一个|我现在有点累，要选更省力的，选啥|要是不想太累该干啥|哪个没那么费力气|要省劲我选哪样比较好|从省体力的角度看哪个合适|选个不怎么消耗体力的|我得留点力气，推荐哪个活动|不太想费劲的话怎么选|我想挑省力的，是哪一项|我比较累，帮忙挑不费劲的那个|这俩哪个省事省力来着|累的时候你说我干什么好",
    ),
    "scene": (
        "这次演戏我给你分的是A，B我自己演|出场时你叫A，我是B|等会我上台演B，你负责A|我当B，A这个人物你来演|剧本里我得演B，你得演A|演一段吧，A算你的角色，我是B|咱们这出戏，A给你，B归我|这段戏分好角了，你是A，我是B|排戏吧，B是我扮的，你扮A|给你定的角色名字叫A，我用B这个名字|在故事里，我负责扮B，A的部分交给你|扮演的时候B由我负责，你来做A|把A分给你，我就扮B啦|分角色朗读吧，我念B，你念A",
        "你拿到的那个角色叫啥|在刚才那个故事里你的名字是|给你的角色是哪一位|说下你扮的角色叫什么|在这出戏里你得演谁|你扮的是哪个角色|扮演时你要用什么名字|台上你的角色是哪个|你在故事中饰演的那位叫什么|在这场戏里你是谁|角色分配里面你叫啥|这会儿你演的人名是什么",
    ),
    "route": (
        "我在L看到了Y。X就在它旁边|X跟Y一起收着，两个都在L|X挨着Y。Y搁在L那边|我把Y放进了L。X跟它放在一块|先把Y收在L，X后来也放到了那儿|Y收在L了，X也在那个地方|Y现在存放的地方是L，X跟Y是搁一块儿的|L收着Y，边上放了X|X和Y没分开。Y原来就放L|收Y的那个地方就是L，X也在那儿|X现在跟Y一起。要找Y的话去L就行|Y的位置是L，X跟它并排摆着|Y在L。另一个X嘛，就在Y边上|L摆着Y。X也一起搁那边了|X和Y归在一块了，L收着Y",
        "现在要去取X，到哪拿|需要X的话去什么地方|上哪儿去拿X才对|想把X带回来该上哪|去哪里能拿回X|那我要拿那个X呢，往哪儿去|我要找X应该往哪里去|X在的地方是哪|要用X该去哪拿|想拿到X得往哪个方向去|X当时和它一起放在哪|X被收去什么地方了",
    ),
    "where": (
        "在L那儿能看到X|我刚往L塞了个X|X让我顺手放L了|L上搁着X呢|就那个X，我给放到L啦|L摆着个X，我当时还拿起来看了看|X的话我留L了，没拿走|X收进L了，你别找错|一进门我就把X放L了|我给那个X搁L了|外边那个X我已经存到L了",
        "放X的地方在哪呢|你瞧见X放什么地方了|X是往哪儿放了|我把X留哪了|要是想用X该到哪儿拿|X我得去哪儿取|说个地方，我去拿X|哪里可以找到我的X",
    ),
    "verify": (
        "他们以为X在M，去看过才发现放在L|B传的是X在M，实际确认的是L|X在M是误传，L才是核对过的位置|起初大家说X搁M。过去一看，X明明在L|核实之后才发现X是放L的，M那条消息不对|我特意找了下，X不在M，在L|先以为M能看见X，查完才发现其实搁L了|X听说在M，可我亲自找到的时候是在L|误传是M，其实X就在L|X的位置我去看过，发现是L，原先以为在M",
        "核对完X到底收哪了|X经确认的存放地点在哪|实际找到X的地方叫什么|X证实在哪个地方|X最后确定搁哪了|实际上到哪找X才对|X后来查到的地点是啥",
    ),
    "update": (
        "X原来放M，这会儿我让人转到L了|X老地方在M，今天换到L啦|从M拿的X我改搁L了|X曾经搁M，我刚换到了L|我把原来留在M的X移去了L|X之前是在M呀，今天我给它搬到L了|我刚把X拿出M，现在收在L|X我从M拿回来了，眼下留L了|X以前在M，转头又被我挪去L|X先前搁M，我把它收到L去了|M收着的X我取出来了，现在它在L",
        "X后面被挪去了什么地方|现在要去哪里拿X啊|X现在收在哪里呢|改过之后X在哪里了|改放以后X的新位置在哪|如今X要在哪里找|X的新地方是|X最后给挪到哪里去啦",
    ),
    "preference": (
        "说到爱好我首选J，K那是A的爱好|K是给A帮忙去的，我最爱的是J|问我的爱好么，那当然是J|K我只是去看热闹，J才是我喜欢的|一闲下来我就爱J，K我兴趣不大|J才是我的兴趣，K是别人的|我偏爱的活动是J，别人更喜欢K|虽然A很喜欢K，我还是偏爱J|真要说自己的喜好，我会选J|A爱K，我自己喜欢的事是J|我最中意J了，一到周末就想去|别人都选K，我最乐意J|我J纯粹因为喜欢，K是陪朋友罢了",
        "平常没事我最愿意干什么|有空的时候我一般爱做啥|我自己更喜欢做哪样|我空闲时的兴趣是什么呀|说说我的爱好是啥|我最喜欢的爱好究竟是什么|空下来我通常最乐意做什么|只说我本人，我偏爱什么活动|闲着的时候我会选啥玩|我一般喜欢做哪件事",
    ),
    "meal": (
        "T那顿我买了P|要问吃的，T我选了P|那份P就是我T点的|吃P那次是在T|T我去吃P了，K是另外一天的安排|我把P当作T那餐了|A跟我T一起吃的P|我T点了一份P，全吃了|T，A带我去吃P|T我只吃了P，没点别的|我吃的P是T那一顿|P啊，那是T我吃的|我和A吃P是在T",
        "你还记得T那会我吃了点什么不|T的饭我点的是什么呀|T我吃的是啥来着|T那顿我选的哪样|我跟别人T吃了什么|说下T吃过的东西|T我吃的是哪一种",
    ),
    "parcel": (
        "X送来时我没空，A帮我签的|我不在家，A就把X收下了|X交到了A那边，B没拿|帮忙接住X的人是A，当时B不在|A收到了X，B只是通知了一声|X被A接了，B只是送过来|是A收下了X，B那会儿没空|X送来的时候是A代领的|代我收X的那位就是A|B只打了电话，负责接收X的是A|X到的时候我出去了，A替我收的|B忙，所以A替B收了X|拿X的是A，B只是路过|A取了X，后来跟B说了一声|送X过来那会是A帮我接的",
        "收到X那个人叫什么|帮我接X的是哪位呢|X谁代收的来着|哪位接了送来的X|替我收下X的是谁|是谁帮我代领的X|X最后归哪位保管|代我拿到X的是哪一位呀|X由谁暂时拿着|哪位帮我接收了X",
    ),
    "emotion": (
        "虽然我挺G，可A倒是觉得N|我是G，可A心里却N|我觉得G，听A说自己挺N的|我当时挺G的，可A却一副N的样子|A跟我讲自己有点N，我倒有些G|A的感受是N，我自己呢，是G|我跟A心情不一样，A觉得N，我感到G|虽然我G，A说他自己是N|我G得很，可A告诉我她心里挺N的|听A说心里N，我自己反倒有点G|A说自己心情是N，我的心情是G|A挺N的样子，可B觉得G|我说我挺G，A的反应却是N|我本来很G，A倒有点N",
        "单讲A的感受，是啥|我说的A是什么心情|只说A的心情，用个词就行|概括一下A的情绪|我问的是A心里怎样|用一个词描述A刚才的心情|说说A当时的感受|你觉得A的心情如何|只回答A的情绪|A形容自己当时是什么感觉|A跟我说的感受是什么|只提A，概括一下感受",
    ),
    "intention": (
        "想去J的是A，B已经K了|A在计划去J，B只是提了建议|去J这事A才刚开始计划，B在K|还没动身呢，打算J的是A|A的想法是J，B已经在K了|说想去J的那个人叫A，B帮忙打听了一下|B做完了K，A盘算着去J|A说要去J，B帮着查了地点|B已着手K，A还只是有意J|A有J的打算，B只负责问问情况|J还只是A脑子里的主意，B已经在K了|B已经K了，准备J的是A|计划J的那位是A，B只是在旁边听",
        "谁刚才提到有意J|是谁有J的打算|谁提过想J这件事|提起想J的是哪位|说要去J的是谁|J这个想法是哪一个人的|谁想去J来着|我刚说谁有意去J|说有J这个计划的是谁|谁准备J呀",
    ),
}

LINKS = {
    "L": (
        "侧柜上 隔板下 地板上 沙发后面 包里 小桌底下 书桌边上 窗边 小柜里面 门外边 盒子上面 走道拐角 卧室地上 衣橱旁边 桌面正中 角落里 电视机下 墙上 架子顶上 架子底层 椅子边 门廊里面"
    ).split(),
    "X": (
        "一袋糖 一包饼干 一筐苹果 一套画笔 那批材料 那套明信片 新买的耳机 新到的包裹 刚买的乐器 那个包 那只皮箱 新寄来的课本 你买的水杯 那箱水果 一箱茶叶 旧车票 一只玩具熊 那卷胶带 那袋面粉 新的公文包"
    ).split(),
    "J": (
        "做小点心 照相 听相声 吹长笛 打太极 看比赛 下象棋 游泳 读小说 对弈 拼积木 上网课 看灯会 泡茶 缝布包 逛街 听广播 学画画 买书 换盆栽 玩风筝"
    ).split(),
}


def generate(r, cat):
    e, q = (r.choice(v.split("|")) for v in SCENES[cat])
    env = draw(r, [e, q])
    for k in LINKS:
        if k not in env or (k == "X" and cat != "parcel") or r.random() > 0.38:
            continue
        new = r.choice(LINKS[k])
        if any(t and (t in new or new in t) for t in env.values()):
            continue
        if new in e or new in q:
            continue
        env[k] = new
    key, second, value = (env[t] for t in SPEC[cat])
    relation = "where" if cat in ("route", "verify", "update") else cat
    facts = [(relation, key, second, value)]
    if cat == "route":
        facts.append(("where", env["Y"], "", value))
    return (surface(r, e, env), tuple(facts)), (surface(r, q, env, True), ((relation, key, second, ""),))


def curriculum(r):
    kinds = list(SCENES)
    r.shuffle(kinds)
    # Keep both new paraphrases and ordinary old phrasing. Some clauses
    # include a cited subject, some include two co-located objects.
    rows = [generate(r, k) for k in kinds[:10]]
    rows.append(lesson(r, r.choice([*PROSE, "two"])))
    rows.append((unsupported(r), unsupported(r)))
    rows.append((unsupported(r), unsupported(r)))
    return rows
