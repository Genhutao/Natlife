"""Counterfactual sentiment pairs with the same speaker, intensity, request and timing."""

from random import Random

from .stance_lessons import Stance
from .stance_training import AFFECT, ASK, choose, lesson
from .timeline import symbols

PAIRS = (
    ("心情", "好", "不好", "happy", "sad"),
    ("心情", "不错", "糟", "happy", "sad"),
    ("心情", "棒", "差", "happy", "sad"),
    ("心里", "舒坦", "不舒服", "relieved", "sad"),
    ("状态", "挺好", "不好", "happy", "sad"),
    ("心里", "痛快", "不痛快", "relieved", "sad"),
    ("过得", "愉快", "不愉快", "happy", "sad"),
    ("心里", "开心", "不开心", "happy", "sad"),
    ("", "快乐", "不快乐", "happy", "sad"),
    ("", "高兴", "不高兴", "happy", "sad"),
    ("", "满意", "不满意", "happy", "sad"),
    ("", "兴奋", "沮丧", "happy", "sad"),
    ("", "有安全感", "没安全感", "relieved", "anxious"),
    ("", "放心", "不放心", "relieved", "anxious"),
    ("心里", "有底", "没底", "relieved", "anxious"),
    ("", "踏实", "不踏实", "relieved", "anxious"),
    ("", "开心", "悲伤", "happy", "sad"),
    ("", "恼火", "委屈", "angry", "sad"),
    ("", "寂寞", "愤怒", "lonely", "angry"),
    ("感觉", "很安心", "很不安", "relieved", "anxious"),
    ("这会儿", "有人陪真开心", "没人陪真孤单", "happy", "lonely"),
)
SELF = "我|我个人|自己|我最近|我刚刚|我那会儿还行可我现在|其实我|我本来还行现在|我的|现在我|我这几天|说实话我|我一整天都|我此刻|我当下|这阵子我|我今天过得一般，现在|我承认我|我发现自己"
PEER = "同事|同桌|王阿姨|姐姐|哥哥|家人|小李|客户|我们经理|邻居|朋友|网友|妹妹|我室友|我同事|同学|朋友小夏|那哥们|家里那位|店员|我家孩子|那位乘客|她|他|队长|我弟|班长|远方的朋友|前排那个人|搭档"
FICTION = "电影里的|故事中的|我写的|书中的|动画里的|剧里那个|小说里的|舞台上的|台本上的|剧本里的|这个虚构的|那篇童话里的|游戏里那个|我扮演的|你扮演的|漫画里的|台词中的"
CHARACTER = "小姑娘|主角|女主|男二号|那个人|旅人|演员|角色|骑士|反派|配角|姑娘|猫咪|英雄|小孩|恶龙|少年|向导|女孩|女主角|小熊|男主人公|老板"
LOOK = "特别|特别特别|超级|非常|很|十分|真|真的|那么|这么|格外|极其|太|相当|挺|实在|真是|实在|确实|还是|越发|有点|有些|确实||||"
REQUEST = {
    "listen": "让我说就行，别帮忙|请你安安静静听我把话说完|你只需要听，不急着教我|只听不评，好不好|我不想听解决方案|能听我说几句吗，不要急着分析|我想吐个槽，不想被教怎么做|我没让你给主意，听我说说就好|当一下听众就行|暂时不谈办法，先听听吧|请不要出主意|光是听我抱怨就好了|你先听，别急着说我哪里错了",
    "advice": "我还可以做点什么|现在给点主意吧|那我接下来该怎么办啊|我不是让你只听，我想知道怎么办|我可以怎么安慰对方|我该从哪开始|给个能做的小建议就好|怎么才能缓和一点|我应该怎么回|想请你分析分析",
    "companion": "能不能给一点点安慰|借个肩膀给我|想要你在我旁边|希望你能陪我|这会我想有个人在|想听句安慰的话|让我靠靠好吗|我只是想有个人陪我待着|给我些鼓励吧",
    "silence": "这回请你先不要回答|等一下，我还没说完|先安静一会儿吧|让我单独待一会儿|先别接话|好啦，这条就不用回啦|暂时别打扰我了",
}


def generate(rng):
    c = rng.choice

    def opt(s):
        return choose(rng, s)

    a, b, d, e, f = c(PAIRS)
    degree = opt(LOOK)
    parts = [(a + degree + b, e), (a + degree + d, f)]
    if rng.random() < 0.54:
        labels = rng.sample(list(AFFECT), 2)
        parts = [(opt(LOOK) + opt(AFFECT[k]), k) for k in labels]
    pre = opt(
        "刚才，|说真的，|今天，|最近，|说起来，|你知道吗，|嗯，|我想和你说，|好吧，|哎，|唉，||||||"
    )
    end = opt("。|！|……|了|唉|的|呀|呢|啊|嘛|哦|||")
    speaker = opt(SELF)
    who = opt(PEER)
    role = opt(FICTION) + opt(CHARACTER)
    request = c(("plain",) * 4 + ("listen", "advice", "companion", "silence"))
    tail = "" if request == "plain" else opt("，|。|！| ") + opt(c([REQUEST[request], ASK[request]]))
    flags = rng.random()
    quote = opt(
        "说自己|最近|跟我说他|一直觉得|好像|其实|告诉我她|来找我，说自己|这两天|的确|似乎|和我说自己|也|看起来|现在|刚才|"
    )
    style = rng.randrange(6)

    def make(k):
        s, m = parts[k]
        alt = parts[1 - k][0]
        if flags < 0.35:
            return Stance(pre + speaker + s + end + tail, m, request, "self")
        if flags < 0.56:
            body = (
                f"{who}{quote}{alt}，而我{s}",
                f"我{s}，{who}却{alt}",
                f"本来我{alt}，但现在我{s}",
                f"我没说我{alt}，我的意思是我{s}",
                f"{role}{alt}。看完后我{s}",
                f"我{s}，{alt}的另有其人",
            )[style]
            return Stance(pre + body + end + tail, m, request, "self")
        if flags < 0.89:
            owner = "other" if flags < 0.74 else "fiction"
            name = who if owner == "other" else role
            body = (
                name + quote + s,
                f"{name}对我说：“我{s}。”",
                f"{name}说自己{s}，我只是转述",
                f"我看到{name}{s}",
                f"{s}的是{name}，跟我没关系",
                f"我听{name}说，最近{s}",
            )[style]
            return Stance(pre + body + end + tail, "neutral", request, owner)
        body = (
            f"别把我说成{s}",
            f"我什么时候跟你说过我{s}",
            f"我没说我是{s}的意思",
            f"我可没有表示自己{s}",
            f"你记错啦，我可没有{s}",
            f"你说我{s}，可我没有啊",
        )[style]
        return Stance(pre + body + end, "neutral", "deny", "unknown")

    return make(0), make(1)


def paired(rng: Random, n):
    result = []
    while len(result) < n:
        rows = generate(rng) if rng.random() < 0.28 else (lesson(rng),)
        result.extend(x for x in rows if 0 < len(list(symbols(x.text))) <= 94)
    rng.shuffle(result)
    return result[:n]
