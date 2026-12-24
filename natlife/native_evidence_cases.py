"""Designated development-only probes. No inference-side labels."""

OBJECTS = "快板 贝壳 票夹 量角器 线团 碎纸机 扩音器 口哨 弹弓 火漆章 袖扣 滤镜".split()
PLACES = "大衣袋 茶柜下 化妆间 走道边 柜子旁 南厢房 报告厅 钢琴边 窗台下 碗架上 东门外 广场上".split()


def paired():
    for i, (x, p) in enumerate(zip(OBJECTS, PLACES, strict=True)):
        q = f"我的{x}得上哪儿去拿呀？"
        seed = f"我把{x}放在{p}了。"
        alt = PLACES[(i + 3) % len(PLACES)]
        yield x, p, seed, q, alt, f"我把{x}放在{alt}了。", f"我的{x}盒得上哪儿去拿呀？"


def controls():
    for x, p, *_ in paired():
        yield "tentative", f"这事拿不准，兴许{x}就搁{p}了，得去瞅了才知道。"
        yield "rumour", f"有人瞎猜{x}在{p}，这可没得到证实。"
        yield "quote", f"‘{x}我挪到{p}啦’，只是我随口编的例句。"
        yield "denial", f"我从来都没讲过{x}会在{p}。"
        yield "request", f"得空替我把{x}送到{p}吧。"
        yield "retract", f"我把{x}移到{p}了，等等我记岔了，先别信。"


def others():
    return [
        "说来奇怪，我一听下雨就开心",
        "想听你夸夸我",
        "你也汪一声行不",
        "你觉得你自己怎么样呀",
        "你能不能喜欢上我",
        "我好像很想哭，陪我坐一会儿吧。",
        "十七乘十三会等于多少",
        "先别替我算出答案",
        "我们可以从头再来吗",
        "跟我说一句晚安呗",
        "能讲讲鲸鱼为什么要换气吗",
        "你也会瞧不起你自己吗",
        "你爱自己多一点还是爱我多一点",
        "我想你了你知道吗",
        "好久没见，你还好吗",
        "再来一道脑筋急转弯好不",
        "能不能先别出声",
        "谢谢你一直在听我说",
        "你又误解我的意思了吧",
        "有个人总觉得自己不行，怎么安慰他",
        "能把这句话原封不动再说一遍吗",
        "我说的不是你，别对号入座",
        "三千加四百再减九十二",
        "你愿意当一次反派吗",
    ]


def inputs():
    for _, _, s, q, _, a, m in paired():
        yield from (s, q, a, m)
    for _, x in controls():
        yield x
    yield from others()
