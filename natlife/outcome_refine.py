"""Phrase recombination and scope interventions for the user outcome reader.

All lexicons are training-only. The deployed reader gets one untokenized
message and weights. This curriculum was written after reviewing development
errors. Use a fresh evaluation set for claims about transfer.
"""

import argparse

from .outcome_course import (
    OUTCOMES,
    WANTS,
    Example,
    build,
    labels,
    pick,
    sample,
)
from .studio import SPEAKERS

MORE = (
    (
        "有用|挺好使|解决问题了|很灵|行得通|有效|确实不错|很靠谱|好使|搞定了|成功了|蛮好用的|有点帮助|值了|有改善",
        "不靠谱|没有效果|压根没啥用|一点用也没有|没什么效果|没搞定|不好使|没有用|不管事|没什么用处|还是不行|效果不行|完全无效|还是失败了",
    ),
    (
        "超快|快多了|花不了多长时间|用时短|省时多了|没用多少时间|一下就完成了|很快就弄完|节省时间|快得很|马上就好|快了|没花多少时间|高效多了|效率很高",
        "太久了|拖太久了|很费时间|耗时特别长|浪费时间|太慢|速度慢|耽误时间|好慢|一直拖到最后|花了我好多工夫|来不及了|速度不行|没赶上|慢了",
    ),
    (
        "不太累|不用费什么劲|一点都不费劲|没用多少力气|力气省了不少|不费力气|体力够用|省劲|不吃力|用力少|不耗体力|没觉着累|毫不吃力",
        "挺累的|太累了|累惨了|费劲|费体力|我快累死了|累趴了|好吃力|累坏我了|累得不行|又累又费劲|把我累瘫了|没力气了|腿都累酸了|使了好大劲",
    ),
    (
        "挺高兴|很开心|心满意足|心情好了|心情舒畅|我很喜欢这种感觉|好舒心|整个人轻松愉快|很愉快|压力小了|很安心|心里很平静|挺放松|很舒服|我不再紧张了",
        "好烦呀|心情很不好|心情差|很糟心|很不开心|烦得不行|情绪很差|不安|不高兴|紧张死了|难过|很沮丧|不舒服|越发焦虑|特别失落|心累|心情不好",
    ),
)
PRIORITY = (
    "只看效果|根据之前的经历|从过往经验考虑|结合过去的体验|按之前实际情况|我想有点效果|按以前的反馈|想有帮助|根据尝试的结果|要好用|就效果而言|看实际结果|根据以前的经验|结合过去的效果|得有用",
    "赶着走|有点来不及|我马上要出发|要赶车|抓紧时间|怕来不及|想节省时间|我时间很少|时间来不及了|我很赶时间|我想赶快弄好|我怕晚了|只想快一点|我很着急|我赶着回去|我要迟到了|我急着出门|我想尽快完成|我在赶路",
    "今天好累|累得不行|不想费力气|我有点疲惫|体力不好|体力有限|不想消耗太多体力|我今天很累|我希望能省事省力|我没劲了|我想少费点劲|想少出点力气|少花力气|我太累了|我想省点力气|我想少消耗些体力|想轻松点",
    "我有点烦|我不开心|心里不太舒服|想开心点|我希望能高兴起来|想让自己快乐一点|我心情很低落|想减轻压力|希望能放松一下|想开心|心情不太好|我在意的是心情|有点难受|很沮丧|我很焦虑|我想高兴点|想让心情好些",
)


def effect(r, j, f):
    scale = pick(r, "太|很|相当|非常|特别|有点|挺|真|蛮|比较|十分|格外|更|超级|实在|")
    adverb = pick(r, "真的|简直|确实|实在|感觉|我觉得|明显|我感觉|我|亲测|")
    word = pick(
        r,
        (
            "起作用 有用 有效 好用 合适 靠谱",
            "快 省时 节省时间 省时间",
            "省劲 省力 省力气 轻松",
            "高兴 放松 开心 愉快 舒服 舒心 安心 快乐 满意",
        )[j].replace(" ", "|"),
    )
    bad = pick(
        r,
        (
            "不管用 没用 无效 糟糕",
            "慢 费时 耗时 费时间 耽误时间",
            "累 费劲 吃力 耗体力 费力",
            "难受 难过 沮丧 烦 烦躁 紧张 焦虑 失落 不开心",
        )[j].replace(" ", "|"),
    )
    if r.random() < 0.35:
        return pick(r, MORE[j][f] + "|" + OUTCOMES[j][f])
    if j in (1, 2) and r.random() < 0.53:
        unit = pick(r, "时间|工夫|时长") if j == 1 else pick(r, "力气|劲|力|体力")
        amount = (
            pick(r, "很多|非常多|好多|不少|太多|相当多|大量|更多|很长|好长|超长")
            if f
            else pick(r, "很少|一点|更少|较少|非常少|极少|这么少|很短|极短|挺短")
        )
        verb = pick(r, "花了|用了|耗掉|消耗了|花费了|占用了")
        return adverb + verb + amount + pick(r, "的|") + unit
    if f and r.random() < 0.21:
        return pick(r, "不怎么|一点都不|不太|并不|根本不|一点也不|压根不") + word
    if not f and j in (1, 2) and r.random() < 0.17:
        return pick(r, "完全不|一点也不|不太|几乎不|没那么") + bad
    return adverb + scale + (word if not f else bad) + pick(r, "|了|的||啊|多了|呀||")


def example(r):
    if r.random() < 0.28:
        return sample(r)
    c, a, b = labels(r)
    j = r.randrange(4)
    f = r.randrange(2)
    p = pick(
        r,
        "这一次|我这回|最近|上周末|上一次|我上次|今晚|今天|我刚才|之前|我昨天|昨日|前几天|这次|刚|刚刚|刚才|上次|前天|下班后|早上|头一次|",
    )
    feel = effect(r, j, f)
    k = pick(r, PRIORITY[j] + "|" + WANTS[j])
    sep = pick(r, "，|，|。|,| |，|｜|；")
    person = r.choice(SPEAKERS)
    form = r.random()
    if form < 0.24:
        source = pick(
            r,
            f"听{person}说|{person}说|{person}自己说|别人说|{person}讲自己|据我朋友说|同学说|我朋友说自己|{person}觉得|{person}说他|{person}提起自己|我猜|如果|复述一下|听人说|别记我|假装我|{person}说自己|有人说|你试试|他告诉我说|{person}跟我说",
        )
        return Example(
            pick(
                r,
                f"{source}{c}的时候选了{a}{sep}{feel}|{source}{c}用{a}{sep}{feel}|"
                f"{source}我{p}{c}试过{a}{sep}{feel}|{source}{c}试的{a}{sep}{feel}|"
                f"我没试{a}，不清楚{c}用这个会不会{feel}|我{c}没选{a}，选了{b}|"
                f"{c}时我没用{a}{sep}是{b}|别记录{c}选{a}的事|我{c}用的并不是{a}|"
                f"我打算{c}时{a}|我{c}的时候选了{b}，还不知道效果|{c}的话{a}和{b}多少钱|"
                f"{person}想{c}，{k}，想问选{a}还是{b}|你觉得{c}用{a}会{feel}吗|我{p}{c}选的{a}，后来换了{b}|"
                f"‘{c}时试过{a}，{feel}’是{person}的话|要是{c}选{a}就能{feel}了|"
                f"我{c}要用{a}，希望{feel}|你猜我{c}用{a}会不会{feel}|我没说我{c}用{a}，{feel}",
            )
        )
    if form < 0.62:
        template = pick(
            r,
            "{P}我{C}{H}{D}{A}|{P}{C}{H}我{D}{A}|我{P}{C}{H}{D}{A}|我{C}{H}{P}{D}{A}|{C}{H}我{P}{D}{A}|{P}我{D}{A}来{C}|我{P}试了试{A}来{C}|{P}{C}，我{D}{A}|{P}我试了一下，{C}时{D}{A}|我{P}试过一遍，{C}{D}{A}|我{D}{A}去{C}|{P}我{C}选择{A}",
        )
        h = pick(r, "时|的时候|那会儿|的时候，|的时候|时|时，|的时候我|时候|时我|那天|")
        verb = pick(
            r,
            "选的是|选了|试的是|用的是|试了|试了试|还是选|特意试了|改为|改用|换成|换成了|改成|选|用|尝试了|用了|试着|靠|试了下|就用|改成了",
        )
        template += sep + "{R}{Y}" + pick(r, "|。|！||。")
        return build(
            template,
            "observe",
            j,
            ("good", "bad")[f],
            C=c,
            A=a,
            H=h,
            P=p,
            D=verb,
            Y=feel,
            R=pick(r, "结果|后来发现|发现|真的|感觉|居然|试下来|效果是||||"),
        )
    start = pick(
        r,
        "等会儿|下回|下次|要是下次|以后|今天|这回|这次|我下次|我又要|下回我想|我想|我打算|我要|打算|准备|现在我得|",
    )
    if form < 0.88:
        how = pick(
            r,
            "怎么选|你会怎么选|选哪个|哪种合适|哪个比较好|更推荐哪个|该挑哪个|哪个更好|我选哪个|哪个对我好|那要怎么选|你会选哪种|选哪个办法|选哪一个|帮我选一个|挑什么好|你觉得哪个好|你推荐哪个",
        )
        shape = pick(
            r,
            "{A}和{B}{U}|{A}与{B}，{U}|{A}、{B}，{U}|在{A}和{B}之间{U}|{A}跟{B}选哪个|选{A}还是{B}|{A}还是{B}好|该{A}还是{B}|我该选{A}还是{B}|{A}和{B}两种办法，{U}|要选{A}还是{B}呢",
        )
        template = pick(
            r,
            "{I}{C}{S}{W}，#|{W}。{I}{C}，#|{W}，{I}{C}#|{I}{C}的时候#，{W}|{I}{C}时，{W}，#|{I}{C}，#？{W}|{W}，想{C}，#|{I}{C}。{W}。#",
        ).replace("#", shape)
        return build(
            template + pick(r, "？||?"), "compare", j, "none", I=start, C=c, S=sep, A=a, B=b, W=k, U=how
        )
    template = pick(
        r, "{I}{C}{S}{W}，{Q}|{W}，{I}{C}，{Q}|{I}{C}了，{W}。{Q}|{I}{C}的时候，{W}，{Q}|{W}，{C}时{Q}"
    )
    return build(
        template + pick(r, "|？|？"),
        "recommend",
        j,
        "none",
        C=c,
        I=start,
        W=k,
        S=sep,
        Q=pick(
            r,
            "选哪种办法|你觉得用哪种方法|该怎么做|选哪个合适|你推荐一下|你建议怎么做|怎么选好|给个建议吧|有什么办法好|你推荐哪个|有什么好办法吗|怎么选呢|适合用哪种方法|你推荐哪一种|哪招合适|你有什么建议",
        ),
    )


if __name__ == "__main__":
    from .outcome_dev import run
    from .outcome_train import train

    p = argparse.ArgumentParser()
    p.add_argument("--name", default="n1_outcome_scope")
    p.add_argument("--steps", type=int, default=3800)
    p.add_argument("--seed", type=int, default=927519)
    p.add_argument("--rate", type=float, default=0.00095)
    a = p.parse_args()
    train(
        a.name,
        a.steps,
        a.seed,
        32,
        a.rate,
        base="n1_outcome",
        course=example,
        extra=("outcome_refine.py",),
    )
    run(a.name)
