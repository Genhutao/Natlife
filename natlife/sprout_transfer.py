"""Separate Mandarin checks written after the wide run launched.

Covers anaphora, omitted subjects, type descriptions and corrections. Exact
normalized utterances regenerated from the three training runs are excluded
from the novel split. Shared words, grammar and concepts are still possible.
"""

import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

import torch

from . import growth_lessons, sprout_lessons, sprout_wide
from .concept_train import ROOT
from .continual import digest
from .growth_language import EDGES, LABELS, GrowthEncoder
from .sprout_development import rows as development
from .timeline import symbols

CHECKS = """
[mentions]
container 还有啊，<它>装在{暖壶套}里。
located 我翻了下登记册，<它们>在{琉璃展柜旁}。
type <这个东西>是一种{鸟哨}
type <这一株>其实是{绣球花}的一种。
trait <它>也很{耐旱}。
trait <那株>也{喜阳}
trait 我今天发现<它>{怕水}！
carrier <它>已经交给{周阿婆}了。
where 现在该去哪里找<它>呢？
where <这个>最后搬到了哪里来着？
keeper <它们>在谁手里来着？
type <前一个>属于{水蜡树}
purpose <这玩意儿>能干什么用？
kind 你知道<这一株>是哪一类的吗？
property 那<它>有什么特点呢？
property 咱们再推测下，<这只>可能有什么特点？
property <刚才那个>有啥特点
direct <它>刚才被放进了什么容器里？
original <它>本来是在哪个房间？
use <这种东西>用来{修剪鱼线}。
[relative]
property <这一类>有何共同特征？
property <同品种的>都有哪些特点
property <这类植物>通常有什么特征呢？
property 你猜<同类的>有什么特点？
property 按刚才的经验，<同类动物>有哪些特点？
property <它的同类>还有哪些相似的特征呢
property 那<这一类的>一般有什么特点？
property <和它一样的>大概会有什么特点
trait <同类的其他个体>一般都{怕光}
trait <同类植物>的特性是{开小白花}
trait <它的同类>通常也{讨厌潮湿}。
trait <这种植物>有个共同点，{叶子窄}。
trait <它们>都{不耐干旱}。
purpose <同类物品>一般是干嘛的
purpose <这种>会派上什么用？
use <这类>还可以用来{裁纸}。
[entity]
introduce 我给你介绍个没见过的东西，叫<杉纹钳>。
type <钉尾>是一只{扁尾燕}
type <琼酥>属于{食用菌}。
type <廊叶>属于{蕨类}。
type <萼鸢>归类为{攀援植物}。
type 这张<回执单>是{确认凭证}。
type 我带来的<鲁滨>是一条{牧羊犬}。
type <泪滴瓜>也是一种{热带水果}。
type <鞠青>和秋蓉一样属于{复叶草}。
type <3号样品>是一块{玄武岩}。
trait <皱丝树>的特点是{树皮开裂}。
trait <松榛>{喜光}。
trait 我发现<榛针>也{不耐寒}。
trait <鸥莹>{喜欢潮湿}。
trait <月石>{遇到热水会泛红}。
trait <蓝栗>的特征是{叶面发黄}。
use <板锤>是用来{敲开石块}的。
use <镊尖>能用来{剔除杂质}
use <小铜铲>一般用来{清灰}
use <手持微镜>的主要作用是{放大文字}。
[correction]
container 不对，是把<卡套>放到{透明封袋}里了。
located 我刚说的位置不对，<木桶>在{影院后门}。
located <铜斗>从溪东搬到了{柳巷}。
located <蓄水桶>之前在厂房，现在在{六楼平台}。
located <短尺>没有留在台面，已经挪到了{台下}。
located 你记一下，<伞架>换地方了，移去了{储物间}。
located 我说错了，<喜鹊笼>其实在{外边的葡萄架旁}。
located <三脚架>现已运到{南侧门}。
located <纸灯>已经不在西廊了，而在{戏台旁}。
carrier <皮夹>先前交给成玉，现在由{蓝姐}保管。
carrier <风筝线>的保管人换成{廉叔}了。
carrier <纪念册>现在在{顾叔}手里。
carrier <台牌>改交给{邢老板}保管了。
carrier 我已把<软尺>交到{朱师傅}手里。
container <木勺>不在花筐里，收在{网袋}里。
container 我刚确认了，<粉笔头>装在{咖啡罐}里
type <君脂>不是果油，而是{树脂}。
type 我说颠倒了，<橡果伞>是种{真菌}。
trait <小蓝雀>的特点并不是怕冷，是{怕热}。
use <菱针>的用途是{挑刺}，不是缝衣。
[oral]
where 想想刚才说的，去哪里能找到<白车票>？
where 那<会员卡>现在在哪里呀？
where 我现在要取<门签>，得上哪儿？
where 你认为<折扇>应该放在什么地方？
original <五香包>以前在什么地方？
original 搬东西以前，<晾衣架>原本在哪里
original <琥珀条>最开始收在哪里来着？
keeper 那个<小算盘>目前是谁拿着的？
keeper 你还记得谁在保管<汽车钥匙>吗
keeper 我得跟谁要<徽章绳>呢？
direct <纸折鹤>装在哪个容器里啊
direct 装<鞋带扣>的是哪个袋子
kind <彩翼鼠>应该属于什么类型？
kind 说说<岩桃>是个什么东西呗
purpose 你回想一下，<钛针>能干啥？
purpose <渔梭>一般都用来干嘛的呀？
property 从你的观察来看，<桃岩>有什么特性？
property <黄玉柏>的特点是什么呀
property 这种<毛絮球>都有哪些特征？
property <燕语虫>会有什么显著特点
[unstated]
plain 那它又如何呢
plain 那这一种呢
plain 还有后面那一只呢
plain 你再说说另一个吧
plain 剩下那株也一样吗
plain 把它换成同类试试
plain 之前那盆也是吗
plain 也有这个特征吗
plain 是这一只吗？
plain 用处又是什么呀
plain 长什么样的
plain 刚才是在谁那里来着
plain 到哪儿去取
plain 之前放在什么地方呀
plain 最先是谁保管的
plain 还会有相同的特点吗？
[uncertain]
plain 我有点怀疑桃岩是一种石英。
plain 那会不会是你以为黄铜钉被放进了盒子？
plain 我没有确认过草图在王姨手里。
plain 余叔拿走了雨披？我可没说。
plain 见过有人把竹盘放到门后吗
plain 假设风铃在音乐教室里，接下来呢
plain 存单应该还在赵大爷那儿吧
plain 我打算明天把弓盒交给林姨保管
plain 千万不要把小凳子搬去门口。
plain 要是雨伞在修理铺就方便了
plain 他说木梨怕热，这个能信吗
plain 你觉得镜花怕冷吗？
plain 星银叶不会发光吧
plain 贝粉是否属于矿物
plain 小灰狼丢了，根本没交给老周。
plain 你别把备用钥匙塞进铁罐里
plain 再说一次，我没把章交给何叔
plain 我不确定鱼夹是不是用来刮鱼鳞的
plain 要是让小顾暂时拿着绿罐会怎样
plain 我记不清了，铁夹好像在车座上
plain 师娘说纸鸢是玩具，我也不知道对不对
plain 细叶蕨并非草本药材。
plain 我没说送货单已经到了浦西。
plain 虽然有人说青螺喜光，我也只是听说。
[chat]
plain 你刚才讲那些话是什么意思呀
plain 怎么就认为我生气了呢？
plain 我不太明白你在说什么诶。
plain 你在家也会有这种感受吗
plain 你为什么觉得我是在发脾气
plain 刚才我跟你说的事情你还有印象么？
plain 你也觉得无聊吗？
plain 换你来演小猫吧
plain 我还没叫你退出角色呢
plain 既然你说喜欢，那喜欢的是什么呀？
plain 这句话里的主语是什么
plain 你能不能说点让我开心的事情
plain 我在家等着吃晚饭
plain 我这边到公司了
plain 我先把昨天发生的事儿跟你讲一下
plain 我有个问题想问你
plain 现在我该怎么做才好呢
plain 你知不知道自己现在是什么样的状态
plain 继续讲前面的小故事呀
plain 你记得我上次扮演谁了不？
"""


def parse_rows():
    for line in CHECKS.strip().splitlines():
        if line.startswith("["):
            group = line[1:-1]
            continue
        act, content = line.split(" ", 1)
        x = re.findall(r"<(.+?)>", content)
        y = re.findall(r"{(.+?)}", content)
        if len(x) != int(act != "plain") or len(y) != int(act in EDGES) or act not in LABELS:
            raise ValueError(line)
        for span in x + y:
            if len(tuple(symbols(span))) > 8:
                raise ValueError(span)
        utterance = content.translate(str.maketrans("", "", "<>{}"))
        yield group, utterance, act, "".join(x), "".join(y)


def normalized(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).lower() if c.isalnum())


def duplicates(cases):
    indexed = {normalized(row[1]) for row in cases}
    records = {}
    for name, source in (
        ("development", None),
        ("n1_growth", growth_lessons),
        ("n1_sprout", sprout_lessons),
        ("n1_sprout_wide", sprout_wide),
    ):
        if source is None:
            stream = (row[1] for row in development())
        else:
            report = json.loads(
                (ROOT / "results" / ("train_" + name + ".json")).read_text(encoding="utf8")
            )
            rng = Random(report["seed"])
            stream = (source.sample(rng)[0] for _ in range(report["batch"] * report["steps"]))
        records[name] = sorted({text for item in stream if (text := normalized(item)) in indexed})
    return records


def interventions():
    # Change one latent variable at a time. Each group has a statement, a
    # different subject, a corrected value and an explicitly hypothetical case.
    rng = Random(884657)
    alphabet = "紊枇楷敛缦锥潼嘉虞珈罂芙孚渚玖序镉窗茧爻鹄野骁巷蟒麓悬爵阵蜡盏鞍鼬辙韵堇库炒苗隽蒙旻蜀弧扉箔洮鄂研咏耘氿滤桐莹澈苦霍青铂橡泊镜珞橱桌橙黛坊"
    forms = {
        "container": ("把X放进了Y里", "X装在Y里面"),
        "located": ("X刚刚搬到Y了", "X在Y"),
        "carrier": ("X由Y保管", "X现在在Y手上"),
        "type": ("X是Y中的一种", "X属于Y"),
        "use": ("X一般用于Y", "X的主要用途是Y"),
        "trait": ("X的特点是Y", "X有个特征是Y"),
    }

    def draw():
        return "".join(rng.choices(alphabet, k=rng.choice((2, 3, 4, 5, 6, 7, 8))))

    for action, pair in forms.items():
        for i in range(48):
            x, z, u, v = draw(), draw(), draw(), draw()
            assert len({x, z, u, v}) == 4
            form = pair[i % 2]
            non = rng.choice(("假如说", "万一", "假设一下，", "我没说", "我不确定是不是", "如果说"))
            rows = []
            for a, b in ((x, u), (z, u), (x, v)):
                rows.append((form.replace("X", a).replace("Y", b), action, a, b))
            rows.append((non + rows[0][0], "plain", "", ""))
            yield action, rows


def sensitivity(net):
    counters = defaultdict(Counter)
    cases = list(interventions())
    for offset in range(0, len(cases), 4):
        batch = cases[offset : offset + 4]
        preds = iter(net.parse([text for _, records in batch for text, *_ in records]))
        for act, items in batch:
            flags = []
            for text, kind, x, y in items:
                h = next(preds)
                flags.append(h.act == kind and (not x or (h.subject, h.value) == (x, y)))
            for name in ("total", act):
                c = counters[name]
                c["groups"] += 1
                c["all_four"] += int(all(flags))
                c["three_observations"] += int(all(flags[:3]))
                c["non_fact"] += int(flags[3])
                c["first"] += int(flags[0])
                c["new_subject"] += int(flags[1])
                c["new_outcome"] += int(flags[2])
    return dict(counters)


def run():
    torch.set_num_threads(2)
    cases = list(parse_rows())
    records = duplicates(cases)
    duplicates_all = {q for v in records.values() for q in v}
    report = dict(
        source=digest(Path(__file__)),
        references=digest(ROOT / "sprout_reference.py"),
        duplicates=records,
        models={},
    )
    novel = [row for row in cases if normalized(row[1]) not in duplicates_all]
    for name in ("n1_growth", "n1_sprout", "n1_sprout_wide"):
        m = GrowthEncoder.load(name)
        pred = []
        for offset in range(0, len(novel), 16):
            pred.extend(m.parse([t for _, t, *_ in novel[offset : offset + 16]]))
        results = defaultdict(Counter)
        mistakes = []
        for (group, text, act, x, y), reading in zip(novel, pred, strict=True):
            same = act == reading.act
            correct = same and (act == "plain" or (reading.subject, reading.value) == (x, y))
            for label in (
                group,
                "all",
                "observations" if act in EDGES else "negative" if act == "plain" else "other_positive",
            ):
                c = results[label]
                c["total"] += 1
                c["act"] += int(same)
                c["exact"] += int(correct)
                c["wrong_edge"] += int(not correct and reading.act in EDGES)
                c["wrong_edge_90"] += int(
                    not correct and reading.act in EDGES and reading.confidence >= 0.9
                )
            if not correct:
                mistakes.append(
                    [
                        group,
                        text,
                        act,
                        x,
                        y,
                        reading.act,
                        reading.subject,
                        reading.value,
                        round(reading.confidence, 4),
                    ]
                )
        report["models"][name] = dict(
            sha256=digest(ROOT / "adapters" / (name + ".pt")),
            counts=results,
            sensitivity=sensitivity(m),
            mistakes=mistakes,
        )
        print(
            name,
            {k: (v["total"], v["exact"], v["wrong_edge_90"]) for k, v in results.items()},
            flush=True,
        )
    (ROOT / "results/sprout_transfer.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    run()
