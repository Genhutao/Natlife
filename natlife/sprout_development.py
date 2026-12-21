"""Handwritten development diagnostics. Do not import these rows in a trainer.

Brackets mark the two target spans, with [subject] and {value}. A mention
inside a question or a non-factual remark must never become a stored edge.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import torch

from .concept_train import ROOT
from .continual import digest
from .growth_language import EDGES, LABELS, GrowthEncoder
from .timeline import symbols

NON_FACTS = {
    "daily": """
诶，怎么得出这个结论的？
为什么这么说
咋又重复刚才的话
我怎么就冲动啦
你是没听明白我的话么？
我没说我生气啊。
我在家
我在公司加班。
我现在就在宿舍啦，放心吧。
我明天可能去隔壁市。
你昨天是去哪里了
那你今天过得如何
我有点委屈，你能不能听我讲完
现在可以给我一点建议啦。
什么呀我完全没听懂
你先回答我这个问题嘛
你会一直陪在我身边吗？
能做我的笔友吗
我才不要你替我决定呢
我不想听大道理。
你刚说什么来着
我在想要不要下楼散步
我要去买画笔啦
刚刚说到哪儿了
怎么感觉你没听懂我
你今天是第一次见我吗？
你真有那么喜欢我嘛
喜不喜欢我，直说就行。
喵，来蹭蹭
不对啦，你说反了。
你是我的搭档对吧
你能不能接着演下去？
你接着扮演之前的小狐狸，不准出戏哦
你没有理解错，我刚才说的就是这个。
我送你的那首歌你听过了没
说说你理解的自己吧。
我们认识多久啦
我刚发现这首歌很好听
我觉得我想错了
不准再提这件事了
你觉得什么时候合适
你叫什么来着
现在几点钟了
难道不是这样吗
为啥呀……
没有，我根本没去过那儿
""",
    "unconfirmed": """
榫石可能是松脂。
我没说银针在方匣里。
玄藤不是草药！
软暖没去东坡。
是你自己以为晚拾在天台。
如果流萤在瓦罐里你会怎么想？
要是手机不在露台怎么办？
蓝碟在床底吗
红本子交给杜师傅了吗
微砂是某种矿物吗？
我想把收据收进铁夹。
钥匙还在鞋架上吗
门禁卡本来是要交给姜琦的，但没交。
他问我铜帽是不是在小卖部
我打算把蓝包交给秦舟。
千万别把那枚指环放进纸盒。
我没拿过旧护照
我不记得谁收走了寄存牌
我没有说白枝是一种菌菇
小说里写紫藤在岛北。
我梦到玉米糖在左边的口袋里
有可能工具箱移到楼顶了，但我没证实
假如这种树怕冷，那要不要搬到室内
我想起白鹿，突然有点伤心
我问过你铁票在不在东屋
蓝伞到底是不是由丁师傅保管
我只是猜过月季喜光。
细萝不属于兰科
别把叶槐当成草药
棘兰的特征是耐阴吗？
刚才说铜镜放在书柜里，那是我猜的
怀疑背包落在教室
""",
    "other_request": """
青屿的颜色是什么？
小圆片是什么时候丢的
山珍的价格是多少
枕星为什么这么容易受潮
小船在水上为什么能漂起来？
帮我用长笛造个句子。
你听说过星篓么
我昨天午饭吃的啥啊
我刚才在聊哪个话题
是谁在跟你生气
你为什么说我把门卡放那了
我们刚刚讲到了几种植物？
帮我找点香菇的做法
说说仙人掌为什么不怕干旱
我不高兴的时候该做什么
能解释一下我这句话吗
你还记得我的生日是什么时候吗
我把相册送给你了，你觉得怎么样
给我讲个跟书架有关的故事吧
这句话里谁是主角？
""",
}
SENTENCES = {
    "introduce": """
第一次认识这个小玩意儿，它叫[点翠尺]。
今天我们认识一下[桃实]。
这个小东西我叫它[熙台]。
刚遇上一个叫[明检尺]的玩意儿。
我们先从[幕荷]这个词说起。
认识一下，[澄榨]。
新名词，[鹤栗]。
我刚发现了个物件，叫[雨杉针]。
""",
    "container": """
我刚把[门铃]装进了{银灰色收纳盒}里。
[牙章]封在{铜瓶}里。
[旧车票]塞在{衬衣口袋}里了
这张[检修单]放到了{牛皮袋}里。
[相片]在{夹层}里面
有个变化，[砾壳]被我放进了{榧木盒}。
[地图]藏在了{针线包}里
{藤编小筐}里放着[线轴]。
我用{琥珀罐}装了[小豆子]。
[皂角]就收在{藤箱}里头。
[浅蓝色指环]收进{贝壳盒}了。
更正一下，[瓷哨]不在信封，改放在{花纹布袋}里了
""",
    "located": """
[北丘]搬到{塔楼}了。
[薄荷盆]在{窗台}。
[画册]现在放在{书桌左边}。
[铁柜]从前厅搬到了{接待室}。
[粟团]从客厅移到{南卧}了。
[灯塔]之前在东城，现在在{南堤}。
我刚把[护照]移到了{床头}。
我记错了，[拼图]其实在{老宅}。
[西装]如今搁在{玄关凳上}
[方格盒]已经被送到了{城北仓库}。
[风扇]换地方了，目前在{外廊}。
[河马玩具]已经挪去{阁楼}。
""",
    "carrier": """
[曲谱]交给了{翟老师}。
我把[挡风帽]交给{肖阿姨}保管。
[佩玉]现在由{方颂}拿着。
[双肩包]谁也没给，还是在{汪琪}手里。
[温度计]的保管人换成了{胡师傅}。
{姜叔叔}拿着[蓝色令牌]。
刚才[旧胶片]交由{薛宇}保管了。
[合影]原来在方成手里，现在由{季文}拿着
[书签]改由{老曹}保管了
[钥匙扣]暂时归{乔乔}管。
[铜壶]被{郑大夫}带走了
{贺姐}负责保管[配件盒]。
""",
    "type": """
[青羽]是只{鹦鹉}。
[暖爪]是一只{布偶猫}
[砚白]是株{兰花}。
[竹芯]是{灯芯草}的一种
[七彩石]属于{矿物}。
[白铃]跟栗豆一样属于{豆科植物}。
[壶莲]其实是一种{水生花卉}。
[丝团]并不是虫，而是{菌类}。
不对，[茱根]不是鲜果，是{根茎}。
[水银表]可以归为{测量仪器}
帮我记一下，[砾椒]是种{香辛料}
[P090]是一台{湿度仪}。
""",
    "use": """
[棉垫]是用来{保持干燥}的。
[锥管]主要用于{采集水样}。
我一般用[梳片]来{整理丝线}。
[光盒]的用处是{验证钞票}。
[微灯]通常拿来{照亮门牌}
[棘轮器]可以用来{紧固螺帽}。
[绣尺]能帮忙{校准刻度}。
[雪粉]的作用就是{清洁地板}
[水绳]能用来{感应漏水}
你记着，[雪莲盏]的主要功能是{过滤灰尘}
[伏珠]可用于{检测震动}。
[炊竹]不是用来装水的，是用来{煮米饭}的
""",
    "trait": """
[紫荚]的特点是{不怕热}。
[秋蒲]的叶子{很细}。
[蒲映]有个特点，{颜色会变深}。
[暮谷]的特性是{夜里开花}。
我发现[斑棕]{怕冷}。
[白棘]也{喜阴}
[丸灯]特别的地方是{遇水变亮}。
我观察到[鱼蒿]的特征是{偏爱潮湿}。
[星苞]和朵米一样{喜欢阳光}
[青菱]的特点不是耐寒，而是{耐热}。
[韵角]这种植物{耐盐碱}。
[翎兰]的一个显著特点是{枝条中空}。
""",
    "where": """
现在去哪儿找[小册子]？
[银哨]被带到什么地方去了
[火漆章]放在哪儿啦
我上哪儿可以找到[冰晶瓶]啊
[金属扣]最后去了哪里呢
告诉我[苏叶盒]目前在哪
想拿回[链坠]应该去什么地方？
请回忆下[玉盏]的位置在哪儿
""",
    "original": """
[艾薇]原来放在哪里？
[柚灯]刚开始在什么地方
没换地方之前[布老虎]在哪儿？
回忆下最早去哪儿找[鲤珠]
[旧眼镜]搬走前放哪儿了
[墨果]以前在哪里呀
[雪衫]一开始放在哪个地方
[河川灯]最先在什么地方？
""",
    "keeper": """
谁在替我保管[贝雕]啊
[铜钩]如今在谁手上？
[簪子]该找谁拿
[签筒]现在是谁拿着的
[赤铁牌]的保管人呢？
我把[浅绿丝巾]交给谁来着
现在谁带着[新相册]？
是谁管着[磁卡]的
""",
    "kind": """
你还记得[铃叶]属于哪一类吗？
[勺草]到底是哪种东西
[枝粉]的类别是什么
[榆杯]算是哪类工具
[信鹿]是什么呀？
[笙杞]能被归到哪一类
[雾波]是什么种类的
[茜团]是哪类的？
""",
    "purpose": """
能说说[棉罩]是干什么用的吗
[凉尘]一般拿来干嘛？
[楸盘]是做啥用的啊
你记不记得[苕网]有啥用处
[纪温笔]的作用是什么
[木芯针]通常是用来做什么的
[熏盒]能有什么用
我们能用[月芽]做哪些事
""",
    "property": """
你能说说[晴石]有什么特点吗
[铁檀]有哪些明显的特征？
[融露]的特性是什么
[陆绒]有些什么特点
你觉得[藤兰]有啥特别的？
按你以前的经验，[雀花]会有什么特征
[星薯]最典型的特征是啥？
[蓝月香]的特点你还记得吗？
""",
    "direct": """
[印泥]装在什么东西里
我把[石珠]放进哪个盒子里了
[青豌豆]被装在什么里面
[细梳]是放在什么容器里的
装着[鹤纹章]的是啥
[护腕]放在哪个袋子里
[朱砂手串]收在哪个盒子里？
你记得用什么装的[冰块]吗
""",
}


def rows():
    for group, corpus in NON_FACTS.items():
        for line in corpus.strip().splitlines():
            yield group, line, "plain", "", ""
    for act, corpus in SENTENCES.items():
        if act not in LABELS:
            raise ValueError(act)
        for line in corpus.strip().splitlines():
            [x] = re.findall(r"\[(.+?)\]", line)
            values = re.findall(r"{(.+?)}", line)
            if len(values) != int(act in EDGES):
                raise ValueError(line)
            y = values[0] if values else ""
            if max(len(list(symbols(w))) for w in (x, y)) > 8:
                raise ValueError(line)
            yield act, line.translate(str.maketrans("", "", "[]{}")), act, x, y


def assess(name):
    net = GrowthEncoder.load(name)
    cases = list(rows())
    preds = []
    for start in range(0, len(cases), 16):
        preds.extend(net.parse([t for _, t, *_ in cases[start : start + 16]]))
    counts = defaultdict(Counter)
    mistakes = []
    for (group, text, act, subject, value), pred in zip(cases, preds, strict=True):
        same = pred.act == act
        exact = same and (act == "plain" or (pred.subject, pred.value) == (subject, value))
        category = (
            "plain"
            if act == "plain"
            else "relations"
            if act in EDGES
            else "queries"
            if act != "introduce"
            else "naming"
        )
        for key in (group, category, "all"):
            c = counts[key]
            c["n"] += 1
            c["act"] += int(same)
            c["exact"] += int(exact)
            c["wrong_edge"] += int(pred.act in EDGES and not exact)
            c["confident_wrong_edge"] += int(pred.act in EDGES and not exact and pred.confidence >= 0.90)
        if not exact:
            mistakes.append(
                [
                    text,
                    act,
                    subject,
                    value,
                    pred.act,
                    pred.subject,
                    pred.value,
                    round(pred.confidence, 3),
                ]
            )
    return dict(
        name=name,
        sha256=digest(ROOT / "adapters" / (name + ".pt")),
        counts=dict(counts),
        mistakes=mistakes,
    )


def run(names):
    torch.set_num_threads(2)
    report = dict(source=digest(Path(__file__)), models=[assess(n) for n in names])
    for model in report["models"]:
        print(model["name"])
        for group, c in model["counts"].items():
            print(group, c["n"], c["act"], c["exact"], c["wrong_edge"], c["confident_wrong_edge"])
    if names[-1].startswith("n1_sprout") and names[-1].replace("_", "").isalnum():
        path = ROOT / "results" / ("development_" + names[-1] + ".json")
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="*", default=["n1_growth", "n1_sprout"])
    run(p.parse_args().models)
