"""Independent Chinese reading-transfer evaluation for BlockReader.

These original test-only texts and questions are fixed, not training data.
No training generator, templates, retrieval preprocessing, or dialogue routing.
Run with python -B -m natlife.reader_transfer.
"""

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch

from .paragraph import BlockReader, blocks

MODEL = "n1_paragraph"
ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Probe:
    kind: str
    question: str
    answer: str = ""
    slot: int = 0
    context: tuple[int, ...] = ()


# Line breaks below annotate the source for review. The reader receives the joined prose.
# slot is the block containing the literal answer. context names any further required evidence.
SCREEN = """
昨晚散场时突然下起雨，来不及当面交接，我把明天重放老电影的事情都记在这里。
放映机在楼上。
备用灯泡放在铁皮柜里。
柜门有点卡，往上提一提再拉，别把左边的玻璃磕碎了。
我先把铁皮柜的钥匙交给了周姨，她答应早晨来开门。
后来周姨要去车站接孙子，临走前又把铁皮柜的钥匙转交给了阿霁。
门房还挂着一串钥匙，那串只开车库，跟放映室没关系。
最早发出去的传单上写的是周六下午在礼堂放映。
礼堂屋顶漏水，今天中午大家重新商量，最后把场地定在了粮仓。
日期也跟着改了，重放安排在周日。
开场前留二十分钟给孩子们认领上次没带走的画，剩下的画就先放回木箱。
木箱在门厅。
小叶在电话里打趣说，要是能把银幕拉到渡船上，观众就能边看边吹江风了。
我也跟着想了想，连开场的汽笛声都仿佛听见了。
至于真正要播的那份拷贝，片名是《河灯》。
之前借来的《渡口》已经退回资料馆，别再照着旧海报报幕。
广播站的实习生来问能否录一段映后谈，我只答应替她问问导演。
字幕由顾衡校对。
同名的另一位顾老师负责给院里的老放映员拍合影，他姓顾，名川。
散场后若还有人在等末班车，就把南侧的雨棚留着，等大家都走了再收。
"""
SCREEN_Q = (
    Probe("direct", "放映机在哪里？", "楼上", 2),
    Probe("paraphrase", "一会儿要搬放映机，师傅从哪儿开始搬？", "楼上", 2),
    Probe("direct", "备用灯泡放在哪儿？", "铁皮柜", 3),
    Probe("correction", "最初拿到铁皮柜钥匙的人是谁？", "周姨", 5),
    Probe("correction", "铁皮柜的钥匙现在在谁手上？", "阿霁", 6),
    Probe("chain", "灯泡坏了，要开存放备件的柜子，眼下得找谁拿钥匙？", "阿霁", 6, (3,)),
    Probe("distractor", "门房那串钥匙能开哪儿？", "车库", 7),
    Probe("imagined", "重放那天，观众实际该去什么场地？", "粮仓", 9),
    Probe("paraphrase", "我按最后定下的地点赶去看电影，该往哪走？", "粮仓", 9),
    Probe("correction", "没改期之前传单写的是星期几？", "周六", 8),
    Probe("correction", "最后敲定星期几重放？", "周日", 10),
    Probe("chain", "要翻一翻没被认领的画，装它们的箱子在哪儿？", "门厅", 12, (11,)),
    Probe("distractor", "这回要放的片子叫什么名字？", "河灯", 15),
    Probe("distractor", "字幕是谁校对的？", "顾衡", 18),
    Probe("imagined", "小叶设想的水上放映会把银幕挂在哪里？", "渡船", 13),
    Probe("unanswerable", "导演最后同意录映后谈了吗？"),
    Probe("unanswerable", "这场电影的票价是多少？"),
    Probe("imagined", "他们实际租到的那条放映船叫什么名字？"),
)

SHORE = """
北湾潮间带调查的最后一天，我醒得很早，推开窗只看见一团白雾。
昨天傍晚我们在栈桥上开了十分钟的碰头会，原本打算让林珂带队去东滩。
今早东滩的路被海水截断，领队没换人，目的地却改成了芦苇洲。
同行的赵雁带了两副望远镜，把较轻的那副借给了我。
真正要数的是反嘴鹬，苍鹭只在旁边的备注栏里记一笔。
去年在同一带见过一只脚上系着红环的白鹭，孩子们给它取名叫米粒。
今年没人提到米粒的下落，我也没再见过它。
上岸时潮位尺的零点被泥遮住，第一张照片拍得很糊。
我把相机搁在木凳上，蹲下来用旧牙刷把刻度刷干净。
午饭前赵雁怕太阳晒坏机器，把相机装进了防水袋。
防水袋在驾驶室。
蓝色帆布袋则留在栈桥边，里面装的全是捡回来的塑料瓶。
收队时我抄下的反嘴鹬数量是四十七只，这个数当场报给了电台。
午后林珂把照片按时间顺序排好，发现有一群鸟绕着小船飞了一圈，又落回我们刚数过的泥滩。
删掉重复的记录以后，调查表里反嘴鹬的最终数量改成了三十九只。
赵雁在速写本上画了一座高高的观鸟塔，旁边写着如果能在岛上住一晚，天刚亮就能从塔顶看到整片滩涂。
图里连塔梯的扶手都涂成了橘色，看得出她很喜欢这个主意。
这趟我们没有留宿，吃过晚饭就乘海燕号回港。
快靠岸时听见岸边有锣鼓声，原来渔民正在给明天的龙舟比赛试音。
码头的值班员把我们的原始调查表收进了牛皮纸袋，封口处盖了枚蓝印章。
从村口到县城还有很长一段路，我在车上睡着了，醒来时窗外已经看不到海。
"""
SHORE_Q = (
    Probe("direct", "防水袋在哪里？", "驾驶室", 11),
    Probe("paraphrase", "我想取回那个防水袋，得去船上的哪个地方找？", "驾驶室", 11),
    Probe("correction", "天刚亮那次改道之前，计划去的是哪里？", "东滩", 2),
    Probe("correction", "道路被水截断后，队伍改去哪儿了？", "芦苇洲", 3),
    Probe("chain", "改去芦苇洲以后是谁带队的？", "林珂", 2, (3,)),
    Probe("distractor", "借望远镜给记日记的人是谁？", "赵雁", 4),
    Probe("distractor", "这次要重点清点的是哪种鸟？", "反嘴鹬", 5),
    Probe("distractor", "孩子们去年给那只戴脚环的鸟取了什么名？", "米粒", 6),
    Probe("chain", "午饭前收好的相机现在能在哪个舱室找到？", "驾驶室", 11, (10,)),
    Probe("distractor", "蓝色帆布袋里装的是什么？", "塑料瓶", 12),
    Probe("correction", "清点数目有误时，电台最初收到的数字是多少？", "四十七只", 13),
    Probe("correction", "去掉重复计数，最终有多少只反嘴鹬？", "三十九只", 15),
    Probe("imagined", "速写里观鸟塔的扶手画成了什么颜色？", "橘色", 17),
    Probe("imagined", "没有在岛上过夜，那天实际乘哪艘船返航？", "海燕号", 18),
    Probe("unanswerable", "那个给调查表盖章的值班员姓什么？"),
    Probe("unanswerable", "米粒今年飞到哪里去了？"),
    Probe("imagined", "岛上的观鸟塔是哪年正式建成的？"),
)

KITCHEN = """
外婆留下的菜谱只记了用料，没记火候，表姐和我便约在清明前一天重新试做一遍。
厨房的钟停在六点一刻，谁也不知道它是什么时候停的。
开工前我把旧菜谱塞进了抽屉，免得溅上洗菜的水。
抽屉里本来就有几张收据和半卷棉线，都是上回包粽子时剩下的东西。
棉线是白色的。
表姐的围裙是浅蓝色的。
邻居送来的艾草有点老，我们还是坚持只摘最嫩的叶尖。
第一锅的馅用了红豆沙，表姐嫌甜，尝了一口就把筷子放下了。
第二锅我们换成了笋丁，出锅后外公一口气吃了三个。
我提议下回可以试试荠菜，外公笑着说，要真做出来他还想再尝一个。
那天我们总共只蒸了两锅。
饭后我在群里发了一张照片，随手把帮忙揉面的堂弟写成了阿栋。
妹妹马上回消息纠正我，揉面的其实是阿澄，阿栋那天一直在医院陪奶奶。
临走前我把旧菜谱从抽屉取出来，用干净的棉布包好，交给了表姐。
表姐怕回去弄丢，把它夹进了字典里。
字典放在书架上。
书架旁那只竹篮归楼下的林伯，明早散步路过他家时记得还给他。
后来我常想，假如外婆还在，她一定会挑一个最圆的青团塞给我，再偷偷把最小的那个留给自己。
可那张合影里只有我们几个晚辈，外公当时正忙着洗锅。
"""
KITCHEN_Q = (
    Probe("direct", "棉线是什么颜色？", "白色", 5),
    Probe("paraphrase", "上次包粽子没用完的线，是什么颜色的？", "白色", 5, (4,)),
    Probe("distractor", "表姐穿的围裙是什么颜色？", "浅蓝色", 6),
    Probe("distractor", "停掉的钟指着几点？", "六点一刻", 2),
    Probe("distractor", "表姐嫌哪一种馅太甜？", "红豆沙", 8),
    Probe("imagined", "这一回最后一锅真正用的是什么馅？", "笋丁", 9, (11,)),
    Probe("imagined", "下回才考虑试做的那种野菜叫什么？", "荠菜", 10),
    Probe("correction", "群消息里最初错把谁写成了揉面的人？", "阿栋", 12),
    Probe("correction", "经妹妹更正，揉面的人究竟是谁？", "阿澄", 13),
    Probe("correction", "收工前，旧菜谱从什么地方拿了出来？", "抽屉", 14),
    Probe("chain", "临走时被棉布包起来的那份菜谱，表姐后来夹进了什么书？", "字典", 15, (14,)),
    Probe("chain", "顺着最后的收纳位置找，夹着菜谱的书摆在哪里？", "书架", 16, (14, 15)),
    Probe("direct", "字典在哪里？", "书架", 16),
    Probe("paraphrase", "竹篮明早要归还给谁？", "林伯", 17),
    Probe("unanswerable", "厨房的钟究竟是哪天坏的？"),
    Probe("unanswerable", "这次用掉了多少克糯米粉？"),
    Probe("imagined", "外婆当天实际吃了几个青团？"),
)

ARCHIVE = """
这篇小记写给下届接手口述史展览的同学，免得大家还得从几十页群聊里猜我们到底做过什么。
第一天进老邮局，我们在柜台底下找到一只扁平的饼干盒，揭开盖子，里面有六盘用牛皮纸裹好的录音带。
其中有一盘的纸套上歪歪斜斜地写着《赶集》，边缘还粘着几颗已经发黑的米粒。
修复师孟晴说先别急着听，磁带受了潮，贸然开机会扯断最薄的部分。
我们听了她的话，把这盘单独装进白木匣，其他五盘仍旧留在饼干盒里。
白木匣交给了沈凡。
那晚回宿舍后，大家一边吃泡面一边争论展览的名字，最后投票最多的是《街角来信》。
开会前有人提议叫《赶集》，因为那几个字写得实在太有味道，可惜这么一来观众容易把展览当成集市。
接下来一周我们各自跑了几趟邻近的村子，想找到当年负责送信的老邮递员。
东头理发店的老师傅记得那人总穿一双蓝色胶鞋，西头杂货铺老板却一口咬定他出门只穿黑布鞋。
后来才知道两个人说的是不同的年代，鞋子自然也换过好几双。
真正让我们找到人的是一张贴在老年大学布告栏上的书法班合影，照片背面用铅笔标了每个人的名字。
坐在最左边、把毛笔举到耳朵旁边的那位，就是我们要找的退休邮递员陆廷。
陆师傅一听来意就搬出两只小板凳，让我们坐下喝茶，自己则站在门槛边比画以前那条送信的山路。
他说进村前最怕遇到一场急雨，雨一来石桥就会淹掉，只好把车锁在村外，从半山腰的小路绕过去。
当年小卖部有一台公共电话，碰上家里有人生病的急信，他就先借电话捎句话，等水退了再把信送到手上。
我们原来以为《赶集》录的是一段评书，因为县文化馆当时经常组织先生去乡下演出。
听完恢复出来的第一分钟，我才意识到那里面是一段现场叫卖，卖竹筛子的老人把价格唱得一波三折。
录音里还夹着几声孩子的笑，最后是一阵自行车铃响，有人隔着半条街大声招呼陆师傅过来喝碗凉茶。
那几秒成了整个展览最受欢迎的部分，连原本只来送午饭的快递员也在耳机架前站了好一会儿。
布展时还有一件小插曲，我把耳机架的标签贴到了旧电话下面，害得试看的老师对着听筒找了半天播放键。
我们撤掉那张标签，重新剪了一块蓝色硬卡纸，系在耳机架中央那根横杆上。
旧电话旁边则摊开一本来访登记簿，留给愿意写几句话的观众，没想到第三天就写满了。
翻到最后几页，能看见好些用彩笔画的自行车，其中一辆的车筐里蹲着一只特别精神的大公鸡。
有人建议下次借辆真车，让小朋友骑着它沿展厅走一圈，在每个展柜前投递一封自己写的信。
不过走道窄，两边又全是玻璃，这个主意最终没有实行。
展览撤下那天下午，沈凡赶着去外地实习，就把一直由他照看的白木匣转交给了齐悦。
齐悦给我发来一张照片，照片里白木匣稳稳当当地放在恒温室，旁边还摆着两盒刚拆封的干燥剂。
此时饼干盒已经由县图书馆接收，收条上写的是五盘录音带，数目没有弄错。
县文化馆来取走了旧电话和两只备用耳机，耳机架太长塞不进车里，只能先放在门卫室。
回学校的路上我才发现钥匙和饭卡都在脖子上挂着，唯独少了一张借书证，到今天也没想起它掉在了哪儿。
如果你们还想做一期这样的展览，记得在开工前就把每次交接的日期写下来，别像我们一样等到最后才到处问人。
"""
ARCHIVE_Q = (
    Probe("direct", "最初在柜台下面一共找到几盘录音带？", "六盘", 2),
    Probe("paraphrase", "提醒同学们先别开机播放的修复师叫什么？", "孟晴", 4),
    Probe("distractor", "这场展览最终用的是哪个名字？", "街角来信", 7),
    Probe("distractor", "照片里那位退休邮递员叫什么？", "陆廷", 13),
    Probe("paraphrase", "水漫过石桥，邮递员以前会把车锁在哪儿？", "村外", 15),
    Probe("correction", "没听到声音时，大家猜磁带里录的是什么节目？", "评书", 17),
    Probe("correction", "录音恢复以后，听见老人实际在卖什么东西？", "竹筛子", 18),
    Probe("distractor", "被贴错了标签的那件老物品是什么？", "旧电话", 21),
    Probe("imagined", "小朋友画的那辆车，车筐里蹲着什么动物？", "大公鸡", 24),
    Probe("imagined", "孩子们在展厅骑的那辆真车是谁借来的？"),
    Probe("chain", "《赶集》这盘带子最后随它的盒子存到哪个房间了？", "恒温室", 28, (3, 5)),
    Probe("chain", "撤展后接手保管《赶集》录音带的人叫什么？", "齐悦", 27, (3, 5)),
    Probe("correction", "转交给齐悦之前，最早照看那只白木匣的同学是谁？", "沈凡", 6),
    Probe("distractor", "图书馆实际接收的是几盘录音带？", "五盘", 29),
    Probe("direct", "耳机架最后放在哪里？", "门卫室", 30),
    Probe("unanswerable", "借书证最后掉在了哪个地方？"),
    Probe("unanswerable", "展览开幕当天一共有多少位观众？"),
)

DOCUMENTS = (
    ("社区电影重放交接便条", SCREEN, SCREEN_Q),
    ("北湾调查日记", SHORE, SHORE_Q),
    ("清明前的厨房", KITCHEN, KITCHEN_Q),
    ("老邮局口述史展览", ARCHIVE, ARCHIVE_Q),
)


def prepare():
    documents = []
    for title, annotated, questions in DOCUMENTS:
        sentences = annotated.strip().splitlines()
        raw = "".join(sentences)
        lines = blocks(raw)
        # Catch an annotation error instead of silently changing a gold support number.
        if lines != sentences or "".join(lines) != raw:
            raise ValueError(f"Check block numbering for {title}")
        for q in questions:
            if bool(q.answer) != bool(q.slot):
                raise ValueError(q)
            if q.answer and q.answer not in lines[q.slot - 1]:
                raise ValueError((title, q, lines[q.slot - 1]))
            if not all(1 <= n <= len(lines) for n in q.context):
                raise ValueError(q)
        documents.append((title, raw, lines, questions))
    return documents


def score(turns):
    known = [t for t in turns if t["expected"]]
    missing = [t for t in turns if not t["expected"]]
    return dict(
        total=len(turns),
        exact=sum(t["exact"] for t in turns),
        answerable=len(known),
        exact_answerable=sum(t["exact"] for t in known),
        abstained_answerable=sum(not t["answer"] for t in known),
        incorrect_answered=sum(bool(t["answer"]) and not t["exact"] for t in known),
        unanswerable=len(missing),
        correct_abstention=sum(not t["answer"] for t in missing),
        false_answer=sum(bool(t["answer"]) for t in missing),
        support_exact=sum(t["support"] == t["expected_support"] for t in known),
        support_covered=sum(set(t["expected_support"]) <= set(t["support"]) for t in known),
        grounded_exact=sum(t["grounded_exact"] for t in known),
    )


def evaluate(reader, documents):
    all_turns = []
    grouped = defaultdict(list)
    results = []
    for title, raw, lines, questions in documents:
        memory = reader.remember(lines)
        turns = []
        for number, q in enumerate(questions, 1):
            read = reader.recall(memory, q.question)
            expected_support = sorted([q.slot, *q.context]) if q.slot else []
            exact = read.value == q.answer
            grounded = (
                bool(q.answer)
                and exact
                and read.answer_slot == q.slot
                and (sorted(read.supports) == expected_support)
            )
            info = read.report()
            row = dict(
                turn=number,
                kind=q.kind,
                question=q.question,
                expected=q.answer,
                expected_slot=q.slot,
                expected_support=expected_support,
                answer=read.value,
                slot=read.answer_slot,
                support=list(read.supports),
                exact=exact,
                grounded_exact=grounded if q.answer else None,
                existence=info["existence"],
                confidence=info["confidence"],
                relevant=info["relevant"],
            )
            grouped[q.kind].append(row)
            turns.append(row)
        all_turns.extend(turns)
        results.append(
            dict(
                title=title,
                text=raw,
                characters=len(raw),
                block_count=len(lines),
                blocks=[dict(id=i, text=s) for i, s in enumerate(lines, 1)],
                score=score(turns),
                turns=turns,
            )
        )
    return dict(
        model=MODEL,
        protocol=[
            "独立手写测试材料，仅用于评估，不作训练或选模。",
            "每篇文章按原文分段，仅调用一次 remember，所有问题按顺序调用同一个记忆上的 recall。",
            "不把之前的问答追加到原文，不使用外部搜索、提示、重排、阈值调整或答案改写。",
            "段号从 1 开始。空字符串表示无答案或模型放弃回答，答案段号为 0。",
            "exact 为逐字完全相等，计入正确拒答。另报可答题命中和不可答题的错误作答。",
            "支持段指标仅限可答题。support_covered 允许多报，support_exact 要求集合相等。",
            "grounded_exact 要求答案、答案所在段及完整支持段同时匹配，不含无答案题。",
            "kind 为主要考点，imagined 包括明确设想、与事实对照和不应当成已发生事件的问题。",
        ],
        score=score(all_turns),
        by_kind={k: score(rows) for k, rows in grouped.items()},
        documents=results,
    )


def file_digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL)
    MODEL = parser.parse_args().model
    if not MODEL.isidentifier():
        raise ValueError("invalid model name")
    docs = prepare()
    torch.set_num_threads(2)
    checkpoint = ROOT / "adapters" / f"{MODEL}.pt"
    before = file_digest(checkpoint)
    report = evaluate(BlockReader.load(MODEL), docs)
    if before != file_digest(checkpoint):
        raise RuntimeError("Weights changed during the evaluation")
    report["weights_sha256"] = before
    report["test_source_sha256"] = file_digest(Path(__file__))
    output = ROOT / "results" / f"reader_transfer_{MODEL}.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(report["score"])
    for doc in report["documents"]:
        print(doc["title"], doc["characters"], doc["block_count"], doc["score"])
