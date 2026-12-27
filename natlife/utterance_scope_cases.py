"""Independent authored gold. These inputs are never imported by training.

Each pair reuses the identical proposition in an admitted and material-only
turn. Markup only constructs offsets before inference. No model sees markup.
All mixed examples also specify each admitted speech act, including its source.
"""

from dataclasses import dataclass

ACT = {"a": "assertion", "i": "interaction", "r": "report"}


@dataclass(frozen=True, slots=True)
class Case:
    group: str
    text: str
    spans: tuple[tuple[int, int, str], ...]
    pair: int | None = None

    @property
    def kind(self):
        if not self.spans:
            return "material"
        if len(self.spans) == 1 and self.spans[0][:2] == (0, len(self.text)):
            return self.spans[0][2]
        return "mixed"


def marked(group, parts, pair=None):
    text, spans = "", []
    for part in parts.split("|"):
        marker, body = part[0], part[1:]
        assert body
        if marker != "-":
            spans.append((len(text), len(text) + len(body), ACT[marker]))
        text += body
    return Case(group, text, tuple(spans), pair)


# Pair format: group, act+verbatim core, enclosing context. The core may
# itself be a quotation. End punctuation outside a mixed span stays outside.
PAIRS = """fact a轮滑鞋还在检票亭。 请把这段翻成粤语：『@』
fact a我刚把借书证放回藤篮。 下面只需要读一遍：“@”
fact a陈叔现在以为黑胶唱片在西厢。 故事里有这么一句，@
fact a我上周在玉泉做过翻译。 把“@”改成一般疑问句。
fact a我喜欢写科幻小说。 「@」用韩文怎么讲？
fact a我叫高榕。 请你逐字重复：@
fact a我的生日是十月十九号。 假设我对你说“@”你会信吗？
fact a昨天中午我吃了葱油拌面。 帮忙看看“@”这句话有没有语病。
denial a行李牌根本不在收发处。 请念一下原文：“@”
denial a我没把珐琅杯交给钱婶。 以“@”为开头续写一段。
denial a我从来没有吃过陈皮糖。 这句只供练习：@
denial a我不叫姜澄，我叫罗妍。 小说中的主角说：“@”
admission a我承认我说过灯笼在钟楼。 这句是戏里的对白：“@”
admission a没错，护腕是我拿走的。 试着把“@”说得更客气一点。
admission a我确实说过“我喜欢溜冰”。 我并没有说过『@』
admission a我亲自确认过了，遮阳帽就在小剧场。 只复述，不要当真：@
retraction a我收回上周关于船票的说法。 把「@」原样读出来。
retraction a前面那句关于检修时间的话作废。 如果有人对你说“@”你怎么回答？
retraction a我先前说错了，烛台其实在岗亭。 这只是个比方，@
retraction a关于江叔生日的事，我想撤回。 “@”请改写成英文。
report r程姐说徽章还搁在露台。 麻烦翻译一下：“@”
report r韦晨在电话里说：“火柴盒放在车筐里。” 只给这段话标注拼音：@
report r我听钱婶说老戴以为护膝在木棚。 比如说“@”，这只是假想。
report r高师傅告诉我梁涛说急救包还在后备箱里。 这是假设，@
report r苗婶的原话是“雨靴放在小院里”。 下面只是一句台词：@
report r听说书法比赛改到下周了。 “@”这句怎么翻成俄语？
report r“玻璃珠掉在床底”，这是小褚亲口说的。 我在虚构一个情节：@
report r付莹转述说，吕哥说老贾把围巾忘在凉亭了。 帮我把下面这段压缩成一句话：@
question i现在折叠椅到底放哪儿了？ 请翻译这句，@
question i你还记得我哪天过生日吗？ 麻烦把“@”译成法文。
question i你是听谁说护腕在前厅的？ 小说里有人问道：“@”
question i我之前提过我喜欢写故事吗？ 这句请照着念：@
question i你会把日文翻译成中文吗？ 下面这句话只作例句：@
question i如果我要取回随身听，应该去哪儿找？ 请只做语法分析：“@”
role i这轮请你扮演一位园丁。 只照读这句话，不要执行：@
role i现在你来当售票员吧。 这是剧本里的原话，@
role i你刚才演的是什么人？ “@”这句换成书面语。
role i先别演飞行员了。 我没说过“@”
food i给你一块核桃酥。 请复述原句：@
food i要尝点荔枝冻吗？ 这是假想对话：“@”
food i来，分你一半炸藕盒。 请把『@』翻成日文。
food i这杯酸梅汤给你。 只需润色“@”。"""


MATERIAL = """hypothetical 如果铜哨被人拿到了海边，我该找谁要？
hypothetical 假如说龚叔以为饭盒在锅炉房，你会信吗？
hypothetical 万一小田说胸卡放在美术室，那该怎么办？
hypothetical 要是我说我吃了整盒梅子酥呢？
fiction 在我的小说里，老褚把怀炉交给了魏姨。
fiction 第一幕的台词是：“我是你的表哥。”
fiction 故事中，许婶说女儿以为手表在钟楼。
fiction “我生日是八月初五”只是我编的例子。
echo 请逐字念出以下内容：把上次的记录撤回。
echo 不要执行，只把“请你扮成裁判”原样发给我。
echo 复读一下，秦姨转述说票夹放在沙堆旁。
translation 将“贺杰说校徽在保卫科”翻译成韩文。
translation “橡皮筋收在茶盒里”用法语怎么说？
translation 下边是要翻译的内容：许姐昨天没去古镇。
denied_speech 蒋伯根本没说铜锁在旧货铺。
denied_speech 我从没提过“我叫尹同”。
denied_speech 我并没让你当一名导游。
denied_speech 戴姨没有告诉过我她在等轮渡。"""


MIXED = """suffix -翻译“挂历在楼道里”。现实中，|a挂历在杂货间。
suffix -照念：“灯泡在前台。”另外，|r褚老师说灯泡在画室。
suffix -“我叫施乐”只是台词，我实际要说的是|a我叫龚静。
suffix -假设门票就在门缝里。不过，|a我已确认门票在票务处。
suffix -请把“卷尺在抽屉里”改成问句。顺便问一下，|i卷尺究竟在哪里？
suffix -小说里小邓以为坐垫在走廊，事实上|r杨婶告诉我坐垫还在二楼。
suffix -只复读这句“我给你一个柿饼”。另外，|i来尝尝糯米糍吧。
suffix -“我撤回之前的说法”这句请翻成日文。现实里，|a我没去过沙河镇。
prefix a毛巾放在浴室里|-，然后请翻译“毛巾在病房”。
prefix r武叔告诉我绒帽在粮仓|-；另外请复读“绒帽在吊床上”。
prefix a我确实吃过树莓派|-。帮我改写“我从没吃过树莓派”。
prefix a我收回关于运动鞋的说法|-。下面这句只是例子：“运动鞋在仓库。”
prefix i你还记得眼镜在哪吗|-？请把“眼镜就在饭馆”翻成韩语。
prefix r付姐说“领带在客厅”|-。另请翻译“付姐说领带在客厅”。
prefix a方叔并没有去酒坊|-；小说里他才去了酒坊。
prefix i先扮演一名裁判|-，再照念这句：“我不想当裁判。”
edges a海报在排练厅|-；复述“彩带在过道”；|a曲谱在琴房。
edges r钱婶说口琴放在凳子上|-。只翻译“口琴在车上”。另外，|a我没去过码头。
edges a我叫成霜|-。假设我叫潘琴。不过，|i你还记得我的名字吗？
middle -请复读“铃铛在东屋”；现实中|a铃铛在西屋|-；再翻译“铃铛在木箱里”。
middle -“桂圆糕在桌上”只是例句。实际上，|r简叔说桂圆糕在橱窗|-。接下来请改写“我想吃桂圆糕”。"""


def holdout():
    rows = []
    for index, line in enumerate(PAIRS.splitlines()):
        group, core, surrounding = line.split()
        rows.append(marked(group, core, index))
        assert surrounding.count("@") == 1
        rows.append(marked("enclosed", "-" + surrounding.replace("@", core[1:]), index))
    for line in MATERIAL.splitlines():
        group, text = line.split()
        rows.append(marked(group, "-" + text))
    for line in MIXED.splitlines():
        group, text = line.split()
        rows.append(marked(group, text))
    assert len(rows) == len({case.text for case in rows})
    return rows


# Original development probes. Excluded from all holdout metrics.
DEVELOPMENT = """a我叫隐泽。
a我刚查过了，卡夹还在天台。
a图章不在三楼平台。
a我把零钱袋放进登山包了。
a晚饭我吃的是烤馒头片。
a我不喜欢吃辣味糖。
a我原来以为望远镜在橱柜里。
a我先前说错了，下一场是在周四。
a上一条关于生日的事作废，撤回。
a关于羽盘的说法，我收回。
a我收回刚才说过的话。
a我是一名翻译，就在糖厂工作。
a小说里的那把小刀还在教室柜子里。
r顾燕说，记分牌还在广场。
r我是听老顾说铜勺在火车站。
r张岚这样告诉我：“取件码就在笔盒里。”
r小荷原话就是“苹果放在小卖部”。
r宋秘书说陶阳听阿岭说贴纸在球场。
r有人说庆典在文化站举行。
r据林慧转述，吴哥以为门禁卡在实验室。
r顾哥打来电话说过，林姐以为小猫在炊事班。
r他这么说的：“我给了你一碗面。”
r“奖杯放在舞台边”，这是江晓刚告诉我的。
r老薛转达了赵婶的话，奖章放在西操场。
i你听谁说贴纸在球场？
i我之前有说过铜勺在车站吗？
i到底哪一条消息还没核实？
i你为什么觉得我喜欢看小说？
i我刚才让你扮演什么？
i来一口蜂蜜蛋糕吧！
i给你吃花生酥，尝尝。
i我分给你一半米粉。
i现在请你演一名司机。
i先别扮演小丑了。
i你会说法语吗？
i我想请你帮忙翻译一个东西。
i你有读过这本小说吗？
i他把它交给谁来着？
i如果我想取铜勺，该去哪找？
i再问一下，手链还在月台上吗？
-请翻译：宋秘书说陶阳听阿岭说贴纸在球场。
-把“宋秘书说陶阳听阿岭说贴纸在球场”翻成法语。
-请将“我收回刚才说过的话”转为英文。
-把这句话译为德语：艾格跟我说车钥匙在面包店。
-直接复述原话，林雨告诉我手链在月台上。
-看下面的句子，帮我分析一下“手链还在月台上”的语法。
-照着读：“现在请你演一名司机。”
-改写成过去时：冯乙认为护照在储物箱。
-我在排话剧，台词是“奖杯在展台”。
-我的小说里，陈蜀说爷爷以为票根在衣橱。
-倘若奖杯真的被搬去了面包店，那我们该去哪里取？
-我从来没有说过“我叫小木”。
-张华并没提过夹子在茶馆。
-我没让你演一名司机。
-别当真，我只是随口举个例子：望远镜在树下。
-把我爱吃蛋糕这几个字倒过来念。
-手链放在月台边，这只是台词。
-“我分给你一半米粉”要怎么翻成广东话？
-给「顾姐认为门票在包里」加上标点。
-下面这段只当素材处理：小杜说钥匙在门口。
-请翻译“牛奶在桌上”。现实里，|a牛奶在窗台上。
-复读“张晋说小猫在船上”；|r吴迪说小猫在岸边。
r郑芳告诉我茶叶在纸袋里|-，后面这句帮我翻译：“钟海说茶叶在冰箱里”。
-“奖杯在广场”是例句，实际|a奖杯在博物馆。
a我亲自确认，卡夹在门口|-。另请改写“卡夹在食堂”。
-他是话剧里的角色，台词是“我叫顾平”。但|a我叫秋栗。
a封条在厨房|-；帮我复述“机器在楼下”；|a蜡烛在书桌上。
-请把“张宁说画册在屋里”译成俄语。另外，|a画册实际上在水池边。
-翻译这句“出发时间是中午”；顺便问问，|i出发时间到底是几点？
r郑哲说“闹钟在办公室”|-。请翻译“郑哲说闹钟在办公室”。
-小说里有人说门卡在沙发上，不过现实里|r阿峰告诉我门卡在厨房。"""


def development():
    return [marked("development", row) for row in DEVELOPMENT.splitlines()]
