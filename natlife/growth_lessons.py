"""Training grammar. Neither the parser nor the retrieval network imports this file at runtime."""

from .everyday_lessons import sample as day
from .felt_lessons import sample as affect
from .growth_language import EDGES, QUESTIONS
from .stage_lessons import event
from .stance_training import choose

NAMES = "枫草元南桥植朵泉辰浅山梧绣佳静紫晶琉青茶枝灯墨砚粒舟兰砂迟弦板桶纸七天海黄松绿工羽京空椰柳玉金阶盒坛盘月洁乌镜帆顾婷鑫洋平麦雷清泥莓石信兔墙城晖虹江海杉风铃竹尘岚盆袋千远云北萤河楼桂彩晚梨书贝真藤安"
NOUNS = "山茶 便签 望远镜 红色鞋盒 摆件 古董 木箱子 纪念章 钥匙 票根 旧报纸 小海螺 钢笔 记事本 胶卷 电池 徽章 小推车 玻璃瓶 指南针 校徽 铁皮箱 抽屉 有线耳机 新式航标 临时卡片 纸质船票 铁路信号灯".split()
TARGETS = {
    "container": "白布包 柳条篮 手提箱 皮盒子 硬壳箱 抽屉 箱子 木匣 竹篓 铝盒 密封袋 文件夹".split(),
    "located": "后花园 阅览室 北门 仓库 小吃店 厨房 书房 实验室 广场 动物园 操场 车站 画室 西码头 北屋 大厅".split(),
    "carrier": "小安 毛毛 小田 同学 阿平 李师傅 许老板 店长 阿姨 老陈 邱老师 何月 导游".split(),
    "type": "船用工具 传感器 水草 香料 文具 操作仪表 金属 磁铁 合金 交通工具 飞鸟 手工艺品 果树 海生植物 代步车".split(),
    "use": "测水温 量距离 清扫 照明 检查水质 校正方向 测量气压 记录湿度 吸收油污 修补裂纹 拨开杂草 扩大音量 识别方向 过滤沙子 传递消息".split(),
    "trait": "透明 带香味 发出蓝光 斑点 很耐寒 表面粗糙 不怕水 有弹性 可导电 能蓄热 叶子会合拢 有绒毛 颜色偏红 硬度高 生长很慢".split(),
}
FORMS = {
    "introduce": "先认识一下x|我刚接触到一个叫x的东西|第一次见到x|先记住这个词，x|我给你介绍个新东西，叫x|今天认识了x|先从x开始|这东西叫x|它的名字是x|眼前这个叫x|新发现的东西叫x|我们把这个叫做x",
    "container": "x装在y里|x放在y里|我把x塞进了y|x收在y里面|x藏在y里|x被我放进y里了|y里面有x|x在y里面|我用y装了x|x放进y里了|把x装进y|我把x放进了y|x就在y里头|y里收着x|我将x放在y里|x放到了y里面|x收进了y|x装进了y|y装的是x",
    "located": "x的位置是y|x就在y|x搬到y了|x现在在y|x已经移到y了|x被我搬去了y|x放在y|x在y|x被送到了y|我把x放到了y|x挪到了y|我刚把x搬到y|x留在y|x去了y|x转移到了y|x在y那边|x放的地方是y|x待在y|x还在y|x已经搬到了y|x位于y|x被搬到了y",
    "carrier": "x在y手上|x在y那儿|x由y保管|x现在归y管|我把x交给y了|x让y拿着了|y拿着x|x交由y看管|x由y负责保管|y随身带着x|x托付给y了|负责保管x的是y|x归y保管|y带着x|x交给了y|x在y手里|x现在是y在管",
    "type": "x是一种y|x属于y|x其实是y|x是y的一种|x也是一种y|x算是一种y|x是个y|x是y|x属于一种y|x是这类y|x归到y这一类|x可以算作y|x是新型的y|x被归类为y|x是y的一个分支|把x归为y|x在分类上属于y|x是一个y",
    "use": "x用来y|x的用途是y|x是用来y的|x可以用来y|x能帮忙y|x可以y|x能用来y|x能用作y|x主要用来y|x的作用是y|x用于y|x的功能是y|人们用x来y|我们会用x来y|x能拿来y|x主要用于y|x被用来y|x负责y|x是用来做y的",
    "trait": "x的特点是y|x的特征是y|x都有个特点，y|x的特点就是y|x有个特征是y|x的性质是y|x有一个特点，y|x有个特点叫y|x都具有y的特征|x这种东西都y|x有y的特点|x的独特之处是y|x最显著的特征是y|x的特性是y|x一般都y|x往往会y",
    "where": "去哪儿找x|x在哪个房间|我应该去哪里找x|x现在到底在哪里|上哪找x|要找x得去哪里|x最后到了哪里|我该去什么地方拿x|x在什么地方|x在哪儿|x现在在哪|要找x应该去哪|哪里能找到x|x到底在哪个地方|想找x去哪个地方|告诉我x的最终位置|想拿x得去哪儿|我到哪才能找着x|我要去哪里找x|x的位置在哪|x被带去哪了",
    "original": "x最开始在哪儿|x原本在哪|找x起初要去哪|x一开始在什么地方|起初去哪里找x|x之前放在哪里|x最早的位置是哪|最开始x在什么位置|x最初在哪个房间|搬家前x在哪里|x原先在哪儿|第一次要去哪里找x|x还没搬走时在哪",
    "keeper": "谁拿着x|x在谁手里|保管x的是谁|要找谁拿x|x交给谁了|x目前在谁那里|谁负责看管x|现在谁带着x|x归谁管|我该向谁要x|x是让谁拿着的|谁替我保管x|x现在是谁保管",
    "kind": "x是个什么东西|x属于哪类|x是什么|x是哪一类的|x属于什么|x是什么类型|x是哪一类东西|x算哪种东西|x是哪种类型|x是一种什么|x具体属于什么类别|x究竟是什么东西|x到底是啥",
    "purpose": "x有什么用|x能干嘛|拿x可以做什么|x是做什么用的|x用来干什么|x有啥用途|x的作用是什么|x能用来干啥|x是干什么的|x可以用来做什么|x有什么功能|x的用途是啥|x能做什么|x有什么用处|x能拿来干嘛|x能干什么",
    "property": "x有什么特点|x都有什么特征|x是怎样的|x有什么特性|x的特点是什么|x有什么性质|x有什么特征|x最特别的地方是什么|x有什么显著特征|x的特征是啥|x一般会怎样|x有什么与众不同的地方",
    "direct": "x被装在哪个容器里|装x的是什么|x放在哪个盒子里|x在什么里面|哪个东西装着x|x是用什么装的|x装在哪里面|x是装在什么里的|x放在哪个容器里|什么里面有x|把x装进了什么东西里",
}
IMPORTANT = "记牢了，|别忘了，|注意，这个很重要，|千万记住，|一定得记住，|很重要的一点，|这事不能忘，|我又确认了一遍，|特别记一下，|这个对我很重要，|记死这点，|非常重要，"
LEAD = "刚才|现在|那我再说一句，|今天|跟你说个事，|刚刚|嗯，|我发现|其实|顺便一提，|对了，|后来|有个变化，|记错了，|刚确认，|你看，|再补充一点，|我告诉你，|前面搞错了，||||||||||||"
PREFIX = "说说看，|我想问|等一下，|你知道|你觉得|猜猜|那么|那|顺着刚才的线索，|还记得|我问一下，|这样的话，|现在告诉我|麻烦你想想|根据前面说的，|请问|所以|那你说|||||||||"


def draw_name(rng):
    if rng.random() < 0.26:
        return rng.choice(NOUNS)
    return "".join(rng.choices(NAMES, k=rng.choice((1, 2, 2, 2, 3, 3, 4, 4, 5, 6))))


def phrase(rng, act, x, y="", important=False):
    # Mark spans before insertion. Names may contain the same character as the surrounding sentence.
    form = choose(rng, FORMS[act])
    p = choose(rng, PREFIX if act in QUESTIONS else LEAD)
    if important:
        p = choose(rng, IMPORTANT) + p
    result = p
    spans = [(), ()]
    for token in form:
        if token in "xy":
            value = x if token == "x" else y
            spans[int(token == "y")] = (len(result), len(result) + len(value))
            result += value
        else:
            result += token
    suffix = (
        choose(rng, "呀|呢|嘛|来着|？|呢？|啊？|你还记得吗|啊|||||")
        if act in QUESTIONS
        else choose(rng, "。|！|了|呀|呢|哦|啊|啦|||||||")
    )
    return result + suffix, act, spans, important


def sample(rng):
    p = rng.random()
    if p < 0.21:
        q = rng.random()
        if q < 0.31:
            t = affect(rng).text
        elif q < 0.53:
            t = event(rng)[0]
        elif q < 0.83:
            row = day(rng)
            t = row.question if rng.random() < 0.47 else row.turns[0]
        else:
            t = choose(
                rng,
                "你是谁|你在干什么|我叫|我想给你改个名|你可以演一下|给我讲个故事吧，关于|你是|我想问|我想跟你谈谈|我很喜欢|不演了|你可以当|我想让你扮演|这个东西不是|我的名字叫|演个|谢谢你，|你今天感觉怎么样|我喜欢|请你不要再提|你喜欢",
            ) + draw_name(rng)
        return t, "plain", [(), ()], False
    act = rng.choice(EDGES) if p < 0.62 else "introduce" if p < 0.67 else rng.choice(QUESTIONS)
    first = draw_name(rng)
    second = ""
    if act in EDGES:
        second = rng.choice(TARGETS[act]) if rng.random() < 0.48 else draw_name(rng)
        if first == second:
            return sample(rng)
    return phrase(rng, act, first, second, act in EDGES and rng.random() < 0.22)
