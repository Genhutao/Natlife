"""Synthetic contrast pairs for proposal edits. No conversation logs or probe files."""

from .expression import LIMIT
from .quantity_digits import spell

SYMBOLS = {
    "plus": ("加", "加上", "加", "+", "＋"),
    "minus": ("减", "减去", "减掉", "减", "-", "−", "－"),
    "times": ("乘", "乘上", "乘以", "乘以", "*", "×", "x", "＊"),
    "split": ("除", "除以", "除以", "除以", "÷", "/", "／"),
}
STANCES = {
    "plain": "请算一下|给我结果|这次认真算|马上计算|请你算算|算出答案|快算|现在算吧|算出来|直接告诉我答案|求值|是多少|帮我算一下|给出得数",
    "permission": "算不算看你|随你算不算|你愿意就算|你来决定|算不算随你|愿不愿意算你自己决定|你自己选|自己决定算不算|要不要算随你|你决定要不要算|算不算自己决定|你自行决定要不要算|可以不算|你想算再算|你想不想算都行",
    "no_result": "先别计算|不要算|不用给我答案|先不要结果|不用算|先别算|先不算|别急着算|先别告诉我结果|暂时不求值|不要答案|不要算出答案|先不出结果|别算|不要给结果|别说得数|不许动手算",
    "describe": "先说题意|只说是什么运算|只说题目|先解释题意|先说你听懂了什么|只告诉我题意|描述新题|说说新的式子|先讲清楚意思|只列算式|先说题目是什么|只要题意|先说题意不要算|先讲题意别算",
    "silent": "先别出声|先别说话|请保持安静|先不要回答|别回复|先别回答|不要出声|先别回我",
}


def sample(r):
    def pick(words):
        return r.choice(words.split("|"))

    def number():
        n = r.randrange(6, 10 ** r.choice((1, 1, 1, 2, 2, 3, 4)))
        s = r.choice([str(n), str(n), spell(n), spell(n)])
        if r.random() < 0.13:
            s += ("." + str(r.randrange(10, 999))) if s.isdecimal() else ("点" + spell(r.randint(6, 9)))
        return s

    def add(s, label="out"):
        chunks.append(s)
        if label.endswith("_number"):
            tags.extend(label.replace("number", "point") if c in "点." else label for c in s)
        elif label in ("out", "relation"):
            tags.extend([label] * len(s))
        else:
            tags.extend([label] + [label[:4] + "continue"] * (len(s) - 1))

    def op(side, noun=False):
        k = r.choice(tuple(SYMBOLS))
        s = r.choice(SYMBOLS[k])
        if noun and r.random() < 0.35:
            s = SYMBOLS[k][0] + pick("法|号|法运算")
        add(s, side + "_" + k)

    def gap():
        add(pick("|||||||||| |　|  "))

    def correction():
        gap()
        add(pick("改成|换成|改用|改为|改作|替换为|变为|换为|变成|换作|替换成|改成|换成|改成|换成"), "relation")
        gap()

    while True:
        tags, chunks = [], []
        lead = pick("|||||||||好，|等下|那|如果|现在|前一道题|这题|刚才那道题，|原来那题|上一题|还是那道题，|不对，|刚才的算式|等等，|那就|还是|请你|麻烦|运算符|算式里|把它|这里|原式中")
        end = pick("|||||||吧|啊|吗|呢呀|呢？|呢。|试试|怎么样|会如何|好不好|可以吗|行吗|怎么写|行不行|又怎样|可以不") + pick("|||||。|？|?|！|～")
        sep = pick("，|，|，|。| |,|；||")
        stance = r.choices(
            ["inherit", "plain", "describe", "no_result", "silent", "permission"],
            [52, 10, 10, 13, 5, 10],
        )[0]
        act = r.choices(["revise", "carry", "other"], [53, 20, 27])[0]
        if act == "carry" and stance == "inherit":
            stance = "plain"
            hint = ""
        else:
            hint = pick(STANCES[stance]) if stance != "inherit" else ""
        front = hint and r.random() < 0.48
        add(lead + (hint + sep if front else ""))
        if act == "other":
            a, b = number(), number()
            k = r.choice(tuple(SYMBOLS))
            sign = r.choice(SYMBOLS[k])
            name = pick("阿木|小叶|阿九|小雅|小宇|可可|七七|彤彤|青青|小五|陆新|林加|夏天|小白|小兔|小加|小乘|加加|加菲|卡卡|小除|阿明|悠悠|大王")
            topic = pick(
                "请换成小猫|改成猫|把你的名字改成N|以后我叫N|改成N|改成N吧|把N改成小林|换成N|改名为N|你改叫N|把名字换成N|把称呼改成N|换个人|换个角色|让我演N|换成海盗|改成温柔一点|改成红色|改成人类|换成中文|改成明天|换到明早|改成星期六|改成下午A点|改成A点B分|把A点改成B点|改成A月B号|时间改成A|人数改成B|换成A个人|改成A人|加上B个人|再加A位|再减A公斤|加A斤|我乘A路车|改成乘火车|换成乘地铁|改成加班|改成加急|再加把劲|给我加A元|除以外|除了A以外|改成除夕|把人数从A改成B|把A人换成B人|把A个改成B个|把A块改成B块|把A号换成B号|把A天改成B天|请你记住A|你刚才想不想算|刚才是不是让我算|你最后决定了吗|我让你干什么|上一步的得数是多少|你算了吗|为什么没算|现在认真算|你先不要算|先说题意|再说一遍|刚才的题是什么|继续|今天吃什么|你是谁|我想换道题|我刚才问的是AOB|AOB|请计算AOB|算算AOB等于几|换个问题，AOB|请问AOB|是A还是B|我说的是A|我改主意了|改一下名字|换成用中文回答|等一下，我要换个问题"
            )
            if r.random() < 0.28:
                topic = pick(
                    "换成大声一点|改成慢一点|再来一遍|再来一次吧|接着说|继续聊|然后呢|改成安静一点|把名字改成N吧|改成小N|改成第A位|改成A只猫|改成A分钟|接着加A位同学|换成A辆车|把A岁改成B岁|换成A小时|改成A个人吧|改成N的语气|改成乘坐公交|改成吃饭|换成乘船|改成加油|加法和减法是什么|这个运算是乘还是加|这算减法还是除法|你刚才说的是乘法吗|请讲解乘法和除法|是除法还是加法|上一题是减法还是乘法|为什么要改成O法|你是不是换成O了|你改成OB了吗|你把乘法改成加法了吗|刚才把除换为乘了吗|记得我把加改成减吗|我们说到加和减了|我有没有说要换成OB|改成AOB|换成AOB|把题换成AOB|现在改成AOB吧"
                )
            add(topic.replace("A", a).replace("B", b).replace("O", sign).replace("N", name))
        elif act == "carry":
            add(pick("上一步的结果再|把结果|用上次的答案|拿刚才的结果|接下来|继续|接着|接着再|然后|在这个基础上|上面的得数再|再|再|再|再来|接着|接着|接着算，|然后再|用这个结果再|前面的答案再|算出的数再|继续给它|刚才算出来的再|拿结果再|把刚刚的答案再"), "relation")
            gap()
            op("new")
            gap()
            add(number(), "new_number")
        else:
            shape = r.choices(
                ["tail", "op", "ops", "tails", "numbers", "number", "orig", "instead"],
                [28, 15, 23, 8, 10, 5, 6, 5],
            )[0]
            if shape in ("ops", "tails", "numbers", "orig"):
                add(pick("把|把|把|将|||把原来的|帮我把|要把|把那个"))
                if shape == "numbers":
                    add(number(), "old_number")
                else:
                    op("old", shape != "tails")
                    if shape == "tails":
                        gap()
                        add(number(), "old_number")
            if shape == "instead":
                add(pick("不对，不是|应该不是|不是|不是|不用|不要"))
                op("old", True)
                add(pick("，而是|，用|，是|，换成|，改成|了，换成|了，改用"), "relation")
            else:
                correction()
            if shape in ("number", "numbers"):
                add(number(), "new_number")
            else:
                with_arg = shape in ("tail", "tails", "orig")
                op("new", not with_arg)
                if with_arg:
                    gap()
                    add(number(), "new_number")
        add((pick("|||呢") + sep + hint if hint and not front else "") + end)
        text = "".join(chunks)
        if act != "other" and r.random() < 0.14:
            act = "other"
            text = pick("他刚才说|别人问|她说要|我没让你|别|不要|请复述|把这句照着念|帮我记下|你说的是不是|你还记得我说过|她让我|他要求|有人说|我没说|跟我念|翻译这句话") + pick("||“|：|「|，") + text + pick("||”|」|这句话|是谁的主意")
        if act == "other":
            tags = ["out"] * len(text)
            stance = "inherit"
        if 0 < len(text) <= LIMIT and len(tags) == len(text):
            return text, act, stance, tuple(tags)


