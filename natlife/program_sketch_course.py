"""Dialogue lessons with moving instruction scope, references and literal operands.

Student receives text alone. All program supervision in this file is for
introductory programs; never count this course as hard problem evidence.
"""

from itertools import product

from .program_sketch import CODE, COUNT_SLOT, COUNTS, EMPTY, LANG, TASK, TEXT_SLOT


def lines():
    for language, task, repeat in product(*CODE):
        loop = repeat == "loop"
        if loop and task not in ("hello", "literal"):
            continue
        text = '"Hello, World!"' if task == "hello" else TEXT_SLOT
        math = dict(
            sum="a + b",
            diff="a - b",
            prod="a * b",
            larger="a if a > b else b",
            smaller="a if a < b else b",
        )
        if language == "python":
            if task in math:
                source = "a, b = map(int, input().split())\nprint(" + math[task] + ")"
            else:
                prefix = ("for _ in range(" + COUNT_SLOT + "):\n    ") if loop else ""
                source = prefix + "print(" + text + ")"
        else:
            cpp = language == "cpp"
            seq = ["#include <stdio.h>", "", "int main() {" if cpp else "int main(void) {"]
            if task in math:
                math.update(larger="a > b ? a : b", smaller="a < b ? a : b")
                seq.extend(
                    [
                        "    long long a, b;",
                        '    if (scanf("%lld%lld", &a, &b) != 2) return 1;',
                        ("    const auto result = " if cpp else "    const long long result = ")
                        + math[task]
                        + ";",
                        '    printf("%lld\\n", result);',
                    ]
                )
            else:
                seq.append(
                    ("    constexpr char message[] = " if cpp else "    const char message[] = ")
                    + text
                    + ";"
                )
                if loop:
                    seq.extend(
                        [
                            "    for (int i = 0; i < " + COUNT_SLOT + "; ++i) {",
                            "        puts(message);",
                            "    }",
                        ]
                    )
                else:
                    seq.append("    puts(message);")
            seq.extend(["    return 0;", "}"])
            source = "\n".join(seq)
        yield (language, task, repeat), source


def contexts():
    yield EMPTY
    for lang in LANG[1:]:
        for status in ("current", "earlier"):
            yield (lang, "none", "none", status)
            for task in TASK[1:]:
                for n in COUNTS[1:] if task in ("hello", "literal") else ("one",):
                    yield (lang, task, n, status)


def desired(request, context):
    action, lang, task, count = request
    was, old, multiple, focus = context

    def no(k, l="none"):
        return (k, l, "none", "none", "none")

    if action == "other":
        return no("pass")
    if action == "unclear":
        return no("limited", lang)
    if action == "ask":
        return no("need_task", lang) if lang != "none" else no("need_language")
    if action in ("language", "execution"):
        if old == "none":
            return no("missing")
        return no("identify" if action == "language" else "untested", was)
    if action == "revise" and focus == "empty":
        return no("pass")
    if lang == "none":
        lang = was if focus == "current" or action == "revise" else "python"
    if task == "none" and action == "revise":
        task = old
    if task == "none":
        return no("need_task", lang)
    if task not in ("literal", "hello"):
        count = "one"
    elif count == "none":
        count = multiple if action == "revise" and old in ("hello", "literal") else "one"
    src = "none" if task != "literal" else "fresh" if request[2] == "literal" else "prior"
    return ("write", lang, task, count, src)


def fixed():
    def item(s, k, lang="none", task="none", count="none", value=""):
        return s, (k, lang, task, count), value

    yield item("写个简单的C++的hellow world代码", "start", "cpp", "hello")
    yield item("给个c++写的 Hello World 吧", "start", "cpp", "hello")
    yield item("能帮我写一个最简单的 C++ HelloWorld 程序吗", "start", "cpp", "hello")
    yield item("c++打印两次hello world", "start", "cpp", "hello", "two")
    yield item("用Python写个helloworld", "start", "python", "hello")
    yield item("C语言版的hello world怎么写", "start", "c", "hello")
    yield item("用C++输出“hellow world”", "start", "cpp", "literal", value="hellow world")
    yield item("请用 Python 打印「晴 · 天」", "start", "python", "literal", value="晴 · 天")
    yield item("写个 C 程序输出 “绿色的海” 三次", "start", "c", "literal", "three", "绿色的海")
    yield item('C++ 打印 "水面上 17 只猫"', "start", "cpp", "literal", value="水面上 17 只猫")
    yield item("帮我写一个读取两个整数输出它们和的 C++ 程序", "start", "cpp", "sum")
    yield item("写个python程序，输入两个数字，输出差", "start", "python", "diff")
    yield item("C语言输入两个整数，求它们的积", "start", "c", "prod")
    yield item("用C++比较两个整数，打印较大的那个", "start", "cpp", "larger")
    yield item("用python接收两个数并输出较小值", "start", "python", "smaller")
    yield item("那换成 Python 呢", "revise", "python")
    yield item("改为C语言", "revise", "c")
    yield item("C++版本呢", "revise", "cpp")
    yield item("那现在输出“你说的都是对的”", "revise", task="literal", value="你说的都是对的")
    yield item("把里面的内容改成「你好呀」", "revise", task="literal", value="你好呀")
    yield item("改为输出5次", "revise", count="five")
    yield item("换成打印三遍", "revise", count="three")
    yield item("求积呢", "revise", task="prod")
    yield item("改成读入两个数求差", "revise", task="diff")
    yield item("刚才那个是什么编程语言", "language")
    yield item("你真运行过这段代码吗", "execution")
    yield item("给个简单的C++程序", "ask", "cpp")
    yield item("给我写段代码", "ask")
    yield item("写个Python快速排序", "unclear", "python")
    yield item("写一段C++代码实现二分查找", "unclear", "cpp")
    for t in (
        "hello world",
        "你好世界",
        "你会写代码吗",
        "你会C++吗",
        "你会用python吗",
        "你能理解代码吗",
        "先别写代码",
        "我在学编程",
        "我用Python写过一个Hello world",
        "他让我写个C++的HelloWorld",
        "用C++和Python有什么区别",
        "你是什么语言模型",
        "介绍一下C语言",
        "别用C++写代码",
        "复述：写个Hello world程序",
        "我也想吃一口",
        "我想听你的建议",
        "来扮演反派",
        "三加三等于多少",
        "打印机坏了怎么办",
        "用C语言写情书这件事很浪漫",
        "你是不是不会写程序",
        "你喜欢什么",
        "你刚才说什么",
        "重复三遍喵",
        "我说的是输出两个字",
        "喵一声",
        "你刚才用了什么语气",
        "我可以吃巧克力吗",
    ):
        yield item(t, "other")


def lessons(r, i):
    def p(words):
        return r.choice(words.split("|"))

    def surround(s):
        return (
            p(
                "|||||||啊|那|嘿，|我有个请求，|拜托|请|请你|麻烦|劳驾|能不能|可不可以|帮我|你能|你能不能|我希望你|现在|来，|可以|我想让你|问下，|辛苦了，"
            )
            + s
            + p(
                "|||||！|？|吗|嘛|吗？|吧|吧！|呀|啊|呢|好不好|一下|好吗|行吗|可以不|可以吗|谢谢|，谢谢|，不要解释|，只要代码|，只给代码|，能跑就行|，越简单越好"
            )
        )

    def record(t, kind, lang="none", task="none", count="none", value=""):
        return t, (kind, lang, task, count), value

    lang = r.choice(LANG[1:])
    L = p(
        dict(
            cpp="C++|cpp|c++|C++|c++|C++17|Cpp|C++语言|c++语言|C加加|cplusplus|C ++",
            python="Python|python|PYTHON|python3|Python 3|py|Py|Python语言|python语言|Python3",
            c="C|c|C语言|c语言|C语言|C 语言|c 语言|C11|C99",
        )[lang]
    )
    L = p("||| ") + L + p("||| ")
    using = p("用|用|使用|通过|以|拿|就用|帮我用|请用|用一下||")
    start = p(
        "写个|写一个|写段|给个|给我写个|生成一个|给一段|写|编写|整一个|写份|实现|做个|来段|帮忙写个|举一个|发个|写一小段|写一份|打一个|提供一份|帮我打个|写下|敲个|弄段"
    )
    simple = p(
        "|||||简单的|最简单的|基础的|基础|入门级的|很短的|简洁的|最小的|能运行的|特别简单的|超简单|很基础的"
    )
    form = p("代码|程序|程序|代码|例子|示例|小程序|代码示例|实例|示例代码|代码片段|源码|源代码|小例子")
    connector = p("||| |的|的|版的|版本的|实现的|写的| 的 ")
    count = r.randrange(1, 11)
    num = (
        p([str(count), "一二三四五六七八九十"[count - 1]][r.randrange(2)] + "|" + str(count))
        if count != 2
        else p("两|二|2")
    )
    times = p("|| ") + num + p("|| ") + p("次|遍|次|遍|行|回")
    h = p(
        "hello world|Hello World|Hello, World!|helloworld|HelloWorld|HELLO WORLD|hello,world|Hello world|HELLO,WORLD!|hellow world|hello word|helloword|helo world|你好世界|你好，世界|Hello, world!|hello  world|Hello,World"
    )
    out = p("打印|输出|显示|在屏幕上输出|打印出|在控制台输出|在终端打印|输出|打印一下|在屏幕上打印")

    def phrase(f):
        return r.choice(
            [
                start + simple + L + connector + f + p("|||的| ") + form,
                using + L + start + simple + f + p("||的") + form,
                using + L + start + simple + form + p("，|来|：| ") + f,
                start + simple + f + p("的|，用|，语言是|的代码，用") + L + p("|代码|程序|版本"),
                using + L + f + p("|||怎么写|的代码|的程序"),
                L + p("版|版本|实现|代码|来个|写一个|写个|版的| ") + f + p("||怎么写|代码|程序"),
                start + simple + L + form + p("，要求|，|，实现|，功能是|：| ") + f,
                f + p("的|用|怎么用|的例子怎么用|的程序怎么用") + L + p("写|代码|实现|写出来|来写"),
            ]
        )

    yield record(surround(phrase(h)), "start", lang, "hello")
    yield record(
        surround(phrase(out + r.choice([h + times, times + h, p("| |一下") + h + times]))),
        "start",
        lang,
        "hello",
        COUNTS[count],
    )
    yield record(surround(start + simple + h + p("的| |") + form), "start", "none", "hello")
    noun = p(
        "清风|河谷|我也想吃|Echo|hello|再见|世界|晴天|一二三|Good night|A+B|小雨在吗|别走|你真棒|晚安|123|python|你还好吗|海浪|猫叫|小苗|你好|早安|你好喵|Hello world|hi|🌙|Note|a=3;|42|不要改|别写代码"
    ) + p("||||!|，朋友|  x|   y|123|🌸| + 4| #1|，明天见| 2027|_ok|呀|--|。| abc|好|!!")
    quote = p("""“”|「」|""|‘’|『』|''|“”|「」""")
    qt = quote[0] + noun + quote[1]
    op = out + p("||| |这几个字|一行|字符串|这句话|文字|文本|内容") + p("|| |：")
    yield record(surround(phrase(op + qt)), "start", lang, "literal", "none", noun)
    yield record(
        surround(phrase(r.choice([out + times + qt, op + qt + times, op + qt + "，重复" + times]))),
        "start",
        lang,
        "literal",
        COUNTS[count],
        noun,
    )
    number = p(
        "两个整数|两整数|2个整数|两个数|两个数字|一对整数|两个整型数|两个正整数|2个数|俩数|两个int|a和b|a、b两个整数"
    )
    task = r.choice(TASK[3:])
    signs = dict(
        sum="和|和|总和|相加的结果|加法结果|a+b|两数之和",
        diff="差|差值|相减的结果|减法结果|a-b|两数之差",
        prod="积|乘积|乘法结果|相乘的结果|a*b|两数的乘积",
        larger="最大值|较大者|较大的数|较大值|较大的一个|其中较大的数|更大的那个",
        smaller="最小值|较小者|较小的数|较小值|较小的一个|其中较小的数|更小的那个",
    )
    effect = p(signs[task])
    brief = p(
        dict(
            sum="相加|加法|加起来|求和|加在一起",
            diff="相减|减法|求差|做减法",
            prod="相乘|乘法|求积|相乘求积",
            larger="取最大|比大小取大|取较大数|求最大值",
            smaller="取最小|比大小取小|取较小数|求最小值",
        )[task]
    )
    math = r.choice(
        [
            number + brief,
            p("输入|读入|接收|读取|比较|从键盘上输入|用户输入")
            + number
            + p("，|再|并|然后|| ")
            + p("输出|打印|返回|求|计算")
            + p("它们的|这两个数的|二者的|其|的|两者之|")
            + effect,
            p("求|计算|打印|输出") + number + p("的|之") + effect,
        ]
    )
    yield record(surround(phrase(math)), "start", lang, task)
    yield record(
        surround(start + p("一段|个||") + form + p("，|来|求|实现|，要求") + math), "start", "none", task
    )
    change = p(
        "改成|请改用|改用|换用|用|那用|换成|换成用|这次用|重新用|帮我换成|还是用|切换到|翻译成|改写成|用回|那换成|改为|转成|改写为"
    )
    yield record(
        surround(
            change
            + L
            + p(
                "||呢|写|写呢|重写|再写一遍|版本|来写|版本呢|实现呢|也写一遍|写一份|写一下|试试|重写一遍|写一遍|重新实现|的版本|可以不"
            )
        ),
        "revise",
        lang,
    )
    yield record(
        surround(
            p("|||那|还有|再给个|改成|来个|写个|这段换成")
            + L
            + p("版本|版|版呢|版本呢|实现呢|的版本|的呢|呢|版的呢|版本的")
        ),
        "revise",
        lang,
    )
    yield record(
        surround(
            p(
                "把内容改成|改成|改为|文字改成|把输出改成|换成|把里面的字换成|改下，打印|改成输出|那输出|改成打印|替换成|内容换为|这次打印|现在输出|把这段话换成|那现在输出|输出改为|把要输出的文字改成"
            )
            + qt
        ),
        "revise",
        "none",
        "literal",
        "none",
        noun,
    )
    yield record(
        surround(
            p("那|改成|换成|改为|那改为|这次|我希望|把它改成|还是|改为循环")
            + p("重复|输出|打印|显示|循环|重复输出|多打印|连续打印|打印出|打印||")
            + times
        ),
        "revise",
        "none",
        "none",
        COUNTS[count],
    )
    yield record(
        surround(change + r.choice([math, brief, p("计算|求|输出") + effect])), "revise", "none", task
    )
    yield record(
        surround(
            p(
                "刚才|上次|上面|这个|那|这一段|上个|刚才那段|之前|你刚才|刚刚|这|这个程序|那份|你写的|刚才写的"
            )
            + p("用的|代码用的|那段代码是|程序是用|用的是|代码是什么|用|这个例子用")
            + p(
                "什么语言|哪门语言|哪种语言|哪种编程语言|什么编程语言|啥代码|哪一门语言|什么语言写的|啥语言"
            )
        ),
        "language",
    )
    yield record(
        surround(
            p(
                "你|你真|刚刚你|这段代码你|你真的|你真有|你已经|刚才那段程序你|你自己|代码你|上面的程序你|你到底"
            )
            + p("执行|跑|运行|编译|测试|试跑|实际运行|实际编译|真的跑")
            + p("过|过了|了|过没有|过吗|过没有啊")
            + p("|||这段代码|这份代码|程序|这代码|这个例子|这个程序|它|那段程序")
        ),
        "execution",
    )
    yield record(surround(start + simple + L + connector + form), "ask", lang)
    yield record(surround(start + simple + form), "ask")
    hard = p(
        "归并排序|冒泡排序|排序|二分搜索|找素数|链表反转|迷宫|猜数字游戏|矩阵乘法|最短路|目标检测|爬虫|三数之和|三数相加|读取文件|快速排序|三角形面积|求平方根|斐波那契|十进制转换|求阶乘|图形界面|队列|小游戏|字符串反转|判断回文|输出数组|数组求和|计算器|登陆页面|矩阵求和|动态规划|贪心算法|99乘法表|汉诺塔|读文件|查找素数|多项式|计算平均数|四则运算|求余|两数相除"
    )
    yield record(surround(phrase(hard)), "unclear", lang)
    for ex in (phrase(h), phrase(math), phrase(op + qt), start + L + form, phrase(hard)):
        yield record(
            surround(
                p(
                    "我刚才|别人说|她让我|我昨天|小林昨天让你|他说|你之前|假如我说|假如他让你|我没有让你|我没让你|我不是要你|我不需要你|先别|别|不要|不用|你别|暂时不要|先不|不想让你|他说想|他问你能不能|复述：|翻译这句：|我朋友说|她说|小吴让我|我想自己|我会|昨天你给我|我今天学着|我看见你|学校要求我|先别急着"
                )
                + ex
            ),
            "other",
        )
    for bad in [
        p(
            "你会|喜欢|讨厌|我会|你会不会|你能不能学会|我想学|我在学|我学过|你懂不懂|你会不会写|能不能看懂|能帮我分析|我会写|我能不能学会|我爱写|你擅长|你喜不喜欢|你会写|你用过"
        )
        + L
        + p(
            "吗|的语法吗|编程吗|代码吗|程序吗|代码|程序|不|嘛|语言嘛|编程|怎么写代码|怎么入门|还容易吗|教程|吗？"
        ),
        L
        + p(
            "是什么|什么意思|难不难|和Python哪个好|和C一样吗|好学吗|编程入门|代码运行出错了|代码怎么运行|怎么下载|怎么编译|语言特点|代码有哪些用法|有趣吗|是什么语言|代码写错了|怎么学|的基本知识"
        ),
        p("用|请用|那换成|来一段|用什么|帮我写|你可以用|帮我用")
        + p("中文|英文|法语|猫的口吻|日文|一句话|代码块|一句诗|英语|简单的话|汉语|喵喵声")
        + p("说|讲|表达|解释|复述|介绍|来解释|说出|告诉我")
        + r.choice([h, L, qt, "你好"]),
        p("复述|重复|再说|喵|读|念|把这话说|叫|写出来|重复这句话|我叫你说") + times + qt,
        p("讲个|解释|帮我写一段|介绍一下|喜欢|展示|写|我刚才听到|我想学|读一读|你能说|刚才说的")
        + p(
            "情书|笑话|中文|日记|作文|算法|动物|故事|小程序是什么|C的发音|计算机语言|笑话|代码是什么意思|数学|编程历史|散文|谜语|自我介绍|编程是什么|手写代码有多难"
        ),
        p("给我|帮我|请|我想|提示我|告诉我|你能不能|我今天")
        + p(
            "打印机坏了|打印机出故障|输出什么|这个程序哪里错了|改成大写|输出文件|讲解这个代码|代码做了什么|编程问题|这是什么意思|复述上面的话|输出答案|你给的代码有问题|最喜欢写的代码|你能写多长的代码|打印机用不了|这怎么改|编辑器|你好世界是什么|读懂这段程序吗|输出是什么|写得更详细点|写短点|结果是多少|运行慢了|运行得快吗|会运行代码吗|能不能自己写代码|写代码吗|你有思考吗|你也叫三次|我刚才说了什么|那句话你还记得吗"
        ),
    ]:
        yield record(surround(bad), "other")
    for s in (
        p("用|请用|帮我用")
        + L
        + p("写一个|写个|做个|输出")
        + p("例子|小程序|入门示例")
        + "，"
        + p("别管我说的|里面不要有|不要用|不许输出|不能是|不用输出")
        + h,
        p("改成|开始|换成|那我改成|名字改成|改名叫|换个名字叫|角色换成|叫我|更喜欢")
        + p(
            "雾遥|林浅|小猫|小乐|周宁|猫|小白|小黑|可爱一点|早点睡|听我说|玩吧|不吃了|先听着|不说话|快些|一只猫|慢一点|想一个人待会儿|小雨|骑士|铅笔|让我抱抱|小敏|讲故事|中文|简单点"
        ),
    ):
        yield record(surround(s), "other")
