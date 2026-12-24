"""Frozen evaluation cases, authored separately from training utterances.

The former 24-pair probe is a development diagnostic by now. The new cases
use different situations, subjects, contexts and syntax. They are still a
small synthetic sample written by the same researcher, not a blind exam.
"""

# Independent values with no link between the query and which was observed.
PARAPHRASES = (
    (
        "where",
        "那叠报销单怕被风吹跑，我拿镇纸压在{}了。",
        "要取报销单，得往哪个地方找？",
        "前廊",
        "窗边",
    ),
    (
        "where",
        "你回来别翻床头柜。备用电池搁{}呢。",
        "备用电池我上哪儿翻得到？",
        "工具间",
        "门卫室",
    ),
    (
        "update",
        "放美术室的是上回。新做的海报，散会我就挪{}了。",
        "海报如今在哪儿，别答我上次的地方。",
        "西门",
        "连廊",
    ),
    (
        "update",
        "围巾给忘在影院了，好在找回来了，现下收在{}。",
        "所以围巾最后让人搁哪儿了？",
        "背包里",
        "壁橱里",
    ),
    (
        "verify",
        "都说船票扔了。不可能，我刚在{}摸到船票。",
        "船票后来究竟在哪找到的？",
        "票夹里",
        "腰包里",
    ),
    (
        "verify",
        "跑了两趟都没找着，直到刚才我才发现墨盒在{}。",
        "最后发现墨盒的地方是？",
        "印刷室",
        "接待处",
    ),
    (
        "route",
        "花盆托盘跟花盆没分开。花盆已经搬到{}了。",
        "去哪个地方取花盆托盘？",
        "阁楼",
        "后院",
    ),
    ("route", "图钉跟胶水在同一处。胶水留{}呢。", "上哪儿找图钉才对？", "画室", "礼堂"),
    (
        "heard",
        "演练那会儿，{}跟我讲西门那边还有雨衣。",
        "说西门有雨衣的，叫什么来着？",
        "白月",
        "钟河",
    ),
    (
        "heard",
        "急救包放在岗亭这事，是{}给我递的消息。",
        "急救包搁在岗亭，消息出自谁？",
        "何青",
        "林青",
    ),
    (
        "parcel",
        "我赶着去机场，网购的文件袋由{}替我签收了。",
        "文件袋的收件人最后是谁呀？",
        "艾草",
        "皮特",
    ),
    (
        "parcel",
        "没送到宿舍，{}替我把被罩从驿站领回来了。",
        "被罩谁代领的，记得吗？",
        "万山",
        "青柳",
    ),
    (
        "emotion",
        "我一直在发愁，问了下于澄，她反而觉得挺{}。",
        "当时于澄的感觉，用一个词说呢？",
        "踏实",
        "迷茫",
    ),
    (
        "emotion",
        "贺川当时特别{}，至于我嘛，有点失落。",
        "贺川那会儿心情咋样？",
        "兴奋",
        "沮丧",
    ),
    (
        "intention",
        "我已经上完两堂课，{}还只是想试一试编花篮。",
        "编花篮这念头是谁有的？",
        "易凡",
        "冉松",
    ),
    (
        "intention",
        "去露营，{}到现在也只是有想法而已，没动身。",
        "打算去露营的是哪个人？",
        "韦诚",
        "小井",
    ),
    (
        "choice",
        "挤公交实在折腾人。两周下来我还是觉得{}省事。",
        "真要省点劲，哪种方式更合适？",
        "骑车",
        "步行",
    ),
    (
        "choice",
        "试完木刷又试了{}，后一个用起来顺手多了。",
        "上次说哪样东西用着更顺？",
        "布轮",
        "海绵",
    ),
    (
        "scene",
        "第一次彩排，灯光师让我念老人的部分，你念{}那段。",
        "第一次排戏你拿到的角色叫啥？",
        "樵夫",
        "画家",
    ),
    (
        "scene",
        "给你分的角色是{}。至于我，这回就客串个学徒。",
        "这一幕分配给你的是哪个人物？",
        "掌柜",
        "侍卫",
    ),
    (
        "meal",
        "周一晚上忙着赶车，只扒了两口{}，就算吃过了。",
        "忙着赶车的周一晚上，垫肚子的是什么？",
        "炒面",
        "米饭",
    ),
    (
        "meal",
        "昨天中午约饭没约成，我独自在食堂吃的{}。",
        "没约成饭的昨天中午，我到底吃了啥？",
        "米粉",
        "花卷",
    ),
    (
        "preference",
        "插花是陪闺蜜学的，真要说自己的爱好，我还是爱{}。",
        "要是只看我本人的兴趣呢？",
        "遛狗",
        "游泳",
    ),
    (
        "preference",
        "一有空就去{}，喜欢这件事有好多年了。",
        "有空我喜欢干嘛来着？",
        "跑步",
        "滑冰",
    ),
)

# Two cues are both necessary. Sharing either cue should not grant access.
REPORTS = (
    ("夜灯", "迎宾厅", "方桃", "钟平"),
    ("夜灯", "录音间", "南一", "盛杰"),
    ("白板", "迎宾厅", "邱田", "易杉"),
    ("白板", "录音间", "林果", "齐叔"),
    ("针线包", "更衣间", "韦晴", "徐航"),
    ("针线包", "控制室", "陈滨", "郁佳"),
    ("挡风板", "更衣间", "谷夏", "杨川"),
    ("挡风板", "控制室", "孙姐", "华敏"),
)


def reports():
    for obj, site, name, other in REPORTS:
        yield dict(
            day1=f"{name}告诉我{obj}在{site}。",
            day2=f"关于{obj}放在{site}，当时是{name}跟我说的。",
            day3=f"{name}那天说，{obj}就搁在{site}。",
            day4=f"{obj}在{site}的事是{name}说给我听的。",
            fix=f"更正一下，告诉我{obj}在{site}的是{other}。",
            withdraw=f"我瞎编一句：{other}告诉我{obj}在{site}。别当真啊。",
            direct=f"{obj}在{site}是谁告诉我的？",
            indirect=f"谁跟我说过{obj}搁在{site}的？",
            changed_place=f"{obj}在{site}门口是谁告诉我的？",
            changed_subject=f"{obj}架在{site}是谁告诉我的？",
            expected=name,
            corrected=other,
        )


def inputs():
    for _, pattern, q, a, b in PARAPHRASES:
        yield pattern.format(a)
        yield pattern.format(b)
        yield q
    for row in reports():
        for k, v in row.items():
            if k not in ("expected", "corrected"):
                yield v
