"""Speaker swaps, contrastive feelings, indirect cues and changes of instruction."""

from .affect_data import INDIRECT, causes, partition, sample
from .coherence_train import EXTRA, INCIDENTS, SPEAKER
from .contrastive_turns import DIRECTIVE, MOOD_CUES, phrase
from .dialogue_state import MOODS
from .timeline import symbols
from .turn_perception import contextual

IMPLICIT = {
    "lonely": "没人会等我回去|想找个人一起坐坐|都不知道该告诉谁|空荡荡的屋子只听得见钟声|好想和谁说说今天的事|连个搭话的人都找不到|一个人挺没意思的|成了局外人|我完全插不上嘴|我根本没法融入他们|身边冷冷清清|一张桌子就我一个人|人很多我还是觉得孤单|手机很久没响了想听谁说句话|少了能说废话的伙伴|一个人去也行就是缺个伴|好想和谁分享一下|大家各有各的小圈子",
    "angry": "太离谱了|我哪咽得下这口气|答应的事怎么能反悔|他把我气坏了|我真替自己不值|谁让他这么干的|简直没道理|我火气一下上来了|我气得脸都红了|想起来就恼火|这也太过分了吧|我忍了又忍还是想发火|越想越觉得不公平|凭啥这么对我|我真想狠狠拍桌子|我特别不爽|连句道歉都没有|就这样出尔反尔吗|怎么能说话不算话",
    "sad": "突然很怀念以前|感觉心都碎了|好像少了一块|想到这里我又哭了一场|我一个人偷偷哭了好久|心里一沉|心像往下坠一样|我眼眶一下就湿了|让我挺伤心的|现在连饭都吃不下|很想念以前的日子|我又偷偷抹眼泪|说完我心里就凉了半截|还是特别舍不得|越想越心酸|心里有些苦涩|实在不想跟他说再见|我又想念它了",
    "anxious": "会不会搞砸了啊|万一做错了怎么办|不知道我能不能胜任|实在害怕不小心搞砸|想到这件事就胃疼|总怕自己会失败|我担心自己弄错|怕明早来不及赶过去|这几天等得特别煎熬|会不会忘了带东西|还没开始我就慌了|怕弄出笑话来|害怕被别人笑|我手都紧张得在抖|担心又要出问题|一直没消息让我心神不宁|我好怕临时出错|心里没底啊",
    "happy": "别提有多美了|激动得说不出话|我笑得脸都酸了|我笑个不停|我控制不住地笑出声|感觉整个人都亮起来了|真想大声欢呼|能让我乐上一整天|这事想想就美|我开心得都快哭了|高兴得想拉着大家跳舞|心里像有烟花绽开|忍不住笑出来|心都要化了|我整个人都飘起来了|这一刻我特别满足|心里暖洋洋的|忍不住想向朋友报个喜",
    "relieved": "之前的担心终于过去了|终于能安心歇一歇了|还好一切顺利|松一口气了|现在不用再害怕了|整个人都轻快多了|也算是虚惊一场|好险还好没事|终于不用再担心了|这下能放心睡觉啦|终于熬到头了|好在最后都解决了|终于有时间喘口气了|这次真是有惊无险|总算放下心了|我觉得好多了|心情已经好了不少|整个人轻松了好多|终于踏实了",
}

CIRCUMSTANCES = (
    "同事准备换工作",
    "上周的汇报结果出来了",
    "他们在群里喊了我一下",
    "我订的车票可以改签了",
    "做的蛋糕刚刚出炉",
    "我妈妈今天打了个电话",
    "门口的小卖部换人了",
    "我自己去打了篮球",
    "凌晨才结束工作",
    "今天第一次站到舞台上",
    "期末答辩安排在下个周一",
    "我跟老师说了那件事",
    "家里来了好几个亲戚",
    "赶上了最后一班公交车",
    "小组的下一次活动改时间了",
    "上次的比赛出了结果",
    "他昨天翻到一张老照片",
    "爸爸说家里最近忙",
    "今天交了第一份报告",
    "刚把家里的房间收拾好",
    "大学的朋友换了个城市",
    "他决定提前回家",
    "我跟他们去玩桌游",
    "我送走了陪我很多年的玩偶",
    "我准备了很久",
    "我又回到了老家",
    "上次我们约好要去爬山",
    "好朋友突然过来找我",
    "他们昨天一起出去玩",
    "我现在刚到一个新地方",
    "这几天我没睡好",
    "下雨了我就没出门",
    "之前的培训告一段落",
    "我等了整整一个星期",
    "本来是个普通的日子",
    "根本没有想到会这样",
    "我也觉得有些突然",
    "别人都觉得这是一件小事",
    "听了他们说的话",
    "我后来想了很多",
) + INCIDENTS


def draw(rng):
    while True:
        row = propose(rng)
        if len(list(symbols(row[0]))) <= 94:
            return row


def feel(rng, m):
    return phrase(rng, rng.choice((IMPLICIT, IMPLICIT, EXTRA, MOOD_CUES, INDIRECT))[m])


def propose(rng):
    roll = rng.random()
    if roll < 0.29:
        return (*contextual(rng), 0)
    if roll < 0.43:
        return sample(rng)
    emotion = rng.choice(MOODS[1:])
    alternate = rng.choice([m for m in MOODS[1:] if m != emotion])
    fact = rng.choice(CIRCUMSTANCES)
    a = feel(rng, emotion)
    b = feel(rng, alternate)
    if roll < 0.64:
        text = rng.choice(
            (
                a + "，" + fact,
                fact + "。" + a + "啊",
                fact + "，我" + a,
                fact + "，但" + a,
                "不是" + b + "，只是" + a,
                "其实" + a + "。" + fact,
                "也知道" + fact + "，可我" + a,
                "说不上来，" + a + "。" + fact,
                "之前" + b + "，现在倒是" + a,
                fact + "。原本" + b + "，后来" + a,
                "我" + a + "。" + fact + "，真的" + feel(rng, emotion),
                fact + "，按理应该" + b + "，我却" + a,
                "好像也没什么大不了，" + fact + "，" + a,
            )
        )
        return text, emotion, "", 0
    if roll < 0.785:
        speaker = rng.choice(
            SPEAKER
            + (
                "我听朋友说",
                "电影里有这么句话",
                "他发来一条消息",
                "我室友说",
                "他向我转述",
                "别人只是提到",
                "我听她说",
                "我哥和我说",
                "朋友说",
                "我同学说",
            )
        )
        label, event, texts, _ = rng.choice(partition()[0])
        quote = rng.choice((a, fact + "，" + a, rng.choice(texts[:3]), event))
        if rng.random() < 0.52:
            return (
                speaker
                + rng.choice(("，", "：“", ""))
                + quote
                + rng.choice(("", "”", "。", "，这是他的感受")),
                "other",
                "",
                0,
            )
        return (
            rng.choice(
                (
                    speaker + b + "，但我" + a,
                    speaker + b + "。我倒觉得" + a,
                    "我" + a + "，" + b + "的是他",
                    "他觉得" + b + "，我其实" + a,
                    "他说我" + b + "，可我自己" + a,
                    "别人会" + b + "，但这让我" + a,
                )
            ),
            emotion,
            "",
            0,
        )
    if roll < 0.86:
        name = "".join(
            rng.choices(
                "风雪青楚夏木一心轻云星语夜小河川江顾山海星叶朝兰筱许璃千莫时唐生鹿霜帆霏霖季然安远白黑林染南冰梦清衣晚光宝空羽",
                k=rng.randint(2, 5),
            )
        )
        return (
            rng.choice(
                (
                    "换成",
                    "改演",
                    "这次演",
                    "现在你得扮演",
                    "能不能改演",
                    "这回假扮",
                    "你演",
                    "现在演",
                    "演一个叫",
                    "你变成",
                )
            )
            + name
            + rng.choice(("", "吧", "嘛", "怎么样", "可以吗", "呗", "好不好", "。", "")),
            "named",
            name,
            0,
        )
    if roll < 0.913:
        emotion = rng.choice(
            (
                "task_start",
                "task_done",
                "task_fail",
                "listen",
                "advice",
                "silence",
                "role_keep",
                "role_exit",
            )
        )
        if emotion in DIRECTIVE:
            req = phrase(rng, DIRECTIVE[emotion])
        else:
            req = phrase(
                rng,
                {
                    "task_start": "动手做这项任务|把这事接着干|开始写吧|继续上次的工作|可以开始执行了|先做这件事",
                    "task_done": "大功告成|工作已经结束|都做完了|已经完成了|任务做完了|做完了|我完成了|收工了|这件事已搞定|已经干完了",
                    "task_fail": "任务出错了|刚才试了一下没用|又失败了|工作没完成|报错了|执行没有成功",
                }[emotion],
            )
        return (
            rng.choice(("", fact + "，", a + "，", "现在", "刚才", "总算", "终于", ""))
            + req
            + rng.choice(("", "，就这样吧", "啦", "，今天到这儿", "。", "！")),
            emotion,
            "",
            0,
        )
    label, event, forms, _ = rng.choice(partition()[0])
    original = label
    if rng.random() < 0.35:
        label = emotion
    text = event if label != original or rng.random() < 0.47 else rng.choice(forms[:3])
    return (
        rng.choice(("其实", "刚刚", "对了，", "我再说一遍，", "")) + text + "。" + feel(rng, label),
        label,
        "",
        causes().get((label, event), 0),
    )


def stream(rng):
    return draw(rng)[:3]
