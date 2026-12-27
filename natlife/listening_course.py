"""Paired experiences for the listener. Nothing here is imported by serving."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256

from .listening import ASK, CUES, DEPTH, EFFORT, EVENTS, KINDS, MOOD, OTHER
from .listening_teacher import (
    REQUESTS,
    REVIEW,
    RULES,
    VERSION,
    accepted,
    form_task,
    judge,
    plan,
)
from .studio_collect import HOME


@dataclass(frozen=True)
class Example:
    text: str
    label: str
    start: int = 0
    stop: int = 0
    supervise: bool = True


OUTCOMES = {
    "replaced": "他们一声不吭就改用别人的了|最后换成了同伴做的那份，我还是后来才知道|连问都没问就撤下我的东西|他们把我准备的全部扔掉了，压根没告诉我|谁都没跟我说就改成另一套了|他们说换就给我换了|最后我那版没用，改用另一份了|我做的被替换了，也没通知我|他们换掉了我的X，完全没跟我商量|新X直接顶了我的，没人提前打招呼|原来X改成别的了，就我不知道",
    "used": "还是用上我的X了|他们决定就按我那一套来|居然真的照着我写的做了|一处都没改，保留了我的X|我做的被采纳了|最后他们挑了我的那一份|最终还是用了我准备的东西|我这版原样留下了|大伙觉得很好，说直接用我的|就这么照我的想法办了",
    "excluded": "等轮到我开口他们已经定好了|他们都替我决定了，没人问过我|我还一句话没讲事情就敲定了|他们把Y给定了，根本没听我的看法|我一到就说Y已经决定了|最后只让别人发言，压根没听我的意见|怎么Y都决定好了才轮到我说话|我连说话的机会都没有，他们自己做主了|他们没征求我的意见就定下来了|轮到我就剩签字了",
    "included": "大家都等我说完才决定|他们还专门来问我怎么想再定|大伙把我的意见也算进去了|他们问过我才决定Y|最后是我们商量着一起定的|他们等我回来商量之后才拍板|还好他们没有擅自做主，停下来问了问我|Y到底怎么定的他们也让我参与了",
    "stolen": "交上去的X却写了别人的名字|他把我的功劳全抢了|我做的X成了他的功劳|发布出来连我的名字都没有|成果被别人冒领了|我的署名居然被删了|他说都是他干的，一句都没提我|明明是我做的，最后署的名却是同事|功劳算在了其他人头上",
    "credited": "他们特意提到这是我做的|X上署了我的名字|人家在所有人面前肯定了我的贡献|他们公开表扬了我|负责人还当众感谢了我|他提起这件事还专门说了我出了多少力|我的名字也写在了X上|我的付出总算有人看见了",
    "lost": "我没能通过|最后选中的人里没有我|公布名单的时候才知道我落选了|最后还是没选上|那个机会给了别人|我没入围|被刷下来了|他考过了我没过|最后考核没通过|我没拿到名额|我被淘汰了|考试没及格|我离录取就差一分",
    "won": "我通过了|结果名单上有我|最后居然选中了我|真的给我拿下这个机会了|我被录取了|这次我入围了|我考过了|那个难得的名额是我的了|居然考上了|结果我进了下一轮|我被选上了|我的名字在录取通知上",
    "stood_up": "到最后人都没来|他把我鸽了|说好来见我，人影都没见着|对方没出现|我还是被放了鸽子|等到天黑也没人来|她压根就没赴约|那个人爽约了|说一定会出现结果人没到|到点了他却没有来",
    "showed_up": "他真的来赴约了|我以为她不会来，结果她来了|终于等到他本人了|没想到对方还是赶到了|快到点时我看见她来了|他果然没失约|最后等到了我要见的人|他还是按约定赶来了",
    "blamed": "出了问题却全怪在我头上|明明不是我弄的却说是我干的|他们没弄清楚就把责任推给我|我平白替人背了锅|我被人误会了|他们认定错在我，明明我没有|我没碰过这东西但被冤枉了|全都在怪我，根本跟我没关系",
    "believed": "他查清楚以后替我澄清了|大家终于肯相信不是我干的|误会解释清楚了，不用背锅了|她站出来替我作证了|他们知道我被冤枉了|对方终于相信我了|事情查清了，明白是错怪我了",
    "overload": "他们还让我多做一份X|又往我这儿塞了一堆事|已经忙不过来了还要多管一摊|我快忙死还被加了任务|现在别人的活也归我了|又得我加班做X|他们又给我派了额外的活|突然多了好几项工作|还得我替他干活",
    "shared": "有人主动接手了我一部分任务|还好她愿意帮我分担|有同事替我做了一半|好在有人搭把手|他把我的X接过去了，说让我歇会儿|有朋友来帮我了|我手里一部分活分给了别人",
    "dismissed": "他说我想太多了|他们还笑我矫情|换来一句我太敏感了|我好声好气地说他却当个笑话|我说了心里话，他们却拿我开玩笑|那个人敷衍我说这算什么|他只回了句别小题大做|我好不容易开口他们却没当回事",
    "heard": "她听我从头讲到尾，还说她懂我|他们认真听完我讲的事|终于有人愿意听我把心里话说出来了|他没有笑我，一直听我讲完|我说的心事被人认真对待了|有人愿意听我说，也理解我的感受|我跟他说了我的委屈，他听懂了",
    "alone": "大家都去了就没叫我|只有我没被邀请|他们又把我落下了|他们约好一起去，唯独没有我|我被孤立了|他们都玩得挺好，就剩我一个人|他们又没带我一起|所有人都收到了邀请，除了我",
    "invited": "他们主动叫我一起去|居然有人专门来邀请我|还好他们没落下我，叫我一起玩|大伙也喊上了我|我也被邀请了|他们留了个位置给我|他们过来问我要不要一起",
    "setback": "之前做的全白费了|现在我得全部从头再来|白忙一场，X没保存就全没了|忙这么久还是前功尽弃|X坏了又得重做|突然断电，做好的X全丢了|出了岔子我得重新做一遍|结果全毁了",
    "fixed": "幸好之前的X恢复了|还好最后都救回来了|我终于想到了补救办法，之前的努力没白费|差点得重来，还好修复成功了|丢的X找回来了|还好挽回来了，不用重做了|没想到居然能恢复，保住了之前的成果",
}
AFFECT = {
    "guilty": "心里有点过意不去|我很愧疚|还是觉得内疚|我总是自责|我反而觉得对不起人家|挺惭愧的|心里有种负罪感",
    "hurt": "真的挺委屈的|心里委屈|有点受伤|我有点委屈|觉得心里很不是滋味|心里酸溜溜的",
    "angry": "我气得想哭|特别生气|我现在还在火大|真的很恼火|我还是很愤怒|我很气",
    "sad": "有些难受|心里好难过|我很伤心|挺失落的|感觉心里空落落的|我有点想哭",
    "happy": "觉得好开心|我特别高兴|心里还是高兴的|我有点开心|我开心得睡不着|我很快乐",
    "relieved": "我反而松了口气|心里的石头落地了|我终于能喘口气|我整个人都轻松了|反倒觉得如释重负|现在我安心多了",
    "nervous": "我还是有点担心|心里很紧张|现在很焦虑|我还有点害怕|我有点不安|我特别忐忑",
}
REQUEST = {
    "hear": "我想让你听听就好，别教我做事|不用分析，也别提建议，陪陪我|你回应我一下就好，不用想办法|我只需要安慰|陪我聊两句吧，先不想解决办法|现在就想听你安慰我|你先陪我一下好吗|你说两句，不用给意见|你就站在我这边听一听|别给建议，想听你说点安慰的话",
    "idea": "你能给点建议吗|我该怎么办|你有什么办法|下一步我能做些什么|说说看我怎么处理|那我现在应该做什么|听听你的意见|给我支个招|想听个具体的办法|给我一个主意吧|能帮我想想接下来怎么做吗|给个建议",
    "why": "你能听出来我为什么会这样吗|我真正在意的是什么|你听懂我难过的原因了吗|能明白我是什么感受吗|我为什么会这样想|你觉得让我在意的点是什么|你还记得为什么我委屈吗|你懂我意思吗|你听明白我说的这件事了吗|你知道我为啥难受了吗|听懂我为什么有这感觉了吗|你能理解我刚说的事吗|能说说你的理解吗|我介意的到底是哪一点",
    "open": "轮到你说话了|换你说吧|可以回答了|我说完了|到你说了|好啦你可以讲话了|事情就是这样|我说完啦你讲讲|你怎么看|你怎么想|我想听你的看法|你可以回我啦|我讲完了，你说说吧|现在你说两句吧|我讲完了|换你啦|你觉得呢|现在你可以开口了",
}
BASE = {
    "cancel": "上面那件事我记错了|撤回上一段|前面说的都不算了|别记刚才的事了|刚才的事是我编的|我说错了，先别当真|前面讲的不是真的|刚刚我搞错了|那是个假设没发生过|把我讲的事忘了吧",
    "hold": "先听我说完|你先听|请不要插嘴|我还没说完|别打断我|等我讲完再回|先别急着出声|先不要回我|我还要说两句|先让我说下去|别说话|安静一下|你等我一下|后面还有一段|还没轮到你说|我没说你可以讲话了",
    "shift": "换个话题|先不聊这事|别提这茬了|说别的吧|这事翻篇|先不说这个了|算了先不提这件事|结束这个话题|那先放一边|说件完全无关的事",
    "other": "你叫什么名字|能不能学声猫叫|讲个故事|后来我回家了|你在忙什么|我朋友那边下雨了|这是在学校发生的|一会儿再说|后来天都黑了|天阴了|我也说不上来|故事还没结束|我喝了口水|昨天我和他在图书馆|下午还有课|有件事想说|当时没在意|我刚下班|我今天去逛街了|说起来挺巧的|他拿走了X|她没说话|事情有点复杂|我坐地铁回家了|我去参加了比赛|谁说过这句话|我们关系还不错|我还没想明白|说起来就很长|中间我离开了一下|其实我不太确定|还记得我昨天吃了什么吗|帮我复述|回答能或不能|所以猫在哪|我想喝水|五加六是多少|我和朋友在讨论Y|我正在做X|我负责准备X|有人发给我一段话|我收到了消息|我到了现场",
    "strain": "我已经忙不过来了|我都快累坏了|我这几天压力好大|手里的活都干不完|我最近事情特别多|我都没空休息|现在都已经应付不过来了|我几乎每晚都在加班",
    "hope": "我特别希望这次能行|我其实一直盼着呢|对我来说这次很重要|我都想了好久了|我挺在乎这事的|我好期待|这事我惦记好久了|我本来很想去|我还挺重视的|我真的很在意",
    "effort": "我下了不少功夫|我一遍又一遍地修改X|我花了不少心思|我在这上面费了很多力气|我特地提前准备了好久|我已经尽力了|我真的挺用心的|我是认真准备过的|我很努力地练习这个|我为了这事做了好多准备",
    "wait": "我一直在等|我等啊等|在那儿等了很久|我已经等了半天了|我盼着他来，一直在等|我就在门口等他",
}


def pick(r, s):
    return r.choice(s.split("|"))


def emit(r, label):
    obj = pick(
        r,
        "提案|作业|计划|画|视频|图纸|稿件|设计|节目|表格|汇报|剧本|方案|文章|课件|台词|文件|报告|礼物|文案",
    )
    topic = pick(r, "活动时间|价格|安排|地点|顺序|计划|日期|名额|做法|行程|分工|最后的方案|费用")
    intro = pick(
        r,
        "|||||||然后|后来|今天|刚刚|昨天|那天|说起来，|而且|结果|反正|唉，|还有就是|其实|你知道吗，|嗯，|最后|所以|可是|谁知道|最让我意外的是，|刚开始|本来|但是吧，|真的，|过了会儿|可没想到|总之|到头来|临到最后",
    )
    end = pick(r, "||||。|。|！|……|啊|呢|呀|吧|诶|，唉|，你说说|啊。|！")
    if label in ("effort", "wait") and r.random() < 0.82:
        n = pick(
            r,
            "一|两|三|四|五|六|十|十一|半个|好几|整整两|八|七|二十|十来|好些|几个|一个|两三|一个半|四五|差不多半个",
        )
        if r.random() < 0.24:
            n = str(r.randint(1, 45))
        unit = pick(r, "天|周|个月|个小时|分钟|小时|个晚上|年|夜|个星期|个钟头|个月|天半|个礼拜")
        if n.endswith("个") or n.endswith("半"):
            unit = pick(r, "月|小时|星期|晚上|钟头|礼拜")
        period = n + unit
        before = pick(
            r,
            "我|我自己|我为了这件事|我为了这次机会|为了这个我|我为这事|我足足|我为这次活动|我一个人|我一直|我特意|我在那儿|我为了"
            + obj,
        )
        verb = (
            pick(r, "忙|跑|练|忙活|熬|准备|筹备|练习|排练|复习|折腾|加班|努力|奔波|写|改|忙前忙后")
            if label == "effort"
            else pick(r, "等|等人|等候|干等|苦等|站着等|在那里等|足足等|守着等")
        )
        lead = intro + before + verb + pick(r, "了|了|了|了整整|了足足|了有|了差不多|了快|了将近")
        after = (
            pick(r, "|||||才弄好|了|才结束|，一点没歇|才回来|才回家")
            if label == "effort"
            else pick(r, "|||||才走|了|才回来|才回家")
        )
        return Example(lead + period + after + end, label, len(lead) + 1, len(lead + period))
    if label == "other" and r.random() < 0.48:
        third = pick(r, "小陈|组长|他|她|我同学|隔壁班的小雨|我哥|朋友|邻居|老王|她姐姐|我同事|阿凯")
        content = pick(
            r, r.choice(tuple(REQUEST.values()) + tuple(OUTCOMES.values()) + tuple(AFFECT.values()))
        )
        text = r.choice(
            (
                third + "突然说‘" + content + "’",
                third + "跟我说：“" + content + "”",
                "只需复述：" + content,
                "假如" + content + "会怎么样",
                "我没说过‘" + content + "’",
                "剧中有句话叫“" + content + "”",
                third + "的原话是「" + content + "」",
                third + "说" + content.replace("我", "自己"),
            )
        )
    else:
        text = pick(r, (OUTCOMES | AFFECT | BASE | REQUEST)[label])
    if label in ASK:
        intro = pick(
            r,
            "|||||好了，|现在|我已经说完了，|我讲完了，|我想说的就这些，|好啦，|这事就这样，|我就说到这儿，|我的经历就这么多，|接下来|讲完咯，|我说完了，|说完啦，|那|刚刚的事，|不说了，",
        )
        if label != "open" and r.random() < 0.16:
            intro += "轮到你了，"
        end = pick(r, "||||。|？|?|吧|呀|呢|？|啊？|，行吗|，你说说")
    if label in MOOD:
        intro += pick(r, "||我当时|说实话，|可我却|但其实|我现在|明明是好事却|可我|不过我反而|但")
    if label in EVENTS and r.random() < 0.17:
        intro = pick(
            r,
            "更正一下，|说错了，实际情况是|我刚才说反了，|其实不是那样的，|弄错了，后来才知道|刚才误会了，",
        )
    return Example(intro + text.replace("X", obj).replace("Y", topic) + end, label)


def read_pairs(start, stop, seed, through):
    """Read both arms or neither. The serial split precedes unpacking the twins."""
    if not 0 <= start < stop or through < 1:
        raise ValueError("bad serial range")
    sql = """select a.serial,a.uid,a.payload,b.uid,b.payload from accepted a join accepted b on a.uid=b.level
        where a.version=? and b.version=? and a.seed=? and b.seed=? and a.serial>=? and a.serial<? and
        a.rowid<=? and b.rowid<=? and a.model=b.model order by a.serial"""
    found = set()
    with closing(sqlite3.connect((HOME / "usage.sqlite3").as_uri() + "?mode=ro", uri=True)) as db:
        for n, u, p, check, record in db.execute(
            sql, (VERSION, REVIEW, seed, seed, start, stop, through, through)
        ):
            task = form_task(n, seed)
            payload = json.loads(p)
            if task.uid != u or check != judge(task, payload).uid or n in found:
                raise ValueError("changed or duplicate teacher data")
            found.add(n)
            if not all(accepted(n, seed, json.loads(record))):
                continue
            yield n, payload


def labels(n, seed, record):
    a, b, j, *_ = plan(n, seed)
    if EVENTS != tuple(t[0] for t in RULES) or ASK != tuple(t[0] for t in REQUESTS):
        raise ValueError("ontology drift")
    h, _, _, x, y, q, _, _ = record
    return (
        Example(h, "hold", supervise=False),
        Example(x, EVENTS[a], supervise=False),
        Example(y, EVENTS[b], supervise=False),
        Example(q, ASK[j], supervise=False),
    )


def norm(s):
    return "".join(c for c in s.casefold() if c.isalnum())


def split(n, seed):
    return int(sha256(f"{n}|{seed}|listening".encode()).hexdigest()[:8], 16) % 10


def histories(r, n):
    """Birth, interruption, invalidation, re-binding and independent mood."""
    result = []
    for _ in range(n):
        truth = [0, 0, 0]
        stream = [""] * DEPTH
        mode = r.randrange(10)
        rows = [r.choice(EFFORT), r.choice(EVENTS)]
        if mode == 0:
            rows = rows[:1]
        elif mode == 1:
            rows = rows[-1:]
        elif mode == 2:
            rows.extend([r.choice(("cancel", "shift", "hold"))])
        elif mode == 3:
            rows.extend(["shift", r.choice(EVENTS)])
        elif mode == 4:
            rows.extend([r.choice(MOOD), r.choice(EVENTS)])
        elif mode == 5:
            rows.append(r.choice(EFFORT))
        if r.random() < 0.58:
            rows.append(r.choice(MOOD))
        for _ in range(r.randrange(4)):
            rows.insert(r.randrange(len(rows) + 1), "other")
        stream[-len(rows) :] = rows[-DEPTH:]
        for t, label in enumerate(stream, 1):
            if label in ("hold", "cancel", "shift"):
                truth = [0, 0, 0]
            for j, group in enumerate(KINDS):
                if label in group:
                    truth[j] = t
                    if j == 1:
                        truth[2] = 0
        current = r.choice(ASK) if r.random() < 0.73 else r.choice(OTHER)
        target = ASK.index(current) + 1 if current in ASK and truth[1] else 0
        result.append(([CUES.index(s) if s else -1 for s in [*stream, current]], truth, target))
    return result
