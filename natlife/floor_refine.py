"""Robustness to clause order, unusual constructions, direct requests and quoted requests."""

import json
import time
from random import Random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .floor_variation import draw
from .timeline import batch_text
from .turntaking import load_floor
from .turntaking_context import ACK, ENDING, HEAR, NOUN, PRE, VERB, dialogue
from .turntaking_phrases import examples
from .turntaking_train import sample


def contrast(rng):
    c = rng.choice
    pause = c(
        (
            "现在别",
            "暂时别",
            "先不用",
            "先别急着",
            "请不要",
            "先不要",
            "先不必",
            "暂时不要",
            "先别",
            "别急着",
            "先不",
            "请先别",
        )
    ) + c(VERB)
    when = c(
        (
            "让我",
            "麻烦等我",
            "请听我",
            "我要",
            "等我把" + c(NOUN),
            "请你等我",
            "我得先",
            "我还没有",
            "先等我",
            "先听我",
            "我想先",
        )
    ) + c(("讲完", "说完", "发齐", "讲清楚", "发完", "贴完", "解释完", "说完整", "写完"))
    lead = c(
        (
            "",
            "你",
            "嗯，",
            "我想问你，",
            "嘿，",
            "那个，",
            "你现在",
            "话说你",
            "我说啊，",
            "能麻烦你",
            "拜托你",
            "那你",
            "我想问一下，",
        )
    )
    heard = (
        lead
        + c(
            (
                "能",
                "可以",
                "可以先",
                "能不能",
                "会",
                "肯",
                "能否",
                "愿意",
                "愿不愿意",
                "可不可以",
                "能先",
                "先",
            )
        )
        + c(
            (
                *HEAR,
                "听我说",
                "听我说说",
                "听我讲一下",
                "听我讲完这件事吗，我需要有人听",
                "听听我说话",
                "听一下我说的",
                "听我讲个事情",
            )
        )
        + c(("吗", "吗？", "么", "行吗", "好不好", "好嘛", "一下", "吧", "不", "？"))
    )
    cue = c(
        ("hold", "hold", "hear", "hear", "release", "mute", "ordinary", "ordinary", "interrupt", "limit")
    )
    if cue == "hold":
        text = c(
            (
                when + "，" + pause,
                pause + "，" + when,
                when + "，现在我还有下文",
                pause + "，下一条还有补充",
                pause + "，后面还有" + c(NOUN),
                "我没" + c(("说完", "讲完", "发完")) + "，" + pause,
            )
        )
    elif cue == "hear":
        text = (
            c(
                (
                    "",
                    c(PRE) + "。",
                    "不用想解决方案。",
                    "我想找个人说会儿话。",
                    "别给建议。",
                    "我只是想说一说。",
                    "你先不用说话。",
                )
            )
            + heard
        )
    elif cue == "release":
        text = c(
            (
                "好了",
                "都讲完啦",
                "我已经说完了",
                "我这边发好了",
                "等一下，现在可以了",
                "结束了",
                "我已经说完了哦",
                "交代完了",
                "补充完了",
                "前面让你等，现在没事了",
            )
        ) + c(
            (
                "，你来吧",
                "，该你了",
                "，说两句",
                "，聊聊你的看法",
                "，请接下去",
                "，继续吧",
                "，能接话了",
                "，回我一句",
                "，给我点意见",
            )
        )
    elif cue == "mute":
        text = (
            c(("", c(PRE) + "，", lead))
            + pause
            + c(
                (
                    "",
                    "我。",
                    "了",
                    "，到这就停",
                    "，一个字也别发",
                    "，也别告诉我你知道了",
                    "，我在忙",
                    "，连个" + c(ACK) + "也不要",
                    "，我要听点东西",
                )
            )
        )
    elif cue == "ordinary":
        text = (
            c(("我弟弟", "邻居", "同事", "我室友", "那个人", "他说他朋友", "你的角色", "朋友", "小猫"))
            + c(("说过", "居然问我", "老是说", "刚跟我讲", "对我说", "这句台词是"))
            + c(("‘", "：", ""))
            + c((heard, when, pause, "你现在可以回答了", "刚才还没说完", "先等我发完再答"))
            + c(
                (
                    "’",
                    "，这是什么意思",
                    "，我有点不高兴",
                    "，跟你无关",
                    "，你觉得我该怎么回答",
                    "。你继续说你的",
                )
            )
        )
    elif cue == "limit":
        text = (
            lead
            + c(("只", "就", "不用多说，", "直接", "别解释，", "给个简短答案，"))
            + c(
                (
                    "说一个字",
                    "回答能还是不能",
                    "回一句",
                    "回答是或者否",
                    "给我一个名字",
                    "说最短的结论",
                    "告诉我答案",
                    "说个数字",
                    "讲重点",
                    "回个行或者不行",
                )
            )
        )
    else:
        text = (
            c((pause, "停一下", "算了", "前面那些别管了", "等会儿再聊", "我改主意了"))
            + c(("，先说说", "，换个话题聊聊", "，改成讨论", "，我更想聊", "。接着聊个别的，比如"))
            + c(
                (
                    "花草",
                    "摄影",
                    "读书",
                    "你是谁",
                    "小猫吧",
                    "这件事的另一个角度",
                    "我周末的工作",
                    "坐车去旅行",
                )
            )
        )
    return text + c(ENDING), cue


def interval(rng):
    """Vary the scope of quiet, speaker commitment and turn handoff."""
    c = rng.choice
    lead = c(
        (
            "",
            "麻烦",
            "接下来",
            "我还在想，",
            "诶，",
            "这会儿",
            "这两分钟",
            "拜托",
            "那你",
            "你就",
            "我希望你",
            "你先",
        )
    )
    let = c(
        (
            "听着",
            "听听就好",
            "听我讲",
            "让我说",
            "听我说一下",
            "听我聊",
            "只管听",
            "让我继续说",
            "安静听我说",
            "听我把这段话说完",
            "让我把事情说清",
            "听一听",
            "听我说",
            "听我继续讲",
            "看我发消息",
        )
    )
    silence = c(
        (
            "暂时不用",
            "先不必",
            "请先别",
            "别",
            "先不要",
            "不需要",
            "不要",
            "先不",
            "不用",
            "别急着",
            "先别",
            "别再",
        )
    ) + c(
        (
            "答",
            "接话",
            "回",
            "做声",
            "打岔",
            "插嘴",
            "跟我说话",
            "吭声",
            "搭话",
            "打断我",
            "作声",
            "回答我",
            "出声",
            "给反馈",
            "发言",
            "说话",
            "理我",
            "回复",
            "回应我",
            "回答",
            "发消息",
            "说什么",
            "回我",
        )
    )
    follow = c(
        (
            "还有内容",
            "我会连着说几句",
            "等我说好了",
            "我接下来要讲一件事",
            "我在打字",
            "我话还多",
            "我打算分开说",
            "我还有话要说",
            "这段有点长",
            "我一会儿再叫你",
            "等我喊你",
            "我这边还在说",
            "我会再发几条",
            "还没轮到你",
            "后面还有好几条",
            "先让我把话说完",
            "下一段马上来",
        )
    )
    p = c((" ", "，", "。", "、", "", "，你", "，就"))
    act = c(
        (
            "hold",
            "hold",
            "hold",
            "hold",
            "hold",
            "mute",
            "mute",
            "hear",
            "ordinary",
            "ordinary",
            "ordinary",
            "release",
            "limit",
            "interrupt",
        )
    )
    if act == "hold":
        text = c(
            (
                let + p + silence,
                silence + p + let,
                silence + p + follow,
                follow + p + silence,
                follow + p + let,
                "只" + let + p + silence,
            )
        )
    elif act == "mute":
        text = c(
            (
                silence + "了",
                silence,
                "这句" + silence,
                "这条消息" + silence,
                "我走了" + p + silence,
                "这一次" + silence,
                "这次" + silence,
            )
        )
    elif act == "hear":
        text = (
            c(("能不能", "可以", "能", "愿意", "能否", "会不会", "可以先"))
            + let
            + c(("吗？", "不", "嘛", "？", "好不好"))
        )
    elif act == "ordinary":
        text = c(
            (
                "？",
                "！！",
                "啊",
                "！",
                "？！",
                "？？？",
                "。",
                "😢",
                "唉",
                "嗯",
                "呀",
                "喵",
                "...",
                "哦",
                "你确定吗",
                "我没让你停下来",
                "我还以为你不说话了",
                "这话我说过吗",
                "没让你回来",
                "我不是说你",
                c(("他说", "同事要求我", "妹妹让我", "室友居然说", "她昨天说", "我看到一句话叫"))
                + "‘"
                + c((let, silence, follow))
                + "’"
                + c(("。", "，我怎么接话", "，我该怎么做", "，你怎么看", "，到底啥意思")),
            )
        )
        if len(text) < 4:
            return text, act
    elif act == "release":
        text = (
            c(
                (
                    "我说完了",
                    "这次发完了",
                    "先说到这里",
                    "我终于打完字了",
                    "以上是全部内容",
                    "就这么多",
                    "结束了",
                    "等久了",
                    "好啦",
                    "你可以接话了",
                    "讲完了",
                )
            )
            + p
            + c(
                (
                    "轮到你了",
                    "现在可以说话了",
                    "下面换你",
                    "你再继续吧",
                    "现在可以聊了",
                    "你来说",
                    "你觉得呢",
                    "接着讲",
                    "你来接",
                    "回一下吧",
                    "你怎么想",
                    "聊聊吧",
                    "给我点意见吧",
                    "你开口吧",
                )
            )
        )
    elif act == "limit":
        text = c(
            ("就回答", "你只要说", "只回复", "直接说", "一句话说", "只需要给我", "不展开，给我")
        ) + c(("行不行", "可以或者不行", "能或不能", "结论", "一个字", "是还是不是", "答案", "你的名字"))
    else:
        text = (
            c(("别等我了", "这个不用再讲", "刚刚那些不重要", "算啦", "我改变主意了"))
            + p
            + c(("换个话题吧", "我想聊个新的", "咱们说点别的", "请重新开始", "先问你件别的事"))
        )
    return lead + text + c(ENDING), act


def perspective(rng):
    c = rng.choice
    intro = c(
        (
            "",
            "嗯",
            "那",
            "拜托",
            "这次",
            "待会儿",
            "接下来",
            "听着，",
            "请你",
            "麻烦",
            "麻烦你",
            "你",
            "你先",
            "你这次",
            "要不",
            "你能不能",
            "我希望你",
        )
    )
    separator = c(("，", "，", "。", "，就", "，你", " "))
    speaker = c(
        (
            "听我讲",
            "听我讲下去",
            "听我往下讲",
            "听我聊",
            "听我说",
            "听我说话",
            "听我说一说",
            "让我慢慢讲",
            "听我把话说完",
            "听我把事情说明白",
            "看我说",
            "听我说完",
            "听着我讲",
            "让我讲",
            "让我继续说",
            "听我解释下",
            "听我唠叨",
            "在旁边听着",
            "听着",
        )
    )
    hush = c(
        (
            "先别",
            "别",
            "先不要",
            "不要",
            "暂时不必",
            "先不用",
            "不用",
            "不能",
            "先不",
            "请不要",
            "不必",
            "别急着",
        )
    ) + c(
        (
            "应我",
            "搭腔",
            "答",
            "回话",
            "接话",
            "回复我",
            "回复",
            "回我",
            "回应",
            "搭话",
            "说话",
            "回消息",
            "发东西",
            "回答",
            "插嘴",
            "打岔",
            "插话",
            "打断",
            "接茬",
            "发言",
            "出声",
        )
    )
    event = c(
        (
            "我在听",
            "我正听",
            "我正在看",
            "我去听",
            "我在等",
            "我要去看",
            "我正和同事聊",
            "我在和别人说",
            "我得先处理一下",
            "这会儿我在写",
            "这阵子我在听",
            "等下我得去听",
            "我在想",
        )
    ) + c(
        (
            "演唱会",
            "一堂课",
            "学生发言",
            "采访",
            "新闻",
            "电话会议",
            "课",
            "报告",
            "领导讲话",
            "我的节目",
            "说明会",
            "今天的录音",
            "书",
            "有声书",
            "工作简报",
            "音乐",
            "一段相声",
            "老师讲解",
            "播客",
            "故事",
            "汇报",
            "演说",
            "报告会",
            "直播",
        )
    )
    exchange = c(
        (
            "我讲完啦",
            "交给你了",
            "好啦",
            "这就是事情的经过",
            "这下我说完了",
            "我都说完了",
            "说完了",
            "说完啦",
            "发完了",
            "交代好了",
            "差不多就是这样",
            "我说的就这些",
            "我讲好了",
            "就是这些",
            "现在都发齐了",
        )
    )
    speak = c(
        (
            "你感觉如何",
            "咋看",
            "你有什么意见",
            "你觉得如何",
            "你说呢",
            "你觉得我该怎么办",
            "你回答吧",
            "你会怎么想",
            "你看呢",
            "你感觉呢",
            "你来评评",
            "请回答我",
            "说句话",
            "你来讲讲",
            "你怎么看待这件事",
            "你会怎么做",
        )
    )
    which = c(
        (
            "hold",
            "hold",
            "mute",
            "mute",
            "release",
            "release",
            "ordinary",
            "ordinary",
            "ordinary",
            "interrupt",
        )
    )
    if which == "hold":
        command = (
            intro
            + c(
                (
                    "",
                    "只",
                    "就",
                    "只要",
                    "只用",
                    "好好",
                    "安静地",
                    "先",
                    "光",
                    "继续",
                    "专心",
                    "耐心",
                    "静静地",
                    "就只",
                )
            )
            + speaker
        )
        text = c((command + separator + hush, hush + separator + command))
    elif which == "mute":
        text = c(
            (event + separator + hush, hush + separator + event, "这次" + hush + "了", "刚这条" + hush)
        )
    elif which == "release":
        text = (
            c(
                (
                    "",
                    event + "。",
                    c(PRE) + "。",
                    "最后一段是这样，" + c(PRE) + "。",
                    "下一个是" + event + "。",
                    "我还想补充一点，" + c(PRE) + "。",
                )
            )
            + exchange
            + separator
            + speak
        )
    elif which == "ordinary":
        text = c(
            (
                event,
                "我现在还挺喜欢" + event[3:],
                "我想听你的看法",
                "你还在听吗",
                "？",
                "！",
                "嗯嗯",
                "咦",
                "哈",
                "喵",
                "你还记得我吗",
                "能懂我在说什么吗",
                "我能听你讲么",
                "你为什么一直不说话",
                "我刚才在听你说话",
                "我没听清",
                "是不是没理解我的话",
                "我在听呢",
                "我想听着你说",
                "我听你的",
                "我想听首歌",
                "我也想听听那个故事",
            )
        )
    else:
        text = (
            c(("换个主题", "开始新的话题", "别再讲那个", "我不想听前面的了", "接下来我想换个话题"))
            + separator
            + c(
                (
                    "聊点别的",
                    "讲个笑话",
                    "来点新鲜的",
                    "讲点轻松的",
                    "说个新故事",
                    "随便说点什么",
                    "咱们换个话题吧",
                )
            )
        )
    return text + c(ENDING), which


def emotional_example(rng):
    from .stance_training import choose
    from .tone_training import REQUEST, generate

    kind = rng.choices(["ordinary", "hear", "mute", "hold", "release"], weights=[17, 24, 12, 7, 7])[0]
    if kind == "ordinary":
        row = rng.choice(generate(rng))
        return row.text, {"silence": "mute", "listen": "hear"}.get(row.intent, "ordinary")
    request = choose(rng, REQUEST["listen" if kind == "hear" else "silence"])
    if kind == "hold":
        request = choose(
            rng,
            "让我接着讲，讲完了会喊你的|我想多分几条发，等我发完再说|先别急，没讲到重点呢|请等我说完，你先不要开口|等我说可以了你再讲|我发的还没齐，先等等",
        )
    if kind == "release":
        request = choose(
            rng,
            "现在可以说了|这些就是我想讲的，你说呢|我说得差不多了，你有什么建议|我说完了，你觉得呢|好了，你来接着讲|我讲好了，你能给点意见吗",
        )
    situation = choose(
        rng,
        "我感觉有点委屈|最近情绪不太好|我有点担心|我和朋友吵了一架|昨晚我一直睡不好|这事让我心里难受|我有些失望|我现在有点火大|我就是想哭|听到这个消息很开心|其实我心里有点慌|我真是开心不起来|今晚只有我一个人|我只是有点累|没关系|不是我生气，是我同学不高兴|我不需要讲道理|我不想想那些办法了|其实我挺害怕的|我还有件事想说",
    )
    return situation + choose(rng, "，|。|！| ") + request, kind


def train(steps=1650, scope=False, speaker=False, emotional=False):
    torch.set_num_threads(2)
    seed = 927228 if emotional else 927213
    rng = Random(seed)
    torch.manual_seed(seed)
    base, target = ("n1_turns", "n1_interval") if scope else ("n1_exchange", "n1_turns")
    if speaker:
        base, target = "n1_handoff", "n1_dialogic"
    if emotional:
        base, target = "n1_dialogic", "n1_attendance"
        speaker = True
        steps = 2400
    m = load_floor(base)
    m.encoder.train()
    opt = torch.optim.AdamW(
        m.encoder.parameters(), lr=0.00016 if speaker else 0.00026, weight_decay=0.01
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.000065)
    start = time.monotonic()
    report = dict(seed=seed, steps=steps, parent=digest(ROOT / "adapters" / (base + ".pt")), log=[])
    for i in range(1, steps + 1):
        examples_in = [
            emotional_example(rng)
            if emotional and rng.random() < 0.36
            else perspective(rng)
            if speaker and rng.random() < 0.19
            else interval(rng)
            if (scope or speaker) and rng.random() < 0.18 + 0.16 * scope
            else rng.choices((contrast, draw, sample, dialogue), weights=(0.35, 0.34, 0.18, 0.13))[0](
                rng
            )
            for _ in range(48)
        ]
        x, l = batch_text([q for q, y in examples_in])
        x.masked_fill_((torch.rand(x.shape) < 0.047) & (x >= 8), 3)
        y = torch.tensor([m.cues.index(v) for q, v in examples_in])
        logits, _, aux = m.encoder(x, l)
        loss = F.cross_entropy(logits, y, label_smoothing=0.015) + 0.003 * aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.encoder.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if i == 1 or i % 200 == 0 or i == steps:
            row = dict(
                step=i, loss=round(float(loss.detach()), 5), elapsed=round(time.monotonic() - start, 1)
            )
            report["log"].append(row)
            print(row, flush=True)
    path = ROOT / "adapters" / (target + ".pt")
    torch.save(dict(cues=m.cues, actions=m.actions, model=m.state_dict()), path)
    m.eval()
    with torch.inference_mode():
        test = list(examples(True))
        y = m.distribution([text for text, cue in test]).argmax(-1)
        predictions = [m.cues[p] for p in y.tolist()]
        count = sum(
            bool(k == z or (k == "ack" and z == "hear"))
            for (_, k), z in zip(test, predictions, strict=True)
        )
        report["heldout"] = dict(correct=count, total=len(test), predictions=predictions)
    report["sha256"] = digest(path)
    print("heldout", count, len(test), flush=True)
    (ROOT / "results" / ("train_" + target + ".json")).write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--scope", action="store_true")
    p.add_argument("--speaker", action="store_true")
    p.add_argument("--emotional", action="store_true")
    train(**vars(p.parse_args()))
