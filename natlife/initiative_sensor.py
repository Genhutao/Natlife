"""Distinguish conversational requests to speak freely from goodbyes, pauses and ordinary turns."""

import json
import random
import time

import torch
from torch.nn import functional as F

from .affect_data import sample
from .concept_train import ROOT
from .continual import digest
from .initiative_model import EXTRA, Openness
from .link_refinement import refine
from .speaker_data import draw
from .timeline import batch_text, symbols
from .turn_perception import contextual

LANGUAGE = {
    "thanks": "谢谢|谢谢你|真是多谢|感谢|谢啦|太谢谢了|谢谢你的陪伴|多谢你|谢谢你听我说|谢谢啦|谢谢关心|谢谢你一直听我说|谢谢你的建议|谢谢呀|很感谢你|谢谢你的鼓励|谢了|实在太感谢你了|太感谢了|谢谢你还记得|感激不尽|多谢关心|谢谢你愿意陪我|感谢你的安慰|辛苦你啦|谢谢你刚才那番话|我真的很感谢你|thank you|thanks|谢谢啦小家伙",
    "bye": "我们明天见|先这样，拜拜|拜拜|再见|我去睡觉了|晚安|我该走了|明天再聊|我要先忙了|就聊到这里吧|下次再见|先睡了|我先下线了|我先走啦|我得先去忙了|回头见|有空再聊|今天先到这儿吧|先不聊了|下次聊|拜啦|我先去上班了|改天聊|我去休息了|睡觉去了|下回见|下次再聊|bye|good night",
    "offer": "你也可以自己说话|你可以主动找我聊天|你想聊就聊|不用等我问你|你想说什么就说|想到啥就主动说出来|你可以自己找话题|你也说点什么|你来起个头|你主动一点|接下来你来聊|你也可以先开口|想说就说呀|想到了就给我发消息|想发就发|不用一直等我回复|你可以多发几条|你也可以单独补充|你可以自己决定聊什么|可以自己想点话题吗|你也可以自己提问|有事直接跟我说|允许你主动发消息|自己找点聊天的话题吧|问我点什么|想补充就再说一句|不用每次都等我说|想发什么就发什么|想找我就找我|不用等我，自己继续聊|咱们随便聊聊|你有什么想问我的|换你开个话题|你先说吧|你来问吧",
    "stories": "给我讲个故事|自己接着讲故事|来个小故事|讲个有反转的故事吧|能不能讲段故事|可以给我编个故事吗|你编段小说|咱们一起编一个故事|给我讲个睡前故事|想听你讲一段故事|讲个灯塔的故事|来编一个短故事|你自己讲下去吧|我想听点故事|说个故事给我听|我们来编个小故事吧|自己写个微型故事|我想听你说故事|给我说个原创童话|讲个短篇故事|请开始讲故事|偷偷编一段小故事",
    "pause": "静一静吧|我现在需要安静|暂时不要发消息|先别主动找我聊天|别打扰我|先不要继续说|不用回复我|先别说了|你别再主动发消息了|停一下|不要自己说话|我不想继续听了|以后别主动找我|我需要清静一下|先安静一下|现在不要再发了|不要继续了|别发了|别主动了|我想先安静一会儿|等我问了你再说|请保持安静|别打扰|先暂停一下|暂时不用给我发消息了|不要再说了|你先别出声|可以停一下吗|麻烦别继续了|不想听你讲了|暂停主动聊天|先别发来消息|别这么主动|不要自己一直说话|我想一个人待着|请勿打扰|我准备忙一会，不用回我",
    "fix": "你这话不太对|我没有这样说过|你误会我的意思了|你怎么老是重复|不是这个意思|你又在重复同一句|我没这么说|刚才理解错啦|答非所问|你听反了|不是我，是别人|你又弄错了|我根本就没说过这句话|你没理解我的意思|又答错了|你理解反了|我没有说这句话|你刚才说的跟我问的无关|说错了吧|这个回答不对|你搞混了|我没这么做|你又在复读|我不是这个意思",
}


def choose(rng):
    if rng.random() < 0.47:
        text = rng.choice((draw, contextual, sample))(rng)[0] if rng.random() < 0.8 else refine(rng).text
        return text, "plain"
    label = rng.choice(EXTRA[1:])
    text = rng.choice(LANGUAGE[label].split("|"))
    if label in ("offer", "stories") and rng.random() < 0.23:
        text = rng.choice(
            ("不用", "先别", "暂时别", "不要", "不用再", "我不想让", "别再", "请别", "不需要")
        ) + rng.choice(
            (
                "主动找我",
                "继续讲故事",
                "主动给我发消息",
                "自己讲下去",
                "主动发言",
                "起新话题",
                "找我说话",
                "打扰我",
                "说下去了",
                "主动聊天",
                "回复我",
                "再发消息",
            )
        )
        label = "pause"
    if rng.random() < 0.2:
        text = (
            rng.choice(
                (
                    "他说",
                    "朋友只是说",
                    "我问她什么叫",
                    "这句话怎么翻译，",
                    "他发消息说",
                    "她说",
                    "故事里写着",
                    "我只是举例，",
                    "同事说",
                    "别人说",
                    "你刚才说",
                    "我朋友说了句",
                )
            )
            + text
        )
        label = "plain"
    return rng.choice(
        (
            "噢，",
            "那个，",
            "嗯，",
            "哈哈",
            "哎",
            "好哦，",
            "诶",
            "唉",
            "那",
            "现在",
            "所以",
            "我说",
            "喵，",
            "麻烦",
            "嗯",
            "好啦",
            "好的，",
            "",
            "",
            "",
            "",
            "",
            "",
            "",
        )
    ) + text + rng.choice(
        ("", "哦", "呀", "啊", "嘛", "呢", "喵", "吧", "啦", "", "", "", "")
    ) + rng.choice(("！", "？", "!", "。", "~", "～", "...", "？", "", "", "")), label


def revised(rng):
    if rng.random() < 0.65:
        return choose(rng)
    intro = rng.choice(
        (
            "你",
            "你也",
            "之后",
            "以后",
            "从现在开始，",
            "这样吧，",
            "接下来你",
            "你自己",
            "有空时你",
            "那个，",
            "嗯嗯，",
            "要是有话，",
            "我觉得你",
            "其实",
            "",
        )
    )
    permit = rng.choice(
        (
            "可以",
            "能够",
            "尽管",
            "尽量",
            "请",
            "随时都能",
            "不妨",
            "随时都可以",
            "就",
            "试着",
            "有空可以",
            "有空就",
            "随时",
            "",
            "",
        )
    )
    tell = rng.choice(
        (
            "想说就说",
            "想发就发",
            "自己找话说",
            "继续聊下去",
            "主动找我说话",
            "主动发消息给我",
            "自己继续补充",
            "主动问问题",
            "说点想说的",
            "接着把想法发过来",
            "自己开口",
            "发你想发的消息",
            "自己接着说",
            "想到什么发什么",
            "有想法就再发一条",
            "直接找我聊天",
            "想到什么说什么",
            "主动说几句",
            "再发一条消息",
            "找我聊聊天",
            "主动发一条",
            "自己找个话题",
            "主动找我聊天",
            "自己发消息",
            "追加一条",
            "多发几条",
            "边想边发",
            "自己讲",
            "继续说",
            "想到啥就发出来",
        )
    )
    opt = rng.choice(
        (
            "不用等我",
            "不用每次都问我",
            "不用等我发消息",
            "不需要我点头",
            "不用等我回复",
            "不用我催",
            "别一直等我的指令",
            "我没回也没关系",
            "我没开口也行",
            "不必等我接话",
            "不要等我来问",
            "我不说话也可以",
            "没必要一直等我",
            "不用每次都等我提问",
            "即使我没有说话",
            "就算我暂时没回",
            "你可以随时开口",
            "想发就自己发",
            "你自己决定",
            "没有人问你也行",
            "就这样",
            "好吗",
            "好嘛",
            "可以吗",
            "都行",
            "",
        )
    )
    stop = rng.choice(("？", "。", "吧", "啊", "哦", "呢", "", "！", "嘛", ""))
    p = rng.random()
    if p < 0.42:
        parts = [intro + permit + tell, opt]
        if rng.random() < 0.4:
            parts.reverse()
        return rng.choice(("，", "。", " ", "", "、")).join(parts) + stop, "offer"
    if p < 0.75:
        refuse = rng.choice(
            (
                "不许",
                "不必",
                "先不用",
                "麻烦别",
                "不需要",
                "别",
                "请先别",
                "先别再",
                "不要",
                "不能",
                "我不希望你",
                "你就别",
                "千万别",
                "不用",
                "暂时不要",
                "请暂停",
            )
        )
        until = rng.choice(
            (
                "等我回来再说",
                "我想安静会儿",
                "我想休息一下",
                "接下来我要忙",
                "现在我得离开一下",
                "等我来问",
                "我要做别的了",
                "等我找你再说",
                "到这里就好",
                "暂时先这样",
                "听我说完",
                "安静一点",
                "",
            )
        )
        return intro + refuse + tell + "，" + until + stop, "pause"
    if p < 0.9:
        return rng.choice(
            (
                "你为什么",
                "他居然",
                "她好像",
                "你之前说",
                "我听说你",
                "有人说你",
                "他好像也",
                "你说过",
                "假如有一天别人",
                "老师说你",
                "你之前怎么没",
                "你的意思是你",
            )
        ) + permit + tell + stop, "plain"
    text, label = choose(rng)
    return rng.choice(
        (
            "对了，",
            "哦，",
            "这件事，",
            "今天晚上，",
            "聊到这里，",
            "刚才我的意思是，",
            "然后",
            "说实话，",
        )
    ) + text, label


def contrast(rng):
    if rng.random() < 0.67:
        return revised(rng)
    pre = rng.choice(
        (
            "",
            "你",
            "你也",
            "其实",
            "那就",
            "咱们",
            "有时候",
            "这样吧",
            "然后",
            "没关系，",
            "现在",
            "接下来",
            "之后",
            "嗯，",
            "我希望你",
            "我觉得你",
            "以后",
            "不然",
            "",
        )
    )
    lead = rng.choice(
        (
            "要是又想到啥",
            "突然想起什么",
            "想到新点子",
            "有新的想法",
            "想起了别的",
            "你要是有话想说",
            "有想跟我分享的东西",
            "有了结果",
            "有话说",
            "想到什么",
            "只要你想说",
            "有空的话",
            "想说话时",
            "有事",
            "有了新发现",
            "想起新的事情",
            "有别的想法",
            "想补充的话",
            "新的念头冒出来",
            "每次想到新东西",
            "讲到有趣的地方",
            "发现哪里说错了",
            "无聊的时候",
            "",
        )
    )
    suggest = rng.choice(
        (
            "可以",
            "尽管",
            "完全可以",
            "就",
            "就可以",
            "记得",
            "随时可以",
            "也能",
            "就来",
            "可以主动",
            "可以直接",
            "自己",
            "顺便",
            "接着",
            "",
        )
    )
    contact = rng.choice(
        (
            "继续跟我说",
            "说给我听",
            "补发一句",
            "接着发一条",
            "跟我说一声",
            "来找我聊",
            "再讲一句",
            "再发句话",
            "多说一点",
            "发过来",
            "告诉我",
            "继续说下去",
            "发给我",
            "多给我发几条",
            "继续讲",
            "再发消息",
            "说出来",
            "再聊点别的",
            "自己给我发",
            "找我说话",
            "和我聊",
            "和我说说",
            "继续问我",
            "直接说",
            "再回复我",
            "主动发消息",
            "发条新消息",
            "自己补充",
            "自己继续说话",
            "多说两句",
        )
    )
    unasked = rng.choice(
        (
            "不用等我先说",
            "不用等我问",
            "不用等我开口",
            "别等我回复了",
            "不需要每次都等我",
            "不必等我回话",
            "不用等我的回应",
            "别总等我提问",
            "我没开口也行",
            "别光等着",
            "你不用干等着",
            "不需要我回话",
            "不要等着我发消息",
            "就算我没接话",
            "也不用等我回你",
            "你不用等着我回",
            "不要傻等我",
            "我没问你也行",
            "哪怕我没说话",
            "别等我开口",
            "不用等",
            "不必等我消息",
        )
    )
    pause = rng.choice(
        (
            "安静",
            "闭嘴",
            "别出声",
            "不用再讲了",
            "停下",
            "不要回我",
            "别说话",
            "先停",
            "保持安静",
            "停止发言",
            "别理我",
            "不回消息",
            "别发",
            "不再跟我聊",
            "停下来",
            "停止讲话",
            "结束对话",
            "沉默",
            "停止回复",
            "什么都不说",
        )
    )
    neg = rng.choice(
        (
            "我不是让你",
            "我没叫你",
            "我并没有让你",
            "谁让你",
            "谁叫你",
            "我哪有让你",
            "我什么时候叫你",
            "我可没说让你",
            "我可没叫你",
            "不用",
            "不用一直",
            "我没说让你",
            "我没有喊你",
            "别老是",
            "没必要",
            "不需要",
            "我还没让你",
            "我不是说要你",
            "我没让你一直",
        )
    )
    end = rng.choice(("喔", "啊", "吧", "", "呢", "呀", "", "啦", "就行", "啊", "哦")) + rng.choice(
        ("？", "！", "。", "", "", "", "~")
    )
    join = rng.choice(("", "，", "。", "，", " "))
    n = rng.random()
    if n < 0.24:
        return pre + neg + pause + end, "offer"
    if n < 0.47:
        return pre + lead + join + rng.choice(
            ("别", "先不要", "请勿", "不用", "暂时别", "不需要", "记得别", "先不用", "请不要", "不要再")
        ) + contact + end, "pause"
    if n < 0.6:
        return pre + rng.choice(
            ("我想让你", "让你", "请你", "麻烦你", "希望你", "可以", "先", "你先", "请", "")
        ) + pause + end, "pause"
    if n < 0.8:
        return pre + lead + join + suggest + contact + end, "offer"
    return pre + unasked + join + rng.choice(
        (
            "你有什么想法就说",
            "你想说什么就说什么",
            "想说啥说啥",
            suggest + contact,
            "有话就多聊两句",
            "想到啥就说",
            "自己决定要不要继续发",
            "你也可以自己挑个话题",
            "你来决定说什么",
            "主动一点",
        )
    ) + end, "offer"


def train(steps=2200, extend=False, contrastive=False, wide=False, perspective=False):
    torch.manual_seed(2125)
    torch.set_num_threads(2)
    rng = random.Random(2125)
    m = Openness()
    parent = ROOT / "adapters" / "n1_resonance.pt"
    if extend:
        parent = ROOT / "adapters" / "n1_openness.pt"
        steps = 1800
    if contrastive:
        parent = ROOT / "adapters" / "n1_invitation.pt"
        steps = 1600
        extend = True
    if wide:
        from .open_utterances import broad

        parent = ROOT / "adapters" / "n1_willing.pt"
        steps = 2500
        extend = True
    if perspective:
        from .open_utterances import perspective as broad

        parent = ROOT / "adapters" / "n1_courtesy.pt"
        steps = 1500
        extend = wide = True
    state = torch.load(parent, weights_only=True, map_location="cpu")["model"]
    m.load_state_dict(
        {k: v for k, v in state.items() if extend or not k.startswith("label.3.")}, strict=False
    )
    opt = torch.optim.AdamW(m.parameters(), lr=0.0005 if extend else 0.00095)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.00016)
    start = time.monotonic()
    report = dict(
        seed=2125,
        steps=steps,
        rows=steps * 48,
        parameters=sum(p.numel() for p in m.parameters()),
        parent=digest(parent),
        log=[],
    )
    for i in range(1, steps + 1):
        rows = []
        while len(rows) < 48:
            q, l = (
                broad(rng)
                if wide
                else contrast(rng)
                if contrastive
                else revised(rng)
                if extend
                else choose(rng)
            )
            if len(list(symbols(q))) <= 94:
                rows.append((q, l))
        x, lengths = batch_text([q for q, l in rows])
        y = torch.tensor([EXTRA.index(l) for q, l in rows])
        x.masked_fill_((torch.rand(x.shape) < 0.05) & (x >= 8), 3)
        pred, _, aux = m(x, lengths)
        loss = F.cross_entropy(pred, y) + 0.003 * aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if i == 1 or i % 200 == 0 or i == steps:
            row = dict(
                step=i,
                loss=round(float(loss.detach()), 5),
                correct=int(pred.argmax(-1).eq(y).sum()),
                elapsed=round(time.monotonic() - start, 1),
            )
            print(row, flush=True)
            report["log"].append(row)
    path = (
        ROOT
        / "adapters"
        / (
            "n1_perspective.pt"
            if perspective
            else "n1_courtesy.pt"
            if wide
            else "n1_willing.pt"
            if contrastive
            else "n1_invitation.pt"
            if extend
            else "n1_openness.pt"
        )
    )
    tmp = path.with_suffix(".pending")
    torch.save(dict(model=m.state_dict(), signals=EXTRA), tmp)
    tmp.replace(path)
    report["sha256"] = digest(path)
    (ROOT / "results" / ("train_" + path.stem + ".json")).write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--extend", action="store_true")
    parser.add_argument("--contrastive", action="store_true")
    parser.add_argument("--wide", action="store_true")
    parser.add_argument("--perspective", action="store_true")
    train(**vars(parser.parse_args()))
