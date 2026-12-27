"""Language lessons for the optional listening voice. No raw chat input.

The exact-fit audit measures finite realization, not understanding. Outcomes
and speaker preferences are inferred upstream and must be assessed separately.
"""

import json
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .listening import EVENTS
from .listening_voice import NAME, PARTS, SCHEMA, STAMP, STYLE, ListeningVoice

OPENINGS = {
    "effort": ("你花了那么多心思，", "这件事你是认真准备过的，"),
    "wait": ("你一直在等，", "你等了那么久，"),
    "hope": ("你这么盼着这件事，", "我听得出你很看重这件事。"),
    "strain": ("你手头已经够忙了，", "光是原来的事就够你累的了。"),
    "time": ("你为这事忙了◇，", "这◇你一直在为它费心，"),
    "delay": ("你等了◇，", "光等就等了◇，"),
}
FEELINGS = {
    "guilty": (
        "可你心里还在自责。愿意说说你觉得自己该为哪部分负责吗？",
        "我听到你说有些内疚。我们可以慢慢分清，哪些真的是你的责任。",
    ),
    "hurt": ("那股委屈，我听到了。", "你说自己很受伤，我想陪你在这儿待一会儿。"),
    "angry": ("听得出你还在气头上。", "你说这让你生气，我愿意听你把这股气说出来。"),
    "sad": ("听起来，你心里还是挺难受的。", "你说心里不好受，我在这儿陪你。"),
    "happy": ("听你说自己这么开心，我也替你高兴。", "你说这让你很高兴，真想多听听那个瞬间。"),
    "relieved": ("对你来说，能松口气也是件要紧的事。", "听你说现在好受了些，我也跟着松了口气。"),
    "nervous": ("听得出你心里还有些不安。", "你说你还是有点紧张，我听到了。"),
}
# Two descriptions, two interpretations and two optional next steps per outcome.
FORMS = {
    "replaced": (
        "最后你的东西被换掉了，事先连声招呼都没有。",
        "他们事先没跟你说，就把你准备的那份换了。",
        "让我在意的是，他们连跟你商量的机会都没留。",
        "这种事难受的地方，可能就在于自己的付出好像没被当回事。",
        "可以先问问为什么要换，再告诉他们，你希望下次能提前商量。",
        "我会先把原来的版本留好，找负责的人问清楚这次改动的原因。",
    ),
    "used": (
        "最后他们真的用了你准备的那份。",
        "你做的东西就这样被采纳了。",
        "看到自己的心思落到了实处，应该很有成就感吧。",
        "这回你花的心思有人看见了。",
        "不妨问问他们最喜欢哪一部分，下回就知道该保留什么了。",
        "可以先把这版留个底，以后再做类似的事就有参考了。",
    ),
    "excluded": (
        "等你想开口时，他们已经替你把事情定下来了。",
        "这件事也关系到你，可做决定时没人听你的意见。",
        "自己明明也有份，却连说话的机会都没有，确实容易憋屈。",
        "我猜你在意的是，自己本来应该有机会参与这个决定。",
        "我会先问还有没有调整的余地，再把你最想改的一点说出来。",
        "可以先讲清楚这个决定对你的影响，再问能不能重新商量那一部分。",
    ),
    "included": (
        "他们把你的意见也听进去了，一起商量着做了决定。",
        "他们还特地停下来问了你的想法才定。",
        "有机会参与和自己有关的决定，被尊重的感觉很重要。",
        "这回你的意见确实有了分量。",
        "可以把大家最后定下的事简单确认一下，免得各自理解得不一样。",
        "如果还有没说完的想法，趁大家愿意听的时候补上一句吧。",
    ),
    "stolen": (
        "明明有你做的那份，最后功劳却没算在你头上。",
        "到了该提起贡献的时候，你的名字却不见了。",
        "自己的劳动被抹掉，这份委屈值得认真对待。",
        "想让人知道那是你做的，一点也不过分。",
        "可以把能说明自己贡献的记录理出来，再和负责人谈谈怎么补上署名。",
        "先列清楚哪些是你完成的，再约对方单独谈谈怎么更正。",
    ),
    "credited": (
        "这次他们明确说出了你的贡献。",
        "你做的那部分终于得到了肯定。",
        "自己的努力被别人认真看见，很值得高兴。",
        "有人愿意说清楚你出了多少力，这份认可挺珍贵的。",
        "可以记下他们特别肯定的地方，给下次的自己留个参考。",
        "不妨把这回自己做得好的地方写下来，低落时也能看看。",
    ),
    "lost": (
        "可这次还是没能通过。",
        "这回你盼的机会没落到你手里。",
        "越是认真对待过，落空时就越不好受。",
        "想到你对这次机会的期待，我会替你觉得可惜。",
        "如果还想试，可以先问问这次差在哪里，只挑一个能改的地方开始。",
        "先缓一缓，等你愿意再看结果时，试着找一条具体的反馈。",
    ),
    "won": (
        "这回你真的通过了！",
        "终于等到你拿到这次机会了！",
        "知道自己做到了的那一刻，应该挺难忘吧。",
        "这份好消息很值得庆祝一下。",
        "可以先确认接下来要做的第一件事和时间，再好好庆祝。",
        "先看看后面有没有需要确认的安排，再给自己放个小假吧。",
    ),
    "stood_up": (
        "约好见面的人却一直没来。",
        "说好了要来的那个人，最后还是失约了。",
        "等不到人，还要一直猜发生了什么，真的很磨人。",
        "时间被这样耽误，难免让人觉得自己没被重视。",
        "先问一句发生了什么，再告诉对方，下次有变动希望能提前说。",
        "可以先结束等待，等对方解释清楚再决定要不要另约。",
    ),
    "showed_up": (
        "最后还是等到对方来了。",
        "说好要见的那个人真的来了。",
        "之前一直悬着的那颗心，或许能放下一点了。",
        "有人兑现了和你的约定，这对你应该挺重要吧。",
        "想见的人来了，就先跟对方说说你刚才最想说的那句话吧。",
        "可以直接告诉对方，看到人来了你心里是什么感觉。",
    ),
    "blamed": (
        "明明没做错，却被人把责任推到了你身上。",
        "他们没弄清楚就怪到了你头上。",
        "被冤枉已经够难受，还得想办法证明自己，真的很累。",
        "听起来你很希望有人能先听听事情的经过。",
        "先把你亲历的过程按顺序理清楚，挑最关键的误会解释。",
        "可以问清他们依据的是什么，再用你手头的记录核对。",
    ),
    "believed": (
        "终于有人弄清了事情的经过，相信了你。",
        "这回误会总算澄清了。",
        "终于不用再为没做过的事辩解，心里可能会轻一点。",
        "被人相信对你来说，应该是很重要的一刻。",
        "如果还有人没弄清情况，可以请了解经过的人一起澄清。",
        "先确认一下先前的误会有没有留下需要纠正的记录。",
    ),
    "overload": (
        "他们又把额外的事情放到了你肩上。",
        "现在还得再接一份活。",
        "听着都觉得喘不过气，你的时间和精力也是有限的。",
        "你可能很想让他们看见，你手里原本就有多少事。",
        "把手头最急的几件事列出来，问问加任务的人，哪件可以往后排。",
        "先说清自己能接下多少，再问能不能把剩下的分出去。",
    ),
    "shared": (
        "现在有人主动帮你分担了。",
        "总算有人接过去一部分了。",
        "不用凡事都一个人扛着，这份支持挺难得的。",
        "听到有人愿意搭把手，我也替你松口气。",
        "可以先和对方确认各自负责哪部分，省得重复忙。",
        "先把交接需要的信息给对方，再给自己留点休息时间吧。",
    ),
    "dismissed": (
        "认真说出来的心事却被对方轻轻带过了。",
        "你鼓起勇气开口，却没被认真对待。",
        "好不容易说出口，又被这样回应，确实会让人更难开口。",
        "你可能只是想让人好好听一次。这份感受值得被认真对待。",
        "如果你还想跟对方聊，可以先说清楚，这次你需要的是有人听完。",
        "可以告诉对方哪句话让你觉得受伤，也可以先找个更愿意听的人聊。",
    ),
    "heard": (
        "有人认真听完了你的心里话。",
        "你说的那些感受，这回有人听进去了。",
        "能放心把心里话说完，本身就很不容易。",
        "有人愿意理解你，这份踏实感挺珍贵的。",
        "可以告诉对方，刚刚哪一句让你觉得被理解了。",
        "如果还有一点没说完，可以问问对方能不能再听一会儿。",
    ),
    "alone": (
        "可是这次大家一起去，偏偏没叫上你。",
        "大家凑到了一块儿，你却被落下了。",
        "看着别人都有份，自己却像个局外人，那种落差挺难受的。",
        "你想和大家一起，却发现自己被漏掉了，心里不好受也很自然。",
        "可以先私下问一个熟悉的人，这次是怎么约起来的，听听对方的说法。",
        "我会先找一个信得过的人，说说你也想参与，再看看对方的反应。",
    ),
    "invited": (
        "后来他们主动邀请你一起去了。",
        "这次有人特意来叫上你。",
        "被人惦记着、想让你一起参与，这种感觉挺暖的。",
        "原来在他们的安排里，也给你留了个位置。",
        "想去的话，可以先问问时间地点，看看自己怎么参加最自在。",
        "可以先跟邀请你的人聊聊具体安排，再决定要不要去。",
    ),
    "setback": (
        "一场意外又让你得从头再来。",
        "可出了意外，之前的成果都得重做了。",
        "明明已经花了那么多精力，突然又回到起点，难免泄气。",
        "想到那些已经付出的时间，我也替你觉得可惜。",
        "先看看有没有哪部分还能找回来，再把要重做的拆成小块。",
        "先别急着全部重来，看看之前留下的记录能不能帮你省点力气。",
    ),
    "fixed": (
        "原以为心血都白费了，最后还是挽回来了。",
        "差点得从头来过，还好补救成功了。",
        "那一下从担心到放下心来，想想都觉得不容易。",
        "能保住之前的成果，真的值得松一口气。",
        "趁经过还记得，先把这次怎么补救的记下来。",
        "我会先把保住的成果留好一份，再弄清楚这次意外出在哪里。",
    ),
}


MINIMAL = {
    "replaced": ("先前那份最终没被采用。", "你那一版没用上。"),
    "used": ("他们最后用了你那份。", "你原来做的那份被采用了。"),
    "excluded": ("他们没等你开口就做了决定。", "这次你没能参与决定。"),
    "included": ("决定之前，他们有问过你。", "这次你也参与了决定。"),
    "stolen": ("你做的那部分没算在你名下。", "你付出了，却没得到应有的认可。"),
    "credited": ("他们肯定了你的贡献。", "你那部分的工作得到了认可。"),
    "lost": ("这次你没能通过。", "这次你没得到那个机会。"),
    "won": ("这次你通过了。", "这次你拿到了那个机会。"),
    "stood_up": ("你约的人没来。", "对方没来赴约。"),
    "showed_up": ("你约的人来了。", "对方来赴约了。"),
    "blamed": ("这次你被冤枉了。", "你被人误会了。"),
    "believed": ("误会解开了。", "这回他们相信你了。"),
    "overload": ("你手头的任务又多了。", "你又得多接一些活儿。"),
    "shared": ("有人帮你分担了。", "有人接过了你手上的一部分工作。"),
    "dismissed": ("你的话被敷衍过去了。", "你说的心事没被认真对待。"),
    "heard": ("你的心事有人认真听了。", "有人听进去了你的话。"),
    "alone": ("他们没叫上你。", "这次他们没邀请你一起。"),
    "invited": ("他们约了你一起。", "这回你也收到了邀请。"),
    "setback": ("之前的成果没保住。", "这次你得重新来过。"),
    "fixed": ("之前的成果挽回来了。", "后来补救成功了。"),
}
REVISION = {
    "correct": ("好，我改过来。", "明白了，刚才说反了。"),
    "clarify": (
        "可能是我理解错了，哪一部分和你说的不一样？",
        "我先不猜了。你能告诉我实际发生了什么吗？",
    ),
}


def examples():
    if tuple(FORMS) != EVENTS:
        raise ValueError("incomplete responses")
    data = []
    for k, (role, name) in enumerate(PARTS):
        for variant in range(STYLE):
            if role == "opening":
                text = OPENINGS[name][variant]
            elif role == "minimal":
                text = MINIMAL[name][variant]
            elif role == "edit":
                text = REVISION[name][variant]
            elif role == "status":
                text = (
                    "好，刚刚那段我不当真了。还有别的想聊吗？",
                    "明白，前面那段就不算了。你想从哪儿接着说？",
                )[variant]
            elif role == "feeling":
                text = FEELINGS[name][variant]
            else:
                text = FORMS[name][2 * ("result", "reading", "action").index(role) + variant]
            if text.count(STAMP) != int(name in ("time", "delay")):
                raise ValueError("wrong duration")
            data.append(((k, variant), text))
    return data


def train():
    path = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if path.exists() or report.exists():
        raise FileExistsError(NAME)
    torch.set_num_threads(1)
    seed = 84521
    torch.manual_seed(seed)
    src = {p: digest(ROOT / p) for p in ("listening.py", "listening_voice.py", "listening_voice_fit.py")}
    data = examples()
    length = 1 + max(len(t) for _, t in data)
    chars = sorted({c for _, s in data for c in s})
    token = {c: i + 2 for i, c in enumerate(chars)}
    x = torch.tensor([k for k, _ in data])
    y = torch.tensor([[*(token[c] for c in s), 1, *([0] * (length - len(s) - 1))] for _, s in data])
    model = ListeningVoice(chars, length)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0035)
    start = monotonic()
    steps = 4500
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0002)
    for i in range(1, steps + 1):
        selected = torch.randint(len(data), (32,))
        z = model(x[selected])
        loss = F.cross_entropy(z.transpose(1, 2), y[selected], ignore_index=0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if i % 200 == 0 or i == steps:
            with torch.no_grad():
                out = model(x)
                exact = int(((out.argmax(-1) == y) | y.eq(0)).all(1).sum())
                minimum = float(out.softmax(-1).amax(-1)[y.ne(0)].min())
                print(i, exact, len(data), round(minimum, 4), flush=True)
                if exact == len(data) and minimum > 0.925:
                    break
    if exact != len(data) or minimum < 0.70 or any(digest(ROOT / k) != v for k, v in src.items()):
        raise ValueError("incomplete realization or source changed")
    with path.open("xb") as f:
        torch.save(dict(schema=SCHEMA, alphabet=chars, length=length, model=model.state_dict()), f)
    with report.open("x", encoding="utf8") as f:
        json.dump(
            dict(
                seed=seed,
                steps=i,
                exact=exact,
                forms=len(data),
                min_probability=minimum,
                elapsed=monotonic() - start,
                sources=src,
                sha256=digest(path),
                parameters=sum(p.numel() for p in model.parameters()),
                scope="Finite two-variant realization of learned events. No free-language accuracy claim.",
            ),
            f,
            indent=2,
        )
        f.write("\n")


if __name__ == "__main__":
    train()
