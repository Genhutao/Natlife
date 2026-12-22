"""Transfer from literal location questions to elliptical and reported questions.

Names may consist entirely of unseen codepoints. Train on both common and
rare fillers of the same construction and keep the short query encoder frozen
at its input. No dialogue, held-out generators or answer text are imported.
"""

import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from .claims_train import batch
from .concept_train import ROOT
from .continual import digest
from .place_view import SCHEMA, Lens
from .place_view_lessons import Phrase
from .place_view_transfer import sample as replay
from .statement_source_course import item, name, pick
from .statement_source_spans import entity, original


def sample(r):
    u = r.random()
    if u < 0.41:
        return replay(r)
    if u < 0.51:
        ex = original(r)
        if len(ex.text) <= 94:
            return Phrase(ex.text, "assert" if ex.claims else "skip")
        return replay(r)
    p = lambda opts: pick(r, opts)
    who = entity(r, name)
    obj = entity(r, item, (1, 2, 2, 3, 3, 4, 5))
    actor = p("H|H|H|H|H|H|H|H|他|她|对方|那个人|当事人|他们|本人|那人||")
    when = p(
        "以前|起先|那时|从前|开头|原来|最初|最早|起初|当初|当时|原本|刚开始|最先|一开始|之前|早些时候|||"
    )
    noun = p("X|X|X|X|X|X|这东西|它|东西|物品|那个|它的|实物|这个|那一件||")
    belief = p("以为|说不准还以为|认为|猜想|心里觉得|觉得|当成|认定|相信|想|看错了|猜错了")
    lead = p(
        "哦，|好啊，|嗯。|那|我只问|我说的就是|说起来，|我问的是|请说说|照刚才的内容，|想知道|那请问|能说说|等等，|再想一下|好了，|那刚刚|照你说的，|你再看看，||||||||||"
    )
    tail = p(
        "？|？|？|啊|呢|呀|吧|哦|嘛|来着|啊？|呢？|呢？|啦？|了|呀？|，麻烦说得具体些|，我还没弄明白|，回答就行|。||"
    )
    kind = p(
        "belief|belief|belief|holder|holder|truth|truth|contrast|contrast|contrast|skip|skip|skip|skip|skip|agent|relayers"
    )
    if kind == "belief":
        form = (
            actor
            + when
            + p("具体|究竟|到底|又|自己|心里||||")
            + p(
                "怎么理解的|是咋判断的|是咋想的|怎么想的|是如何想的|认准的地点呢|以为的是什么地方|认定的位置|记成了哪里|把地点记成什么了|把地方搞错成哪儿|以为放的地方是哪里|想的是哪一处|把地点想成什么地方|觉得应该去哪里取|想的地点又是什么|以为是放哪儿了|会去哪里找|心目中东西放在哪里|以为那个位置是哪里"
            )
        )
        if r.random() < 0.45:
            form = (
                actor
                + when
                + p("本人|自己||")
                + belief
                + noun
                + p(
                    "在哪边|到底在哪|放在什么地方|在什么位置|在哪里|应该放哪儿|是放哪儿的|搁哪边|放何处|放哪去了"
                )
            )
    elif kind == "holder":
        form = (
            when
            + p("谁|有谁|究竟谁|哪位|哪个人|谁自己|到底哪一位|是哪位|是什么人|谁还|谁才")
            + belief
            + noun
            + p(
                "在这里|在那|摆在那个位置|还在那边|留在那儿|在那个地方|是在那里|一点位置也没变|还搁在那|在那里的|一直在那里|没被动过|在那一带|放在那边了|在原来的地方|留在那里"
            )
        )
        if r.random() < 0.38:
            form = p(
                "这个主张是谁的|谁最早这样认为|这主意是哪位想出来的|这份判断是谁做的|误以为在那里的叫什么|误会地点的人叫什么名字|谁才是有这个想法的人|当初是谁这么判断的|这是哪位的猜想|自己这样认为的那位呢|谁的观点是这样|究竟是谁把位置记错了|谁认定放在那儿的"
            )
    elif kind == "truth":
        subject = noun or "它"
        search = p("找|找到|拿到|拿|取|取回|去拿|寻找|拿回|看到")
        act = p("现在|实际上|真的|最后|确切|确认过|最终|究竟|真实|到底|算下来|说到底|这一次||||")
        form = p(
            "M"
            + act
            + "的去处|M"
            + act
            + "放在哪一处|M"
            + act
            + "会在哪里|M"
            + act
            + "是在哪个地点|想"
            + search
            + "M我"
            + act
            + "去哪里|"
            + act
            + "能确定M放在哪吗|要"
            + search
            + "M"
            + act
            + "应该往哪边走|要"
            + search
            + "M我往哪去|到底该上哪"
            + search
            + "M|M要去哪儿找|M最后究竟去哪儿了|M查出来的位置|M的位置能确认了吗|核实下来M放哪了|我去什么地方才找得到M|到底去哪儿才拿得到M|应该在哪个地方"
            + search
            + "M|M"
            + act
            + "是放在哪里的"
        ).replace("M", subject)
    elif kind == "contrast":
        target = p(
            "两处|两个|两种|前后两个|不同|真实和猜测的|他说的跟实际的|原先想的和查到的|各自的|已知的和推断的|猜想跟真实的|真和假这两个|不同版本的"
        ) + p("地址|地方|地点|位置|去向|说法|下落|记录")
        action = p(
            "比较一下|对照起来说|分开列一下|一起说一下|比一下|分别讲清楚|分开说说|比较比较|对照一下|都讲清楚|分别说给我听|列出来|作个比较|对比着讲|分别说说|分辨一下|讲清区别"
        )
        form = r.choice(
            (
                p("把|将|你把|能把|给我把|帮忙把|帮我把") + target + action,
                action + target,
                target
                + p(
                    "怎么不一样|分别是什么样的|差别是什么|差在哪|有什么异同|是否一致|有何不同|能说说有什么不同吗"
                ),
            )
        )
    elif kind == "agent":
        form = p(
            "是谁到场确认过|亲自验过的是哪一位|谁来核实这件事|哪位去检查的|帮忙证实的人是哪个|哪位实际看了|现场是谁检查的|是谁亲眼看了才确认的|谁负责查证|后来又是谁去查清的"
        )
    elif kind == "relayers":
        form = p(
            "哪几位把这段话传过来了|经过哪些人转述过|说这条消息的都有谁|请数一下传话人的顺序|有几人接力传递消息，名字呢|帮我回想谁传给谁|按先后列一下转述人|转手传达的中间人是哪几位"
        )
    else:
        form = p(
            "我突然想讲个故事|能不能给我讲一个关于X的故事|帮我编个发生在晚上和清晨的故事|你能帮忙写一小段误会吗|请你把X放在心上|你真的在乎我吗|他念念不忘的究竟是什么|H心里想的那个人是谁|她以为喜欢我的人是谁|你把谁放在第一位|想象一个场景|你怎么会喜欢我呢|谁会在意H的感受|你觉得我是个什么样的人|对方说自己在做什么|我能相信他说的这些话吗|我们为什么会吵架呢|我想不起来昨天的午饭了|想听个温暖的童话|我想知道H在干什么|H在思念谁|别人的想法重要吗|你先别说话|帮我复述X|想想你前面说了什么|能告诉我你的想法吗|你在回忆什么|H以为你在逗我|H在意的人到底是谁|他记挂的到底是什么|这段话是谁发给我的|谁让谁带的话|他总在等我吗|让我们换一个话题|我今天想玩角色扮演|你的心情怎么样|前两句你是怎么判断的|能不能教我一种新办法|我终于知道他的用意了|谁能给我讲一段往事|你为什么那么认为|我相信你了|我遇到点麻烦你能帮帮我不|能不能给点具体建议|假如他没有遇见我|我并没有说过这个日期|H想的是你还是我|她以为你在骗我|你为什么说我心情不好|我想请你把两个方案比较一下"
        )
        return Phrase(lead + form.replace("H", who).replace("X", obj) + tail, "skip")
    out = list(lead)
    bounds = [0] * 6
    for c in form + tail:
        if c in "XH":
            slot = 2 if c == "H" else 0
            val = who if slot else obj
            bounds[slot : slot + 2] = [len(out) + 1, len(out) + len(val)]
            out.extend(val)
        else:
            out.append(c)
    return Phrase("".join(out), kind, tuple(bounds))


def train(name="n1_place_view_ellipsis", seed=762921, steps=3400):
    src = random.Random(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    path = ROOT / "adapters" / (name + ".pt")
    report = ROOT / "results" / ("train_" + name + ".json")
    if path.exists() or report.exists():
        raise FileExistsError(name)
    parent = "n1_place_view_transfer"
    model = Lens.load(parent).train()
    model.emb.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.00063, weight_decay=0.006)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00007)
    history = []
    total = good = 0
    for i in range(1, steps + 1):
        x, y = batch([sample(src) for _ in range(32)])
        pred = model(*x)
        loss = sum(
            F.cross_entropy(z, k, label_smoothing=0.007) for z, k in zip(pred[:3], y[:3], strict=True)
        )
        loss += (
            2
            * (
                F.cross_entropy(pred[-1].flatten(0, 1), y[-1].flatten(), reduction="none")
                * torch.where(y[-1].flatten() > 0, 3.0, 0.38)
            ).mean()
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        with torch.no_grad():
            good += int(
                torch.stack(
                    [
                        (z.argmax(-1) == target).view(32, -1).all(-1)
                        for z, target in zip(pred, y, strict=True)
                    ]
                )
                .all(0)
                .sum()
            )
        total += 32
        if i % 200 == 0 or i == steps:
            history.append(dict(step=i, correct=good, count=total))
            print(history[-1], flush=True)
            good = total = 0
    torch.save(dict(model=model.state_dict(), schema=SCHEMA), path)
    report.write_text(
        json.dumps(
            dict(
                seed=seed,
                steps=steps,
                items=steps * 32,
                trainable=sum(p.numel() for p in params),
                source=digest(Path(__file__)),
                parent=digest(ROOT / "adapters" / (parent + ".pt")),
                sha256=digest(path),
                train=history,
                scope="Synthetic examples. Development feedback informed the curriculum. Counts here are in training.",
            ),
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    train()
