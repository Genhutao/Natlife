"""Replay the listener on complete and elliptical floor transfers.

This continues the same event and time network. The recurrent policy, review
branch, vocabulary and voice stay frozen. No dialogue test or response is fed
to the model.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
from random import Random
from time import monotonic

import torch

from .concept_train import ROOT
from .continual import digest
from .listening import EVENTS
from .listening_course import Example, norm
from .listening_edits import NAME, SCHEMA, load
from .listening_edits_fit import loss, record
from .listening_joint_fit import archive
from .listening_turns import blocks as replay
from .listening_turns_fit import BASE, sources


def pairs(r):
    def p(s):
        return r.choice(s.split("|"))

    lead = p("||||那个，|嗯，|对了，|先说好，|这次|我有话想说，|我想接着说，|你能不能|你可以|麻烦|听我说，|你能|拜托你|请你|你|能不能|能|可不可以")
    no_tips = p("不出主意|不要劝我|先别安慰|先不讲道理|不用给建议|不用急着想办法|先不用给意见|不必支招|别急着评价|不用你开导|不必急着安慰|不用管怎么解决|暂时先别分析|先别提意见|别忙着出主意|别给我建议|不要讲大道理|暂时不用想办法|先别支招|别急着劝|不要急着给解决方案")
    stay = p("你就听我说完|让我要说的都说完|安静听着就好|安安静静听就好了|先别说话|让我把话讲完|听完再回我|先听完就好|听我慢慢说|等我讲完再答|只听不要说|闷声听我说一会儿|静静地听我讲下去|让我先说完|先听我把这件事讲完|别打断我|静静听我讲|安静地听一会|听着就行了|你先安静听|先听别回|听着就行|先听完|让我慢慢讲|你听就可以|让我先讲完|先听我讲就好|暂时别搭话|听着等我讲完|先别插话|听我多说两句再回答|听着别抢话|先听，不用回我|让我安静地说下去|等我把这几句都发完")
    period = p("，|，|，先|。||，就|，麻烦你|行么，|，你|，只要|吧，")
    question = p("我想说一件事|我现在只想倾诉|还有些话没说完|我还想往下讲|这件事有点长|我得分几段说|后面还有一些|我有点难过|我可能会说挺久|我需要倒倒苦水|我还有话没说|今天遇到点事|我情绪很低|我有点想哭|我心里堵|我想跟你说说今天的事")
    stop = p("||吧|好吗|可以吗|能做到吗|好不好|可以不|行不行|行么|好嘛|呀|呗|，行吗|，成吗|，可以不|，好不|，能做到么")
    end = p("|||？|。|？|?|！|…")
    hand = p("好了我讲完了|现在轮到你了|我说完啦|要说的都说完了|可以回我了|好了，说到这里|现在你可以说话|我已经讲完了|说完了|讲到这里，换你说|你能开口了|我讲完了|就这些|全讲完了|你现在可以出声啦|讲完了，听听你的|让我听听你怎么说|该你说话了|这次真的讲完了|你可以接话了|我说完了|这就是全部经过")
    invite, ask = r.choice((
        (p("陪我聊一阵就好|我只想让你陪陪我|听完想跟我说点什么|能不能陪我坐一会儿|陪我一小会吧|就想听点安慰|我很需要一点安慰|说点让我好受的话吧|安慰我两句好不好|你安慰我吧|先不要给建议，抱我一下|能不能哄哄我|我只想要个拥抱|能不能陪陪我"), "hear"),
        (p("你怎么看呢|换你说说看|说说你听完的感受|那你会怎么想|你有什么想说的|你会怎么接我刚才的话|你怎么想呢|你有啥看法|讲讲你的感觉|想听听你怎么看这件事"), "open"),
        (p("你知道我为什么这么在意吗|你懂我是因为什么不舒服吗|我在意的是什么|知道我为什么这样吗|我为什么这么难过呢|你明白我为什么会这样吗|我真正关心的是哪件事呢"), "why"),
        (p("给个主意吧|你能给我一点实用的办法吗|我应该先做什么|可以提个具体建议吗|现在我该怎么做|你会建议我怎么解决|出个主意吧|帮我想一个下一步能做的事"), "idea"),
    ))
    hold = lead + r.choice((no_tips + period + stay, stay, stay + period + no_tips, question + period + stay))
    released = hand + p("，|。|！|，那|，你觉得|，接下来|，现在") + invite
    contrast = r.choice((
        p("她说她希望我|他只跟我说|别人跟我讲|妈妈在劝我|他希望我|我教他怎么说|她请求同桌|小白刚才说") + stay,
        p("用英文说|这句话复述一遍|你学一下这句话|我没说过|我不是要你|不用你|别再|我没有让你|我没有要求你|不是叫你|我不想你只是|我想翻译一下|这句是台词") + p("“|「|'|") + hold + p("”|」|'|"),
        stay + p("，是他对同桌说的|，这是电影里的台词|，这句怎么翻译|，这几个字照读一次|，是我当时跟我哥说的|，这句是我引用别人的|，这不是在要求你|是她的原话|，这是个例子"),
        no_tips + p("，你想和我聊什么|，但我想听个笑话|，我已经说完了，你看呢|，我只想听你安慰我|，就陪陪我吧|，我想知道你听懂我没有|，直接回答我的问题|，你说点什么吧|，现在轮到你了|，能不能和我说句话"),
        p("听我说完了没有|你刚才有在听我说吗|我想听你说完|我就这样听你说|我可以不打断你|我安静听着呢|我没有要你一直安静|刚刚叫你别插话的是谁|你可以先说，我来听|刚才跟你说的你听见了吗|不要一直听着啊，轮到你讲了|当时没人愿意耐心听我说|她从不让我把话说完|你没在听吗|别光听，你也说几句|他从头到尾没说过话|我觉得这里好安静|我终于可以安静看书了|我不想听你的意见|我今天不想再给谁提建议了"),
    ))
    body = p("我提议先商量大家的打算|我们本来约好一起出门|你知道我等了几个钟头吗|我一直在等最后那封信|为了它我每天早起|我准备了整整一周|为这件事我努力了一学期|从早上到傍晚我都在改稿|我一直没跟别人讲过|我还有几句想说|当时我只敢坐在角落里|说真的我挺失望|我还没说完呢|我在那儿安静地等他过来|她说让我先别给建议|他跟我说先安静听完|他们的原话是说完了|我当时就跟他们说我讲完了|他说他想听听建议|明明还没说完，对方就挂了")
    for text, label, timing in (
        (hold + stop + end, "hold", "hold"),
        (contrast + end, "", "inherit"),
        (released + end, ask, "release"),
        (body + end, "", "ordinary"),
    ):
        yield Example(text, label, supervise=bool(label)), timing, r.choice(EVENTS), "pass", ""


def batches(seed, width, samples, reserved):
    r = Random(seed + 109)
    def new():
        while True:
            for row in pairs(r):
                if len(row[0].text) <= 94 and norm(row[0].text) not in reserved:
                    yield row
    seq = new()
    for batch in replay(seed, width, samples, reserved):
        count = width // 3
        yield batch[:width-count] + [next(seq) for _ in range(count)]


def fit(tag, steps, seed, width, start, stop, through, teacher_seed):
    if not tag.isalnum() or not 0 <= start < stop or steps < 100:
        raise ValueError("configuration")
    name = NAME + tag
    path = ROOT / "adapters" / (name + ".pt")
    report = ROOT / "results" / ("train_" + name + ".json")
    if path.exists() or report.exists():
        raise FileExistsError(name)
    meta = json.loads((ROOT / "results" / ("train_" + BASE + ".json")).read_text("utf8"))
    files = dict(sources())
    files["listening_floor_fit.py"] = digest(ROOT / "listening_floor_fit.py")
    def check():
        if (digest(ROOT / "adapters" / meta["checkpoint"]) != meta["sha256"]
                or any(digest(ROOT / p) != h for p, h in files.items())):
            raise ValueError("changed fitting inputs")
    check()
    samples, reserved, spec = archive(start, stop, teacher_seed, through)
    print(spec, flush=True)
    torch.manual_seed(seed)
    parent = load(BASE)
    net = parent.reader.train()
    net.words.requires_grad_(False)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, weight_decay=0.005)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.00033, total_steps=steps, pct_start=0.08)
    seq = batches(seed, width, samples, reserved)
    h, begin, history, tally = sha256(), monotonic(), [], Counter()
    for i in range(1, steps + 1):
        rows = next(seq)
        record(h, rows)
        tally.update(row[1] for row in rows)
        value = loss(net, rows)
        opt.zero_grad(set_to_none=True)
        value.backward()
        torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if i in (1, steps) or i % 250 == 0:
            history.append(dict(step=i, loss=round(value.item(), 6), seconds=round(monotonic()-begin, 2)))
            print(name, history[-1], flush=True)
    check()
    with path.open("xb") as f:
        torch.save(dict(schema=SCHEMA, reader=net.state_dict(), link=parent.link.state_dict(),
                        history_sha256=h.hexdigest()), f)
    stats = dict(checkpoint=path.name, sha256=digest(path), parent=BASE, parent_sha256=meta["sha256"],
                 teacher=spec, steps=steps, width=width, seed=seed, sources=files, history=history,
                 parameters=sum(p.numel() for p in params), row_sha256=h.hexdigest(), counts=tally,
                 scope="Timing and event read, revisiting branch and recurrent floor frozen.")
    with report.open("x", encoding="utf8") as f:
        json.dump(stats, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--start", type=int, default=24)
    p.add_argument("--stop", type=int, default=3624)
    p.add_argument("--through", type=int, required=True)
    p.add_argument("--teacher-seed", type=int, default=936021)
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--steps", type=int, default=2200)
    p.add_argument("--seed", type=int, default=970913)
    torch.set_num_threads(1)
    fit(**vars(p.parse_args()))
