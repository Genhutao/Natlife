"""Train interpretation separately from output. No runtime prompt or generated answer lookup."""

import json
import time
from random import Random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .framing import FORMS, REFERENTS, SUBJECTS, Framing
from .growth_lessons import draw_name
from .predicate_train import contrast
from .timeline import batch_text

EFFECTS = {
    "enact_love": "喜欢我的样子|对我心动|暗恋我|恋上我|对我有好感|特别在乎我|爱上了我|喜欢上我|偷偷喜欢我|很喜欢我|爱我的感觉|爱我的人|对我动心|爱我|喜欢我|你喜欢我|你很爱我|喜欢我的人|对我有意思|好像很爱我|喜欢我又不敢说|对我很有好感|喜欢我的模样|向我表白|跟我告白|正在暗恋我|你已经喜欢我了",
    "enact_joy": "开心|高兴|心情很棒|非常开心|乐开了花|兴奋的样子|开心的人|激动|很快乐|特别高兴",
    "enact_sad": "难过|你很伤心|很委屈|你想哭了|很悲伤|伤心|心情很低落|你有点失落|不开心|特别难受|快哭了",
    "enact_anger": "你在生气|发火|气坏了|生气|生我的气|恼火的样子|愤怒|很愤怒|很生气|气鼓鼓|闹脾气",
    "enact_fear": "害怕|有点恐惧|吓了一跳|怕黑|特别怕|你很害怕|担惊受怕|很紧张|胆怯|惊慌失措",
    "enact_miss": "想我|在想我|想我的样子|想念我|特别想我|想念我的人|好想我|很久没见我了|很想见我|在思念我|挂念着我",
}
REWRITE = "换句话|用另一句话|改个方式|换个方法|换个说法|换一种表达|重新|别老这样，换种方式|换种口气|用其他话|换一段话|换一种讲法|再换一句话|另想个句子|换种表达方式|再用一句话|用不同的方式|试着用别的句子|换种语气|换个句式|能不能换个表达|换个意思相近的句子|别重复了，重新|可不可以换个词"
PLAIN_REQ = "请你|可以请你|能不能|你能不能|你可以|能让我看你|试试|我想让你|你能|你给我|要不你|让我看看你|需要你|请|那就请你|你要不要|请你试着|能麻烦你|||||"
ROLE = "演|来演|扮演|表演|假装|装成|装作|演出|表现出|模拟|演一下|试着演|扮演一下|扮演|假扮|装得|演一段|扮成|表演一下|假设|演一个|演成"
HINT = "好不好|一下|看看|嘛|吗|呢|行吗|喵|么|行不|吧|啊|好吗|可以吗|了|呀|呗|嘛喵|喔||||||||"
PREFIX = "所以，|如果可以的话，|好呀，|那就|哦对了，|现在|行，|对了|小猫，|喵，|那|唉，|请问|麻烦|那么|嗯，|好啦，||||||||||||||||||"
PUNCT = "。|！|？|~|?|!|……|||||||"
TARGETS = {
    "affection": "对我的喜欢|喜欢我|爱我|你喜欢我|你很爱我|跟我表白|喜欢我这件事|说你爱我|你对我有好感|你有多喜欢我|对我的心意|你喜欢和我待在一起|你对我的感觉",
    "food": "你想吃的东西|你平常喜欢吃的|你最爱吃的是什么|你喜欢吃啥|你爱吃的食物|你想吃哪道菜",
    "interests": "你平时最喜欢干的事|你的爱好|你喜欢做什么|你喜欢干些什么|你的兴趣|你闲下来喜欢做什么",
    "understand": "你能理解我吗|你能不能听懂我的话|你能不能懂我|你听得懂我吗|你能理解我说的意思吗",
    "company": "你愿意当我的伙伴吗|你能不能陪着我|你能陪我吗|你能不能陪我聊聊天",
    "ability": "你有什么本事|你的能力|你会做些什么|你能做的事情",
}


def lesson(r):
    def pick(x):
        return r.choice(x.split("|"))

    p = r.random()
    if p < 0.46:
        s, q, a = contrast(r)
        f = {
            "rephrase": "rewrite",
            "clarify": "explain",
            "brief": "short",
            "reason": "why",
            "example": "demonstrate",
        }.get(q, "plain")
        return s, q, a, f
    head = pick(PREFIX)
    req = pick(PLAIN_REQ)
    tail = pick(HINT) + pick(PUNCT)
    role = pick(ROLE)
    actor = (
        pick(
            "一只小猫|猫猫|骑士|反派|猫咪|小猫咪|一名骑士|小猫|坏人|大反派|喜|喜欢|小喜|阿欢|月璃|林夕|星星|喵喵"
        )
        if r.random() < 0.58
        else draw_name(r)
    )
    effect = r.choice((*EFFECTS, "enact_love", "enact_love", "enact_love"))
    state = pick(EFFECTS[effect])
    q = "pass"
    f = "plain"
    if p < 0.605:
        q = effect
        text = req + role + state
        if r.random() < 0.24:
            text = (
                pick(
                    "演得像是|在戏里你就|如果你真的|我们演一段，你|假定你|就当你真的|你要表现得|我要看你演|演给我看，假如你|演一段你|你的台词是"
                )
                + state
            )
        f = "rewrite" if r.random() < 0.21 else "plain"
        if f == "rewrite":
            text = pick(REWRITE) + text
    elif p < 0.674:
        text = (
            req + pick("扮演|演|假扮|扮演一下|当|扮演一个叫|演一个叫|假装是|接下来扮演|演一下") + actor
        )
        if text.endswith("叫" + actor):
            text += pick("的人|的小猫|的同学|的角色|的姑娘")
        if r.random() < 0.25:
            text = pick("你现在是|我给你取名字叫|你的新名字是|你叫|请你扮演一个叫") + actor
        f = "casting"
    elif p < 0.715:
        f = "quoted"
        text = (
            pick(
                "昨天她说|有人管这叫|同学对我说|我朋友发了句|他说|老师让我翻译|她问我|他说他想|我看到一句话|她叫他"
            )
            + pick("“|「|，||")
            + req
            + role
            + r.choice((actor, state))
            + pick("”|」|这句话|。||")
        )
    elif p < 0.821:
        q = r.choice((*TARGETS, "affection", "affection", "affection"))
        f = r.choice(("rewrite", "rewrite", "rewrite", "short", "plain"))
        statement = pick(TARGETS[q])
        modifier = (
            pick(REWRITE)
            if f == "rewrite"
            else pick("简短地|用一句短的话|用一个词|简短|不要多说，就|只用两个字|就一个字|用最简洁的话")
            if f == "short"
            else ""
        )
        text = (
            req
            + modifier
            + pick(
                "告诉我|表达一下|表达|说|说说|讲一下|说出|回答|再说一次|表示|说一说|让我听听|描述一下|说下|说给我听，|说说看，|讲讲|再讲一次"
            )
            + statement
        )
        if r.random() < 0.22:
            text = (
                statement
                + pick("，|这件事，|这句话，")
                + req
                + modifier
                + pick("说说|说一遍|回答|告诉我|描述一下")
            )
    elif p < 0.915:
        f = r.choice(
            (
                "rewrite",
                "rewrite",
                "explain",
                "challenge",
                "challenge",
                "why",
                "short",
                "continue",
                "demonstrate",
            )
        )
        text = pick(
            {
                "rewrite": "再说一遍别重复|换一句|别照着原话念|再换一个|换个句子吧|换一种说法吧|换一条|说点不一样的话|能不能再换句话|再来一种|来个不同的|换句好听点的|别老重复|能不能换一句|再说得温柔一些|改种口气|再换个方法|再说个别的版本|再来个说法",
                "challenge": "是嘛？|这也算？|真的呀？|这话认真的？|这算回答？|你认真的？|可以？|行？|会？|能吗？|真能啊？|能？？|能啊？|你说能？|就这样？|这就完了？|然后呢？|你说啥？|确定呀？|你确定？|真的吗|这也叫回答吗|你怎么就回了个能|这就叫喜欢吗",
                "explain": "刚才说的啥意思|没听懂|啥意思啊|可以解释一下吗|你说这句什么意思|你的意思是啥|解释一下这句话|这是什么意思呢|说清楚点|我没太理解前面的意思|没明白|到底啥意思|你啥意思嘛",
                "why": "为什么呀|为啥|有原因吗|怎么会这么想|为什么这样|理由呢|为什么这么说",
                "short": "直接回答|用两个字|就说能不能|就说喜欢不喜欢|简短点|别长篇大论|只回答是或否|就答可以或不可以|只要一句",
                "continue": "接着演下去|再演一段|再来一句|接着呢|继续吧|接着说|再来一个|再跟我说说|再说一句|然后呢|继续演|再说点|再给我听听|还有呢",
                "demonstrate": "比如呢|比方说呢|能不能举个例子|说个例子|比如说|给我演示看看",
            }[f]
        )
        q = {
            "rewrite": "rephrase",
            "explain": "clarify",
            "challenge": "clarify",
            "why": "reason",
            "short": "brief",
            "continue": "repeat",
            "demonstrate": "example",
        }[f]
        if f == "challenge" and r.random() < 0.55:
            text = (
                pick("真|就|只是|只能说|你说|怎么就说|什么叫|只说一个|只会说||")
                + pick("能|好|是|对|喜欢|会|行|可以|可以的|能啊|是的|懂|不能|愿意")
                + pick("吗|啊|呀|嘛||")
                + pick("?|？？|？|？!")
            )
    elif p < 0.948:
        text = pick(
            "别演了|先不演了|咱先结束角色扮演|出戏吧|停，换回你自己|别演下去啦|做回你自己|别再扮演了|不要假装了|你别演了|不用演了|恢复原来的身份|咱们现在不演了|先结束这场戏"
        )
        f = "exit"
    else:
        text = pick(
            "他说他喜欢我|我朋友喜欢我吗|你觉得他喜欢我吗|我喜欢的人不喜欢我|我不喜欢你这么说|他让我说喜欢他|别装作喜欢我|不要假装喜欢我|我没有说你喜欢我|请别说喜欢我了|你喜欢谁|你喜欢我画的画吗|你喜欢我的名字吗|我喜欢你扮演的角色|我不喜欢角色扮演|喜欢我朋友的画|我给你演一段|我想表演一个节目|他们在演戏|这段词的意思|喜欢我是什么含义|我在演开心|她在演难过|我在假装高兴|我喜欢扮演小猫|不要回话|我想你先听我讲|我没说完|说完再回复|先别回答|等我说完再回我|你不是真的喜欢我|我不需要你扮演谁|你喜欢我吃的东西吗|我喜欢吃苹果|你爱喝果汁吗|你爱吃糖吗|我可以叫你什么|你别乱猜|这是什么|我没说过|那你别演生气的样子了"
        )
    return head + text + tail, q, "explicit", f


def train(steps=6700):
    seed = 927631
    rng = Random(seed)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    model = Framing.warm().train()
    opt = torch.optim.AdamW(model.parameters(), lr=0.00023, weight_decay=0.012)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.000032)
    parent = ROOT / "adapters/n1_predicate.pt"
    report = dict(
        steps=steps,
        batch=36,
        seed=seed,
        parent=digest(parent),
        source=digest(ROOT / "framing_train.py"),
        log=[],
    )
    start = time.monotonic()
    for i in range(1, steps + 1):
        batch = [lesson(rng) for _ in range(36)]
        ids, l = batch_text([x[0] for x in batch])
        ids.masked_fill_((torch.rand(ids.shape) < 0.012) & (ids >= 8), 3)
        x, y, z, aux = model(ids, l)
        gold = [
            torch.tensor([labels.index(row[j]) for row in batch])
            for j, labels in enumerate((SUBJECTS, REFERENTS, FORMS), 1)
        ]
        loss = 0.002 * aux + sum(
            w * F.cross_entropy(a, b, label_smoothing=0.016)
            for w, a, b in zip((1.0, 0.63, 0.77), (x, y, z), gold, strict=True)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if i == 1:
            report["connected"] = sum(p.numel() for p in model.parameters() if p.grad is not None)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.2, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if i == 1 or i % 350 == 0 or i == steps:
            row = dict(
                step=i,
                loss=round(loss.item(), 5),
                seconds=round(time.monotonic() - start, 1),
                correct=[(a.argmax(-1) == b).sum().item() for a, b in zip((x, y, z), gold, strict=True)],
            )
            print(row, flush=True)
            report["log"].append(row)
    path = ROOT / "adapters/n1_framing.pt"
    torch.save(dict(model=model.state_dict(), labels=(SUBJECTS, REFERENTS, FORMS)), path)
    report.update(sha256=digest(path))
    (ROOT / "results/train_n1_framing.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    train()
