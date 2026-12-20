"""Training examples for free user turns. This module is not imported by online prediction."""

import json
import random
import time
from functools import lru_cache

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .dialogue_examples import EXAMPLES
from .dialogue_state import SIGNALS, TurnEncoder
from .timeline import batch_text, symbols
from .timeline_data import example
from .timeline_variation import GIVEN, NAMES, variation
from .turn_curriculum import BOXES, ITEMS, PLACES

EXTRA = {
    "see": "你能看到我身边吗|听得到我声音么|你能听到我吗|看到我的桌子没有|你能看见我吗|你能猜到我心里在想什么么|你可以读心吗|看得见我家里吗|你能看到摄像头吗|你有没有听见外面的声音|你能看到我周围的环境吗|你现在看见我房间了吗|看得见我手里拿的东西吗|你知道我穿什么衣服吗|你听得见我吗|你听得到我在放的歌吗|你能看到我的屏幕吗",
    "self_feel": "你有没有自己的情绪|你有自我意识吗|你会难过吗|你是不是活着的|你真的有感觉吗|你心里是怎么想的|你自己也有感情吗|你会心痛吗|你自己有灵魂吗|你真的能感到开心么|你的情感是真实的吗|你有情绪吗|你会伤心难过嘛|你算是人类吗|你有意识么|你有独立思考能力吗|你自己会生气吗|你会想念别人吗",
    "role_talk": "跟我走|（我拿起手里的剑）|接下来我们去哪|你来这里做什么|你的目的是什么|好啦快过来|过来抱抱|摸摸脑袋|给我看看你的宝物|起身吧|哼，我才不怕你|我要挑战你|这里交给我了|我轻轻碰了碰你的手|（推开门）|摸摸头|快去看看那边|轮到你啦|我们走吧|（微笑）|你想带我去哪儿|你会保护我吗|你凭什么命令我|小家伙，过来|我要打败你|宝藏在哪里|我推门走进大厅",
    "self_remember": "刚才空闲时想到了什么|你刚才回忆了什么|你在想什么呢|刚才发呆想啥呢|还记得我刚才说了啥吗|我之前跟你说了什么|你在回想哪件事|刚刚说的事你还记得吗|你记得哪些刚才的事|你记住了什么|你有什么联想|回忆一下我们刚才说的内容|你现在想到什么了|这让你联想起什么|还在琢磨刚刚的事吗|你刚在想啥|记忆里有什么|你对我之前说的有印象吗",
    "hint": "再想想|给你一点线索再回忆|想起来没有|再仔细想想|想想刚才那件事|还记得不|能想起来吗|再回忆一下|仔细回想|你再想一下|我给过你线索了|对这事还有印象吗|回想起来了吗|能不能再试着想起来|想到了吗",
    "correct": "你答错了|你说的不对|刚才说错了吧|请订正一下|这个回答有误|你又误会了我的意思|你说反了|搞错了吧|这个答案不太对|上一个回答有问题|你记错了吧|这不是我问的东西|你弄混了|我说的不是这个|别再重复那句话了|别答非所问|你又开始复读了|别重复",
    "topic": "我们换个话题|不谈这个了|换个话头吧|先说点别的吧|咱们换个主题|结束前面那个话题|别说这事啦|聊点新的|我不想再讨论这个|不聊这个了|换个问题|到此为止吧|到这里就好|换个事聊聊|算了，说点别的|咱聊点别的话题|先翻篇吧",
    "lonely": "好孤单|我觉得孤独|能陪我一下吗|我只想要有人陪着|一个人很寂寞|我好孤独啊|没人跟我说话|陪我聊会天吧|想有人陪|你能陪陪我吗|有点寂寞了|没朋友跟我玩",
    "sad": "心里特别失落|我很失落|难过死了|好想哭|我不太开心|今天心情糟透了|心里难受|心情不好|我有些低落|我有点委屈|我难受|很伤心|开心不起来|情绪有些低落|现在很沮丧",
    "anxious": "我好担心|好焦虑|好紧张啊|我好害怕|有一点点忐忑|心里不踏实|我怕明天搞砸|马上轮到我了很紧张|我很慌|我有点焦虑|我觉得害怕|别提多紧张了",
    "happy": "我好开心|今天真高兴|太爽啦|激动死我了|我很开心|我终于考过了|我被录取了|我做到了|我特别高兴|太兴奋了|今天是个好日子|我感觉很开心",
    "angry": "好生气|我快气死了|气死我了|我生气了|现在特别恼火|火大|气得我直发抖|气到爆炸|我真的很愤怒|他把我惹火了",
    "relieved": "好多了|现在好受多了|已经不难过了|我没那么紧张了|心情好起来了|总算过去了|我缓过来了|我现在好些了|其实没那么难受了|刚才太担心了，现在放心了",
    "binary": "只要是或者否|直接回答能不能|对或错，不要解释|你就说可以还是不可以|回答能或不能|就回一个字|只用能不能来回答|说能或者不能就好|回答是还是不是就行|只回答是或否|只回答可以不可以|能不能，别解释|你就说行不行吧|请回答能和不能就可以",
    "role_keep": "我没叫你回来|没让你回来|不是喊你出来|继续扮演|别跳戏|别出戏啊|你别退出角色|我什么时候让你回来啦|谁说不演了|还没演完|保持现在的角色|你还是刚才那个身份|请继续表演",
    "role_exit": "别演了|不扮演了|退回本来身份|解除扮演|不玩角色扮演了|退出角色吧|停止表演|出戏吧|恢复正常|演完了|恢复你原来的样子|跳出角色|不要再扮演啦|切回正常模式",
    "reason": "？|？？？|???|为什么|啥意思|为啥|为什么这么讲|为什么这样说我|你这么说是因为啥|什么意思|你说这话的依据是什么|根据呢",
    "repeat": "回答呀|回答一下|正面回答|回答我|回我呀|请回答|我让你回答上一次的问题|回答我啊|你倒是回答我|你还没回答我呢|回答我的问题",
    "greet": "你好|你好喵|嗨|早安|晚上好|在吗|哈喽|早上好|Hi|我来了|你好呀|在不在|中午好|hello|晚上好呀",
    "affection": "你爱不爱我|你喜欢我吗|喜不喜欢我|能喜欢我么|你是不是喜欢我|你爱我么|你喜欢我不|你对我有好感么|喜欢我不|你喜欢我嘛|你爱我嘛|会想我吗|你会想我吗|你能爱我吗|爱我吗|你会不会想我",
    "listen": "只需要听我讲|就听我说好了|先别给我建议|先听我说说|只想让你听我说|暂时不用你教我|你听着就好|陪我听我说一下|你先听，别急着说|让我说完嘛",
    "identity": "你叫什么|你是谁|怎么称呼你|你叫什么名字|你是哪位|你叫什么呀|介绍一下自己|你的名字是啥|你是哪一个模型|你是哪个AI|你到底是谁|告诉我你叫什么",
    "companion": "能成为我的情感伙伴吗|可以做我的朋友吗|我能和你做朋友吗|你能当我的聊天搭子吗|你可不可以当我的情绪伙伴|你愿意做我的伙伴吗|你可以做我的心灵伴侣吗",
    "surprise": "！|！！|!|!!!|哇|诶|啊|呀|哇哦|啊哈|哎呀|咦|哎哟|喵|欸|哇塞|啊啊啊|诶嘿",
    "understand": "你理解我吗|你能听懂我说的话吗|你能理解我吗|你听得懂我说话吗|你能明白我的意思吗|你能看懂中文吗|你懂我在说什么吗|可以听懂中文吗|你听懂了吗|你可以理解中文吗",
}


@lru_cache(maxsize=1)
def sources():
    d = {k: list(v) for k, v in EXAMPLES.items()}
    for k, text in EXTRA.items():
        d.setdefault(k, []).extend(text.split("|"))
    for file, codes in [
        ("companion_refine", {"language": "understand"}),
        ("beat_refine", {"startle": "surprise", "stay": "role_keep"}),
        ("repair", {"basis": "reason", "deny": "deny"}),
    ]:
        for line in (ROOT / "data" / (file + ".jsonl")).read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            key = codes.get(row["meta"]["category"])
            if key:
                d[key].append(row["messages"][-1]["content"])
    return {k: tuple(dict.fromkeys(v)) for k, v in d.items()}


def make(rng):
    p = rng.random()
    name = ""
    if p < 0.14:
        role = rng.choice(("cat", "knight", "villain", "named", "named", "named"))
        if role == "named":
            name = rng.choice(NAMES) + "".join(
                rng.choices(
                    GIVEN + "霜夕绘古璃梦真凝星风水银河初蓝名云冰若瑶白九紫叶霖苏朝夏",
                    k=rng.randint(1, 4),
                )
            )
            target = name
        else:
            target = rng.choice(
                dict(
                    cat=["猫猫", "小猫", "猫", "小猫咪", "猫咪", "小花猫", "猫娘", "喵星人"],
                    knight=[
                        "骑士",
                        "守护骑士",
                        "中世纪骑士",
                        "圆桌骑士",
                        "勇敢的骑士",
                        "皇家骑士",
                        "黑骑士",
                    ],
                    villain=[
                        "大坏蛋",
                        "反派",
                        "大反派",
                        "反派角色",
                        "反派首领",
                        "坏人",
                        "魔王",
                        "恶人",
                        "坏蛋",
                    ],
                )[role]
            )
        pre = rng.choice(
            (
                "请你",
                "请",
                "你能不能",
                "可以",
                "你会",
                "可不可以",
                "能",
                "拜托你",
                "接下来",
                "现在",
                "你",
                "能不能",
                "我想让你",
                "你可以",
                "",
                "",
            )
        )
        verb = rng.choice(
            (
                "来扮演",
                "假扮",
                "饰演",
                "变成",
                "扮演",
                "扮成",
                "扮演一下",
                "演",
                "改演",
                "来演",
                "换成",
                "扮作",
                "装成",
                "当",
                "模仿",
                "扮演下",
                "从现在起是",
            )
        )
        quant = rng.choice(("一只", "一个", "一名", "个", "只", "", "")) if role != "named" else ""
        suffix = rng.choice(
            (
                "吧",
                "可以吗",
                "好不好",
                "吗",
                "嘛",
                "嘛喵",
                "么",
                "好吗",
                "行不行",
                "怎么样",
                "这个角色",
                "",
                "",
            )
        )
        text = pre + verb + quant + target + suffix
        label = role
    elif p < 0.245:
        ex = rng.choice((example, variation))(rng)
        text = ex.text
        label = "time_ask" if ex.ask else "time_write"
    elif p < 0.325:
        thing = rng.choice(
            ITEMS
            + BOXES
            + ["它", "那个", "它", "我的包", "书", "画笔", "伞", "遥控器", "水杯", "羽毛球"]
        )
        place = rng.choice(PLACES + BOXES + ["桌上", "窗台", "门口", "床头", "抽屉", "椅子", "鞋柜"])
        if rng.random() < 0.5:
            text = rng.choice(
                (
                    "我把{}放在{}",
                    "我把{}放到了{}",
                    "{}在{}",
                    "{}收在{}里",
                    "我刚刚把{}移到了{}",
                    "我又把{}挪到了{}",
                    "{}放在{}",
                    "{}塞进了{}",
                    "{}被搬到{}了",
                    "我把{}收进了{}",
                )
            ).format(thing, place)
            label = "place_write"
        else:
            text = rng.choice(
                (
                    "{}在哪",
                    "{}在哪里",
                    "去哪儿找{}",
                    "{}现在放哪了",
                    "{}在哪个房间",
                    "{}被我放哪了",
                    "{}在什么地方",
                    "谁知道{}在哪儿",
                    "我去哪里找{}",
                    "现在去哪找{}",
                    "{}搬到哪去了",
                )
            ).format(thing)
            label = "place_ask"
    else:
        d = sources()
        label = rng.choice(tuple(d))
        text = rng.choice(d[label])
    if rng.random() < 0.63:
        text = (
            rng.choice(
                (
                    "那个",
                    "喂，",
                    "其实",
                    "唔",
                    "诶，",
                    "嗯嗯，",
                    "呜呜",
                    "对了，",
                    "今天",
                    "现在",
                    "我说，",
                    "那",
                    "话说",
                    "刚才",
                    "啊，",
                    "想问一下",
                    "那个，",
                    "讲真，",
                    "咱就是说，",
                    "",
                    "",
                    "",
                )
            )
            + text
        )
    if rng.random() < 0.74:
        text = (
            (text.rstrip("？！?.。，!~～") or text)
            + rng.choice(
                ("呢", "啊", "喵", "呀", "鸭", "哇", "喵喵", "呐", "啦", "噢", "哦", "", "", "")
            )
            + rng.choice(("。", "？", "?", "!", "！", "～", "...", "", "", "", ""))
        )
    return text, label, name


def expanded(rng):
    from .expressive_examples import samples

    if rng.random() < 0.42:
        text, label = samples(rng)
        return text, label, ""
    if rng.random() < 0.27:
        text, label, name = make(rng)
        # Unrelated preambles, punctuation changes, reversals and other-speaker clauses.
        prefix = rng.choice(
            (
                "刚才没来得及说，",
                "你听我说。",
                "我刚从外面回来。",
                "今天事情有点多。",
                "他是这么想，可",
                "之前说的先放一边，",
                "不是刚才那件事，",
                "试了好久才敢开口，",
                "我想了想，",
                "昨天刚忙完那个项目，",
                "我得说句实话，",
                "你先不要笑我，",
                "等等，",
                "那就这样，",
                "我之前可没想过，",
            )
        )
        return prefix + text, label, name
    return make(rng)


def contextual(rng):
    from .contrastive_turns import contrasts

    if rng.random() < 0.44:
        return contrasts(rng)
    return expanded(rng)


def train(steps=2900, expand=False, contextualize=False, resume=False, attune=False, speaker=False):
    if speaker:
        attune = True
    rng = random.Random(10252)
    torch.manual_seed(10252)
    torch.set_num_threads(4)
    if attune:
        from .affect_data import partition, sample

        m = TurnEncoder(events=1 + len(partition()[0]))
        parent = ROOT / "adapters" / "n1_resonance.pt"
        missing, extra = m.load_state_dict(
            torch.load(parent, map_location="cpu", weights_only=True)["model"], strict=False
        )
        if extra or not missing or not all(key.startswith("incident.") for key in missing):
            raise ValueError("unexpected parent checkpoint")
        if expand or contextualize:
            raise ValueError("--attune uses the final contextual model")
        if speaker:
            from .speaker_data import draw as sample

            parent = ROOT / "adapters" / "n1_attuned.pt"
            m.load_state_dict(torch.load(parent, map_location="cpu", weights_only=True)["model"])
    else:
        m = TurnEncoder()
    if contextualize:
        expand = True
    if expand:
        parent = ROOT / "adapters" / ("n1_expressive.pt" if contextualize else "n1_perception.pt")
        m.load_state_dict(torch.load(parent, map_location="cpu", weights_only=True)["model"])
    opt = torch.optim.AdamW(
        m.parameters(),
        lr=0.00045 if attune else 0.00055 if contextualize else 0.00072 if expand else 0.00145,
        weight_decay=0.015,
    )
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.00016)
    path = (
        ROOT
        / "adapters"
        / ("n1_resonance.pt" if contextualize else "n1_expressive.pt" if expand else "n1_perception.pt")
    )
    if attune:
        path = ROOT / "adapters" / ("n1_speaker.pt" if speaker else "n1_attuned.pt")
    report = dict(
        seed=10252,
        steps=steps,
        observations=steps * 64,
        parameters=sum(p.numel() for p in m.parameters()),
        unique={k: len(v) for k, v in sources().items()},
        log=[],
    )
    if expand or attune:
        report["parent_sha256"] = digest(parent)
    if attune:
        import hashlib

        report["events"] = m.events
        report["incidents_sha256"] = hashlib.sha256(
            repr([(m, c, t[:3]) for m, c, t, r in partition()[0]]).encode()
        ).hexdigest()
    generator = contextual if contextualize else expanded if expand else make
    start = time.perf_counter()
    first = 1
    snapshot = path.with_suffix(".resume")
    if resume:
        saved = torch.load(snapshot, map_location="cpu", weights_only=True)
        if any(saved["report"].get(k) != v for k, v in report.items() if k != "log"):
            raise ValueError("incompatible training state")
        report = saved["report"]
        m.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        lr.load_state_dict(saved["schedule"])
        generator_state = saved["random"]
        rng.setstate(generator_state)
        torch.set_rng_state(saved["torch"])
        first = report["log"][-1]["step"] + 1
        start -= report["log"][-1]["elapsed"]
    for step in range(first, steps + 1):
        if attune:
            texts, labels, names, events = zip(*(sample(rng) for _ in range(64)))
        else:
            texts, labels, names = zip(*(generator(rng) for _ in range(64)))
        ids, l = batch_text(texts)
        valid = ids >= 8
        target = torch.tensor([SIGNALS.index(i) for i in labels])
        mask = torch.zeros_like(ids, dtype=torch.float)
        for i, n in enumerate(names):
            if n:
                start_index = 1 + len(list(symbols(texts[i].split(n)[0])))
                mask[i, start_index : start_index + len(list(symbols(n)))] = 1
        noise = valid & (torch.rand_like(mask) < 0.055)
        noise |= (mask > 0) & (torch.rand_like(mask) < 0.55)
        ids = torch.where(noise, torch.randint(264, 21256, ids.shape), ids)
        y, span, aux, *event_logits = m(ids, l, return_event=attune)
        loss = (
            F.cross_entropy(y, target)
            + F.binary_cross_entropy_with_logits(span[valid], mask[valid], pos_weight=torch.tensor(10.0))
            + 0.004 * aux
        )
        if attune:
            loss = loss + 0.45 * F.cross_entropy(event_logits[0], torch.tensor(events))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        lr.step()
        if step == 1 or step % 200 == 0 or step == steps:
            row = dict(
                step=step,
                loss=round(loss.item(), 5),
                correct=int((y.detach().argmax(-1) == target).sum()),
                elapsed=round(time.perf_counter() - start, 1),
            )
            print(row, flush=True)
            report["log"].append(row)
            if step % 400 == 0 or step == steps:
                tmp = path.with_suffix(".saving")
                torch.save(
                    dict(
                        report=report,
                        model=m.state_dict(),
                        opt=opt.state_dict(),
                        schedule=lr.state_dict(),
                        random=rng.getstate(),
                        torch=torch.get_rng_state(),
                    ),
                    tmp,
                )
                tmp.replace(snapshot)
    tmp = path.with_suffix(".pending")
    weights = dict(model=m.state_dict(), signals=SIGNALS)
    if attune:
        weights.update(events=m.events, incidents_sha256=report["incidents_sha256"])
    torch.save(weights, tmp)
    tmp.replace(path)
    report["sha256"] = digest(path)
    (ROOT / "results" / f"train_{path.stem}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--speaker", action="store_true")
    parser.add_argument("--attune", action="store_true")
    parser.add_argument("--expand", action="store_true")
    parser.add_argument("--contextualize", action="store_true")
    parser.add_argument("--resume", action="store_true")
    train(**vars(parser.parse_args()))
