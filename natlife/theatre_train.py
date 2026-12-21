"""Separate performance direction and voice training. The runtime loads only neural weights."""

import argparse
import json
import time
from random import Random

import torch
from torch.nn import functional as F

from . import theatre_data as data
from .concept_train import ROOT
from .continual import digest
from .dialogue_state import MAX_NAME, MOODS, ROLES
from .dialogue_voice import BOS, EOS, VARIANTS, DialogueVoice
from .theatre_model import DIRECTIONS, SceneEncoder
from .timeline import batch_text, symbols
from .turn_perception import contextual


def directing(rng):
    label = rng.choice(DIRECTIONS[1:])
    c = rng.choice
    persona = {
        "enter_cat": "小猫 猫咪 猫猫 猫娘 小猫咪 爱晒太阳的猫 会说话的猫 一只流浪猫 小橘猫 家里的小猫 奶猫 只猫 猫 小奶猫 猫爬架上的小猫",
        "enter_knight": "骑士 圣骑士 城堡里的骑士 圆桌骑士 护送我的骑士 骑士大人 年轻的骑士 巡逻的骑士 勇敢的骑士 一名骑士 骑马的骑士 守城骑士 游侠骑士",
        "enter_villain": "反派 恶人 大反派 反派头子 大魔王 野心家 坏蛋 幕后黑手 坏人 反派角色 这出戏的反派 最后登场的恶棍 魔王 大坏蛋 反派人物 故事里的坏人",
    }
    intro = c(
        (
            "",
            "今天",
            "这次",
            "现在",
            "接下来",
            "能不能",
            "换个剧本，",
            "来玩角色扮演。",
            "换个角色，",
            "演个故事，",
            "假设这是舞台，",
            "玩个游戏，",
            "咱们来即兴表演，",
            "从现在起",
        )
    )
    closing = c(
        (
            "",
            "吧",
            "行吗",
            "。",
            "！",
            "一下",
            "，可以吗",
            "好吗？",
            "，别出戏",
            "嘛",
            "，我演另一个人",
            "怎么样",
            "，我当旁白",
            "，可以开演了",
        )
    )
    order = c(
        (
            "请你演",
            "你演",
            "你来演",
            "你当",
            "请扮演",
            "你扮演",
            "你现在是",
            "你就是",
            "你来当",
            "麻烦你饰演",
            "你的角色是",
            "假装你是",
            "来做",
            "换你演",
            "能扮演",
            "可以扮演",
            "你改成",
            "来客串",
            "让你扮演",
            "要不你扮",
        )
    )
    if label in persona:
        modifier = c(
            (
                "",
                "",
                "那个",
                "一位",
                "故事里的",
                "那个爱喝茶的",
                "藏着秘密的",
                "穿着披风的",
                "会说话的",
                "神秘的",
                "爱捉弄人的",
                "爱冒险的",
                "神出鬼没的",
                "有点傲娇的",
            )
        )
        text = intro + order + modifier + c(persona[label].split()) + closing
        return text, label, ""
    if label == "exit":
        text = c(
            (
                "停演",
                "不扮了",
                "回到正常聊天",
                "恢复原来的身份",
                "这个角色就到这里",
                "结束扮演",
                "这出戏结束了",
                "退回普通模式",
                "退出这个角色",
                "你不用再演了",
                "好啦别演了",
                "不做角色扮演了",
                "咱不演了",
                "把角色放下",
                "不当猫了",
                "退场一下",
                "先别演了",
                "跳出剧情",
                "回到你自己",
                "别用这个身份了",
                "先收一下戏",
                "切回原来的你",
                "结束故事",
                "出戏吧",
                "现在结束角色扮演",
                "不演骑士了",
                "不用再当坏人了",
            )
        )
        return (
            c(("", "先这样，", "咔！", "好，", "行吧，", "好啦，", "算了，", "谢谢，"))
            + text
            + c(("", "。", "，先聊正事", "，我有个问题", "吧", "，我改主意了")),
            label,
            "",
        )
    if label == "stay":
        return (
            c(
                (
                    "我没让你退场",
                    "不许跳出角色",
                    "谁让你结束扮演了",
                    "别变回去",
                    "你继续扮演",
                    "接着刚才的身份",
                    "别切回去",
                    "我没叫你停止",
                    "还在戏里呢",
                    "不要出戏",
                    "没让你回去",
                    "继续表演",
                    "别老自我介绍",
                    "维持原角色",
                    "咱们继续演",
                    "刚才那只是台词",
                    "不要退出角色",
                    "还没演完呢",
                    "我刚才说的停是台词",
                    "他在喊停，你接着演",
                    "刚才那句别演了是剧本里写的",
                )
            )
            + closing,
            label,
            "",
        )
    name = "".join(
        rng.choices(
            "池林苏陆秦朱庄韩双苗紫朵叶月风兰晚花冉熙森槐心洛桥羽声瑶岚小宁檀真雨菲辰晓澄可影白安星银鹿松辞初冬北染雪晴河清向凝温秋凌空千涵璃香明桥梨音",
            k=c((2, 2, 3, 3, 4)),
        )
    )
    job = c(
        (
            "船长",
            "画家",
            "掌柜",
            "旅人",
            "预言家",
            "老师",
            "侦探",
            "小提琴手",
            "花商",
            "魔法师",
            "医生",
            "女王",
            "馆主",
            "作家",
            "店员",
            "小精灵",
            "歌手",
        )
    )
    text = (
        intro
        + order
        + c(
            (
                name,
                job + name,
                job + "，名字叫" + name,
                "一个叫" + name + "的" + job,
                "名叫" + name + "的" + job,
                "叫" + name + "的" + job,
                job + "，你叫" + name,
            )
        )
        + closing
    )
    return text, label, name


def line(rng, varied=False):
    p = rng.random()
    if p < (0.18 if varied else 0.27):
        return directing(rng)
    if p < (0.28 if varied else 0.43):
        while True:
            text, label, _ = contextual(rng)
            if (
                label
                not in (
                    "cat",
                    "knight",
                    "villain",
                    "named",
                    "role_exit",
                    "role_keep",
                    "role_talk",
                    "affection",
                    "greet",
                    "identity",
                    "surprise",
                    "sad",
                    "happy",
                    "angry",
                    "lonely",
                    "anxious",
                )
                and len(list(symbols(text))) < 90
            ):
                return text, "plain", ""
    sample = data.sample(rng)
    phrase, partner = sample.utterance, sample.partner
    if varied and rng.random() < 0.75:
        from .theatre_variation import expand

        phrase, partner = expand(rng, sample.scene)
    if rng.random() < 0.48:
        phrase = (
            rng.choice(
                (
                    "你呀，",
                    "猫猫，",
                    "骑士大人，",
                    "小家伙，",
                    "朋友，",
                    "我说，",
                    "嘿，",
                    "喂！",
                    "对了，",
                    "那我问问你，",
                    "主人公，",
                    "报告长官，",
                    "魔王大人，",
                    "反派先生，",
                    "我刚才说，",
                    "这位朋友，",
                    "嗯，",
                    "你先听我说，",
                )
            )
            + phrase
        )
    if rng.random() < 0.44:
        phrase += rng.choice(
            (
                "呢",
                "呀",
                "吧",
                "。",
                "！",
                "诶",
                "啊",
                "嘛",
                "哦",
                "~",
                "喵",
                "来着",
                "好吗",
                "可以吗",
                "，你听清了吗",
                "，快点告诉我",
                "，然后呢",
            )
        )
    return phrase, sample.scene, partner


def train_sense(steps, rng, varied=False):
    net = SceneEncoder(data.SCENES)
    parent = ROOT / "adapters" / "n1_attentive.pt"
    state = torch.load(parent, weights_only=True, map_location="cpu")["model"]
    keys = net.state_dict()
    net.load_state_dict(
        {
            k: v
            for k, v in state.items()
            if k in keys and keys[k].shape == v.shape and not k.startswith(("name.", "label.3."))
        },
        strict=False,
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.00085, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.0001)
    start = time.monotonic()
    report = dict(
        parent=digest(parent), steps=steps, parameters=sum(p.numel() for p in net.parameters()), log=[]
    )
    for i in range(1, steps + 1):
        rows = [line(rng, varied) for _ in range(40)]
        ids, lengths = batch_text([x[0] for x in rows])
        mask = ids >= 8
        if int(lengths.max()) > 96:
            raise ValueError("scene prompt too long")
        target = torch.zeros_like(ids, dtype=torch.float)
        for j, (text, _, entity) in enumerate(rows):
            if not entity:
                continue
            pos = 1 + len(list(symbols(text[: text.rindex(entity)])))
            size = len(list(symbols(entity)))
            if size > MAX_NAME:
                raise ValueError(entity)
            target[j, pos : pos + size] = 1
        labels = torch.tensor([net.kinds.index(x[1]) for x in rows])
        ids.masked_fill_(mask & (torch.rand(ids.shape) < (0.078 if varied else 0.039)), 3)
        if varied:
            mask = ids >= 8
        logits, span, aux = net(ids, lengths)
        ce = F.cross_entropy(logits, labels, label_smoothing=0.065 if varied else 0.0)
        point = F.binary_cross_entropy_with_logits(
            span[mask], target[mask], pos_weight=span.new_tensor(3.0)
        )
        loss = ce + 0.83 * point + 0.003 * aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if i == 1 or i % 250 == 0 or i == steps:
            row = dict(
                step=i,
                loss=round(float(loss.detach()), 6),
                intent=int((logits.argmax(1) == labels).sum()),
                exact_span=int(((span > 0) == target.bool()).all(-1).sum()),
                elapsed=round(time.monotonic() - start, 1),
            )
            print(row, flush=True)
            report["log"].append(row)
    return report, dict(model=net.state_dict(), directions=DIRECTIONS, scenes=data.SCENES)


def train_voice(steps, rng, corpus=data, roles=data.ROLES, width=192):
    styles = tuple(corpus.SCENES)
    texts = [
        (styles.index(scene), ROLES.index(role), j, text)
        for scene in styles
        for role in roles
        for j, text in enumerate(corpus.variants_for(role, scene))
    ]
    alphabet = [0, 0, EOS] + sorted({c for *_, text in texts for c in symbols(text.replace("#", ""))})
    vocab = {v: i for i, v in enumerate(alphabet)}
    net = DialogueVoice(alphabet, width, styles=styles)
    rows = []
    seqs = []
    groups = []
    needs = []
    for scene in styles:
        values = {"#" in w for r in roles for w in corpus.variants_for(r, scene)}
        if len(values) != 1:
            raise ValueError(scene)
        needs.append(values.pop())
    for scene, role, v, text in texts:
        indices = []
        for size in range(1, MAX_NAME + 1) if "#" in text else (0,):
            seq = [BOS]
            for code in symbols(text):
                if code == ord("#") + 8:
                    seq.extend(range(len(alphabet), len(alphabet) + size))
                else:
                    seq.append(vocab[code])
            indices.append(len(rows))
            rows.append((scene, role, v, size))
            seqs.append(torch.tensor([*seq, EOS]))
        groups.append(indices)
    y = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True)
    features = torch.tensor(rows)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0035, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.00022)
    start = time.monotonic()
    report = dict(
        steps=steps, parameters=sum(p.numel() for p in net.parameters()), utterances=len(texts), log=[]
    )
    for i in range(1, steps + 1):
        chosen = [rng.choice(rng.choice(groups)) for _ in range(32)]
        a, b, c, size = features[chosen].unbind(-1)
        target = y[chosen]

        def one(x, n):
            return F.one_hot(x, n).float()

        condition = net.condition(
            one(a, len(styles)),
            one(b, len(ROLES)),
            torch.zeros(len(a), len(MOODS)),
            one(c, VARIANTS),
            (torch.arange(MAX_NAME)[None] < size[:, None]).float(),
        )
        scores, _ = net(condition, target[:, :-1])
        loss = F.cross_entropy(scores.transpose(1, 2), target[:, 1:], ignore_index=0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if i == 1 or i % 250 == 0 or i == steps:
            correct = ((scores.argmax(-1) == target[:, 1:]) | (target[:, 1:] == 0)).all(1)
            row = dict(
                step=i,
                loss=round(float(loss.detach()), 5),
                exact=int(correct.sum()),
                elapsed=round(time.monotonic() - start, 1),
            )
            print(row, flush=True)
            report["log"].append(row)
    return report, dict(
        alphabet=alphabet,
        width=width,
        model=net.state_dict(),
        roles=ROLES,
        scenes=styles,
        needs_word=tuple(needs),
    )


def train(voice, varied=False):
    seed = 61421
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    rng = Random(seed)
    name = "n1_actor" if voice else ("n1_perform" if varied else "n1_stage")
    report, data_dict = (
        train_voice(6300, rng) if voice else train_sense(5200 if varied else 3800, rng, varied)
    )
    if varied:
        report["varied"] = digest(ROOT / "theatre_variation.py")
    path = ROOT / "adapters" / (name + ".pt")
    tmp = path.with_suffix(".next")
    torch.save(data_dict, tmp)
    tmp.replace(path)
    report.update(seed=seed, sha256=digest(path), data=digest(ROOT / "theatre_data.py"))
    (ROOT / "results" / ("train_" + name + ".json")).write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--voice", action="store_true")
    group.add_argument("--varied", action="store_true")
    train(**vars(ap.parse_args()))
