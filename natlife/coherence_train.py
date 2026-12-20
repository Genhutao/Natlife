"""Learn how much the conversational and situated experts contribute under conflicting evidence."""

import json
import math
import random
import time
from collections import Counter

import torch
from torch.nn import functional as F

from .affect_data import INDIRECT, causes, partition, sample
from .coherence import Coherence
from .concept_train import ROOT
from .continual import digest
from .contrastive_turns import MOOD_CUES, phrase
from .dialogue_state import MOODS, SIGNALS
from .timeline import batch_text, symbols
from .turn_perception import contextual


def lexical_statistics(m):
    training = partition()[0]
    support = []
    for label, event, forms, answers in training:
        seqs = [list(symbols(s)) for s in [event, *forms[:3]]]
        chars = Counter(i for seq in seqs for i in set(seq))
        pairs = Counter((i * 131 + j) % 16384 for seq in seqs for i, j in zip(seq, seq[1:]))
        support.append((chars, pairs, set(seqs[0])))
    total = Counter(k for row in support for k in row[0])
    common = Counter(k for row in support for k in row[1])
    for j, (chars, pairs, core) in enumerate(support):
        m.calibration.tone[SIGNALS.index(training[j][0]), j] = 1.0
        for k, count in chars.items():
            specificity = math.log((len(training) + 1) / (total[k] + 1)) / math.log(len(training))
            m.evidence[k, j] = specificity * (0.3 + 0.12 * count + 0.4 * (k in core))
            m.evidence[k, j + len(training)] = specificity * int(count > 1)
        for k, count in pairs.items():
            m.phrase[k, j] = min(1.0, count / 2.0) / math.sqrt(common[k])


SPEAKER = (
    "我听同事说",
    "小区的小孩跟我讲",
    "她在群里提了一嘴",
    "来问我意见的朋友说",
    "他说",
    "我看见她发了条消息",
    "是别人告诉我",
    "我读到一句台词",
    "昨天他跟我说",
    "阿齐刚才说",
    "我听他说",
    "她写道",
    "有人说",
    "群里有人说",
)
EXTRA = {
    "lonely": "手机里连个能说话的都找不到|餐桌上只有我的碗和筷子|不想一个人过节|突然好想找个人一起去|要是有人能和我一起就好了|和大家说不上话|好久没有人一起散步了|突然觉得身边很冷清|就我形单影只的|想找个能陪我吃饭的人",
    "sad": "我哭了好久|眼睛酸得难受|我舍不得|心里觉得空了一块|一整天都闷闷不乐|实在没忍住哭了|有些遗憾|让我难过了好几天|心里酸酸的|想起这事就想哭|忍不住掉眼泪了|越想越委屈|刚才差一点儿哭出来",
    "angry": "凭什么要我买单|这么欺负人真是够了|我忍不了|火一下上来了|我挺冒火的|烦透了|真是越想越气|他们这样做对我不公平|也太欺负人了|气都不打一处来|我有点恼|他怎么能这样对我",
    "anxious": "要是又失败了怎么办|心跳快得不行|我紧张得说不出话|有点上不来气|要是出了问题可咋办|我担心来不及|真害怕我做不到|担心得吃不下饭|越来越心慌了|我怕自己做不好|怕又搞砸了",
    "happy": "我要开心一整天了|我都乐坏了|看得我心里暖暖的|感觉像中了彩票一样|真的太幸运了|我忍不住一直在笑|我乐得蹦起来|笑得我脸都酸了|我心里特别甜|激动得想发朋友圈",
    "relieved": "真是松了好大一口气|我也能把心放回去了|现在终于能睡着了|还好之前担心的事情没发生|整个人都放松了|好歹能歇会儿了|总算不用再为这件事操心了|真好终于扛过来了|这下好了我可不紧张了|我终于能踏实了",
}
INCIDENTS = (
    "音乐节结束",
    "刚到新办公室",
    "我们一家搬家",
    "训练的时候摔了一跤",
    "我换了把吉他",
    "社团招新结束",
    "手机的屏碎了",
    "老师说要重新分组",
    "打了三个小时比赛",
    "我刚拿到成绩单",
    "去见了老同学",
    "不准备继续练琴了",
    "之前的房子卖了",
    "明天就要开始第一次彩排",
    "妈妈这周要来这边",
    "那个账号停用了",
    "他刚刚给我回了消息",
    "第一天到学校",
    "我换了个新环境",
    "今天是最后一天上班",
    "等了两天事情有结果了",
    "他们出了新通知",
    "租了间房子",
)


def draw(rng):
    p = rng.random()
    if p < 0.27:
        return (*contextual(rng), 0)
    if p < 0.60:
        return sample(rng)
    rows = partition()[0]
    k, event, phrases, _ = rng.choice(rows)
    if p < 0.70:
        text = rng.choice((event, rng.choice(phrases[:3]), rng.choice(INCIDENTS)))
        return (
            rng.choice(SPEAKER) + rng.choice(("，", "：“", "")) + text + rng.choice(("", "。", "”")),
            "other",
            "",
            0,
        )
    if p < 0.77:
        return (
            rng.choice(
                (
                    "你改扮",
                    "咱们接着演",
                    "改演",
                    "换个角色，来演",
                    "先不提这个了，现在扮演",
                    "改成扮演",
                    "接下来你是",
                    "来演一下",
                )
            )
            + (
                name := "".join(
                    rng.choices(
                        "岩西浅江墨白琉叶云澈玉柔风青温宁之尘夏沈春沐凝阳岚瑶雪宁诗林季蓝衣灵钟月川小",
                        k=rng.randint(2, 4),
                    )
                )
            )
            + rng.choice(("", "吧", "呀", "好吗", "呗", "。")),
            "named",
            name,
            0,
        )
    if p < 0.84:
        words = rng.choice(
            (
                "现在我心情缓过来了",
                "刚才还有点心慌，现在好很多了",
                "我好多啦",
                "好多了呀",
                "我感觉好多了",
                "已经缓过来啦",
                "好了好多",
                "现在已经好受多了",
                "这会儿好多了",
                "心情好多了",
                "已经没事了",
                "已经好些了呀",
                "已经好很多了",
            )
        )
        return rng.choice(("", "我", "谢谢你，", "刚才难受，", "放心吧，")) + words, "relieved", "", 0
    label = rng.choice(MOODS[1:])
    feeling = phrase(rng, rng.choice((EXTRA, MOOD_CUES, INDIRECT))[label])
    if rng.random() < 0.80:
        event = rng.choice(INCIDENTS)
    contrast = rng.choice([x for x in MOODS[1:] if x != label])
    old = phrase(rng, MOOD_CUES[contrast])
    text = rng.choice(
        (
            event + "，" + feeling,
            feeling + "。" + event,
            "我不是" + old + "，其实" + feeling + "。" + event,
            event + "。本来" + old + "，但现在" + feeling,
            feeling,
            "说实话，" + event + "。我" + feeling,
        )
    )
    return text, label, "", causes().get((label, event), 0) if event in text else 0


def stream(rng):
    return draw(rng)[:3]


def tune_stream(rng):
    from .speaker_data import draw as detailed

    return detailed(rng)[:3]


def train(n=38400, steps=2400, attentive=False):
    torch.set_num_threads(3)
    torch.manual_seed(7123)
    rng = random.Random(7123)
    base = ROOT / "adapters"
    before = base / "n1_resonance.pt"
    after = base / ("n1_speaker.pt" if attentive else "n1_attuned.pt")
    generator = draw
    if attentive:
        from .speaker_data import draw as generator
    tuned = torch.load(after, map_location="cpu", weights_only=True)
    m = Coherence(tuned["events"])
    m.general.load_state_dict(torch.load(before, map_location="cpu", weights_only=True)["model"])
    m.personal.load_state_dict(tuned["model"])
    m.eval()
    lexical_statistics(m)
    obs = []
    labels = []
    targets = []
    start = time.perf_counter()
    with torch.no_grad():
        for i in range(0, n, 96):
            sentences, classes, _, events = zip(*(generator(rng) for _ in range(min(n - i, 96))))
            obs.append(m.observe(*batch_text(sentences))[0])
            labels.extend(SIGNALS.index(s) for s in classes)
            targets.extend(events)
            if i % 9600 == 0:
                print("encoded", i, flush=True)
        features = tuple(torch.cat(entries) for entries in zip(*obs))
        del obs
        y = torch.tensor(labels)
        e = torch.tensor(targets)
    m.calibration.train()
    opt = torch.optim.AdamW(m.calibration.parameters(), lr=0.005)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.0004)
    report = dict(
        observations=n,
        steps=steps,
        seed=7123,
        parents={k.stem: digest(k) for k in (before, after)},
        parameters=sum(p.numel() for p in m.parameters()),
        trainable=sum(p.numel() for p in m.calibration.parameters()),
        lexical_weights=m.evidence.numel() + m.phrase.numel(),
        log=[],
    )
    for step in range(1, steps + 1):
        indices = torch.randint(len(y), (96,))
        chosen = [x[indices] for x in features]
        # Requiring independent support discourages overconfidence in incident logits.
        chosen[3] = chosen[3] * torch.empty(96, 1, 1).uniform_(0.50, 1.14)
        if step % 3 == 0:
            chosen[2] = chosen[2] * 0.3
        logits, events, mix = m.calibration(*chosen)
        loss = F.cross_entropy(logits, y[indices]) + 0.55 * F.cross_entropy(events, e[indices])
        if attentive:
            # L2 keeps a shift in class priors from dominating an unfamiliar conversation.
            correction = logits - (mix * chosen[1] + (1 - mix) * chosen[0])
            loss = loss + 0.10 * correction.square().mean() + 0.018 * (mix - 0.4).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.calibration.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        lr.step()
        if step == 1 or step % 300 == 0 or step == steps:
            row = dict(
                step=step,
                loss=round(float(loss.detach()), 5),
                correct=int((logits.detach().argmax(1) == y[indices]).sum()),
                events=int((events.detach().argmax(1) == e[indices]).sum()),
                mix=round(float(mix.detach().mean()), 5),
                elapsed=round(time.perf_counter() - start, 1),
            )
            report["log"].append(row)
            print(row, flush=True)
    out = base / ("n1_attentive.pt" if attentive else "n1_coherence.pt")
    temp = out.with_suffix(".pending")
    torch.save(
        dict(
            model=m.state_dict(),
            signals=SIGNALS,
            events=m.events,
            incidents_sha256=tuned["incidents_sha256"],
        ),
        temp,
    )
    temp.replace(out)
    report["sha256"] = digest(out)
    (ROOT / "results" / ("train_" + out.stem + ".json")).write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--attentive", action="store_true")
    train(**vars(parser.parse_args()))
