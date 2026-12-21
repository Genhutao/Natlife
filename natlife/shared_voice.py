"""Training-only targets for regular conversations and grounded, uninterrupted little tales."""

import json
import sys
from random import Random

import torch

from .concept_train import ROOT
from .continual import digest
from .dialogue_state import ROLES
from .theatre_train import train_voice

OPEN = {
    "give": "要是能隔着屏幕递东西就好了。你要找的是#吗？|你需要#。我没法直接递给你，想一起想想放哪儿了吗？|隔着屏幕我递不过去，但我听见你要#了。|要拿#对吧？我够不到那边的东西。",
    "hold": "先记下你交给我的#。想确认时可以再问我。|把#托付给我啦？我会记着这件事。|我会记着你交代的#。|#，记下来了。在这里我能帮你记住这个约定。",
    "gift": "谢谢你送的#，我很喜欢这份心意。|没想到会收到#。谢谢你想到我。|给我的#？这份心意我收下了。|谢谢你，#我会好好记住的。",
    "lost": "#不见了？先别急。|找不到#了呀。一起捋捋刚才的事吧。|别慌，咱们一块儿回想一下#。|你说#找不到了，我陪你想办法。",
    "destination": "那咱们就把#定为目的地。|#听起来不错。|好，先记下咱们说的地方，#。|去#呀，听起来你想出门走走。",
    "rendezvous": "好，我记下见面地点是#。|咱们约的是#，我记住了。|在#碰头，是这么打算的吧？|#，咱们说的就是这里。",
    "food": "要说#，我没法亲口尝，但愿意听听你怎么形容它。|#啊。你一说，我就想听你聊聊味道。|谢谢你惦记我。#就留给你慢慢享用啦。|我尝不到，不过可以陪你边吃#边聊。",
    "wait": "好，那咱们等等#。|等#的工夫，我在这里陪你。|咱们先等#，不着急。|没问题，那就等#。",
    "call": "你想喊#过来？我只能在这里陪你商量怎么开口。|我没法联系#。要不要一起想想怎么叫人？|要不要发条简短的消息给#？|我联系不到#，不过我可以帮你想一句开场白。",
    "relay": "谢谢你捎话，也替我向#问好吧。|收到啦！代我和#说声好。|很高兴听到#的问候，也祝你们今天愉快。|谢谢你，也向#问声好。",
}
STORY = {
    "story": "有一天，邮差收到了一封写给#的信，可地址那一栏画着一朵云。|城里最后一家小书店打烊了。就在这时，#从书页里跑了出来。|夜里，孩子把#的名字写在窗上，想着要是能见一面就好了。|有个小岛每天都会少一件东西。今天消失的是#。",
    "wonder": "邮差走了整整一天。黄昏时，云朵终于落下来，变成了#门前的一滩水。|#第一次走上街。每踩过一块石板，脚下就多出一行字。|第二天窗上多了一行小字，落款正是#。上面写着，今晚别关窗。|岛上的人四处找#，却听见海底有人在开一场热热闹闹的集市。",
    "ending": "信上只有一句，雨季到了，记得带伞。#笑了，撑开伞，邀邮差一起回家。|等#走回书店，一条街的故事正好写满一本书。天亮时，它已经摆在了橱窗里。|那晚风把窗帘轻轻掀开，#就在窗外。孩子把枕头往旁边挪了挪，腾出一半月光。|原来潮水只是把东西借去摆摊。退潮时，#回来了，身边还多了一枚小贝壳。",
}
VOICE = {
    (
        "cat",
        "story",
    ): "喵，我在一封信上看见了#的名字。邮差说，地址栏只有一朵云。|（竖起耳朵）书店刚关门，#就从一本书里蹦了出来。|我看见一个孩子把#的名字写在窗上，悄悄许了个见面的愿望。|小岛上的东西每天都少一件。今天#不见了，连我的鼻子都闻不到，喵。",
    (
        "knight",
        "story",
    ): "旅伴，听我讲个邮差的故事。他要去给#送信，地址是一朵云。|巡夜时，书店里掉下一本书。#从书页里跳了出来。|城堡里有个孩子，睡前把#的名字写在窗上，想见它一面。|我奉命去一座每天都丢东西的小岛。那天清晨，#消失了。",
    (
        "villain",
        "story",
    ): "那封写给#的信是我寄的。我故意给邮差出了道难题，地址只画了一朵云。|我锁上了书店的门。谁知#从书页里一跃而出，溜到了街上。|我曾在窗上写下#的名字。那时候我还是个孩子，只想见它一面。|岛上每天都丢东西。今天连#也消失了。先说好，这回跟我没关系。",
}
SCENES = tuple((*OPEN, *STORY))


def variants_for(role, scene):
    lines = VOICE.get((role, scene), STORY.get(scene, OPEN.get(scene)))
    return tuple(lines.split("|"))


def train():
    seed = 32783
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    stats, ck = train_voice(6600, Random(seed), sys.modules[__name__], ROLES, 176)
    path = ROOT / "adapters/n1_shared_voice.pt"
    torch.save(ck, path)
    stats.update(seed=seed, sha256=digest(path), corpus=digest(ROOT / "shared_voice.py"))
    (ROOT / "results/train_n1_shared_voice.json").write_text(
        json.dumps(stats, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    train()
