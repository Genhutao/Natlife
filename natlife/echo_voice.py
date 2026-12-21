"""Training-only descriptions for remembered affect and model state, with multiple phrasings."""

import json
import sys
from random import Random

import torch

from .concept_train import ROOT
from .continual import digest
from .dialogue_state import ROLES
from .theatre_train import train_voice

LINES = {
    "forgot": "我没记清你当时的心情。能给我一点线索吗？|那次的感受我没有把握，能提醒我一句吗？|我想不起来了。你愿意再说一次吗？|我没有足够的线索判断那时你的心情。",
    "lost_role": "之前的角色我记不清了，能提示一下吗？|我没想起上次演的是谁。|那次的扮演我没有记准。|我这边没有把握说出之前的角色。",
    "role": "我当时扮演的是#。|前面我演过#。|上次的角色是#。|刚才那个角色叫#。",
    "lonely": "我记得你当时有点孤单，想有人陪着。|你之前说过有些孤独。|那时你好像很想找个人说说话。|我记得你说过，你有点孤单。",
    "sad": "你当时听起来有些难过。|我记得那会儿你心情不太好。|听你前面说的，那时你有些低落。|我记得你说过心里不好受。",
    "angry": "那会儿你有点生气。|我记得，当时有件事让你很恼火。|你那时的语气里有些火气。|你之前说过自己有点生气。",
    "anxious": "你当时有些担心。|我记得你那时不太踏实，有些不安。|那会儿你好像有点紧张。|我记得你说过心里有些不安。",
    "happy": "你当时挺开心的。|你之前提到过一件让你高兴的事。|那会儿你听起来挺高兴。|我记得你当时心情很好。",
    "relieved": "你当时好像松了口气。|我记得，那会儿你的心情轻松了些。|之前你说自己安心了不少。|我记得你说过，那时你放松下来了。",
    "settled": "我现在的状态比较平稳，可以慢慢聊。|现在我这边很平静，在听你说。|我这边的状态比较平静，想听听你在想什么。|此刻我的状态很平稳。",
    "concerned": "我现在更想安静陪你，等你愿意再多说。|我还惦记着你刚才的感受，想先听听你说。|我现在有点挂心，想多听听你的感受。|我这边更想放慢一点，给你留点时间。",
    "upbeat": "我现在的语气也轻快起来了。|我这边的状态轻快了些，想听你接着说。|现在我更想和你一起分享这份好心情。|聊到这儿，我也想轻快地和你聊下去。",
    "alert": "我现在更专注，想先把情况弄清楚。|我这边会更谨慎些，想和你把思路理清。|此刻我更想集中注意力，看看能帮你什么。|我现在的状态更专注，想先听清你的意思。",
    "rested": "我也慢慢放松了说话的节奏。|我现在放松了一点，愿意陪你慢慢聊。|我这边没那么紧绷了，想和你慢慢聊聊。|我现在的状态舒缓了一些。",
}
SCENES = tuple(LINES)


def variants_for(role, scene):
    return tuple(LINES[scene].split("|"))


def train():
    seed = 713373
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    stats, ck = train_voice(4200, Random(seed), sys.modules[__name__], ROLES, 152)
    p = ROOT / "adapters/n1_echo_voice.pt"
    torch.save(ck, p)
    stats.update(seed=seed, sha256=digest(p), source=digest(ROOT / "echo_voice.py"))
    (ROOT / "results/train_n1_echo_voice.json").write_text(json.dumps(stats, indent=2), encoding="utf8")


if __name__ == "__main__":
    train()
