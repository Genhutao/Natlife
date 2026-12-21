"""Train expression of evidence, remaining uncertainty and tentative transfer."""

import json
import sys
from random import Random

import torch

from .concept_train import ROOT
from .continual import digest
from .dialogue_state import ROLES
from .theatre_train import train_voice

LINES = {
    "new": "好，我们先从#说起。|#，听起来是个新名字。|我想听听#是怎么回事。|叫#呀，接着说。",
    "container_seen": "哦，装在#里。|放进#里了。|嗯，收在#里面。|要找它得先看#。",
    "located_seen": "好，位置是#。|在#啊。|嗯，在#那边。|记下了，在#。",
    "carrier_seen": "那就先找#。|好，在#手上。|原来是#拿着。|交给#了呀。",
    "type_seen": "原来属于#。|好，我把它归到#这一类。|也是#呀。|嗯，它是#。",
    "use_seen": "能用来#呀。|原来是用来#的。|好，用途是#。|我明白了，可以#。",
    "trait_seen": "#，这点记下了。|哦，它的特点是#。|嗯，#。|原来它有这个特点，#。",
    "where": "去#找找看。|在#。|应该在#。|我会去#找。",
    "original": "一开始在#。|原来是在#。|我记得最早在#。|起初的位置是#。",
    "keeper": "找#拿吧。|在#手里。|#在保管。|我记得是#。",
    "kind": "它属于#。|是#。|算是#这一类。|我记得它是#。",
    "purpose": "用来#。|可以拿来#。|它的用途是#。|能用来#。",
    "property": "它的特点是#。|#。|我记得它有这个特点，#。|说到它的特点，我记得是#。",
    "direct": "装在#里。|在#里面。|我记得放在#里。|就在#里。",
    "unsure": "我还缺一点线索，能再告诉我一些吗？|我现在还不确定。|我还不知道，能给我一点提示吗？|手上的线索还不够。",
    "partial": "我只想到#，再往后就不清楚了。|我想到了#，还缺下一条线索。|我能追到#这儿，后面呢？|跟#有关，再往后我就没把握了。",
    "likely_trait": "前面几个例子里常见的是#。这个也可能一样。|按以前的观察，我猜可能是#，还得再看看。|同类里我见过几次#，这一个还不能确定。|我倾向于猜#，但这只是从同类推测的。",
    "likely_use": "从同类来看，可能也能用来#。|以前几个能用来#，这个我还没把握。|我猜能用来#，得再确认。|之前的例子里常用来#，这个也许可以。",
    "found": "我把刚才的线索接起来了，应该在#。|对了，刚才要找的东西应该在#。|这么一想，可以去#找。|我想起来了，去#找找看。",
}
SCENES = tuple(LINES)


def variants_for(role, scene):
    return tuple(LINES[scene].split("|"))


def train():
    seed = 623735
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    stats, ck = train_voice(5100, Random(seed), sys.modules[__name__], ROLES, 164)
    p = ROOT / "adapters/n1_growth_voice.pt"
    torch.save(ck, p)
    stats.update(seed=seed, sha256=digest(p), source=digest(ROOT / "growth_voice.py"))
    (ROOT / "results/train_n1_growth_voice.json").write_text(
        json.dumps(stats, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    train()
