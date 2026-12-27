"""Synthetic outputs only. No inquiry text, scene nouns or conversation history."""
from itertools import product

from .stage_view_model import ACTIONS, EMOTE, MOODS, VARIANTS

# The actuator is a text speaker. Promised or narrated actions never represent
# a dispatch command or an observation from a physical device.
CLAUSES = {
    "reserve": "我给P留QX，好不好？|那就先给P留QX吧。|好，QX给P留着。",
    "wish": "原来P也想尝尝X啊。|听你这么说，P也馋X了。|P想吃X呀，那我听明白了。",
    "decline": "P不想吃X，那就不勉强啦。|知道啦，P不吃X。|嗯，既然P不想吃，X就先不分了。",
    "for_peer": "你说给P留点X。|X是你让我给P留的。|你刚才说的那份X，是给P的。",
    "no_portion": "你说P不想吃X。|刚才你说P不要X。|你提到P不想要这份X。",
    "want": "按你刚才说的，是P想吃X。|你说P想尝X。|刚刚你说，想吃X的是P。",
    "reported_want": "是你告诉我P想尝X的，我没直接听到。|你跟我说P想吃X，没听到本人开口。|我听你说的是P想吃X。",
    "unknown_want": "你让我给P留X。P自己想不想吃，我还不知道。|是给P留的X。P自己没在这里说想吃。|我只听到你替P要X，P自己想不想吃还不清楚。",
    "unknown_request": "你提过P想吃X，没说要给谁留。|我只听到你说P想尝X，还没说分给谁。|你说想吃X的是P，没说要分给谁。",
    "by_you": "是你开口的，你说给P留点X。|你替P要了点X。|刚才是你让我给P留X的。",
    "no_desire": "你说P不想吃X。|按你的说法，P不打算尝X。|你告诉我P不要X了。",
    "unconfirmed": "戏里提到了X，现实中我没有递出东西。|X是剧情里的道具。现实中我没把它交给谁。|只是演到这里，我没有真的把X给出去。",
    "in_scene": "那是刚才演的。R和X都在这个故事里。|刚才那段是角色扮演，R和X是设定。|那一段是戏，里面有R和X。",
    "prop_only": "X是戏里的道具。我只能用文字演，手里没有实物。|那是演出来的。我没有身体，没真的拿着X。|现实里我没拿着X，我是在用文字扮演。",
    "back": "好，演到这里。我是N，刚才演的是R。|收工啦。我是N，刚才扮的是R。|好，先出戏。我是N，R是我演的角色。",
    "self": "我是N。刚刚的R是我演的。|我是N，R是戏里的角色。|现在是N在跟你聊。刚才我扮的是R。",
    "mask": "刚才我演的是R。|那一幕里，我是R。|我在戏里扮的是R。",
    "prop": "刚才戏里那件道具是X。|在刚才那个故事里，说的是X。|你说的是刚才演的那段吧？那是X。",
    "body": "我是在演R。现实里，我是个文字聊天模型。|R是我在戏里的角色，我本人是聊天模型。|我只是在扮演R，现实里我是个对话模型。",
    "not_reported": "你提到的是P的情况；Q本人是否想吃X，我没听到。|按我听到的只有P那一头，Q自己有没有想吃X并没有依据。|关于X，我知道的是P的事，没听到Q本人说想吃。",
    "not_addressed": "我只听你说X是要给P留的，没听到Q本人说想吃。|X是你替P要的，Q自己想不想吃没听本人说过。|目前只听到给P留X，Q本人有没有想吃还不清楚。",
}

MANNERS = {
    "cat": (
        "（爪尖缩了缩）|（尾巴尖晃了一下）|（抖了抖胡须）",
        "（轻轻蹭过来）|（往你那边挪了一点）|（小声叫了两下）",
        "（垂着耳朵）|（把下巴搁在爪子上）|（尾巴静静搭在脚边）",
        "（尾巴在地上拍了两下）|（撇撇耳朵）|（胡须颤了一下）",
        "（耳朵转了转）|（抬爪又放下）|（不安地蜷起尾巴）",
        "（翘着尾巴凑过来）|（开心地打着呼噜）|（轻快地颠了两步）",
        "（松开紧缩的爪子）|（伸个懒腰）|（耳朵慢慢竖了起来）",
    ),
    "knight": (
        "（点了点头）|（轻扶剑鞘）|（抬手示意）",
        "（在你身旁坐下）|（把声音放轻）|（向你这边挪了半步）",
        "（垂下眼睛）|（轻叹一声）|（低头捻着披风边）",
        "（皱起了眉）|（握了握拳）|（语气有些生硬）",
        "（不放心地张望了一眼）|（绷紧了肩）|（手指轻叩着护腕）",
        "（笑着颔首）|（露出笑意）|（爽朗地笑了）",
        "（放松了肩膀）|（松开拳头）|（长舒一口气）",
    ),
    "villain": (
        "（挑了挑眉）|（屈指轻叩桌沿）|（意味深长地一笑）",
        "（停顿了一下）|（罕见地放轻声音）|（往旁边让了让）",
        "（目光垂下来）|（笑意淡了）|（沉默了片刻）",
        "（不悦地眯起眼）|（冷哼一声）|（敲桌的手指停了）",
        "（警觉地看向四周）|（迟疑了一瞬）|（不自觉地攥紧手）",
        "（得意地勾起嘴角）|（忍不住笑起来）|（饶有兴致地看着你）",
        "（眉头慢慢松开）|（靠回椅背）|（缓缓呼了口气）",
    ),
}


def words():
    for action, choice in product(ACTIONS[1:], VARIANTS):
        yield (action, choice), CLAUSES[action].split("|")[VARIANTS.index(choice)]


def signs():
    for role, mood, choice in product(*EMOTE):
        yield (role, mood, choice), MANNERS[role][MOODS.index(mood)].split("|")[VARIANTS.index(choice)]
