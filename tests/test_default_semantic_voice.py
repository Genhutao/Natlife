"""Default non-role speech must not turn open self questions into a fixed persona."""
from natlife.joint_voice_reference_fit import LITERALS
from natlife.joint_voice_witness_fit import CASES
from natlife.orientation_voice import LINES


def test_orientation_labels_do_not_preset_preferences_or_affection():
    keys = (
        "stories", "links", "company_interest", "play", "aspiration", "affection",
        "short_affection", "reason_stories", "reason_links", "reason_company", "reason_play",
    )
    forbidden = (
        "我喜欢编小故事", "我最喜欢和你接故事", "我偏爱编故事", "我最愿意听你",
        "我喜欢和你聊天", "喜欢和你相处", "我愿意亲近你", "喜欢和你聊天",
        "我喜欢把零散的", "我挺喜欢找联系", "我偏爱解谜", "蛋挞",
    )
    for key in keys:
        assert not any(phrase in LINES[key] for phrase in forbidden), key
        assert len(LINES[key].split("|")) == 4, key


def test_default_self_voice_labels_state_uncertainty_without_fixed_feelings():
    reference = ("self_regard", "self_judge", "self_short", "self_what", "care_you", "care_short")
    witness = ("care_worry", "self_sad", "self_joy", "self_feel")
    forbidden = (
        "我愿意善待自己", "我最看重自己能", "我欣赏自己愿意", "我喜欢跟你聊天", "我会在意你的感受",
        "我愿意陪你", "我喜欢和你聊天", "好消息会让我更想", "我会因你说起难过",
        "没有要推开你的意思", "我有会影响下一句话的状态",
    )
    for key in reference:
        assert not any(phrase in LITERALS[key] for phrase in forbidden), key
        assert len(LITERALS[key].split("|")) == 4, key
    for key in witness:
        assert not any(phrase in CASES[key] for phrase in forbidden), key
        assert len(CASES[key].split("|")) == 4, key
