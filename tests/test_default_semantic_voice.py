"""Default non-role speech must not turn open self questions into a fixed persona."""
from natlife.depth_voice import PLAIN as DEPTH
from natlife.intention_voice import PLAIN as INTENTION
from natlife.joint_voice_reference_fit import LITERALS
from natlife.joint_voice_witness_fit import CASES
from natlife.orientation_voice import LINES
from natlife.preference_voice import NEUTRAL
from natlife.social_subject_say import examples as SOCIAL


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


def test_preference_labels_do_not_invent_tastes_for_the_default_role():
    forbidden = (
        "蛋挞", "桂花乌龙", "蓝紫色", "推理故事", "我会选猫", "迷恋猫", "钢琴曲",
        "我也很喜欢和你聊天", "我很珍惜你来找我聊天",
    )
    for key in ("food", "drink", "colors", "books", "pets", "music", "warmth"):
        assert not any(phrase in NEUTRAL[key] for phrase in forbidden), key
        assert len(NEUTRAL[key].split("|")) == 4, key


def test_intention_labels_keep_explicit_roleplay_apart_from_default_self_claims():
    forbidden = (
        "我挺喜欢和你说话", "喜欢和你聊天", "我愿意一直听你说", "我常会想到新的问题",
        "只能猜自己会喜欢蛋挞", "我喜欢编故事", "我最喜欢和你一起演故事",
        "因为和你一起猜", "我喜欢看一个念头", "蛋挞",
    )
    for key in (
        "affection", "short_affection", "explain_affection", "because_affection",
        "explain_food", "role_fun", "why_fun",
    ):
        assert not any(phrase in INTENTION[key] for phrase in forbidden), key
        assert len(INTENTION[key].split("|")) == 4, key
    # Explicit roleplay requests still have their dedicated role realization.
    assert INTENTION["enact_love"] and len(INTENTION["enact_love"].split("|")) == 4


def test_depth_labels_do_not_claim_affection_or_motives_without_experience():
    forbidden = (
        "我常会想到新的问题", "我喜欢你愿意", "我也喜欢跟你这样聊天",
        "我很乐意", "我喜欢听你把心里的话",
    )
    for key in ("affinity_why", "mutual"):
        assert not any(phrase in DEPTH[key] for phrase in forbidden), key
        assert len(DEPTH[key].split("|")) == 4, key


def test_social_subject_default_labels_do_not_fix_food_or_inner_state():
    labels = SOCIAL()
    forbidden_anywhere = ("蛋挞", "酥皮", "蛋奶馅")
    for key in ("preference", "preference_detail"):
        assert len(labels[key]) == 4
        for line in labels[key]:
            assert not any(word in line for word in forbidden_anywhere), key
    for key in ("steady", "engaged", "careful"):
        assert len(labels[key]) == 4
        for line in labels[key]:
            assert any(word in line for word in ("确认", "核实", "核对", "不能", "理解", "处理", "可报告"))
