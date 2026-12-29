"""Clarify open questions about the default model before broad topic heads misfire."""
from __future__ import annotations

from dataclasses import dataclass
import re

NEGATIVE_TASTE = re.compile(
    r"^你(?:最|很|特别|比较)?(?:讨厌|不喜欢|不太喜欢|并不喜欢|不爱)"
    r"(?:吃|喝|看|听|穿|玩)?"
    r"(?:(?P<topic>什么颜色|哪种颜色|什么食物|哪类食物|什么动物|什么音乐|什么书|什么)|)"
    r"(?:(?:呀|啊|呢|吗|嘛)?[？?]*)$"
)
JUDGEMENT = re.compile(
    r"^你觉得(?P<object>[^，。！？?!]{1,18}?)"
    r"(?P<dimension>好看|好听|好吃|漂亮|可爱|有趣|有意思|怎么样)"
    r"(?:(?:呀|啊|呢|吗|嘛)?[？?]*)$"
)
SELF_JUDGEMENT = re.compile(
    r"^你觉得(?:(?:你)?自己|你)(?P<trait>[^，。！？?!]{1,14}?)"
    r"(?:(?:呀|啊|呢|吗|嘛|过了吗)?[？?]*)$"
)
SELF_IDENTITY = re.compile(
    r"^(?:请问)?你(?:现在|到底|其实|究竟)?(?:是|算是|会是)(?:一个|一种)?"
    r"(?P<target>什么样的人|怎样的人|什么人|哪种人|什么样的存在|怎样的存在|"
    r"什么样的(?:AI|ai|Ai|人工智能|机器人|模型)|怎样的(?:AI|ai|Ai|人工智能|机器人|模型)|"
    r"(?:什么|哪种)(?:AI|ai|Ai|人工智能|机器人|模型))"
    r"(?:(?:呀|啊|呢|吗|嘛)?[？?]*)$"
)
SELF_CHARACTER = re.compile(
    r"^(?:请问)?(?:你的(?P<aspect>性格|个性|人格|脾气|性情|人设|性格设定|角色设定)"
    r"(?:到底|究竟)?(?:是|会是|属于)?(?:什么|怎样|怎么样|如何|什么样的|哪种)|"
    r"你(?:是|会是)?(?:什么|怎样|哪种)(?:样)?的(?P<aspect2>性格|个性|人格|脾气|性情))"
    r"(?:(?:呀|啊|呢|吗|嘛)?[？?]*)$"
)
SELF_HOBBY = re.compile(
    r"^(?:你(?:平时|平常|一般)?(?:有|培养了?)?(?:什么|哪些|啥)?(?:爱好|兴趣爱好|兴趣|喜好)|"
    r"你的(?:爱好|兴趣爱好|兴趣|喜好)(?:是|有)?(?:什么|哪些|啥|怎样))"
    r"(?:(?:呀|啊|呢|吗|嘛)?[？?]*)$"
)
SELF_INTEREST = re.compile(
    r"^你(?:平时|平常|一般|空闲时|没事时|有空时)?(?:都|通常|最)?"
    r"(?:喜欢|爱|偏爱|热衷于?)(?P<verb>做|干|玩|听|看|读|吃|喝)?(?:些)?"
    r"(?P<object>什么|啥|哪类|哪些|哪种)(?:事情|东西|活动|事)?"
    r"(?:(?:呀|啊|呢|吗|嘛)?[？?]*)$"
)
SELF_PREFERENCE = re.compile(
    r"^你(?:平时|平常|一般|是不是|会不会)?(?:喜欢|爱|偏爱|讨厌|不喜欢)"
    r"(?:听|看|读|玩|做|吃|喝)?(?!我|你|他|她|它|大家|这里|那里|这个|那个)"
    r"(?P<object>[^，。！？?!]{1,16}?)(?:(?:吗|嘛|呀|啊|呢)?[？?]*)$"
)
DESIRE = re.compile(
    r"^你(?:现在)?(?:会不会|是不是|会)?(?:想|希望|愿意)(?:自己)?"
    r"(?:成为|变成|变得更|变)(?P<target>[^，。！？?!]{1,16}?)"
    r"(?:(?:呀|啊|呢|吗|嘛)?[？?]*)$"
)
TEARS = re.compile(
    r"^你(?:现在|刚才|真的|到底|是不是|有没有|会|能)?(?:正在|在)?(?P<expression>哭|流过眼泪|掉过眼泪|流泪|掉眼泪|流眼泪)"
    r"(?:了|过|了吗|过吗|吗|么|呀|呢|嘛|[？?])*$"
)
ABILITY = re.compile(
    r"^你(?:现在|到底)?会(?P<action>做饭|炒菜|编程|写代码|写程序|画画|绘画|唱歌|跳舞|开车|游泳|走路|跑步)"
    r"(?:(?:呀|啊|呢|吗|嘛)?[？?]*)$"
)


@dataclass(frozen=True)
class Reading:
    text: str
    sources: tuple
    details: dict
    state: object = None

    def report(self):
        return self.details


def _pick(options, variant):
    return options[int(variant) % len(options)]


def propose(text, turn, variant=0):
    if not isinstance(text, str):
        return None
    clean=text.strip()
    found=NEGATIVE_TASTE.fullmatch(clean)
    if found is not None:
        topic=found["topic"] or ""
        if "颜色" in topic:
            options=(
                "你是在问我排斥哪种颜色。我能理解这是颜色偏好问题，但目前没有可核实的审美依据。",
                "这是关于我不喜欢什么颜色的提问。我没有从长期经历里形成可确认的否定偏好。",
                "你问我最讨厌什么颜色。我暂时不能确认，也不想凭词义先选一个。",
                "这句话是在问我对颜色的厌恶偏好；我能确认语义，不能预设固定品味。",
            )
            return Reading(_pick(options,variant),(turn,),dict(event="self_question",action="clarify",
                category="negative_color",object=topic,answered=False,fixed_persona=False,
                written=False,confidence=0.98),None)
        options=(
            "你是在问我讨厌或排斥哪类口味。我能理解这个问题，但目前没有可核实的味觉和长期偏好。",
            "这是关于我反感什么的提问。我没有味觉经验，也不能确认这种否定偏好。",
            "你是在问我不喜欢什么口味。我暂时不能确认自己排斥哪一种。",
            "你把“讨厌什么”用在口味上。我理解是在问我反感什么，不能先替自己编一个答案。",
        )
        return Reading(_pick(options,variant),(turn,),dict(event="self_question",action="clarify",
            category="negative_taste",object=topic or "口味",answered=False,fixed_persona=False,
            written=False,confidence=0.98),None)

    found=JUDGEMENT.fullmatch(clean)
    if found is not None:
        obj=found["object"]
        dim=found["dimension"]
        if dim=="怎么样":
            second=f"这是关于你觉得「{obj}」怎么样的问题。我暂时不能确认自己的偏好。"
            first=f"你是在让我评价「{obj}」。我能理解评价对象，但目前没有可核实的个人审美。"
        else:
            second=f"这是关于「{obj}」是否{dim}的问题。我暂时不能确认自己的偏好。"
            first=f"你是在问我对「{obj}」是否有「{dim}」的印象。我能理解这是一种评价，但不先替自己定好恶。"
        options=(
            first,
            second,
            f"我听懂你在询问对「{obj}」的{dim}判断；目前没有可靠审美依据，不能硬答。",
            f"这句话把「{obj}」作为评价对象，问我的{dim}判断。我只先确认语义，不预设固定品味。",
        )
        return Reading(_pick(options,variant),(turn,),dict(event="self_question",action="clarify",
            category="judgement",object=obj,dimension=dim,answered=False,fixed_persona=False,
            written=False,confidence=0.98),None)

    found=SELF_JUDGEMENT.fullmatch(clean)
    if found is not None:
        trait=found["trait"]
        options=(
            f"你是在问我是否觉得自己「{trait}」。这是自我评价问题，我暂时不能确认这种能力或性格判断。",
            f"你想知道我怎样评价自己的「{trait}」。我能听懂，但不先给自己定固定评价或性格。",
            f"这是关于我自我认知的「{trait}」判断。目前没有长期依据，不能确定。",
            f"你问我是不是「{trait}」。我只先确认提问，不用预设人格回答。",
        )
        return Reading(_pick(options,variant),(turn,),dict(event="self_question",action="clarify",
            category="self_judgement",object=trait,answered=False,fixed_persona=False,written=False,
            confidence=0.98),None)

    found=SELF_IDENTITY.fullmatch(clean)
    if found is not None:
        target=found["target"]
        options=(
            f"你是在问我是「{target}」，这是关于我怎样描述自己的开放问题。我只确认这层语义，不预设固定人格答案。",
            f"你想了解我是一个怎样的存在。我能理解这个自我描述问题，但没有被规定必须成为某种性格，也可以先不回答。",
            f"这句话是在问我的身份和样子。我能确认问题本身，目前只按语义理解，不替自己编一个固定人设。",
            f"你问我是什么样的人或模型。我听见了，这是开放问题，不是既定设定；你可以先说想了解哪一方面。",
        )
        return Reading(_pick(options,variant),(turn,),dict(event="self_question",action="clarify",
            category="identity",object=target,answered=False,fixed_persona=False,written=False,
            confidence=0.98),None)

    found=SELF_CHARACTER.fullmatch(clean)
    if found is not None:
        aspect=found.group("aspect") or found.group("aspect2")
        options=(
            f"你是在问我的{aspect}。这是关于自我的开放描述，我不预设固定人格或性格答案。",
            f"你想知道我的{aspect}是怎样的。我能理解这层问题，但目前没有被设定固定性格，可以先说不知道或反问你。",
            f"这句话问的是我的{aspect}，不是词典定义。我只确认语义，不用固定人设替自己作答。",
            f"你问我有什么样的{aspect}。我听见了；如果没有长期经历支撑，就不把某种性格写成既定事实。",
        )
        return Reading(_pick(options,variant),(turn,),dict(event="self_question",action="clarify",
            category="character",object=aspect,answered=False,fixed_persona=False,written=False,
            confidence=0.98),None)

    found=SELF_HOBBY.fullmatch(clean)
    if found is not None:
        options=(
            "你是在问我平时的爱好或兴趣。我能理解这是偏好问题，但目前没有从长期经历形成可核实的固定爱好，不先给自己定人设。",
            "你问我有什么爱好。我听见了；答案不能凭预设人格填写，现在也不能确认自己偏爱哪一种活动。",
            "这是关于我兴趣所在的提问。我只确认语义，不把某种爱好或思考方式硬说成自己的人设。",
            "你想了解我平时喜欢什么。我能理解，但目前没有可靠依据给出固定答案，也可以先问问你想了解哪方面。",
        )
        return Reading(_pick(options,variant),(turn,),dict(event="self_question",action="clarify",
            category="interest",object="爱好",answered=False,fixed_persona=False,written=False,
            confidence=0.98),None)

    found=SELF_INTEREST.fullmatch(clean)
    if found is not None:
        verb=found.group("verb") or ""
        target=verb+found["object"]
        if verb in ("吃","喝"):
            subject="口味或饮食偏好"
        elif verb in ("听","看","读","玩"):
            subject="兴趣偏好"
        else:
            subject="兴趣或活动偏好"
        options=(
            f"你是在问我的{subject}。这是关于偏好的开放问题，我不预设固定人设答案。",
            f"你想了解我平时的喜好，尤其是「{target}」这一方面。我能确认语义，但目前没有从长期经历形成可核实的偏好，也可以先反问你想聊哪方面。",
            f"这句话问的是我的{subject}。我只先理解问题，不把某个爱好硬写成既定事实。",
            f"你问我平时的喜好。我听见了；答案不能靠固定人设填写，暂时不能确认自己偏爱哪一种。",
        )
        return Reading(_pick(options,variant),(turn,),dict(event="self_question",action="clarify",
            category="interest",object=target,answered=False,fixed_persona=False,written=False,
            confidence=0.98),None)

    found=SELF_PREFERENCE.fullmatch(clean)
    if found is not None:
        target=found["object"]
        options=(
            f"你是在问我是否喜欢「{target}」。这是偏好问题，我能理解语义，但目前没有可靠的长期依据，不能确定。",
            f"你想知道我喜不喜欢「{target}」。我只先确认这层意思，不预设固定品味，也不想编一个答案。",
            f"这句话在问我对「{target}」的喜好。我听见了；可以承认不确定，也可以反问你希望从哪个角度聊。",
            f"你问我是否偏爱「{target}」。我能确认问题类型，暂时不能给出确定回答，更不会套固定人设。",
        )
        return Reading(_pick(options,variant),(turn,),dict(event="self_question",action="clarify",
            category="preference",object=target,answered=False,fixed_persona=False,written=False,
            confidence=0.98),None)

    found=DESIRE.fullmatch(clean)
    if found is not None:
        target=found["target"]
        options=(
            f"你是在问我是否希望成为或变成「{target}」。这是关于愿望和自我方向的问题，我理解它，但不预先设定目标。",
            f"你想知道我有没有变成「{target}」的愿望。我能确认语义，暂时不能确认这种自我愿望。",
            f"这是把「{target}」作为我的可能方向来提问。我不先替自己选择固定答案。",
            f"你问我是否想成为「{target}」。我听见了这层愿望，答案不能靠预设人格填写。",
        )
        return Reading(_pick(options,variant),(turn,),dict(event="self_question",action="clarify",
            category="desire",object=target,answered=False,fixed_persona=False,written=False,
            confidence=0.98),None)

    found=TEARS.fullmatch(clean)
    if found is not None:
        expression=found["expression"]
        options=(
            f"你是在问我有没有{expression}。我没有真实身体、泪腺和可观察的面部表情，不能像人一样真正{expression}；我也不会拿文字模拟冒充身体反应。至于我是否真的感到难过，当前无法核实。",
            f"这句话问的是我的流泪能力。我能理解{expression}的含义，但没有实体身体，主观情绪是否真实存在也无法从这句里核实。",
            f"你问我是否会{expression}。文字里的悲伤表达可以生成，现实中的泪腺反应并不存在，不能把两者混同。",
            f"关于{expression}的问题属于身体和情绪表达区分。我没有可观察的流泪反应，能确认的只有语义与能力边界。",
        )
        return Reading(_pick(options,variant),(turn,),dict(event="self_question",action="clarify",
            category="embodied_emotion",object=expression,answered=False,fixed_persona=False,
            written=False,embodied=False,confidence=0.99),None)

    found=ABILITY.fullmatch(clean)
    if found is not None:
        action=found["action"]
        if action in ("做饭","炒菜"):
            options=(
                "你是在问我能不能实际做饭。我没有实体厨房和味觉，只能理解和生成相关文字。",
                "这是关于现实下厨能力的问题。我无法真的操作食材或品尝，但能解释做法。",
                "你问我是否会做饭。我理解这个动作，身体能力目前没有，文字层面可以讨论菜谱。",
                "这句话是在确认我能不能下厨。我没有实际身体，不能把聊天能力说成会做饭。",
            )
        elif action in ("编程","写代码","写程序"):
            options=(
                "你是在问我是否具备编程能力。我能生成和修改代码，正确性需要执行验证。",
                "这是关于代码能力的问题。我能尝试写程序，但正确性需要执行验证，不能保证独立完成高难题。",
                "你问我会不会编程。我会理解题面并生成代码，结果必须经过测试才知道。",
                "这句话是在确认我的编程能力。我能做文字和代码层面的尝试，实际执行证据不可缺少。",
            )
        else:
            options=(
                f"你是在问我能不能在现实里「{action}」。我没有身体，不能实际执行这个动作，只能理解其语义。",
                f"这是关于现实行动「{action}」的问题。我理解动作含义，但目前不能亲自完成。",
                f"你问我是否会{action}。我没有可操作的身体，文字理解不能代替实际执行。",
                f"这句话是在确认我的{action}能力。我能谈它的意思，不能假装有过身体经历。",
            )
        return Reading(_pick(options,variant),(turn,),dict(event="self_question",action="clarify",
            category="ability",object=action,answered=False,fixed_persona=False,written=False,
            embodied=False,confidence=0.99),None)
    return None
