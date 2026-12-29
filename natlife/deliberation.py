"""Public explanations of observed model decisions. No prompts or generated private monologue.

All inferred words in this view come from the same actual model call, a
verified memory path, or a separate, read-only counterfactual check. A feature
changing the output is useful evidence, but not a proof that the answer is true.
"""

from time import perf_counter_ns

import torch

from .timeline import decode

SUBJECT = {
    "silence": "你想先安静一会儿，不希望我接着打扰",
    "pause": "你想先暂停一下",
    "bye": "你准备结束这次聊天",
    "idea_love": "你想了解爱是什么意思",
    "affinity_why": "你在问喜欢你的具体原因",
    "affection": "你想知道我对你的感受",
    "mutual": "你在表达对我的好感",
    "turn_page": "你想把原来的话题先放下",
    "concern": "你在关心我现在的状态",
    "recovery": "你在更新刚才的感受，现在已经缓过来一些",
    "human": "你在问如何理解人类",
    "language": "你在问语言的含义",
    "feeling": "你在问情感这个概念",
    "memory": "你在问记忆是怎么回事",
    "learning": "你在问什么是学习",
    "animal": "你想了解动物这个类别",
    "self_model": "你在问意识和自我认知",
    "teach_me": "你希望由我来教你",
    "teach_you": "你想教我一些东西",
    "accept_example": "你想确认我能不能跟着例子学",
    "instant_learning": "你在问一次示范能不能带来持久的改变",
    "understand": "你在确认我能不能听懂你的意思",
    "pace_reason": "你在问为什么回复得这么快",
    "pace": "你希望我放慢一点",
    "food": "你在问我的口味",
    "drink": "你在问我喜欢喝什么",
    "music": "你想聊音乐偏好",
    "interests": "你在问我平时喜欢做什么",
    "about": "你在问我的身份",
    "ability": "你想知道我能做些什么",
    "limits": "你想了解我的能力边界",
    "example": "你想看一个具体的例子",
    "reason": "你在追问原因",
    "clarify": "你想弄清上一句话的意思",
    "rephrase": "你希望我换一种说法",
    "brief": "你希望我直接给出简答",
    "repeat": "你希望我再答一次",
    "hesitation": "你给了一个简短的反应",
    "company": "你想找人陪一会儿",
    "enact_love": "你希望我演出喜欢你的感觉",
    "enact_sad": "你希望我表演难过的情绪",
    "enact_joy": "你想看高兴的表现",
    "enact_anger": "你想看生气的表现",
    "enact_fear": "你想看害怕的表现",
    "enact_miss": "你让我表现出想念",
    "greet": "你在打招呼",
    "listen": "你希望先把话说完",
    "advice": "你想听一个建议",
    "surprise": "你对前面的话有些意外",
    "deny": "你在否认先前的判断",
    "correct": "你在指出前面的理解有误",
    "time_ask": "你在按时间回想之前的事情",
    "time_write": "你提到了一件带有时间的事",
    "place_ask": "你在查找位置",
    "place_write": "你在更新位置信息",
    "imagine": "你想听一段想象中的情节",
    "role_exit": "你希望结束当前扮演",
    "identity": "你在确认我的身份",
    "binary": "你只要一个明确的简答",
    "role_keep": "你还想延续之前的角色",
    "self_feel": "你在问我的感受",
    "companion": "你想找个聊天伙伴",
    "see": "你想确认我能感知到什么",
    "topic": "你想转移话题",
    "task_start": "你想继续任务",
    "task_fail": "你在反馈刚才的尝试没有成功",
    "task_done": "你在反馈任务已完成",
    "role_talk": "你想接着演下去",
    "hint": "你在给我补充线索",
    "definition": "你在问一个概念的定义，需要确认词义，不能误当成我的喜好或经历",
    "definition_follow": "你还在追问同一个概念的定义，不能假装已经知道",
    "self_question": "这是一个关于我自己的开放问题，只确认语义，不预设固定人格答案",
    "hypothetical_self": "你在设一个“假如我变成人类”的反事实前提，问我开放的人格设想",
    "comparison": "你在比较两个对象，想确认它们的异同或关系",
    "repair": "你在让我拆解或修正上一句的语义",
    "preference": "你在陈述或询问偏好，需要区分明确陈述和推测",
    "touch": "你在表达一个触摸动作，需要按动作语义理解",
    "intimacy": "你在问亲密边界或感受，不预设固定回应",
    "links": "你在问我平时的兴趣或喜好，答案不能靠固定人设填写",
    "stories": "你在问我是否喜欢故事，答案不能靠固定人设填写",
    "aspiration": "你在问我希望成为怎样的人或往哪里发展，这是开放设想",
    "continuity": "你在问我的学习、记忆或持续变化能力，需要按实际证据回答",
}
ROLES = {"cat": "一只小猫", "knight": "骑士", "villain": "反派", "named": "你指定的角色"}
MOODS = {
    "sad": "难过",
    "angry": "生气",
    "anxious": "担心",
    "lonely": "孤单",
    "relieved": "松了口气",
    "happy": "开心",
}
QUERIES = {
    "where": "当前位置",
    "original": "最早的位置",
    "property": "特点",
    "purpose": "用途",
    "kind": "类别",
    "keeper": "保管人",
    "direct": "直接放置的位置",
}
EDGE = {
    "located": "地点",
    "container": "容器",
    "carrier": "保管人",
    "type": "类别",
    "use": "用途",
    "trait": "特征",
}


def codeword(seq):
    try:
        return decode(seq)
    except (ValueError, TypeError):
        return ""


def memory_summary(after, focus, checks, day):
    att = after.acquired.attention
    route = focus.get("provenance") or {}
    answer = focus.get("evidence")
    if answer in ("introduced", "written") and att.recent:
        recent = att.recent
        name = codeword(recent.subject)
        if answer == "introduced":
            return f"我把「{name}」记成这段对话里的新对象。"
        for binding in after.acquired.memory.bindings:
            if binding.witnesses[-1].turn == after.turn:
                return f"关于「{name}」的同一条线索已在 {len(binding.witnesses)} 个日期得到确认。我更新了个人概念权重。"
        pairs = after.acquired.memory.recent
        if pairs and recent.act in EDGE and pairs[-1][0] == recent.subject:
            val = codeword(pairs[-1][1])
            return f"我把这句话理解成一条新线索。「{name}」对应的{EDGE[recent.act]}是「{val}」。"
    cue = att.question
    if not cue or answer not in ("observed", "recalled", "inferred", "unknown", "partial"):
        return ""
    name = codeword(cue.subject)
    if not name:
        return ""
    memory = after.acquired.memory
    graph = after.system.learning.graph
    when = day.toordinal()
    effort = att.recall.effort if answer == "recalled" and att.recall else None
    effort_args = dict(effort=effort) if effort else {}
    fact = graph.query(memory, cue.subject, cue.act, when, **effort_args)
    lead = (
        f"你在追问「{name}」那条回答的依据。我重新核对了当时的记录。"
        if focus.get("action") == "explain"
        else f"我理解你想查的是「{name}」的{QUERIES.get(cue.act, '相关信息')}。"
    )
    if answer == "unknown":
        return lead + "现有记录还不足以确定答案。"
    if answer == "partial":
        if fact.words:
            return lead + f"线索只追到「{codeword(fact.words[-1])}」，后面还缺一段。"
        return lead + "我只找到一部分关联，无法确认最终结论。"
    if answer == "inferred":
        info = focus.get("trend") or {}
        test = graph.query(memory, cue.subject, cue.act, when, without="weight")
        if fact.guessed and not test.guessed:
            checks.append("在副本中清零经验权重后，原先的推测不再出现。")
        examples = info.get("turns") or []
        return lead + f"这是从{len(examples)}组同类经历推测出来的，不能当作这个对象的已知事实。"
    if not fact.settled:
        return lead + "这一次重新查找没能复现原来的结论。"
    if effort:
        lead += f"经过 {effort.steps} 轮线索传播，找回了先前的记录。它反映的是当时的情况。"
        control = graph.query(memory, cue.subject, cue.act, when)
        if not control.settled or control.words[-1] != fact.words[-1]:
            checks.append("取消本轮临时激活后，普通检索仍无法找回同一结论。")
    if route.get("bindings"):
        counts = [b["days"] for b in route["bindings"]]
        lead += f"这里用到了跨{min(counts)}天以上重复确认的概念。"
        control = graph.query(memory, cue.subject, cue.act, when, without="binding", **effort_args)
        if not control.settled or control.words[-1] != fact.words[-1]:
            checks.append("在副本中移除固化权重后，没能找回相同的结论。")
    paths = route.get("routes", ())
    if len(paths) > 1:
        lead += f"有{len(paths)}条路径指向同一个结果。"
    if len(fact.words) > 1:
        vals = [codeword(k) for k in fact.words]
        lead += "其中一条关联是" + " → ".join([name, *vals]) + "。"
        test = graph.query(memory, cue.subject, cue.act, when, without="link", **effort_args)
        if not test.settled or test.words[-1] != fact.words[-1]:
            checks.append("暂时切断对象之间的联系再查，无法得到同一个结论。")
        else:
            checks.append("去掉跨对象连接后仍能得到同一个结果。")
    elif fact.words:
        lead += f"直接关联到的记录是「{codeword(fact.words[-1])}」。"
    if route.get("revised"):
        lead += "同一对象还有其他时间的记录。"
    if route.get("alternatives"):
        lead += "另有线索指向不同结果，仍需留意冲突。"
    return lead


def describe(before, after, text, day, out):
    """Describe accepted state only. This function never picks or edits the answer."""
    checks = []
    f = out.get("focus") or {}
    t = f.get("topic")
    role = out.get("role", "none")
    act = out.get("signal")
    social = out.get("social") or {}
    topic = t if t in SUBJECT else act
    refs = list(
        dict.fromkeys(int(n) for n in out.get("sources", ()) if type(n) == int and 0 < n <= after.turn)
    )
    summary = ""
    op = out.get("operation") or {}
    if op.get("event") == "listening_edit":
        summary = {
            "correct": "这次把你后来的更正和先前的结果对照，按新结果回答。",
            "clarify": "你对之前的理解提出了异议，结果还有待确认。",
            "recap": "我重新提取了你刚才确认的结果。",
        }.get(op.get("move"), "")
        if op.get("revised"):
            checks.append("较早那条标明改的是什么，不能继续当成现状。")
    if op.get("event") == "listening_cancel":
        summary = "你撤回了刚讲的内容，这次回应只引用撤回那一条。"
        checks.append("这次倾听不再沿用先前的事件和感受。")
    if op.get("event") == "listening":
        seen = op.get("positions", ())
        summary = "我在你刚讲的经历里找到了事情的结果。"
        if len(seen) == 3 and seen[0]:
            summary = "我把前面的投入和后来的结果联系起来了。"
        if len(seen) == 3 and seen[2]:
            summary += "心情按你后来亲口说的来理解。"
            checks.append("用户明确说过感受，优先于对结果的猜测。")
        checks.append("临时倾听记录只保留类别、时长和来源，未回放整段原文。")
    if op.get("event") == "role_follow":
        from .role_follow_session import describe as role_summary

        summary = role_summary(op, checks)
    if out.get("style") == "reverie":
        if not op["available"]:
            summary = (
                "本页没有可以复述的近期联想。"
                if op.get("creative")
                else "本页还没有可供复述的近期核验或联想。"
            )
        elif op["fiction"]:
            summary = "取自本页刚才展示的自由联想，内容属于想象。"
            checks.append("未把想象内容写入事实记忆。")
        else:
            summary = "复述本页最近一次展示的线索核验结果，沿用它的原始来源。"
    if out.get("style") == "conversation":
        if op["intent"] == "summary":
            if op["topics"]:
                summary = "已从近期实际对话中取回" + str(len(op["topics"])) + "个不同话题。"
                checks.append("这次用到了话题和来源编号，没有重放整段原文。")
            else:
                summary = "没有足够的近期话题可以回顾。"
        elif op["intent"] in ("interest", "peer"):
            summary = (
                "对照先前保留的称呼，核对它是否属于你。" if op["bound"] else "我还没找到有把握的称呼。"
            )
        elif op["intent"] in ("binary", "justify"):
            summary = f"这句沿用第{op['origin']}轮的问题，核对的是同一项能力。"
        elif op["intent"] == "moment":
            from .moment_session import describe

            summary = describe(op, checks)
        elif op["intent"] == "relationship":
            from .relationship_session import describe_relation

            summary = describe_relation(op, checks, role)
        elif op["intent"] in ("inverse_request", "request_owner"):
            summary = "核对的是谁向谁提出了任务。"
            checks.append(f"第{op['origin']}轮的题目来自你，本轮没有重新计算。")
        elif op["intent"] == "prior_formula":
            summary = "你在问前面那道题的题目。"
            checks.append(f"沿用了第{op['origin']}轮的算式，没有重新执行。")
        elif op["intent"] in ("prior_request", "prior_done", "initial_request", "initial_done"):
            summary = (
                "核对的是当时的要求。"
                if op["intent"] in ("prior_request", "initial_request")
                else "核对的是当时实际采取的行动。"
            )
            checks.append(f"来源是第{op['origin']}轮的任务记录，本轮没有重新计算。")
        elif op["intent"] in ("obliged", "discretion"):
            summary = "这句话在问我能否自己选择。没有把它当成执行任务的要求。"
            if op.get("discussed"):
                checks.append(f"沿用了第{op['discussed']}轮的任务，执行状态没有改变。")
        elif op["intent"] in ("hear", "vision", "talk_mode", "physical"):
            summary = "本页只接收和发送文字，没有现场音频和画面。"
        elif op["intent"] == "join":
            summary = "你想聊一会儿。"
            if op["angle"] in ("sensitive", "positive", "shared"):
                checks.append("这次回应也参考了你刚才提到的心情。")
        elif op["intent"] == "teach":
            summary = "你想示范给我看，尚未证明我已经学会了。"
        elif op["intent"] in ("learn", "lasting"):
            summary = "区分了当前可以参考的反馈和以后还能保留的记忆。"
        elif op["intent"] in ("aware", "tender"):
            summary = "能追踪自身状态，不能据此证实主观体验。"
        elif op["intent"] == "love_concept":
            summary = "你问的是感情的含义。"
        else:
            summary = "这次核对的是我能怎样理解或回复你的文字。"
    if out.get("style") == "purpose":
        if op["angle"] in ("speak", "read"):
            summary = "你在问我能用什么方式跟你交流。"
        elif op["angle"] in (
            "suppose",
            "attribute",
            "check",
            "conflict",
            "maybe",
            "guess",
            "speculation",
        ):
            summary = "区分了假设、猜测和转述，没把它们记成你确认的理由。"
        elif op["angle"] in (
            "replace",
            "negative",
            "exclude",
            "unchanged",
            "refute",
            "denied",
            "withdraw",
        ):
            summary = "对照你排除或撤回的说法，更新这次请求的线索。"
        elif op["angle"] == "provoked":
            summary = "已核对你说明的用意，接下来想了解你对回应的期待。"
        elif op["angle"] in ("pending", "done"):
            summary = "核对了之前听到的题目和实际执行记录。"
        elif op["why"] != "none":
            summary = "用这次请求和你亲口说明的理由核对。"
        else:
            summary = "你为什么提出请求，还没有足够依据。"
        if op["kind"] == "math":
            checks.append("这次只核对之前的请求，没有重新计算。")
    if out.get("style") == "program":
        act = op.get("act")
        if act == "write":
            summary = "程序读头识别了语言、任务和次数；冻结的神经写入器生成了代码草稿，尚未运行验证。"
        elif act == "identify":
            summary = "回查了刚才那段程序在短期状态中记录的语言。"
        elif act == "untested":
            summary = "把已生成的代码和实际运行结果分开核对。"
        elif act == "limited":
            summary = "这道题超出了当前入门程序任务集合，没有假装能够独立完成。"
        elif act in ("need_task", "need_language", "missing"):
            summary = "当前程序状态不足以写出结果，保留了需要补充的字段。"
        checks.append("程序请求、语言、任务和次数来自 n1_program_sketch_factors。")
        checks.append("本轮没有执行或编译代码，不能把草稿当成验证结果。")
    if out.get("style") == "word_use":
        from .word_use_session import describe

        summary = describe(op,checks)
    if out.get("style") == "imitation":
        from .imitation_session import describe

        summary = describe(op, checks)
    if out.get("style") == "action_follow":
        if op["angle"] == "missing":
            summary = "没有找到你指的那次动作，先请你补充线索。"
        elif op["intent"] in ("meow", "bark", "play", "laugh"):
            summary = "听到了一声回应，单凭这个声音不能判断你的心情。"
        elif op["intent"] == "guess":
            summary = "这次只提出一个猜测，没有把它记作你的理由。"
        elif op["intent"] == "tell" or op["why"] != "none":
            summary = "依据你自己说明的原因和对应的动作。"
        elif op["intent"] in ("retract", "deny_guess", "release"):
            summary = "不再沿用前面的推测或理由。"
        elif op["intent"] in ("self", "again"):
            summary = "核对了本次对话中实际完成的动作。"
        else:
            summary = "你的用意还没得到确认，先听你怎么说。"
    if out.get("style") == "contact":
        if op["angle"] in ("on", "muted"):
            summary = "已核对当前页面是否允许主动发言。"
        elif op["angle"] in ("withdraw", "withhold"):
            summary = "先停止主动发言，继续保持关注。"
        elif op["angle"] == "thinking":
            summary = "你在问持续思考怎样运行。"
        elif op["angle"] == "solitude":
            summary = "这次我听到的是孤单的感受。"
        else:
            summary = "当前描述还有几种可能，先确认你想说的是哪一种。"
    if out.get("style") == "invitation":
        summary = "你把话题交给了我。"
        if op["angle"] == "listen":
            summary = "你有话想说，我先听。"
        elif op["prior"]:
            summary += f"这次接话还用到了之前的 {op['prior']} 条线索。"
        elif op["angle"] == "fresh":
            summary += "这次选了一个新话题。"
        else:
            summary += "这次没有引用之前的经历。"
    if out.get("style") == "impulse":
        if op["fiction"]:
            summary = "这一条来自自由联想，没有当成真实经历。"
        else:
            summary = f"安静了约 {round(op['since_speech'])} 秒后，模型选择主动接话。"
        checks.append("这次发言会影响下一次主动接话的倾向。")
    if out.get("style") == "occasion":
        from .occasion_dialogue import NAMES

        if op["event"] in ("record", "amend", "append"):
            summary = "这轮补充了一段经历。单次记录不会直接变成习惯。"
        elif op.get("missing_reason") == "field_not_recorded":
            field = NAMES.get(op.get("missing_field"), "这个细节")
            summary = f"已找到第{op['episode']}轮的经历，但那次没有记下{field}。"
            checks.append("找到了相关经历，仍缺少这项细节的依据。")
        elif op.get("missing_reason") == "no_matching_episode":
            summary = "还没有找到同时符合这些条件的经历。"
        elif op.get("missing_reason") == "unverified":
            summary = "目前的线索还不足以确认这个细节。"
        elif op["habit"]:
            summary = f"正在核对不同日期的记录，共有 {len(refs)} 条支持来源。"
        else:
            names = list(dict.fromkeys(NAMES[k] for k in op["probes"]))
            summary = "依次核对了" + "、".join(names) + "。" if names else "缺少能定位那次经历的线索。"
            if op["discovered"] > 1:
                checks.append(f"第 {op['discovered']} 次查找时找到了相符的记录。")
        if op["revised"]:
            checks.append("排除了更正前的旧信息。")
    if out.get("style") == "practical":
        count = len(op["constraint_spans"])
        summary = f"打算来自第 {op['goal_source']} 轮，这次用到了 {count} 条限制。"
        if op["event"] == "original":
            checks.append("这次问的是最初的要求。")
        if op.get("revision"):
            checks.append(f"第 {op['revision']} 轮对要求做过调整。")
        if op.get("action") != "none":
            checks.append("建议和已经发生的事分开记录。")
    if out.get("style") == "situation":
        summary = "我从之前的打算和后来补充的限制中找回了你问的部分。"
        if op.get("cleared"):
            checks.append("已区分解除限制与当前仍有效的要求。")
    if (out.get("situation") or {}).get("committed"):
        checks.append("本轮更新了当前任务的短期记忆。")
    if out.get("style") == "place":
        if op["conflict"]:
            summary = "同一物品有不同的实际位置记录，需要进一步核对。"
        elif op["status"] in ("relay", "chain", "source", "closest"):
            summary = "这次查的是引述关系，区分了转述人和持有看法的人。"
        elif op["status"] in ("difference", "same"):
            summary = "已分别读出当事人的看法和关于实际地点的记录。"
        elif op["status"] in ("person", "past", "belief", "compare_missing"):
            summary = "我找到了当事人原先的看法，单凭这个看法还不能证明实际位置。"
        elif op["status"] in ("confirmed", "moved", "present", "verifier"):
            summary = "依据来自直接陈述或后续核实的地点记录。"
        else:
            summary = "我按问题对应的人物和物品检查了可用的位置记录。"
        if "believed" in op["views"]:
            checks.append("单独保留了当事人的看法。")
        if "hearsay" in op["views"]:
            checks.append("没有把转述当作单独核实的结果。")
    if out.get("style") == "claim":
        if op["conflict"]:
            summary = "同一对象有互相冲突的说法，还需要确认。"
        elif op["known"]:
            summary = "找到了你直接陈述或确认过的信息。"
        elif op["status"] == "removed":
            summary = "撤回的信息已停止参与当前判断。"
        else:
            summary = "目前没有足以确认这一点的直接记录。"
        if "hypothetical" in op["views"] or "speculative" in op["views"]:
            checks.append("假设和推测与确认过的信息分开保留。")
        if "hearsay" in op["views"]:
            checks.append("转述仍有独立来源，重复转述不会变成确认。")
        if op["committed"]:
            checks.append("这次变化保留在当前对话的短期记忆中。")
    if out.get("style") == "outcome":
        criterion = op["criterion"]
        if op["action"] in ("observe", "feedback"):
            if op["status"] == "duplicate":
                summary = f"今天已经记录过这个办法对{criterion}的影响，没有重复增加天数。"
            elif op["status"] == "conflict":
                summary = f"这次关于{criterion}的反馈和先前有冲突，暂停采用原来的推荐。"
            else:
                summary = (
                    f"这项体验涉及{criterion}，同一办法在这个方面已有 {op['support'][0]} 天的反馈。"
                )
            if op["committed"]:
                checks.append(f"本次更新后，个人选择权重共有 {op['parameters']} 个参数。")
        elif op["action"] == "basis":
            summary = f"找回前一次推荐所用的{criterion}反馈及各自的来源。"
        else:
            summary = f"根据{criterion}方面的实际体验比较办法。"
            estimates = "、".join(f"{score:+.2f}" for score in op["utilities"])
            checks.append(f"本次读取的效果估计为 {estimates}，范围从 −1 到 +1。")
            if not op["known"]:
                checks.append("依据还不充分，暂时不作个人推荐。")
    if out.get("style") == "interaction":
        if op["intent"] == "query":
            summary = (
                "根据几天里亲自收到的反馈，回忆这一角色的答题风格。"
                if op["angle"] != "unclear"
                else "现有经历不足以确定稳定偏好。"
            )
        elif op["angle"] == "rollback":
            summary = "已经恢复到上一次评价之前的参数状态。"
        elif op["observed"]:
            summary = "已关联刚才的回答和你对答题方式的评价。"
            checks.append("同一天只贡献一次反馈。跨日后才会更新这个角色的长期参数。")
        elif op["angle"] == "mismatch":
            summary = "你评价的答法和刚才的实际回应不一致，暂不更新偏好。"
        elif op["angle"] == "unsure":
            summary = "答题后我又说过话，暂时无法确认你在评价哪一句。"
        else:
            summary = "只参考当下的意愿，未新增长期反馈。"
    if out.get("style") == "request":
        summary = "这次还没有足够的线索确定题意。"
        if op["recognized"]:
            summary = f"识别到算式 {op['expression']}。"
            if op["verified"]:
                summary += "已完成运算并核对结果。" if op["executed"] else "沿用之前核对过的结果。"
            elif op["executed"]:
                summary += "尝试了计算，没有得到可确认的结果。"
            elif op["action"] == "quiet":
                summary += "已记下题意，暂不计算或发言。"
            elif op["action"] in ("decline", "tease", "why"):
                summary += "理解了要求，这次选择先不算。"
            else:
                summary += "这次没有执行计算。"
        elif op["action"] in ("play", "serious", "free"):
            summary = "这一轮调整了接话的方式。"
        if op.get("edit"):
            src = op["edit_source"]
            if op["recognized"]:
                checks.append(
                    f"沿用第{src}轮的题目，替换其中一部分。"
                    if op["edit"] == "revise"
                    else f"从第{src}轮的已核对结果继续。"
                )
            elif op["action"] == "unresolved":
                summary = "你想接着算，但原题还没有可用的结果。"
            elif op["action"] == "clarify":
                summary = "这次没有明确定位到要改的部分，原题保持不变。"
        personal = op.get("experience")
        if personal and personal["changed"]:
            checks.append(
                f"参考了这个角色在 {personal['days']} 个日期的反馈。去掉相关权重，选择会改变。"
            )
        if op["attitude"] == "describe":
            checks.append("你要求解释题意，未把它当成给出答案的指令。")
    if out.get("style") == "quantity":
        if op["action"] == "recall":
            summary = "我找回了前面提到的条件。"
        elif op["verified"]:
            summary = "我核对了涉及的数量、单位和已知条件。"
        else:
            summary = "目前的数量或归属信息还不够明确。"
        if op["committed"]:
            checks.append("本轮数量已写入短时记忆。")
    if out.get("style") == "episode":
        if op["relation"] == "observation":
            summary = "这轮更新了物品和位置之间的关系。"
        else:
            summary = f"这次回答用到了 {len(op['edges'])} 条有来源的关系。"
        checks.extend(
            f"第 {edge['turn']} 轮更新了第 {edge['replaces']} 轮的记录。"
            for edge in op["edges"] if edge["replaces"]
        )
    if out.get("style") == "day_memory":
        if op.get("action") == "withdraw":
            summary = ("这次撤回只移除了与这件事对应的经历。" if op["changed"]
                       else "你收回了这个说法，当前没有找到与它对应的记忆。")
        elif op.get("action") == "replace":
            summary = "这次更正会取代相同线索下的旧说法。"
        elif op.get("action") == "event":
            summary = ("不同日期的经历都指向了这件事。" if op["repeated"]
                       else "这是一次具体的经历，还不能确定它是不是习惯。")
        elif op["selected"]:
            summary = "我从积累的记忆权重中找到了相符的经历。"
            checks.append(f"匹配到 {op['candidates']} 组线索，选中的经历有 {len(refs)} 个记录日期。")
        else:
            summary = "找到了相关线索，但还不能从这些经历中确定唯一的答案。"
    if out.get("style") == "role_prompt":
        summary = {
            "cast": "这轮设定了要扮演的人物，人物特征和名字分开记录。",
            "exit": "这轮结束了角色扮演。",
            "stay": "你希望延续刚才的角色。",
            "previous": "这轮换回了之前的人物。",
            "swap": "你和我在戏里的身份刚刚互换。",
            "assign": "这轮补充了你扮演的人物。",
            "who": "这轮问的是我在戏里的身份。",
            "partner": "这轮问的是你在戏里的身份。",
            "alias": "这轮询问角色名字，角色的身份和名字分别核对。",
            "personality": "这轮回看了角色的性格设定。",
            "join": "你邀请当前角色一起参加活动。",
            "act": "这轮让当前角色做一个动作。",
            "encourage": "这轮想得到角色的鼓励。",
            "company": "这轮想要角色陪伴。",
        }.get(op.get("intent"), "你描述了想让我扮演的人物，还可以补充名字或场景。")
        if op.get("selection_source"):
            checks.append(f"沿用第{op['selection_source']}轮调整后的角色分工。")
    if out.get("style") == "role_goal":
        summary = "这句回应沿用当前角色的目标和眼前的阻碍。"
        if op.get("mood_source"):
            checks.append("角色的情绪也参与了这次选择。")
    if out.get("style") == "participants":
        relation = "传话的起点、经手人和收话人" if op["family"] == "relay" else "谁来教、谁来学"
        if op["known"]:
            summary = f"我按这段对话里的说话方向，核对了{relation}。"
        else:
            summary = f"还缺少足够的线索来确定{relation}。"
        if op["edit"] in ("join", "invert", "edit"):
            checks.append("用这一轮的补充更新了短时人物关系。")
    if out.get("style") == "language":
        summary = "本轮只读取当前文字，未把里面的内容写入经历。"
        if op.get("extended"):
            checks.append("这条输入较长，由本机语言模型直接处理。")
        if op.get("model"):
            checks.append(f"本机 Adhara2 输入 {op['input_tokens']} 个词元，生成 {op['output_tokens']} 个词元。")
    if out.get("style") == "verbatim":
        count = op["count"]
        if op["operation"] == "span":
            a, b = op["range"]
            summary = f"你要求原样复述。我从这句话中选出了要读的 {count} 个字符，保留原有的写法。"
            if text[a:b] == out["text"]:
                checks.append(f"已逐字比对本轮输入的第 {a + 1} 至 {b} 个字符，内容一致。")
        elif op["operation"] == "echo":
            summary = "上一条跟读指令仍有效，本轮复述整条消息。"
            if text == out["text"]:
                checks.append("已与输入全文逐字比对。")
        elif op["operation"] in ("target", "last_user", "last_reply"):
            part = {"last_user": "你发来的原话", "last_reply": "我的答复", "target": "上次复述的内容"}[
                op["operation"]
            ]
            summary = f"按你的要求，取出第 {op['source']} 轮中{part}。"
        else:
            summary = {
                "continuous": "你希望我持续跟读，后续消息按原文复述。",
                "once": "你要我只跟读下一条消息。",
                "stop": "你希望结束跟读，恢复普通对话。",
            }[op["operation"]]
    if out.get("channel") == "calendar" and act == "time_ask":
        if not refs:
            summary = "我尝试用日期和已有线索定位这次经历，还没找到能确认的记录。"
        elif out.get("linked") and len(refs) > 1:
            summary = "我先用你给的线索定位日期，再从同一天的记录里找你问的那件事。"
            checks.append("本次回忆关联了不同来源的事件。")
        elif out.get("linked"):
            summary = "这次我沿用了前一个问题的时间或目标，并结合这一轮的提示回忆。"
        else:
            summary = "我在按日期变化的记忆中查找这段经历。"
    if out.get("style") == "social_subject":
        from .social_subject import describe_view

        summary = describe_view(before, after, text, day, out["speaker_view"], checks)
    if out.get("style") == "affective":
        from .affective_bridge import evidence

        summary = evidence(out["affective"], before, after, text, day, refs, checks)
    if (
        not summary
        and getattr(after, "acquired", None) is not None
        and f.get("evidence") not in (None, "dialogue")
    ):
        summary = memory_summary(after, f, checks, day)
    if not summary:
        if out.get("voluntary"):
            if out.get("pending_work") or out.get("work") not in ("none", None, "wait"):
                summary = "这条补充来自正在进行的模拟任务。"
            elif out.get("style") in ("story", "twist", "spark") or out.get("continuation") in (
                "story",
                "ending",
            ):
                summary = "这次没有新的提问。我沿着之前的故事继续了一小段。"
            elif out.get("mood") in MOODS:
                summary = f"这次是主动补充。此前保留的情绪判断是「{MOODS[out['mood']]}」。"
            else:
                summary = "这次没有新提问，是沿着上一段对话主动补充的。"
        elif act in ROLES and role in ROLES:
            summary = f"我把这句理解为切换角色。接下来以{ROLES[role]}的身份回应。"
        elif topic == "greet":
            summary = "我把这句话当作问候。先简单打个招呼，把接下来聊什么留给你。"
        elif topic in SUBJECT:
            summary = "我的理解是，" + SUBJECT[topic] + "。"
        elif act in MOODS:
            summary = f"从你这次的表达里，我读到的是「{MOODS[act]}」。这只是对语气的判断。"
        elif out.get("style") == "recall":
            summary = "我从先前提到的内容中取出了一段与这次提问相关的记录。"
        elif social.get("owner") == "other":
            summary = "这句话更像是在讲别人的情况。我暂时没把对方的感受算作你的。"
        else:
            summary = "这句话的具体意图我还没判断清楚。"
        if t == "idea_love" and out.get("style") == "idea_love":
            summary += "这次回答着重解释这种感受，和直接表态是否喜欢你有区别。"
        if t == "affinity_why" and out.get("style") == "affinity_why":
            summary += "这里的重点是解释缘由，单说喜欢还没有回答完整。"
        if role in ROLES and act not in ROLES:
            summary += f"当前仍在扮演{ROLES[role]}。"
        if f.get("form") == "short" and topic not in ("brief", "binary"):
            summary += "你还要求简短作答。"
        if (
            social.get("owner") == "self"
            and social.get("feeling") in MOODS
            and act not in MOODS
            and topic != "recovery"
        ):
            summary += f"同时，我从这句话里读到一点{MOODS[social['feeling']]}的感觉。"
        if f.get("evidence") == "dialogue" and text and refs and before.acquired.attention.previous:
            prior = before.acquired.attention.previous
            if prior.source in refs:
                contrast = before.system.learning.attend(
                    before.acquired,
                    text,
                    before.turn + 1,
                    day.toordinal(),
                    before.active_role,
                    without="focus",
                    event=(out.get("reflection") or {}).get("event", ""),
                )
                if not contrast.response or contrast.response.style != f.get("style"):
                    summary += f"这句还承接了第{prior.source}轮的话题。"
                    checks.append("清空短期专注后，模型选择了不同的回答方式。")
    scope = out.get("utterance_scope") or {}
    if scope.get("kind") == "mixed":
        checks.append("这句话包含不同用途的片段，已分开判断哪些内容能作为经历。")
    if out.get("corrected"):
        summary = "我按你刚才的纠正更新了这一轮的判断。" + summary
        checks.append("已用更新后的参数核对意图，未重复写入这条消息。")
    if social.get("owner") and social.get("request") == "listen":
        checks.append("检测到先倾听的请求。")
    register = out.get("presentation") or (out.get("operation") or {}).get("presentation")
    if register:
        source = register["source"]
        desc = "比较简短" if register["aim"] == "compact" else "比较详细"
        checks.append(f"沿用第{source}轮的表达偏好，在同一意思的候选中选了{desc}的说法。")
        if source not in refs:
            refs.append(source)
    if out.get("used_preview"):
        checks.append("本轮采用了上一轮生成回复时并行做出的预判。")
    return dict(summary=summary, checks=checks, sources=refs, model="Galaxy N1 · 语义与证据摘要")


@torch.inference_mode()
def explain(before, after, text, day, out, started):
    if not out.get("text") and out.get("style") != "request":
        return
    try:
        data = describe(before, after, text, day, out)
    except (ValueError, AttributeError, IndexError, KeyError, RuntimeError, TypeError):
        # Losing optional diagnostics may not change the reply or prevent a successful turn.
        data = dict(
            summary="这轮未能完整复核判断依据。", sources=[], model="Galaxy N1", checks=["摘要不可用"]
        )
    data["elapsed_ms"] = round((perf_counter_ns() - started) / 1e6, 3)
    out["deliberation"] = data
