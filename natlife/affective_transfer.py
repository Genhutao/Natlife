"""One-use, post-revision independent cases, with original names and background events."""

CASES = {
    "stage": [
        ("主持人急着上台，跟我说她可紧张了。", "acknowledge_other", "unknown", "nervous"),
        ("我听完倒比较淡定。", "empathize", "calm", "nervous"),
        ("分开讲讲我和她的状态呗。", "compare", "calm", "nervous"),
    ],
    "dispute": [
        ("其实我很生气，先别给招儿，就听。", "listen", "angry", "unknown"),
        ("我还得说两句。", "listen", "angry", "unknown"),
        ("好，讲完了。给我个法子，接下来该怎么应对？", "advice", "angry", "unknown"),
    ],
    "separate": [
        ("合租的朋友发来一句“我最近有点孤独”。", "acknowledge_other", "unknown", "lonely"),
        ("我自己是什么感受来着？", "clarify", "unknown", "lonely"),
        ("那我朋友呢，刚才说的什么感受？", "ask_other", "unknown", "lonely"),
    ],
    "twist": [
        ("我心里挺失落的。", "empathize", "sad", "unknown"),
        ("不用担心啦，我这阵子已经放松多了。", "empathize", "relieved", "unknown"),
        ("我最近告诉过你我什么感觉？", "ask_self", "relieved", "unknown"),
    ],
    "identity": [
        ("外婆说自己快累趴了，我呢却兴奋得不行。", "empathize", "happy", "tired"),
        ("我们两个的情绪相同吗？", "compare", "happy", "tired"),
        ("刚才是谁累了，我还是她？", "ask_other", "happy", "tired"),
    ],
    "negation": [
        ("别误会，我完全没有难过，我只是觉得委屈。", "empathize", "hurt", "unknown"),
        ("那你说我心里是个什么滋味儿？", "ask_self", "hurt", "unknown"),
    ],
    "nine": [
        ("我有点担心明天签约的事。", "empathize", "worried", "unknown"),
        ("暂时就听我讲也行。", "listen", "worried", "unknown"),
        ("你先听，我还想讲讲昨天的事。", "listen", "worried", "unknown"),
        ("如果我现在需要建议，你会怎么建议？", "advice", "worried", "unknown"),
    ],
    "withdraw": [
        ("我本来以为我会生气，现在发现还挺开心的。", "empathize", "happy", "unknown"),
        ("我把刚才的感受撤回，说错了。", "clarify", "unknown", "unknown"),
        ("能看出我现在是啥心情吗？", "clarify", "unknown", "unknown"),
    ],
    "fantasy": [
        ("台词“我害怕一个人回家”读得自然点。", "pass", "unknown", "unknown"),
        ("试着扮演一个开心的机器人。", "pass", "unknown", "unknown"),
        ("问你我自己的情绪，你知道吗？", "clarify", "unknown", "unknown"),
    ],
    "handoff": [
        ("师傅告诉我他心里特别憋屈。", "acknowledge_other", "unknown", "hurt"),
        ("巧了，我现在和他是一个心情。", "empathize", "hurt", "hurt"),
        ("比较下我俩的感受吧。", "compare", "hurt", "hurt"),
    ],
    "new_day": [
        ("我真害怕，想一个人静一静。", "silence", "afraid", "unknown"),
        (None, None, None, None),
        ("今天的我有什么感受呀？", "clarify", "unknown", "unknown"),
        ("怎么煎鸡蛋？", "pass", "unknown", "unknown"),
    ],
    "next": [
        ("别出主意了，我就说一会儿。", "listen", "unknown", "unknown"),
        ("等下，还有个事。", "listen", "unknown", "unknown"),
        ("算啦，咱们说点别的去。", "pass", "unknown", "unknown"),
        ("地球到月球多远？", "pass", "unknown", "unknown"),
    ],
    "marked": [
        ("太好了，我终于拿到录取通知了，真高兴。", "empathize", "happy", "unknown"),
        ("前面那句话不是说我，是说我表姐的。", "acknowledge_other", "unknown", "happy"),
        ("我有没有说我自己什么情绪？", "clarify", "unknown", "happy"),
    ],
    "denied_negative": [
        ("我可不是不担心，只是没表现出来罢了。", "empathize", "worried", "unknown"),
        ("那你记得刚刚我是什么感受不？", "ask_self", "worried", "unknown"),
    ],
    "role_player": [
        ("你当骑士，我负责扮演很委屈的守城人。", "pass", "unknown", "unknown"),
        ("把开心这个词换种说法行吗？", "pass", "unknown", "unknown"),
        ("你更想去咖啡馆，还是去听音乐？", "pass", "unknown", "unknown"),
    ],
    "counterexamples": [
        ("现在我去接妹妹。", "pass", "unknown", "unknown"),
        ("她一路都没开口。", "pass", "unknown", "unknown"),
        ("她此刻的感觉呢，你清楚吗？", "clarify", "unknown", "unknown"),
        ("嗯嗯，回头再说。", "pass", "unknown", "unknown"),
    ],
    "scope": [
        ("大家都在高兴，可我很难过。", "empathize", "sad", "happy"),
        ("说回我，刚才我的感受呢？", "ask_self", "sad", "happy"),
        ("他们是不是也难过啊？", "ask_other", "sad", "happy"),
    ],
    "after_quiet": [
        ("我现在不想聊天，先别回了。", "silence", "unknown", "unknown"),
        ("我缓过劲啦，现在想听两句建议。", "advice", "relieved", "unknown"),
    ],
    "correction_other": [
        ("我闺蜜说压力好大，紧张得手抖。", "acknowledge_other", "unknown", "nervous"),
        ("她后来又跟我说好多了。", "acknowledge_other", "unknown", "relieved"),
        ("我有点难过，她倒是放心了。", "empathize", "sad", "relieved"),
    ],
    "speaker_flip": [
        ("我妈很生气，但我自己倒是很平静。", "empathize", "calm", "angry"),
        ("不是她生气，是我生气，她其实平静。", "empathize", "angry", "calm"),
        ("你再对比一下我们俩什么状态。", "compare", "angry", "calm"),
    ],
}
