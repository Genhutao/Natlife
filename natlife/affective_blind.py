"""Prospective handwritten transfer split. Training code must not import this module.

The final action and participant states are checked at selected turns, not
only at the end of a dialogue. The comparison group includes both matching
and conflicting participant reports. Empty record means no grounded claim.
"""

# Each row is (dialogue text, action, user, counterpart). A day boundary is
# represented separately so the model never receives a reminder in words.
CASES = {
    "source_reversal": [
        ("小唐通知我，说她这两天一直闷闷不乐。", "acknowledge_other", "unknown", "sad"),
        ("其实轮到我上场，我心里特别激动，开心坏了。", "empathize", "happy", "sad"),
        ("说说刚刚咱俩分别什么感受？", "compare", "happy", "sad"),
        ("她是啥心情来着？", "ask_other", "happy", "sad"),
    ],
    "mixed_ownership": [
        ("弟弟考得好挺高兴的，我倒觉得好委屈。", "empathize", "hurt", "happy"),
        ("有没有弄混呀？我心里是什么滋味？", "ask_self", "hurt", "happy"),
        ("那我弟是什么反应？", "ask_other", "hurt", "happy"),
    ],
    "simultaneous": [
        ("心里空落落的，感觉好孤独。你先听，别急着给解决办法。", "listen", "lonely", "unknown"),
        ("我想接着倒倒苦水。", "listen", "lonely", "unknown"),
        ("话都倒完了，能帮我想个招了么？", "advice", "lonely", "unknown"),
        ("我说的是哪种感受？", "ask_self", "lonely", "unknown"),
    ],
    "implicit_carry": [
        ("让我先讲吧，暂时不需要主意。", "listen", "unknown", "unknown"),
        ("昨天到现在一直在忙，我累得够呛。", "listen", "tired", "unknown"),
        ("那你现在给点建议呢？", "advice", "tired", "unknown"),
    ],
    "conflicting": [
        ("这件事让我十分窝火。", "empathize", "angry", "unknown"),
        ("讲错了，我才没生气，是一想到登台就紧张。", "empathize", "nervous", "unknown"),
        ("所以我的感受到底是啥？", "ask_self", "nervous", "unknown"),
    ],
    "day": [
        ("我有点害怕，别丢下我。", "empathize", "afraid", "unknown"),
        (None, None, None, None),
        ("你还知道我眼下什么心情吗？", "clarify", "unknown", "unknown"),
    ],
    "fiction": [
        ("剧本里男主的原话是「我好寂寞啊」，你接他的戏。", "pass", "unknown", "unknown"),
        ("我本人心情如何？", "clarify", "unknown", "unknown"),
    ],
    "quoted_view": [
        ("朋友在电话里冲我喊：‘我生气了！’", "acknowledge_other", "unknown", "angry"),
        ("有没有看出来我的心情？", "clarify", "unknown", "angry"),
        ("那来电话那位呢，他是什么心情？", "ask_other", "unknown", "angry"),
    ],
    "ambiguous": [
        ("她把门关得特响。", "pass", "unknown", "unknown"),
        ("你觉得她是啥心情？", "clarify", "unknown", "unknown"),
    ],
    "switch": [
        ("我好失落，先听我絮叨就行。", "listen", "sad", "unknown"),
        ("心情这段翻篇吧，换个话题。", "pass", "unknown", "unknown"),
        ("下个月是几月份？", "pass", "unknown", "unknown"),
        ("我这会儿情绪怎么样？", "clarify", "unknown", "unknown"),
    ],
    "mood_and_change": [
        ("她说她心里慌得很。", "acknowledge_other", "unknown", "nervous"),
        ("我也一样。", "empathize", "nervous", "nervous"),
        ("后来我就放心了。", "empathize", "relieved", "nervous"),
        ("我跟她此刻心情还一样吗？", "compare", "relieved", "nervous"),
    ],
    "negated": [
        ("要说我心里一点都不难过，那是假的。", "empathize", "sad", "unknown"),
        ("之前确实不好受，不过这会儿已经缓过劲了。", "empathize", "relieved", "unknown"),
        ("我现在的感受是什么？", "ask_self", "relieved", "unknown"),
    ],
    "denial": [
        ("最近老觉得特别孤单。", "empathize", "lonely", "unknown"),
        ("不对，孤单那个词用错了，收回。", "clarify", "unknown", "unknown"),
        ("我这会儿啥感觉？", "clarify", "unknown", "unknown"),
    ],
    "correction": [
        ("今天真高兴，拿了个第一！", "empathize", "happy", "unknown"),
        ("刚说的是我室友啦，我一点也不清楚自己什么感觉。", "acknowledge_other", "unknown", "happy"),
        ("你能分清我和他各自的感受吗？", "clarify", "unknown", "happy"),
    ],
    "no_guess": [
        ("你能表演一下那种快气炸了的样子吗？", "pass", "unknown", "unknown"),
        ("‘紧张’这个词的近义词有哪些？", "pass", "unknown", "unknown"),
        ("你觉得我是在紧张吗？", "clarify", "unknown", "unknown"),
    ],
    "other_denial": [
        ("我担心钱不够。", "empathize", "worried", "unknown"),
        ("姐姐说她现在很开心，手里的活儿快弄完了。", "acknowledge_other", "worried", "happy"),
        ("我姐更正了，原来不是开心，是松了口气。", "acknowledge_other", "worried", "relieved"),
        ("你记得咱俩是什么感受不？", "compare", "worried", "relieved"),
    ],
    "recover_speech": [
        ("暂时别吱声，让我安静会。", "silence", "unknown", "unknown"),
        ("好啦，我想听听你的看法，怎么弄比较好？", "advice", "unknown", "unknown"),
    ],
    "no_reuse": [
        ("她现在真的很焦虑。", "acknowledge_other", "unknown", "worried"),
        ("我先去洗手。", "pass", "unknown", "worried"),
        ("我回来了。", "pass", "unknown", "worried"),
        ("东西带上了吗？", "pass", "unknown", "worried"),
        ("嗯，放在车里了。", "pass", "unknown", "worried"),
        ("车开到哪一层？", "pass", "unknown", "worried"),
        ("刚才说她啥心情了来着？", "clarify", "unknown", "unknown"),
    ],
    "no_identity": [
        ("我扮演同学，你扮演很激动的班长。", "pass", "unknown", "unknown"),
        ("你还喜欢听音乐吗？", "pass", "unknown", "unknown"),
        ("我愿意教你怎么打结。", "pass", "unknown", "unknown"),
    ],
    "unknown_peer": [
        ("真是心慌，越等越紧张。", "empathize", "nervous", "unknown"),
        ("她也和我一样吗？", "clarify", "nervous", "unknown"),
    ],
}
