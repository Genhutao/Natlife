"""Fresh minimal pairs, including absent evidence and multiple possible speakers.

Evaluation only. The reader's tokenizer sees none of these normalized strings
during training of the new heads. Historic collisions are reported separately.
"""


def prompts():
    for w in ("藕圆", "露比", "小梨", "枫糖", "沙沙", "阿闻", "方知知", "泡芙团", "咕唧", "川川"):
        for p, k in (
            ("我没说我叫X呀", "deny_label"),
            ("我从来没说过我叫X", "deny_label"),
            ("我可没有让你叫我X", "deny_label"),
            ("我不叫X，别记错了", "reject_label"),
            ("我的名字才不是X呢", "reject_label"),
            ("别再管我叫X了", "reject_label"),
            ("你叫我X就行啦", "my_name"),
            ("我叫X，见到你很开心", "my_name"),
            ("说到我自己，我叫X", "my_name"),
            ("我没有说我叫夏天，我叫X", "my_name"),
            ("那只仓鼠也叫X", "pass"),
            ("我叫X回家吃饭了", "pass"),
            ("你先陪我念一句「我叫X」", "recite"),
            ("你别叫我去接X呀", "pass"),
        ):
            yield p.replace("X", w), k, "我叫" + w if k == "recite" else "" if k == "pass" else w
    for k, texts in {
        "origin": "选N1这个名当初是怎么想的呀|我想打听下你名儿的由来|为什么偏偏选这个名字呢|我是想问起名的时候怎么考虑的|这个称呼背后有啥故事不|那你这名儿又是打哪儿来的|我想打听一下，你当时取名字的缘故|N1这个名字有什么讲究|你叫这个是出于什么考虑|能介绍一下你名字的来历么",
        "relate": "有听出来我这两句话之间的联系不|我刚才那两个问题是一个意思吗|我前面那两句想问的有啥共同点|我之前那两问意思一样吗|你听懂上一句和上上一句的关联了吗|我这两句有什么关系啊|前后两句话问的是同一件事吗|能说说前面两个问题有什么联系吗",
        "curious": "你就不想知道我为啥让你复述吗|你不想知道我为什么让你这么叫吗|你难道就不好奇我干吗让你学这个|你不想知道我是怎么想的嘛|你难道不好奇我怎么突然让你算这个吗",
        "say_label": "只叫一声我的名字吧|你能不能就喊一下我的名字|叫声我的小名听听|现在叫我一声名字就行|喊一下我的昵称听听呗",
        "not_address": "叫我早起是不可能的|叫我去见他我是真不想去|叫我每天跑五公里？我做不到|叫我去睡觉我也睡不着|叫我上台可真难为我",
        "pass": "你的名字怎么写|为啥叫你干这个|我这名字有什么含义|你的名字是什么|我为什么会叫这个名字|她为什么叫安娜|叫我帮忙？|请你说你叫什么|你叫什么名字呀|那两个人认识吗|这两句话谁说的|我挺喜欢你的名字|我叫你喵一声呀|我想接着做上一题|听我说完好吗|你爱你自己吗|你知道我为什么难受么|你为何爱我|你知道这两个数有什么联系吗|你们有关系吗|我也想改个昵称|你是个女巫，叫林铃|你自己取个名字吧|我没听见你叫|先别算|为什么叫我去吃饭|我叫什么名字来着|这两个地方是挨着的吗",
        "call": "你也叫叫看嘛|你先叫三声试试吧|那你学着叫两下嘛|让我听你叫一声好嘛",
    }.items():
        for t in texts.split("|"):
            yield t, "ask_my_name" if t == "我叫什么名字来着" else k, ""
