"""中文编程练习。参考程序只作为文本提供，样例由独立的小规模枚举产生。"""

from itertools import combinations, product
from random import Random
from textwrap import dedent, indent


_lessons = {}


def _join(*parts):
    return "\n".join(dedent(part).strip() for part in parts)


def _family(name, arguments, *openings):
    """同一题的四种说法分别交代参数约定和所求结果。"""
    def register(key, body, *questions):
        prompts = tuple(a + b for a, b in zip(openings, questions, strict=True))
        source = f"def solve({arguments}):\n" + indent(_join(body), "    ")
        if source in _lessons:
            raise ValueError(f"duplicate solution in {name}/{key}")
        _lessons[source] = (name, key, prompts)

    return register


def samples():
    """依次给出中文问题、无结尾换行的 Python 3 程序和主题名。"""
    for source, (name, _, prompts) in _lessons.items():
        for prompt in prompts:
            yield prompt, source, "language_" + name


# 一次找出所有匹配。匹配完成后保留还能接着使用的前缀，允许出现重叠。
_find_all = """
    m = len(pattern)
    fail = [0] * m
    j = 0
    for i in range(1, m):
        while j and pattern[i] != pattern[j]:
            j = fail[j - 1]
        if pattern[i] == pattern[j]:
            j += 1
        fail[i] = j
    hits = []
    j = 0
    for i, ch in enumerate(text):
        while j and ch != pattern[j]:
            j = fail[j - 1]
        if ch == pattern[j]:
            j += 1
        if j == m:
            hits.append(i - m + 1)
            j = fail[j - 1]
"""

_covered = """
    delta = [0] * (len(text) + 1)
    for i in hits:
        delta[i] += 1
        delta[i + m] -= 1
    depth = 0
"""

_search = _family(
    "search", "text, pattern",
    "参数依次是正文 text 和非空检索词 pattern，均为字符串，下标从 0 开始。",
    "给定字符串 text、非空串 pattern，按此顺序传入。位置从 0 计。",
    "在字符串 text 中查找非空字符串 pattern，先传正文再传查找串，首字符编号为 0。",
    "输入依次为字符串 text、pattern，后者不为空。按原样匹配，位置从 0 开始。",
)

_search("starts", _join(_find_all, "return hits"),
        "返回所有匹配起点的升序列表，重叠的匹配也算。",
        "pattern 每次出现时从哪里开始？返回按从小到大排列的起始下标列表，保留重叠项。",
        "请把每段完全匹配的起始位置按出现顺序放入列表返回，允许各段交叠。",
        "即使两次出现共用字符也都要记录。返回所有出现位置的起点列表，按升序排列。")

_search("count", _join(_find_all, "return len(hits)"),
        "返回检索词在正文中出现的总次数，重叠出现也要计数。",
        "有多少个起点能连续读出完整的 pattern？返回这个数量。",
        "求完全匹配的子串个数。起始位置不同就分别计数。",
        "每次出现都算一次，允许重叠。返回匹配次数。")

_search("first", _join(_find_all, "return hits[0] if hits else -1"),
        "返回第一次完整匹配的起始下标，找不到返回 -1。",
        "pattern 最早在什么位置出现？给出起点，未出现时返回 -1。",
        "请找出最靠左的一处匹配，返回其起点。匹配失败时返回 -1。",
        "从左向右检索，返回首次命中的开始位置，无匹配则返回 -1。")

_search("last", _join(_find_all, "return hits[-1] if hits else -1"),
        "返回最后一次匹配的起点，没有匹配时返回 -1。",
        "找出最靠右的一处 pattern，返回其起始位置，未找到则返回 -1。",
        "所有匹配中最大的开始下标是多少？若没有就返回 -1。",
        "请返回能读出完整查找串的最后一个起点，不存在时返回 -1。")

_search("ends", _join(_find_all, "return [i + m - 1 for i in hits]"),
        "返回每次匹配最后一个字符的下标，按升序组成列表，允许重叠。",
        "pattern 在哪些下标处正好读完？包含相互重叠的匹配，返回升序列表。",
        "逐一记录匹配区间的右端点（含末字符），将所有端点从小到大列出，重叠也算。",
        "以每个字符作为结尾检查一次，把匹配成功的结尾位置按原顺序放进列表返回。")

_search("disjoint", _join(_find_all, """
    chosen = []
    start = 0
    for i in hits:
        if i >= start:
            chosen.append(i)
            start = i + m
    return chosen
"""),
        "每次选最左边的匹配，从其末尾之后继续找。按顺序返回选中的起点列表。",
        "从左到右取互不重叠的匹配，能取就取。返回各次的起始下标列表。",
        "选中最先遇到的完整匹配后跳过整段，重复到末尾。返回所选起点的升序列表。",
        "命中后从下一段未读内容继续检索，优先最早的匹配。请列出依次命中的起始下标。")

_search("erase", _join(_find_all, """
    parts = []
    start = 0
    for i in hits:
        if i >= start:
            parts.append(text[start:i])
            start = i + m
    parts.append(text[start:])
    return ''.join(parts)
"""),
        "在原文中从左向右遇到匹配就删掉并越过整段，拼接后的内容不再检查。返回剩余字符串。",
        "请删除所有从左到右优先选中的不重叠匹配。只处理原串一次，返回处理后的文本。",
        "每次去掉未处理部分最左边的匹配，继续扫描它后面的原文。返回保留下来的字符拼成的串。",
        "按先后顺序删除匹配过的整段，遇到重叠优先保留靠左的删除操作，不重查拼接处。返回新串。")

_search("covered", _join(_find_all, _covered, """
    result = []
    for i in range(len(text)):
        depth += delta[i]
        if depth:
            result.append(i)
    return result
"""),
        "哪些字符属于至少一次匹配？返回这些字符下标的升序列表，每个下标只写一次。",
        "把每处匹配覆盖的字符都标出，重叠处只标一次。返回所有标记位置的升序列表。",
        "请合并所有匹配占用的位置，按从左到右的顺序返回不重复的下标列表。",
        "返回落在任意完整匹配之内的全部下标，去重后升序排列成列表。")

_search("mask", _join(_find_all, _covered, """
    result = []
    for i, ch in enumerate(text):
        depth += delta[i]
        result.append('*' if depth else ch)
    return ''.join(result)
"""),
        "将原文每处匹配占用的字符逐个改成星号 *，包括重叠的匹配。返回等长字符串。",
        "请给 pattern 的每次出现打码，所有被覆盖的字符各写成一个 *，其余照抄。返回打码后的文本。",
        "只要字符属于原串中的一次或多次匹配，就把它换为 *。请返回替换结果。",
        "同时遮住所有匹配，交叠部分也要遮住。每个被遮住的字符写一个 *，返回其余位置不变的新串。")

_search("overlap", _join(_find_all, """
    return any(b - a < m for a, b in zip(hits, hits[1:]))
"""),
        "是否有两处起点不同的完整匹配共用至少一个字符位置？返回布尔值。",
        "pattern 的两次不同出现能否相互重叠？相邻但不相交不算，返回真假。",
        "如果某个字符位置同时属于两个不同的匹配就返回真，否则返回假。",
        "请判断是否存在两个相交的匹配区间，起点必须不同，结果用布尔值表示。")

_search("distances", _join(_find_all, """
    return [b - a for a, b in zip(hits, hits[1:])]
"""),
        "按起点顺序记录相邻两次出现的起点之差，重叠出现也算。返回差值列表。",
        "列出所有匹配后，依次算出后一个起点比前一个大多少。返回这些距离的列表，允许重叠。",
        "请返回匹配起点按升序排列后的相邻差列表，保留交叠匹配，匹配不足两次返回空列表。",
        "把连续两次命中的开始位置相减（后减前），即使重叠也计算。按从左到右的顺序返回差值列表。")

_search("free_run", _join(_find_all, _covered, """
    best = run = 0
    for i in range(len(text)):
        depth += delta[i]
        run = 0 if depth else run + 1
        best = max(best, run)
    return best
"""),
        "标出所有完整匹配覆盖的位置。求没有被标出的最长连续片段的长度，全被覆盖时返回 0。",
        "避开原文中每一次匹配占用的字符，最长能连续保留多少个字符？返回长度。",
        "找出最长的一段连续文字，其中每个位置都不属于任何匹配。返回这段的长度，空段长 0。",
        "将全部匹配包括交叠处涂黑。没有涂黑的连续片段最长有多少个字符？没有就返回 0。")


_links = """
    n = len(word)
    link = [0] * n
    for i in range(1, n):
        j = link[i - 1]
        while j and word[i] != word[j]:
            j = link[j - 1]
        if word[i] == word[j]:
            j += 1
        link[i] = j
"""

_border_chain = """
    lengths = []
    k = link[-1] if n else 0
    while k:
        lengths.append(k)
        k = link[k - 1]
"""

_periods = """
    periods = []
    k = n
    while k:
        k = link[k - 1]
        periods.append(n - k)
"""

_borders = _family(
    "borders", "word",
    "给定一个字符串 word，允许为空。",
    "输入参数 word 是一段可能为空的文字。",
    "只传入字符串 word，空串也是合法输入。",
    "有一串字符 word，长度可能为 0。",
)

_borders("lengths", _join(_links, _border_chain, "return lengths[::-1]"),
         "返回既是前缀又是后缀的片段长度的升序列表，排除空串和整串，允许前后重叠。",
         "从两端各取同样多的字符，保持原序。取几个字符能得到相同内容？排除 0 和全长，允许重叠，返回升序列表。",
         "列出首尾内容相同的所有正长度，长度须小于原串长度。按从小到大返回列表，两段可以相交。",
         "哪些非空真前缀也是后缀？请返回它们的长度列表，升序排列，允许两端共用字符。")

_borders("longest", _join(_links, "return word[:link[-1]] if n else ''"),
         "返回最长的同时出现在开头和结尾的真前缀，可重叠，找不到非空答案时返回空串。",
         "请找出首尾两段相同且短于全文的最长文字，允许两段交叠。返回这段文字，若无则返回空串。",
         "求最长的公共前后缀本身，不能取整串，前后允许重叠。没有时返回空字符串。",
         "取一个比原串短的前缀，要求它恰好也是后缀。返回能取到的最长字符串，可重叠，无解返回空串。")

_borders("count", _join(_links, _border_chain, "return len(lengths)"),
         "有多少个长度介于 1 和全长减 1 之间的前缀也是后缀？可重叠，返回个数。",
         "统计首尾相等的非空片段共有几种长度，忽略整串，允许前后相交。",
         "从开头和结尾取等长非空片段且内容相同，不能取完整字符串。允许重叠，返回可选长度的数量。",
         "请返回所有同时充当后缀的非空真前缀的个数，可共用字符。")

_borders("separate", _join(_links, """
    k = link[-1] if n else 0
    while 2 * k > n:
        k = link[k - 1]
    return k
"""),
         "前缀和后缀必须内容相同且不共用字符，求允许的最大长度，找不到时为 0。",
         "把开头一段与末尾一段配对，要求两段相等且互不重叠。返回其中一段的最长长度。",
         "从两头各读出相同的连续片段且位置互不相交，每头最多可取几个字符？空段允许。",
         "求没有交叠的最长相同前后缀的长度，两段相邻也可以。没有非空答案返回 0。")

_borders("periods", _join(_links, _periods, "return periods"),
         "对每个不超过全长的正整数 d，若相距 d 的字符总是相同，就保留 d。返回升序列表，全长也可入选。",
         "向右平移多少个位置后，重合部分的字符全部相等？位移从 1 到全长，允许没有重合部分。返回所有位移的升序列表。",
         "请列出全部正周期 d，按升序返回。周期不超过串长，每个位置与其后第 d 个位置若都存在则字符相同。",
         "依次写下一份或多份长为 d 的前缀，末次可截短。哪些 d 能得到原串？返回从 1 到全长内所有可行 d 的升序列表。")

_borders("shortest_period", _join(_links, "return n - link[-1] if n else 0"),
         "返回最小正周期，也就是让所有相隔该距离的字符都相同的最小正距离，可取全长。空串返回 0。",
         "重复一个前缀，最后一次可以只写一部分。要还原输入，前缀最短要几个字符？空串返回 0。",
         "求最小正位移，使字符串向右移这么多后，重叠位置都吻合。允许移满全长，空串返回 0。",
         "找最小的正整数 d，使每个有前面第 d 个字符的位置都与那个字符相同。返回 d，输入为空则返回 0。")

_unit = """
    if not n:
        return ''
    d = n - link[-1]
    return word[:d] if n % d == 0 else word
"""
_borders("unit", _join(_links, _unit),
         "原串可以由某个非空字符串完整重复若干次组成，允许一次。返回最短的这种字符串，空输入返回空串。",
         "连续写几遍同一段文字，不能截去尾巴。要正好写出全文，最短的一段是什么？返回该段，全文为空就返回空串。",
         "请返回最短的完整重复单元本身。重复一次也算，不能省去最后一份的字符，空串返回空串。",
         "将原串切成若干个相同的块，可只切成一块。返回块长最小时的块内容，原串为空返回空串。")

_borders("copies", _join(_links, """
    if not n:
        return 0
    d = n - link[-1]
    return n // d if n % d == 0 else 1
"""),
         "把它切成若干个完全相同的非空块，最多能切几块？允许只有一块，空串返回 0。",
         "同一段非空文字完整重复若干遍恰好得到全文。返回最大的重复遍数，全文为空返回 0。",
         "请计算最多能把原串表示成多少份相同非空片段的拼接。不能截短最后一份，空输入返回 0。",
         "求相同非空子串连续拼成原串的最大份数，每份都须完整。空串的份数规定为 0。")

_borders("tiles", _join(_links, _periods, "return [d for d in periods if n % d == 0]"),
         "把原串完整切成相同的非空块，可只有一块。按升序返回所有可行块长的列表。",
         "哪几种长度的前缀能完整重复若干次，正好拼出全文？返回所有正长度的升序列表，允许重复一次。",
         "请列出能整齐铺满整个串的重复单元长度，不能截短，允许一份。按从小到大返回正整数列表。",
         "按固定正长度分块，要求不留余数且每块完全一致。返回所有可行块长的升序列表，允许整串成一块。")

_borders("prefix_longest", _join(_links, "return link"),
         "对每个非空前缀，求它的最长相同前后缀的长度，不能取该前缀本身，可以重叠。按前缀由短到长返回列表，无则记 0。",
         "每读入一个字符，就在已读部分找最长的同时也是后缀的真前缀，允许相交。按读取顺序返回这些长度，找不到记 0。",
         "依次检查长度从 1 到全长的开头片段。返回每段首尾相同且短于该段的最大长度列表，可交叠，空段长 0。",
         "对长度递增的每个非空前缀，首尾可重叠但均需短于该前缀，最多能取多长的相同串？返回长度列表，无解填 0。")

_borders("prefix_counts", _join(_links, """
    counts = [0] * (n + 1)
    for i, k in enumerate(link, 1):
        if k:
            counts[i] = counts[k] + 1
    return counts[1:]
"""),
         "对每个非空前缀，统计其非空真前缀中有几个也是它的后缀，允许重叠。按前缀由短到长返回计数列表。",
         "从左向右每多读一个字符，就数一数已读部分有多少种非空且短于已读全长的相同首尾，允许交叠。依次返回计数列表。",
         "依次取前 1 个、前 2 个直到全部字符。每段有几种首尾相等的正长度？不计该段全长，可重叠。按顺序返回列表。",
         "对所有非空前缀按长度递增统计公共前后缀的个数，首尾可相交，排除空串和该前缀本身。返回统计列表。")

_borders("append", _join(_links, _periods, """
    if not n:
        return 2
    best = n
    for d in periods:
        copies = max(2, (n + d - 1) // d)
        best = min(best, copies * d - n)
    return best
"""),
         "只准在末尾添加任意字符，使结果由至少两份相同的非空块完整拼成。最少要添加多少个字符？",
         "要让全文变成某段非空文字连续完整重复两遍或更多遍，最少需要在末尾补几个字符？原本满足就返回 0。",
         "可以在串尾续写，使新串能切成至少两个完全相同的非空片段。返回所需续写的最短长度。",
         "原串保持在开头，补完后须由同一非空单元完整重复至少两次而成。返回最少补入的字符数，允许补 0 个。")


# 行列都保留长度为零的前缀，空输入无需特殊处理。
_alignment = _family(
    "alignment", "left, right",
    "按顺序输入两个字符串 left 和 right，二者都可能为空。",
    "给定字符串 left、right，按此顺序传参，允许空串。",
    "先给出文本 left，再给出文本 right，长度都可以为零。",
    "比较依次传入的字符串 left 和 right，空串也要处理。",
)

_lcs = """
    row = [0] * (len(right) + 1)
    for a in left:
        new = [0]
        for j, b in enumerate(right, 1):
            if a == b:
                new.append(row[j - 1] + 1)
            else:
                new.append(max(row[j], new[-1]))
        row = new
"""

_alignment("common_length", _join(_lcs, "return row[-1]"),
           "两串可各自删去任意字符而不改变其余字符的顺序，剩下的相同字符串最长有多长？",
           "求最长公共子序列的长度，选中的字符在各自串内顺序不变，可以不连续。",
           "从两段文字里各挑一些字符，按原顺序拼成相同内容。最多能挑出多少个字符（按一边计）？",
           "返回两边都能按顺序读出的最长字符串的长度，可以跳过字符。没有共同字符时返回 0。")

_alignment("common_count", """
    n = len(right)
    length = [0] * (n + 1)
    count = [1] * (n + 1)
    for a in left:
        sizes = [0]
        ways = [1]
        for j, b in enumerate(right, 1):
            if a == b:
                sizes.append(length[j - 1] + 1)
                ways.append(count[j - 1])
            else:
                best = max(length[j], sizes[-1])
                total = 0
                if length[j] == best:
                    total += count[j]
                if sizes[-1] == best:
                    total += ways[-1]
                if length[j - 1] == best:
                    total -= count[j - 1]
                sizes.append(best)
                ways.append(total)
        length, count = sizes, ways
    return count[-1]
""",
           "能从两串分别按原序选出的最长相同字符串有多少种？可以跳过字符，按内容去重，空串算一种。",
           "统计不同的最长公共子序列数量，字符可不连续但顺序不变。相同内容只计一次，没有共同字符时返回 1。",
           "两边都可以删字符，留下同样长且内容相同的最长文字。返回不同结果的个数，空结果计一种。",
           "按顺序从两串各抽取相同内容，长度要尽可能大。这样的内容去重后有多少种？唯一结果为空串时返回 1。")

_alignment("common_first", """
    row = [''] * (len(right) + 1)
    for a in left:
        new = ['']
        for j, b in enumerate(right, 1):
            if a == b:
                new.append(row[j - 1] + a)
            else:
                choices = (row[j], new[-1])
                new.append(min(choices, key=lambda s: (-len(s), s)))
        row = new
    return row[-1]
""",
           "求最长公共子序列本身，允许跳过字符但不能调换顺序。若有多个答案，返回字典序最小的一个。",
           "两边各删去任意字符使结果相同，先让剩下的串最长，再按字典序选最小的串返回。",
           "要按原序从两边读出完全相同的文字，可不连续。返回长度最大且字典序最小的结果。",
           "返回两串共同拥有的最长子序列中按字典序排第一的字符串，允许不连续，无共同字符时返回空串。")

_alignment("merge_length", _join(_lcs, "return len(left) + len(right) - row[-1]"),
           "求最短字符串的长度，要求从中按原顺序跳读字符能分别得到两串，两次跳读可用同一位置。",
           "需要写一个串，使两个输入都能由它删去若干字符得到。写出的串最短有多长？",
           "将两段文字合到一起，同时保留各自的字符顺序，相同字符可以共用。返回最少需要的字符数。",
           "求能同时以两串为子序列的最短字符串长度，子序列可以不连续，允许共用字符位置。")

_alignment("merge_first", """
    n = len(right)
    row = [right[j:] for j in range(n + 1)]
    for i in range(len(left) - 1, -1, -1):
        new = [''] * n + [left[i:]]
        for j in range(n - 1, -1, -1):
            a, b = left[i], right[j]
            if a == b:
                new[j] = a + row[j + 1]
            else:
                options = (a + row[j], b + new[j + 1])
                new[j] = min(options, key=lambda s: (len(s), s))
        row = new
    return row[0]
""",
           "返回同时以两串为子序列的最短字符串，多解取字典序最小者。子序列可跳过字符，顺序不变。",
           "找一个串，通过分别删去若干字符可得到两个输入。返回这样的最短串，有并列时选字典序最小的。",
           "把两段文字合成一串，各自的顺序要保留，相同字符可共用。先让总长度最短，再返回字典序最小的合并结果。",
           "请写出能按原序跳读出两个输入的同一个最短串，两次可读同一位置。若不唯一就返回字典序在前的。")

_alignment("delete", _join(_lcs, "return len(left) + len(right) - 2 * row[-1]"),
           "每次从任一串删除一个字符，使两串相等最少一共需要几次删除？",
           "只允许删字符，不能改动或重排。返回让两个输入相同所需删除的字符总数的最小值。",
           "从两段文字中删去一些字符，使剩下的内容完全一致。两边加起来至少要删多少个字符？",
           "求把两串删成同一串的最少操作次数，每次操作选一边删一个字符。")


def _edit(insert, delete, replace):
    return f"""
        row = [j * {insert} for j in range(len(right) + 1)]
        for i, a in enumerate(left, 1):
            new = [i * {delete}]
            for j, b in enumerate(right, 1):
                change = 0 if a == b else {replace}
                new.append(min(row[j] + {delete}, new[-1] + {insert}, row[j - 1] + change))
            row = new
        return row[-1]
    """


_alignment("edit", _edit(1, 1, 1),
           "每次可插入、删除或替换一个字符，返回把前者变成后者所需的最少次数。",
           "把 left 改成 right，一步能增、删或改一个字符。最短需要几步？",
           "一次编辑只允许增加一个字符、去掉一个字符或改写一个字符。求第一段变成第二段的最少编辑次数。",
           "求从左串变到右串的最小代价，单字符插入、删除、替换都花费 1。")

_alignment("weighted_edit", _edit(2, 1, 2),
           "插入一个字符花 2，删除花 1，替换花 2。返回把前者改成后者的最小总花费。",
           "将 left 编辑成 right，单字符的插入、删除、改写费用依次为 2、1、2。最少要花多少？",
           "把第一段变成第二段，每增添或更改一个字符用 2 分，每去掉一个用 1 分。求最低分数。",
           "求从左串变到右串的最低成本，每删除一个字符成本为 1，每插入或替换一个字符成本为 2。")


def _contiguous(setup, collect, result):
    return f"""
        row = [0] * (len(right) + 1)
        {setup}
        for a in left:
            new = [0]
            for j, b in enumerate(right, 1):
                size = row[j - 1] + 1 if a == b else 0
                new.append(size)
                {collect}
            row = new
        return {result}
    """


_alignment("block", _contiguous("best = 0", "best = max(best, size)", "best"),
           "求两串中内容完全一样的最长连续片段的长度，无共同字符时返回 0。",
           "两边各截取一段连续子串，要求两段相同，最长可以截取几个字符？",
           "找出在两段文本里都连续出现过的最长文字，返回它的长度。允许长度为 0。",
           "请返回最长公共子串的长度，两个输入中都不能跳过中间字符。")

_alignment("interval_pairs", _contiguous("total = 0", "total += size", "total"),
           "从两串各选一个非空连续区间，内容相同的选法共有多少种？任一边区间不同就分开计数。",
           "有多少对内容相同的非空子串？一边取一个，按两边的位置区分，重叠也算。",
           "两段文字中各截一段连续非空文字，要求一模一样。返回全部位置组合的数量，重复内容也要按位置算。",
           "请统计两个输入中相等的非空连续片段对数。每种长度和两边起点的组合单独算一对。")

_alignment("suffix", """
    size = 0
    for a, b in zip(reversed(left), reversed(right)):
        if a != b:
            break
        size += 1
    return size
""",
           "返回最长公共后缀的长度，可以取完整字符串，末尾不同则为 0。",
           "两个字符串末尾最多有多少个连续字符完全一样？从最后一位向前比较，返回相同的长度。",
           "两段文字各从末尾截取等长的一段，最多能截出多长的相同内容？空段允许。",
           "找出两串共同的最长结尾，给出字符数，整串相同也算。")

_alignment("embeddings", """
    ways = [1] + [0] * len(right)
    for a in left:
        for j in range(len(right), 0, -1):
            if a == right[j - 1]:
                ways[j] += ways[j - 1]
    return ways[-1]
""",
           "在前者中按顺序选一些位置使读出的字符恰为后者。位置不同分别计算，返回选法数，选空算一种。",
           "从 left 中删除若干字符得到 right，有多少种保留位置的方案？可一个也不删，目标为空时有一种。",
           "第二段文字在第一段中作为子序列出现多少次？允许不连续，不同下标组合分别计数，空串计一次。",
           "统计在左串中从前往后选出右串的下标组合数，位置严格递增。右串为空时只算一种。")


_palindrome = _family(
    "palindrome", "text",
    "输入字符串 text，可能为空。回文指正读反读相同的串。",
    "给定一段可为空的文字 text，正着和倒着读完全相同就算回文。",
    "参数是字符串 text，允许空串，回文要求字符顺序倒过来仍不变。",
    "只传入字符串 text，长度可以为零。按字符判断回文，区分大小写。",
)

_pal_table = """
    n = len(text)
    pal = [[False] * n for _ in range(n)]
    for i in range(n - 1, -1, -1):
        for j in range(i, n):
            if text[i] == text[j] and (j - i < 2 or pal[i + 1][j - 1]):
                pal[i][j] = True
"""

_longest = """
    start = size = 0
    for i in range(n):
        for j in range(i + size, n):
            if pal[i][j]:
                start = i
                size = j - i + 1
"""

_palindrome("occurrences", _join(_pal_table, "return sum(sum(row) for row in pal)"),
            "返回非空回文子串的总个数，按位置区分，重叠的也算。",
            "能截出多少段连续非空的回文？内容相同但起止区间不同要分开算。",
            "统计所有构成回文的非空连续区间数，允许区间相交。",
            "每个非空连续片段按位置算一次，其中有多少个是回文？")

_palindrome("length", _join(_pal_table, _longest, "return size"),
            "返回最长连续回文子串的长度，空输入返回 0。",
            "能连续截出的回文最多包含几个字符？空段长度为 0。",
            "求一个最长的回文片段的字符数，要求整段连续。空串记 0。",
            "从中选一段连续内容，使它是回文，返回能选到的最大长度。")

_palindrome("leftmost", _join(_pal_table, _longest, "return text[start:start + size]"),
            "返回最长连续回文子串，有多段同长时选起点最靠左的一段。",
            "请截出尽量长的连续回文并返回其内容，若并列则取最先出现的，空输入返回空串。",
            "按长度优先、起点靠前优先的规则选一个回文子串。返回选中的字符串，允许空串。",
            "找一段从头到尾连续的最长回文，返回它本身。相同长度时只取最左边的。")

_palindrome("prefix", _join(_pal_table, """
    for j in range(n - 1, -1, -1):
        if pal[0][j]:
            return text[:j + 1]
    return ''
"""),
            "返回从开头开始的最长回文前缀，可以是整串。",
            "从第一个字符开始连续截取，能得到的最长回文是什么？返回该串，空输入返回空串。",
            "只准从末尾删除任意多个字符，返回能留下的最长回文，允许一个也不删。",
            "请找出所有前缀中最长的回文，返回它的内容，空串也算候选。")

_palindrome("extend", _join(_pal_table, """
    for i in range(n):
        if pal[i][n - 1]:
            return text + text[:i][::-1]
    return ''
"""),
            "只能在末尾补字符，返回补成的最短完整回文，原串已满足时原样返回。",
            "在末尾添加尽可能少的字符，让文字变成回文。请返回得到的整段文字。",
            "请返回以原串为前缀的最短回文字符串，也可不添加字符。",
            "保持现有开头不动，在右端续写使整串成为回文。返回续写后尽可能短的整串。")

_pal_min = """
    best = [0] + [n] * n
    for end in range(1, n + 1):
        for i in range(end):
            if pal[i][end - 1]:
                best[end] = min(best[end], best[i] + 1)
"""

_palindrome("fewest", _join(_pal_table, _pal_min, "return best[n]"),
            "将原串切成若干非空回文，返回最少的段数，空串为 0 段。",
            "整段文字最少要分成几段连续的非空回文？空输入返回 0。",
            "从头到尾分段，每段都须是非空回文。求最小段数，空串不需要任何段。",
            "请返回能按序拼成原串的非空回文片段的最少个数，允许零段。")

_palindrome("prefix_min", _join(_pal_table, _pal_min, "return best[1:]"),
            "对每个非空前缀，求把它完整切成非空回文所需的最少段数，按前缀长度升序返回列表。",
            "每读入一个字符，就算一次把已读文字分成非空回文段的最小段数。依次返回这些段数的列表。",
            "从最短非空前缀到全串，分别求分成若干个非空回文的最少段数。按此顺序返回列表。",
            "请给出所有非空前缀的最少分段数列表，每段都要是非空回文，前缀由短到长排列。")

_palindrome("partitions", _join(_pal_table, """
    ways = [1] + [0] * n
    for j in range(n):
        for i in range(j + 1):
            if pal[i][j]:
                ways[j + 1] += ways[i]
    return ways[n]
"""),
            "把原串切成连续非空回文，共有多少种切法？按切口区分，空串有一种。",
            "要求每一段都是非空回文，分完整段文字有多少种方案？空串按一种空方案算。",
            "统计非空回文分段的全部方案，切分位置不同就分开计数。空输入返回 1。",
            "用若干段非空回文恰好拼回原串，返回切分方案数。没有字符时只有一种方案。")

_palindrome("optimal", _join(_pal_table, _pal_min, """
    ways = [1] + [0] * n
    for j in range(n):
        for i in range(j + 1):
            if pal[i][j] and best[i] + 1 == best[j + 1]:
                ways[j + 1] += ways[i]
    return ways[n]
"""),
            "将它切成尽量少的非空回文段。返回达到最少段数的不同切法数量，空串算一种。",
            "先让非空回文分段的段数最少，再统计有多少种切分方式达成该段数。空输入记一种。",
            "完整分成非空回文且段数最少的方案有几种？按切口区分，空串有一种方案。",
            "返回段数最少的回文分割方案数，每段非空，切分位置不同分别计数，空串返回 1。")

_palindrome("three", _join(_pal_table, """
    for i in range(1, n - 1):
        if pal[0][i - 1]:
            for j in range(i + 1, n):
                if pal[i][j - 1] and pal[j][n - 1]:
                    return True
    return False
"""),
            "能否恰好切成三个非空回文？返回布尔值。",
            "能在两个不同的内部位置切开，使所得三段全是回文吗？返回真假。",
            "若能用三个非空回文片段依次拼出原串则返回真，否则返回假。",
            "判断能否将整个串分成正好三段，每一段都是非空回文，结果用布尔值表示。")

_pal_subsequence = """
    n = len(text)
    best = [0] * n
    for i in range(n - 1, -1, -1):
        inside = 0
        best[i] = 1
        for j in range(i + 1, n):
            old = best[j]
            if text[i] == text[j]:
                best[j] = inside + 2
            else:
                best[j] = max(old, best[j - 1])
            inside = old
"""

_palindrome("subsequence", _join(_pal_subsequence, "return best[-1] if n else 0"),
            "允许跳过字符，求按原先顺序选出的最长回文的长度。",
            "任选一些字符，保持原先次序拼成回文，最多可以选几个字符？",
            "求最长回文子序列的长度，字符可以不连续，空串长度记 0。",
            "删除任意多个字符后，剩下的回文最多能有多长？不改变字符顺序。")

_palindrome("deletions", _join(_pal_subsequence, "return n - best[-1] if n else 0"),
            "每次删一个任意位置的字符，求使整串变成回文的最少删除次数。",
            "不调换字符位置，至少去掉多少个字符才能让剩下的内容是回文？",
            "只允许单字符删除操作，返回得到回文的最小操作数，原本是回文就返回 0。",
            "从串中删去尽量少的字符，使保留下来的内容按原序组成回文。返回所删字符数。")


_segment = _family(
    "segment", "text, words",
    "依次传入字符串 text 和词表 words，词表是由不同非空字符串组成的列表，词可反复使用。",
    "依次给出文本 text、字符串列表 words。列表中没有空串和重复词，每个词不限次数。",
    "参数依次为字符串 text、词典列表 words，词条互异且非空。允许多次选同一个词。",
    "先输入文字 text，再输入由互不相同的非空词组成的列表 words。拼接时词可重复。",
)

_seg_counts = """
    ways = [1] + [0] * len(text)
    for i in range(len(text)):
        if ways[i]:
            for word in words:
                if text.startswith(word, i):
                    ways[i + len(word)] += ways[i]
"""
_seg_bool = """
    possible = [True] + [False] * len(text)
    for i in range(len(text)):
        if possible[i]:
            for word in words:
                if text.startswith(word, i):
                    possible[i + len(word)] = True
"""

_segment("possible", _join(_seg_bool, "return possible[-1]"),
         "能否用词表中的词恰好拼成全文？返回布尔值，空串可由零个词拼成。",
         "判断能否把文本完整切成若干个词表中的词。空文本返回真，无法切分时返回假。",
         "若所有字符都能依次划入词典中的词则返回真，否则返回假。允许零个词。",
         "请判断能否按任意次序选词相连得到整个输入串，用布尔值表示，空串算可行。")

_segment("ways", _join(_seg_counts, "return ways[-1]"),
         "返回恰好拼成全文的不同词序列数，空文本有一种拼法。",
         "有多少种完整切词方案？切口不同分别计数，空串计一种。",
         "选词依次相连正好得到文本，不同的有序选法有几种？空串只有一种。",
         "求整串切分成词表中各词的方案数，无解为 0，空输入为 1。")

_segment("prefix_lengths", _join(_seg_bool, """
    return [i for i in range(1, len(possible)) if possible[i]]
"""),
         "哪些非空前缀能由这些词完整拼成？返回它们的长度升序列表。",
         "从开头读若干个字符，要求正好由若干词拼出。把所有可行的正长度从小到大列出来。",
         "请列出能完整分词的非空前缀长度，按长度递增返回列表。",
         "逐个检查所有非空前缀，返回可以恰好切成若干词的前缀的长度列表，短的在前。")

_segment("prefix_counts", _join(_seg_counts, "return ways[1:]"),
         "每个非空前缀分别有多少种完整切词方案？按前缀从短到长返回数量列表。",
         "从前 1 个字符到全部字符，按顺序列出每段开头文字能被恰好拼成的词序列数。",
         "求所有非空前缀的分词方式数，切口不同分别计数。按前缀长度递增返回列表。",
         "每读一个字符便统计一次已读部分完整切词的方案数，不能切词就填 0。依次返回列表。")

_segment("suffix_starts", """
    n = len(text)
    possible = [False] * n + [True]
    for i in range(n - 1, -1, -1):
        for word in words:
            if text.startswith(word, i) and possible[i + len(word)]:
                possible[i] = True
                break
    return [i for i in range(n) if possible[i]]
""",
         "返回可以完整拼成的所有非空后缀的起点列表，下标从 0 开始，升序排列。",
         "从哪些位置一直到文本末尾能恰好切成若干词？只考虑非空段，返回从 0 编号的起点升序列表。",
         "请找出可以完整分词的非空结尾片段，按升序返回各片段的开始下标，首字符为 0。",
         "逐一检查非空后缀，把能够由词拼出的后缀起点从小到大放进列表返回，位置从 0 计。")


def _seg_opt(direction, count=False):
    compare = "<" if direction == "min" else ">"
    counts = "ways = [1] + [0] * n" if count else ""
    update = _join(f"""
        if best[j] is None or size {compare} best[j]:
            best[j] = size
    """)
    if count:
        update += "\n    ways[j] = ways[i]\nelif size == best[j]:\n    ways[j] += ways[i]"
    return _join("""
        n = len(text)
        best = [0] + [None] * n
    """, counts, """
        for i in range(n):
            if best[i] is None:
                continue
            for word in words:
                if text.startswith(word, i):
                    j = i + len(word)
                    size = best[i] + 1
    """) + "\n" + indent(update, " " * 12) + "\n" + (
        "return ways[n]" if count else "return -1 if best[n] is None else best[n]"
    )


_segment("min", _seg_opt("min"),
         "完整拼成全文最少需要多少个词？无解返回 -1，空串为 0。",
         "切开文本使每段都是词表中的词，求最小段数，不能切分返回 -1，空文本记 0。",
         "要让所选词按顺序恰好构成文本，最少要选几次？不能组成返回 -1，可取零次。",
         "请返回覆盖整串且不重叠、不留空隙的最少词数，空串返回 0，无法覆盖返回 -1。")

_segment("max", _seg_opt("max"),
         "完整拼成全文最多用多少个词？无解返回 -1，空串返回 0。",
         "切分文本使每段都是词表里的词，最多能分多少段？不可行返回 -1，空输入为 0。",
         "若要所选词恰好连成这段文本，最多可选几次？空串取零次，无法组成返回 -1。",
         "求恰好拼成整串时词数的最大值，无解记 -1，空串为 0。")

_segment("min_count", _seg_opt("min", True),
         "用最少的词完整拼成全文，共有多少种词序列？空串计一种，无解为 0。",
         "先让完整分词的段数最少，再统计达到最少段数的切法数，空串只有一种切法。",
         "在能拼成原文的所有有序词列表中，词数最少的有几种？无解返回 0，空输入算一种。",
         "求用词数最少的完整切词方案数量，按切口区分。空串返回 1，不能切分返回 0。")

_segment("max_count", _seg_opt("max", True),
         "完整拼成全文并使用尽量多的词。返回达到最大词数的有序拼法数，空串有一种，无解为 0。",
         "把文本完整分词，段数最多的方案有几种？空文本计一种，不能分词返回 0。",
         "统计能恰好组成原文且所含词最多的词序列数量，空输入算一种，没有可行序列就返回 0。",
         "在所有完整分词方案中，有多少种切法的词数达到最大值？无解记 0，空串记 1。")

_segment("longest", """
    size = [0] * (len(text) + 1)
    for i in range(len(text)):
        for word in words:
            if text.startswith(word, i):
                j = i + len(word)
                size[j] = max(size[j], size[i] + len(word))
    return max(size)
""",
         "找出能恰好由这些词拼成的最长连续子串，返回其字符数，没有非空答案返回 0。",
         "从文中连续截取一段使它能被完整分词，最多能截取几个字符？空段也可。",
         "原文中可以完整分词的连续片段最长有多长？返回字符数，无匹配记 0。",
         "返回能由若干词首尾相连拼出的最长连续文本片段的长度，起点不限，允许长度为 0。")

_segment("uncovered", """
    n = len(text)
    cost = list(range(n + 1))
    for i in range(n):
        cost[i + 1] = min(cost[i + 1], cost[i] + 1)
        for word in words:
            if text.startswith(word, i):
                j = i + len(word)
                cost[j] = min(cost[j], cost[i])
    return cost[n]
""",
         "选取互不重叠的原文连续片段，每段必须是词表中的词，最少剩下多少个未选字符？",
         "用词覆盖原文，词与词不能重叠，允许留下空隙。每个词须连续出现。返回最少的未覆盖字符数。",
         "从原文里圈出若干个不相交的词条，每次圈连续的一段。未被圈住的字符最少有几个？",
         "可跳过单个字符或读出一个完整的词，跳过的字符不能用来拼词。读完整串最少要跳过几个字符？")

_segment("lex", """
    n = len(text)
    best = [None] * n + [[]]
    for i in range(n - 1, -1, -1):
        for word in words:
            if text.startswith(word, i):
                rest = best[i + len(word)]
                if rest is not None:
                    candidate = [word] + rest
                    if best[i] is None or candidate < best[i]:
                        best[i] = candidate
    return best[0] or []
""",
         "返回能拼成全文的字典序最小的词列表，按词逐项比较。无解或空文本返回空列表。",
         "对所有完整分词的结果按词逐个比较字典序，返回最小的词序列列表，不能分词返回空列表。",
         "选词拼成原文，要求所得列表依次按词比较时字典序最小。请返回这个列表，无解返回空列表。",
         "请按列表字典序找出排在最前的完整切分，返回切分后的词列表，空串和无法拼成的情况返回空列表。")


_schedule = _family(
    "schedule", "gains",
    "给出可能为空的整数列表 gains，按天列出收益。可选若干天，但相邻两天不能都选。",
    "输入每日得分列表 gains，元素是可正可负或为零的整数。相邻两天不能都选，允许列表为空。",
    "参数 gains 是各日的整数收益列表，可能为空。所选日期不能相邻。",
    "有一列整数 gains，表示逐日收益，可含负数，也可以为空。每次选一天就得到当天的收益，相邻日期互斥。",
)


def _line(opt):
    return f"""
        earlier = last = 0
        for gain in gains:
            earlier, last = last, {opt}(last, earlier + gain)
        return last
    """


_schedule("max", _line("max"),
          "可以一天不选，求可得的最大收益总和。",
          "返回能达到的最高总分，允许放弃所有天数得到 0 分。",
          "日期任选，也可全不选。最多一共能拿到多少收益？",
          "请返回所选收益之和的最大值，空选的收益为 0。")

_schedule("min", _line("min"),
          "可以一天不选，返回收益总和的最小值。",
          "求能达到的最低总分，所有天都跳过得 0 分。",
          "允许放弃全部日期，所选各天收益相加最少是多少？",
          "请返回最小的收益和，一天也不选时按 0 计算。")

_schedule("all", """
    earlier = last = 1
    for _ in gains:
        earlier, last = last, last + earlier
    return last
""",
          "不限制收益总和，返回合法的选日方案总数。按日期区分，空选也算一种。",
          "共有多少种选择得分日期的办法？得分数值相同但日期不同要分别算，包括一天不选。",
          "请统计不同日期集合的数量，不论收益高低都算，允许空集合。",
          "返回所有可选日期组合的个数，选取次序无关。相同收益的不同日期仍区分，包含空选。")

_count_best = """
    before = best = 0
    old_count = count = 1
    for gain in gains:
        take = before + gain
        ways = 0
        if take >= best:
            ways += old_count
        if best >= take:
            ways += count
        before, best = best, max(best, take)
        old_count, count = count, ways
"""

_schedule("best_count", _join(_count_best, "return count"),
          "达到最大总收益的日期集合有多少种？允许不选，日期不同分别计数。",
          "求最高总分对应的选日方案数。空选合法，得分相同的不同日期组合单独计数。",
          "请返回总收益最大的选法数量，按日期区分，一天也不选同样是候选。",
          "先让总和最大，再数一数有多少个不同的日期集合能达到这个总和。空选也算。")


def _size_tie(sign):
    return f"""
        earlier = last = (0, 0)
        for gain in gains:
            candidate = (earlier[0] + gain, earlier[1] {sign} 1)
            earlier, last = last, max(last, candidate)
        return abs(last[1])
    """


_schedule("few_days", _size_tie("-"),
          "优先使总收益最大，再尽量少选。返回所选天数，允许不选。",
          "得分最高时最少要选几天？一天不选也是合法方案。",
          "请找出所有总收益最高的方案中，用到的最少天数，空选合法。",
          "先求最大总和，若有并列只看天数最少的方案。返回天数，允许选 0 天。")

_schedule("many_days", _size_tie("+"),
          "总收益达到最高时，最多能选多少天？也允许空选。",
          "在得分最高的全部方案中，返回选中天数的最大值，可一天不选。",
          "先让收益总和尽可能大，再尽可能多选日期。请返回所选天数，空选合法。",
          "求不损失最大总收益时所选日期的最大数量，允许选 0 天。")

_schedule("nonempty", """
    if not gains:
        return 0
    earlier = last = 0
    best = gains[0]
    for gain in gains:
        take = earlier + gain
        best = max(best, take)
        earlier, last = last, max(last, take)
    return best
""",
          "只要有日期就必须至少选一天，求最高总收益，列表为空返回 0。",
          "必须选中至少一天时最多得几分？没有任何日期时约定返回 0。",
          "若列表非空则不许空选，返回最大的收益和。空列表单独返回 0。",
          "收益即使都为负也得选一天或多天，求可达到的最大总和，没给日期时返回 0。")

_schedule("spaced", """
    a = b = c = 0
    for gain in gains:
        a, b, c = b, c, max(c, a + gain)
    return c
""",
          "再要求每两次选择之间至少空出两整天，返回最大总收益，可以一天不选。",
          "选一天后接下来的两天都必须跳过，求最高总分。允许全跳过。",
          "所选日期两两之差至少为 3，日期从 0 起依次编号。求可得收益总和的最大值，空选可行。",
          "相邻两次入选之间至少隔两个没选的日期。在此条件下求最大收益和，允许空选。")

_schedule("pair", """
    if len(gains) < 3:
        return 0
    first = gains[0]
    best = first + gains[2]
    for i in range(2, len(gains)):
        first = max(first, gains[i - 2])
        best = max(best, first + gains[i])
    return best
""",
          "必须恰好选两天，返回最大的收益总和。无法选出两天时返回 0。",
          "只选两天且必须选够，两天合计最高能得几分？不存在合法日期对时返回 0。",
          "从中选一对不相邻的日期，求二者收益和的最大值，无法满足则返回 0。",
          "即使总和为负也要正好选两天。返回可得的最大和，无可行选择返回 0。")

_schedule("ring", """
    if len(gains) < 2:
        return max([0] + gains)
    best = 0
    for line in (gains[1:], gains[:-1]):
        earlier = last = 0
        for gain in line:
            earlier, last = last, max(last, earlier + gain)
        best = max(best, last)
    return best
""",
          "若首日与末日不同，它们也算相邻。请返回最大总收益，允许全不选。",
          "再把不同的首尾两天视作相邻日期，选日最高能得几分？可以不选，只有一天时可选它。",
          "将日期排成一个环，第一天与最后一天若是两天也不能同时选。求最大收益总和，允许空选。",
          "额外规定至少有两天时首尾不能都选。返回可得最大收益和，允许一天也不选。")

_schedule("ring_count", """
    def line(days):
        previous = best = 0
        old = count = 1
        for gain in days:
            take = previous + gain
            ways = (old if take >= best else 0) + (count if best >= take else 0)
            previous, best = best, max(best, take)
            old, count = count, ways
        return best, count

    if not gains:
        return 1
    skip, a = line(gains[1:])
    take, b = line(gains[2:-1])
    take += gains[0]
    if skip == take:
        return a + b
    return a if skip > take else b
""",
          "不同的首末两日也视作相邻。返回总收益达到最大的选日方案数，按日期区分，空选合法。",
          "日期排成环，首尾若为不同日期就不能同时选。共有多少个日期集合可达最高总分？允许空选。",
          "至少有两天时第一天和最后一天互斥。求总收益最大的不同日期集合数量，允许不选。",
          "另有首尾不同两日不能同时选的约束。求最高总和对应的选法数，日期不同分别计数，空选也算。")

_schedule("lex", """
    n = len(gains)
    best = [0] * (n + 2)
    for i in range(n - 1, -1, -1):
        best[i] = max(best[i + 1], gains[i] + best[i + 2])
    result = []
    i = 0
    while i < n and best[i] > 0:
        if gains[i] + best[i + 2] == best[i]:
            result.append(i)
            i += 2
        else:
            i += 1
    return result
""",
          "日期从 0 编号，允许空选。返回总收益最大的日期升序列表，有多个时取列表字典序最小者。",
          "返回最高总分方案的日期下标列表，下标从 0 开始并递增排列。允许不选，并列取字典序最小的列表。",
          "求最优总收益对应的日期列表，首日为 0，日期按升序写。可一天不选，最大收益相同时返回字典序最小者。",
          "用从 0 开始的升序下标列表表示选法，允许空列表。返回收益和最大且按字典序最先的列表。")


_binary = _family(
    "binary", "n, k",
    "依次传入非负整数 n、k。只考虑长度为 n、恰有 k 个 1 的零一串，允许前导零。",
    "输入两个非负整数 n 和 k。用 0 和 1 填满一排 n 个位置，其中必须有 k 个 1。",
    "参数依次为非负整数 n、k，串长固定为 n，字符只有 0 和 1，且 1 正好出现 k 次。",
    "给定非负整数 n、k，考虑所有由 n 个二进制字符组成并恰含 k 个 1 的字符串。",
)


def _states(initial, advance, condition=""):
    """按一位位读入字符的顺序更新状态，只保留仍有用的历史。"""
    accept = " and " + condition if condition else ""
    body = _join(f"""
        states = {{(0, {initial}): 1}}
        for pos in range(n):
            nxt = {{}}
            for (ones, state), ways in states.items():
                for bit in '01':
                    used = ones + int(bit)
                    if used > k or used + n - pos - 1 < k:
                        continue
                    ADVANCE
                    key = (used, value)
                    nxt[key] = nxt.get(key, 0) + ways
            states = nxt
        return sum(ways for (ones, state), ways in states.items() if ones == k{accept})
    """)
    return body.replace("ADVANCE", _join(advance).replace("\n", "\n" + " " * 12))


def _avoid(pattern):
    return _states("''", f"""
        window = state + bit
        if window == '{pattern}':
            continue
        value = window[-{len(pattern) - 1}:]
    """)


_binary("no11", _avoid("11"),
        "若不能出现相邻的两个 1，返回不同字符串的个数。",
        "任意两个 1 之间都要有 0，问有多少种填法？",
        "请统计不包含连续片段 11 的不同字符串数。",
        "禁止两个 1 紧挨着，满足条件的串共有多少个？")

_binary("no00", _avoid("00"),
        "返回没有两个 0 紧挨着的字符串个数。",
        "如果一格填了 0，后面紧邻的一格若存在就必须填 1。共有多少种填法？",
        "统计所有不含连续片段 00 的字符串数量。",
        "要求每两个 0 之间至少有一个 1，请返回可行串数。")

_binary("no111", _avoid("111"),
        "不能连续出现三个 1，返回合法字符串的数量。",
        "任意连续三格中至少有一格是 0，共有多少种填法？",
        "统计不含连续片段 111 的不同字符串数量。",
        "如果 1 连在一起最多只能有两个，合格的串有多少个？")

_binary("short_runs", _states("''", """
    window = state + bit
    if window in ('000', '111'):
        continue
    value = window[-2:]
"""),
        "任一字符连续出现的长度都不能超过 2，求这样的串有多少个。",
        "不允许有连续三格填入相同字符。返回不同填法总数。",
        "请返回既没有 000 也没有 111 这两种连续片段的串数。",
        "统计所有由一段段长度至多为 2 的相同字符组成的串，相邻两段必须字符不同。")

_binary("different", _states("''", "value = state[:1] + bit", "state in ('01', '10')"),
        "返回首尾字符不同的串数，空串不算。",
        "首格和末格要填不同的数，一共有多少种方法？不足两格时返回 0。",
        "请统计开头与结尾不一样的非空字符串数量。",
        "只保留第一位和最后一位不同的非空串，返回剩余的个数。")

_binary("ring", _states("''", """
    if state.endswith('1') and bit == '1':
        continue
    value = state[:1] + bit
""", "state != '11'"),
        "把不同的首尾位置也视作相邻，不能有相邻的 1。按原下标区分，返回合法串数。",
        "把带编号的位置围成环，任意相邻的两个不同位置不能都填 1。不同填法有几种？",
        "统计没有相邻两个 1 的串数。长度至少为 2 时首尾也算相邻，旋转后若串改变则另计。",
        "禁止连续出现 11，若有至少两位还禁止首尾都是 1。满足要求的字符串有多少个？")

_binary("two_runs", _states("('0', 0)", """
    last, groups = state
    if bit == '1' and last == '0':
        groups += 1
    if groups > 2:
        continue
    value = (bit, groups)
""", "state[1] == 2"),
        "把连续的 1 归为一段，要求刚好有两段 1，返回串的个数。",
        "所有填 1 的位置要恰好分为两个连续块，中间至少隔一个 0。共有多少种填法？",
        "相邻的 1 合并到同一组，求最终正好有两组 1 的字符串数量。",
        "若要让 1 恰好组成两段互相分开的非空连续区间，符合条件的串有几个？")

_binary("prefix", """
    ways = [1] + [0] * min(n, k)
    for length in range(1, n + 1):
        for ones in range(min(k, length // 2), 0, -1):
            ways[ones] += ways[ones - 1]
    return ways[k] if k <= n else 0
""",
        "每个前缀中 1 的数量都不得多于 0，返回可行串的数量。",
        "从左到右填写，任意时刻已填的 0 都要至少和 1 一样多。共有几种填法？",
        "请统计所有前缀均满足零的个数不少于一的个数的字符串数量。",
        "若从头读到任一位置时，1 的累计个数从未超过 0 的累计个数，这样的串有多少个？")

_binary("rise", _states("('', 0)", """
    last, times = state
    if last + bit == '01':
        times += 1
    if times > 1:
        continue
    value = (bit, times)
""", "state[1] == 1"),
        "要求连续片段 01 恰好出现一次，返回字符串数量。",
        "相邻两格中前一格是 0、后一格是 1 的情形只能出现一次且必须出现。共有多少种填法？",
        "从左往右看，相邻字符由 0 变为 1 的次数恰为一次。求符合条件的串数。",
        "请返回只有一处 0 后面紧接着 1 的字符串个数。")

_binary("even11", _states("('', 0)", """
    last, parity = state
    if last + bit == '11':
        parity = 1 - parity
    value = (bit, parity)
""", "state[1] == 0"),
        "连续片段 11 出现偶数次的串有多少个？重叠也计，0 次是偶数。",
        "统计相邻两格同为 1 的位置对数，允许重叠。该对数为偶数的填法共有几种？",
        "每一处连续的 11 都计一次，允许两处共用数字。请返回计数为偶数的字符串数量。",
        "哪些串中相邻两个 1 的出现次数为偶数？重叠分别算，包含零次。返回合格串总数。")

_binary("no010", _avoid("010"),
        "不能出现连续片段 010，求合法串数。",
        "禁止连续的三格依次填成 0、1、0，满足条件的填法有多少种？",
        "请统计没有任何一个 1 左右紧邻的字符同时为 0 的字符串数量。",
        "若串中找不到连续的 010 就算合格。返回合格的字符串个数。")

_binary("has101", _states("''", """
    if state == '101' or state + bit == '101':
        value = '101'
    else:
        value = (state + bit)[-2:]
""", "state == '101'"),
        "要求连续片段 101 至少出现一次，求不同字符串的总数。",
        "至少有三格相连且依次是 1、0、1。符合条件的填法有几种？",
        "求包含子串 101 的不同字符串数量，出现多次也只算一个串。",
        "请统计至少有一个 0 的左右相邻字符均为 1 的串数。")


_bracket = _family(
    "bracket", "s",
    "给定只含 (、) 和 ? 的字符串 s，每个 ? 独立换成一个左括号或右括号。合法指任一前缀左括号不少于右括号且全串左右等量。",
    "输入字符串 s，由左右圆括号和问号组成。每个问号填一个圆括号。合法要求从左读时右括号从不比左括号多，读完两者一样多。",
    "参数 s 是只含圆括号或 ? 的字符串，? 必须逐个替换为 ( 或 )。每个前缀的左括号数减右括号数都非负且最终为零时算合法。",
    "串 s 中只有左右圆括号与问号，需把每个问号改成一个左或右圆括号。合法串的任一前缀里右括号不多于左括号，整串两者相等。",
)

_balance = """
    ways = {0: 1}
    for ch in s:
        nxt = {}
        for h, count in ways.items():
            if ch != ')':
                nxt[h + 1] = nxt.get(h + 1, 0) + count
            if ch != '(' and h:
                nxt[h - 1] = nxt.get(h - 1, 0) + count
        ways = nxt
"""

_bracket("count", _join(_balance, "return ways.get(0, 0)"),
         "返回使整个串合法的填法数量，空串有一种填法。",
         "有多少种不同的填法能让整串合法？空串算一种。",
         "请统计替换后合法的不同字符串个数，空串计一次。",
         "求使括号全部合法的方案总数，空输入返回 1。")

_bracket("possible", """
    lo = hi = 0
    for ch in s:
        lo += 1 if ch == '(' else -1
        hi += -1 if ch == ')' else 1
        if hi < 0:
            return False
        if lo < 0:
            lo = 1
    return lo == 0
""",
         "能否填成合法串？返回布尔值，空串合法。",
         "是否存在一种填法使整串合法？请返回真假，空输入为真。",
         "若能得到合法结果返回真，否则返回假，空串算合法。",
         "请用布尔值表示能否补全为合法串，空串也能。")


def _bracket_order(opt):
    return f"""
        choices = {{0: ''}}
        for ch in s:
            nxt = {{}}
            for h, prefix in choices.items():
                for mark in ('()' if ch == '?' else ch):
                    level = h + (1 if mark == '(' else -1)
                    if level >= 0:
                        candidate = prefix + mark
                        nxt[level] = {opt}(candidate, nxt.get(level, candidate))
            choices = nxt
        return choices.get(0, '-')
    """


_bracket("first", _bracket_order("min"),
         "返回字典序最小的合法结果，左括号排在右括号前。无解返回单个减号 -。",
         "按 ( 在 ) 之前排列，合法填法中字典序第一的完整串是什么？没有时返回字符串 -。",
         "求最靠前的合法字符串，按字典序比较且左括号较小，不存在就返回一个减号 -。",
         "请找出合法补全结果中字典序最小的串，规定 ( 小于 )，无法补全时返回 - 这个字符。")

_bracket("last", _bracket_order("max"),
         "返回字典序最大的合法结果，左括号排在右括号前。无解返回单个减号 -。",
         "按 ( 在 ) 之前排列，最后一个合法的完整字符串是什么？不存在则返回字符串 -。",
         "求按字典序排在最后的合法字符串，左括号较小。无解时返回一个减号 -。",
         "请返回合法补全中字典序最大的串，规定 ( 小于 )，不能补全就返回 - 这个字符。")

_bracket("primitive", """
    if not s:
        return 0
    ways = {0: 1}
    for i, ch in enumerate(s, 1):
        nxt = {}
        for h, count in ways.items():
            if ch != ')':
                nxt[h + 1] = nxt.get(h + 1, 0) + count
            if ch != '(' and h and (h > 1 or i == len(s)):
                nxt[h - 1] = nxt.get(h - 1, 0) + count
        ways = nxt
    return ways.get(0, 0)
""",
         "返回非空且合法、没有非空合法真前缀的填法数。",
         "若合法串非空且直到末尾才首次读到左右数相等，这样的填法有多少种？",
         "统计非空合法结果中，每个非空真前缀都满足左括号严格多于右括号的个数。",
         "只要非空合法结果，并且不能切成两段非空合法串。返回这样的填法数。")


def _depth(opt):
    return f"""
        depths = {{0: 0}}
        for ch in s:
            nxt = {{}}
            for h, peak in depths.items():
                for mark in ('()' if ch == '?' else ch):
                    level = h + (1 if mark == '(' else -1)
                    if level >= 0:
                        depth = max(peak, level)
                        nxt[level] = {opt}(depth, nxt.get(level, depth))
            depths = nxt
        return depths.get(0, -1)
    """


_bracket("shallow", _depth("min"),
         "嵌套深度为左减右的最大前缀差。合法结果的深度最小是多少？空串深度 0，无解返回 -1。",
         "要让合法串的最大嵌套层数尽量低，最低能到几层？空串是 0 层，无法合法时返回 -1。",
         "把各前缀差的最大值称作深度。返回合法串的最小深度，算上空前缀，无解返回 -1。",
         "求合法补全后最小的最大嵌套深度。空串深度为 0，不可能时返回 -1。")

_bracket("deep", _depth("max"),
         "嵌套深度为左减右的最大前缀差。合法结果最深有几层？空串为 0，无解返回 -1。",
         "能填出的合法串中，最大的嵌套层数是多少？空串有 0 层，不可行返回 -1。",
         "用所有前缀差的最大值表示深度，计入空前缀。求合法串能达到的最大深度，无解记 -1。",
         "求合法补全时可以达到的最大嵌套深度。空串深度 0，不能补全时返回 -1。")

_bracket("bounded", _join(_balance.replace("if ch != ')':", "if ch != ')' and h < 2:"),
                          "return ways.get(0, 0)"),
         "有多少种合法结果在任意前缀中左括号都至多比右括号多 2 个？空串算一种。",
         "合法且最大嵌套深度不超过两层的填法有多少种？空输入有一种。",
         "若所有前缀差还必须不大于 2，请统计合法替换结果数量。空串计一次。",
         "返回最多嵌套两层的合法补全方案数，空串按一种计算。")

_bracket("two", """
    ways = {(0, 0): 1}
    for ch in s:
        nxt = {}
        for (h, groups), count in ways.items():
            for mark in ('()' if ch == '?' else ch):
                level = h + (1 if mark == '(' else -1)
                done = groups + (level == 0)
                if level >= 0 and done <= 2:
                    key = (level, done)
                    nxt[key] = nxt.get(key, 0) + count
        ways = nxt
    return ways.get((0, 2), 0)
""",
         "合法结果中恰有两个非空前缀左右括号等量（包括全串）的有几种？",
         "从首字符起，每逢左右数量相等便记一次，末尾也记。返回合法且正好记两次的填法数。",
         "统计恰好有两个非空前缀差为零的合法结果数，全串也算前缀。",
         "有多少种合法填法能使读过字符后左右括号数量相等的时刻恰有两次？算上结尾。")

_bracket("one_peak", """
    n = len(s)
    if not n or n % 2:
        return 0
    half = n // 2
    return int(')' not in s[:half] and '(' not in s[half:])
""",
         "有多少种合法填法让连续片段 () 只出现一次且必须出现？",
         "要求合法串里左括号后立刻跟着右括号的地方正好有一处，返回填法数。",
         "统计合法结果中恰好只出现一处相邻字符为 () 的字符串数量。",
         "返回仅含一处连续子串 () 的合法补全结果数。")

_bracket("prefixes", _join("sizes = []", _balance, """
    return sizes
""").replace("for ch in s:", "for i, ch in enumerate(s, 1):")
         .replace("    ways = nxt", "    ways = nxt\n    if 0 in ways:\n        sizes.append(i)"),
         "哪些非空前缀能独立填成合法串？忽略其余字符，按升序返回可行前缀的长度列表。",
         "每次只填开头一段，不管后面。能填成合法串的正长度有哪些？返回升序列表。",
         "分别考虑每个非空前缀是否可单独合法，返回能做到的前缀长度列表，按从小到大排列。",
         "只检查每段开头文字自身能否合法补全。按升序列出所有可行的非空前缀长度，后文不受限制。")

_bracket("heights", _join(_balance, "return sorted(ways)"),
         "这次仅要求前缀条件，结尾可不等量。返回最终左括号数减右括号数的所有可能值，升序去重成列表。",
         "放宽读完时的要求，只需任一前缀右不多于左。返回所有可能的最终左减右之差，去重后升序排列成列表。",
         "若保留前缀非负的要求，但允许最终差不为零，返回所有可能的最终差的升序列表，重复值只列一次。",
         "只要求每个前缀左括号不少于右括号，允许全串不等量。求所有可能的最终左减右差值，返回去重升序列表。")


# 下列函数只处理极短的输入。它们按题意枚举候选，不读取或运行参考程序。
def _check_search(key, text, pattern):
    width = len(pattern)
    starts = [i for i in range(len(text)) if text[i:i + width] == pattern]
    used = set()
    chosen = []
    erased = set()
    for i in starts:
        span = set(range(i, i + width))
        used.update(span)
        if span.isdisjoint(erased):
            chosen.append(i)
            erased.update(span)
    boundaries = [-1] + sorted(used) + [len(text)]
    return {
        "starts": starts,
        "count": len(starts),
        "first": min(starts, default=-1),
        "last": max(starts, default=-1),
        "ends": [i + width - 1 for i in starts],
        "disjoint": chosen,
        "erase": "".join(ch for i, ch in enumerate(text) if i not in erased),
        "covered": sorted(used),
        "mask": "".join("*" if i in used else ch for i, ch in enumerate(text)),
        "overlap": len(used) < len(starts) * width,
        "distances": [starts[i] - starts[i - 1] for i in range(1, len(starts))],
        "free_run": max(b - a - 1 for a, b in zip(boundaries, boundaries[1:])),
    }[key]


def _check_borders(key, word):
    n = len(word)
    prefixes = [[d for d in range(1, i) if word[:d] == word[i - d:i]]
                for i in range(1, n + 1)]
    borders = prefixes[-1] if n else []
    periods = [d for d in range(1, n + 1) if (word[:d] * n)[:n] == word]
    tiles = [d for d in range(1, n + 1) if word[:d] * (n // d) == word]
    extra = 2
    if n:
        # 最多补一份原串。枚举补全长度和块长，逐一核对已有字符。
        extra = min(size - n for size in range(n, 2 * n + 1)
                    for d in range(1, size // 2 + 1)
                    if size % d == 0 and (word[:d] * (size // d)).startswith(word))
    return {
        "lengths": borders,
        "longest": word[:max(borders, default=0)],
        "count": len(borders),
        "separate": max((d for d in borders if d * 2 <= n), default=0),
        "periods": periods,
        "shortest_period": min(periods, default=0),
        "unit": word[:min(tiles, default=0)],
        "copies": max((n // d for d in tiles), default=0),
        "tiles": tiles,
        "prefix_longest": [max(ds, default=0) for ds in prefixes],
        "prefix_counts": [len(ds) for ds in prefixes],
        "append": extra,
    }[key]


def _subsequences(text):
    for size in range(len(text) + 1):
        for chars in combinations(text, size):
            yield "".join(chars)


def _edit_price(a, b, insertion, deletion, change):
    # 枚举两边没有被删除或插入的位置，余下按原序一一对应。
    m, n = len(a), len(b)
    return min((m - k) * deletion + (n - k) * insertion
               + change * sum(x != y for x, y in zip(left, right))
               for k in range(min(m, n) + 1)
               for left in combinations(a, k)
               for right in combinations(b, k))


def _merged_words(left, right, length):
    slots = range(length)
    shared = len(left) + len(right) - length
    for selected in combinations(slots, len(left)):
        gaps = set(slots).difference(selected)
        for common in combinations(selected, shared):
            chars = dict(zip(selected, left))
            for i, ch in zip(sorted(gaps.union(common)), right):
                if i in chars and chars[i] != ch:
                    break
                chars[i] = ch
            else:
                yield "".join(chars[i] for i in slots)


def _slices(text):
    for i, j in combinations(range(len(text) + 1), 2):
        yield text[i:j]


def _check_alignment(key, left, right):
    if key == "embeddings":
        return sum("".join(chars) == right for chars in combinations(left, len(right)))
    if key in ("edit", "weighted_edit"):
        prices = (1, 1, 1) if key == "edit" else (2, 1, 2)
        return _edit_price(left, right, *prices)
    if key == "suffix":
        return max(len(left[i:]) for i in range(len(left) + 1) if right.endswith(left[i:]))
    if key in ("block", "interval_pairs"):
        matches = [a for a in _slices(left) for b in _slices(right) if a == b]
        return len(matches) if key == "interval_pairs" else max(map(len, matches), default=0)
    common = set(_subsequences(left)).intersection(_subsequences(right))
    size = max(map(len, common))
    longest = [s for s in common if len(s) == size]
    length = len(left) + len(right) - size
    if key == "merge_first":
        return min(_merged_words(left, right, length))
    return {
        "common_length": size,
        "common_count": len(longest),
        "common_first": min(longest),
        "merge_length": length,
        "delete": len(left) + len(right) - 2 * size,
    }[key]


def _cuts(text):
    if not text:
        yield []
        return
    for flags in product((False, True), repeat=len(text) - 1):
        cuts = [0] + [i for i, split in enumerate(flags, 1) if split] + [len(text)]
        yield [text[a:b] for a, b in zip(cuts, cuts[1:])]


def _check_palindrome(key, text):
    if key in ("subsequence", "deletions"):
        longest = max(len(s) for s in _subsequences(text) if s == s[::-1])
        return longest if key == "subsequence" else len(text) - longest
    if key == "extend":
        for i in range(len(text) + 1):
            candidate = text + text[:i][::-1]
            if candidate == candidate[::-1]:
                return candidate
    pals = [s for s in _slices(text) if s == s[::-1]]
    best = max(pals, key=len, default="")
    sizes = [[len(parts) for parts in _cuts(text[:i]) if all(p == p[::-1] for p in parts)]
             for i in range(len(text) + 1)]
    counts = sizes[-1]
    return {
        "occurrences": len(pals),
        "length": len(best),
        "leftmost": best,
        "prefix": max((p for p in pals if text.startswith(p)), key=len, default=""),
        "fewest": min(counts),
        "prefix_min": [min(row) for row in sizes[1:]],
        "partitions": len(counts),
        "optimal": counts.count(min(counts)),
        "three": 3 in counts,
    }[key]


def _check_segment(key, text, words):
    def choices(s):
        return [parts for parts in _cuts(s) if all(p in words for p in parts)]

    n = len(text)
    if key == "longest":
        return max((len(s) for s in _slices(text) if choices(s)), default=0)
    if key == "uncovered":
        return min(sum(len(p) for p in parts if p not in words) for parts in _cuts(text))
    if key == "suffix_starts":
        return [i for i in range(n) if choices(text[i:])]
    if key.startswith("prefix"):
        counts = [len(choices(text[:i])) for i in range(1, n + 1)]
        if key == "prefix_lengths":
            return [i for i, count in enumerate(counts, 1) if count]
        return counts
    valid = choices(text)
    sizes = [len(parts) for parts in valid]
    low, high = min(sizes, default=-1), max(sizes, default=-1)
    return {
        "possible": bool(valid),
        "ways": len(valid),
        "min": low,
        "max": high,
        "min_count": sizes.count(low),
        "max_count": sizes.count(high),
        "lex": min(valid, default=[]),
    }[key]


def _check_schedule(key, gains):
    n = len(gains)
    plans = []
    for flags in product((False, True), repeat=n):
        days = [i for i, flag in enumerate(flags) if flag]
        if all(j - i >= 2 for i, j in zip(days, days[1:])):
            plans.append((sum(gains[i] for i in days), days))
    best = max(score for score, _ in plans)
    winners = [days for score, days in plans if score == best]
    ring = [score for score, days in plans if n < 2 or 0 not in days or n - 1 not in days]
    return {
        "max": best,
        "min": min(score for score, _ in plans),
        "all": len(plans),
        "best_count": len(winners),
        "few_days": min(map(len, winners)),
        "many_days": max(map(len, winners)),
        "nonempty": max((score for score, days in plans if days), default=0),
        "spaced": max(score for score, days in plans
                      if all(j - i >= 3 for i, j in zip(days, days[1:]))),
        "pair": max((score for score, days in plans if len(days) == 2), default=0),
        "ring": max(ring),
        "ring_count": ring.count(max(ring)),
        "lex": min(winners),
    }[key]


def _check_binary(key, n, k):
    result = 0
    for ones in combinations(range(n), k):
        s = "".join("1" if i in ones else "0" for i in range(n))
        valid = {
            "no11": "11" not in s,
            "no00": "00" not in s,
            "no111": "111" not in s,
            "short_runs": "000" not in s and "111" not in s,
            "different": n > 1 and s[0] != s[-1],
            "ring": n < 2 or "11" not in s + s[:1],
            "two_runs": len([group for group in s.split("0") if group]) == 2,
            "prefix": all(s[:i].count("1") <= s[:i].count("0") for i in range(1, n + 1)),
            "rise": s.count("01") == 1,
            "even11": sum(s.startswith("11", i) for i in range(n)) % 2 == 0,
            "no010": "010" not in s,
            "has101": "101" in s,
        }[key]
        result += int(valid)
    return result


def _fill_brackets(s):
    for marks in product("()", repeat=s.count("?")):
        it = iter(marks)
        full = "".join(next(it) if ch == "?" else ch for ch in s)
        heights = [full[:i].count("(") - full[:i].count(")") for i in range(len(s) + 1)]
        if min(heights) >= 0:
            yield full, heights


def _check_bracket(key, s):
    if key == "prefixes":
        return [i for i in range(1, len(s) + 1)
                if any(h[-1] == 0 for _, h in _fill_brackets(s[:i]))]
    partial = list(_fill_brackets(s))
    valid = [(word, h) for word, h in partial if h[-1] == 0]
    words = [word for word, h in valid]
    peaks = [max(h) for word, h in valid]
    return {
        "count": len(valid),
        "possible": bool(valid),
        "first": min(words, default="-"),
        "last": max(words, default="-"),
        "primitive": sum(h.count(0) == 2 for word, h in valid),
        "shallow": min(peaks, default=-1),
        "deep": max(peaks, default=-1),
        "bounded": sum(peak <= 2 for peak in peaks),
        "two": sum(h.count(0) == 3 for word, h in valid),
        "one_peak": sum(word.count("()") == 1 for word in words),
        "heights": sorted({h[-1] for word, h in partial}),
    }[key]


_checks = {
    "search": _check_search,
    "borders": _check_borders,
    "alignment": _check_alignment,
    "palindrome": _check_palindrome,
    "segment": _check_segment,
    "schedule": _check_schedule,
    "binary": _check_binary,
    "bracket": _check_bracket,
}


# 每题先得到同主题的固定边界用例，再用种子添加若干不重复的小输入。
# 内部用元组保存列表参数，返回时另建列表，避免某次调用影响下一次。
_edges = {
    "search": (
        ("", "a"), ("a", "aa"), ("abc", "x"), ("abc", "abc"),
        ("aa", "a"), ("aaaaa", "aa"), ("ababa", "aba"), ("ababab", "ab"),
        ("aabcbc", "abc"), ("xxabcxabc", "abc"), ("猫猫狗猫猫", "猫猫"), ("*a*a*", "*a*"),
    ),
    "borders": tuple((s,) for s in (
        "", "a", "ab", "aa", "abcab", "aaaaa", "ababab", "abcabcab",
        "aabaab", "abacaba", "雪花雪花", "aAaA",
    )),
    "alignment": (
        ("", ""), ("a", ""), ("", "ab"), ("a", "a"), ("ab", "xy"), ("ab", "ba"),
        ("aaaa", "aa"), ("abca", "aca"), ("abab", "baba"), ("abc", "acb"),
        ("猫狗猫", "猫猫"), ("aBc", "abc"),
    ),
    "palindrome": tuple((s,) for s in (
        "", "a", "ab", "aa", "aaa", "abba", "abab", "aabcb", "babad", "abca", "山水山", "AaA",
    )),
    "segment": (
        ("", ()), ("", ("a",)), ("a", ()), ("b", ("a",)), ("ab", ("ab",)),
        ("aaa", ("aa", "a")), ("aaaa", ("a", "aaa", "aa")), ("abab", ("ab", "a", "b")),
        ("abxa", ("ab", "a")), ("xab", ("ab", "b")), ("ababa", ("aba", "ba", "ab")),
        ("山水山", ("山", "水山", "山水")),
    ),
    "schedule": tuple((days,) for days in (
        (), (0,), (-5,), (4,), (0, 0), (2, 2), (1, 0, 1), (-3, -1, -2),
        (0, 3, 3, 0), (2, -1, 2, 2, -1, 2), (4, 4, 4, 4), (0, -1, 1, 0, 1, 0),
    )),
    "binary": (
        (0, 0), (0, 1), (1, 0), (1, 1), (2, 1), (2, 2), (3, 1), (3, 2),
        (4, 2), (5, 3), (6, 3), (7, 4),
    ),
    "bracket": tuple((s,) for s in (
        "", "?", "(", ")", "()", ")(", "??", "???", "????", "(?)?", "(())()", "??????",
    )),
}


def _random_args(name, rng):
    def word(low, high, alphabet="abc"):
        return "".join(rng.choice(alphabet) for _ in range(rng.randint(low, high)))

    if name == "search":
        text = word(4, 8, "ab")
        i = rng.randrange(len(text))
        return text, text[i:i + rng.randint(1, 3)]
    if name == "alignment":
        return word(1, 5), word(1, 5)
    if name in ("borders", "palindrome"):
        return (word(3, 8, "ab"),)
    if name == "segment":
        vocab = ["a", "b", "aa", "ab", "ba", "bb", "aba", "bab"]
        return word(3, 7, "ab"), tuple(rng.sample(vocab, rng.randint(2, 6)))
    if name == "schedule":
        return (tuple(rng.randint(-3, 4) for _ in range(rng.randint(3, 8))),)
    if name == "binary":
        n = rng.randint(4, 8)
        return n, rng.randint(0, n + 1)
    if name == "bracket":
        return (word(3, 8, "()???"),)
    raise ValueError(name)


def examples(source, seed=412):
    """为给定参考程序返回独立的 (位置参数列表, 期望值) 列表。"""
    name, key, _ = _lessons[source]
    rng = Random(f"{seed}/{name}/{key}")
    inputs = list(_edges[name])
    while len(inputs) < len(_edges[name]) + 4:
        candidate = _random_args(name, rng)
        if candidate not in inputs:
            inputs.append(candidate)
    check = _checks[name]
    cases = []
    for row in inputs:
        args = [list(x) if isinstance(x, tuple) else x for x in row]
        cases.append((args, check(key, *args)))
    return cases
