"""Protect the held-out statements without running any submitted or reference code."""

import re
from unicodedata import normalize

from natlife.compositional_code import CONFIG
from natlife.technique_practice import samples
from natlife.technique_transfer import PROMPTS
from natlife.timeline import batch_text

# Keep the order explicit: it is part of the problem interface.
_ARGS = {
    "n edges": ("residual_flow", "dag_reachability", "clique_cover"),
    "n rules": ("two_camps",),
    "n edges order": ("disappearing_nodes",),
    "parent cost": ("guard_cost",),
    "parent score k": ("constrained_tree_budget",),
    "words": ("unknown_alphabet",),
    "n trips": ("periodic_connections",),
    "text words": ("failure_links",),
    "s": ("suffix_states", "mirror_tail", "overpainting", "bracket_completion"),
    "a b target": ("two_spools",),
    "expr": ("logic_trees",),
    "a b": ("shortest_supersequence",),
    "board": ("tiling_masks",),
    "grid": ("island_shapes",),
    "board k": ("rook_run",),
    "n m k": ("kings",),
    "cost k": ("color_change",),
    "freq": ("optimal_search",),
    "a": ("two_ends",),
    "a changes": ("update_best_run",),
    "points": ("strict_dominance", "hull_area"),
    "buildings": ("silhouette",),
    "courses": ("course_deadlines",),
    "gas cost": ("circular_supply",),
    "n left right": ("visible_towers",),
    "a k": ("group_lamps",),
}


def _normalized(text):
    return re.sub(r"[\W_]+", "", normalize("NFKC", text)).casefold()


def test_independent_statements_and_signatures():
    training = list(samples())
    names = {family for _, _, family in training}
    signatures = {
        "technique_" + family: args.split() for args, families in _ARGS.items() for family in families
    }
    assert len(names) == 32 and names == set(PROMPTS) == set(signatures)
    seen = {_normalized(question) for question, _, _ in training}
    for family, pair in PROMPTS.items():
        assert isinstance(pair, tuple) and len(pair) == 2
        for text in pair:
            assert isinstance(text, str) and text.strip() and text == text.strip()
            key = _normalized(text)
            assert key and key not in seen, family
            seen.add(key)
            identifiers = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text)
            order = [identifiers.index(arg) for arg in signatures[family]]
            assert order == sorted(order), family


def test_no_reference_solution_identifiers_or_examples():
    sources = {source.strip() for _, source, _ in samples()}
    for pair in PROMPTS.values():
        for statement in pair:
            assert not any(source in statement for source in sources)
            assert not re.search(r"technique_|\b(def|return|import|class|solve)\b|\n|\x60", statement)
            assert not re.search(
                r"样例|例如|示例|参考解|提示|答案是|解法|伪代码|输入输出示范", statement
            )
            assert not re.search(
                r"自动机|线段树|树状数组|并查集|前缀函数|动态规划|位集|拓扑排序|最短路算法", statement
            )
            assert not re.search(r"\[\s*-?\d+\s*,\s*-?\d+", statement)


def test_encoder_budget_including_standard_request_and_boundaries():
    prefix = "请用 Python 3 实现函数 solve，按题目变量顺序传参，只输出完整代码。"
    statements = [prefix + text for pair in PROMPTS.values() for text in pair]
    ids, lengths = batch_text(statements)
    assert len(statements) == 64
    assert ids.size(1) == int(lengths.max()) <= CONFIG.max_seq_len
