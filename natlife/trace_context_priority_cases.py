"""Untrained arbitration cases for concrete event versus preference scope."""

from .trace_context_open import Line


CASES = (
    (
        "companions",
        (
            Line(0, "昨天我跟何芳在文化宫吃了炒面。"),
            Line(0, "我上午跟李明在新城吃了豆花。"),
            Line(0, "我下午跟何芳在青山路吃了煎饼。"),
            Line(0, "我喜欢吃炒面，上次跟小王吃了炒面。", "defer"),
            Line(0, "事实不等于爱好，我只是记下昨天那顿炒面。", "defer"),
            Line(0, "我昨天跟何芳在文化宫吃了炒面吗？", "answer", "food", "炒面", (1,)),
            Line(0, "昨天跟我一起在文化宫吃饭的是谁？", "answer", "person", "何芳", (1,)),
        ),
    ),
    (
        "preference_boundary",
        (
            Line(0, "我喜欢豆花，但上午跟李明在新城吃的是豆花。"),
            Line(0, "事实不等于爱好，我上午只是记录了那一顿。", "defer"),
            Line(0, "上午在新城和我吃豆花的人是谁？", "answer", "person", "李明", (1,)),
        ),
    ),
    (
        "negative_quote",
        (
            Line(0, "据说昨天我跟何芳在文化宫吃了炒面。", "defer"),
            Line(0, "要是昨天我跟何芳在文化宫吃了炒面就好了。", "defer"),
            Line(0, "昨天我没跟何芳在文化宫吃炒面。", "defer"),
        ),
    ),
)
