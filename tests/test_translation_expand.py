from natlife.translation_expand import parse_seed_lines


def test_seed_line_parser_cleans_numbering_quotes_and_rejects_titles():
    text = "1. 今天的风有点大。\n2、我今天认识了一个新朋友！\n以下是10句话：\n- “请帮我开一下门。”\n主题：日常\n3) 出租车快到了"
    lines = parse_seed_lines(text, limit=8)
    assert lines == ["今天的风有点大。", "我今天认识了一个新朋友！", "请帮我开一下门。", "出租车快到了"]
    assert parse_seed_lines("  这是一句很短的句子。", limit=1) == ["这是一句很短的句子。"]


def test_seed_parser_limit_and_deduplicate():
    text = "我想喝热水。\n我想喝热水。\n我想学一门新语言。\n请把窗户打开。"
    assert parse_seed_lines(text, limit=2) == ["我想喝热水。", "我想学一门新语言。"]
