"""Correct the manual span ground truth and compare three frozen food readers."""
import json
from pathlib import Path
from natlife.stage_food_span import Reader

CASES = (
    ('她说他想吃三明治', '三明治'),
    ('她说他想吃芝士', '芝士'),
    ('她说他想吃披萨', '披萨'),
    ('同学说过弟弟想吃芝士', '芝士'),
    ('阿澈刚说小葵想吃三明治', '三明治'),
    ('朋友表示姐姐不想尝虾滑', '虾滑'),
    ('刚才她说她想吃披萨', '披萨'),
)

def main():
    out = {}
    for name in ('a','b','c'):
        reader = Reader.load('n1_food_span_' + name)
        rows = []
        for text, want in CASES:
            found = reader.scan(text)
            rows.append(dict(text=text, expected=want, actual=found.text if found else None,
                             ok=bool(found and found.text == want)))
        out[name] = dict(ok=sum(r['ok'] for r in rows), total=len(rows), rows=rows)
    path = Path('natlife/results/food_span_compare_2026_12_28.json')
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print({k:(v['ok'],v['total']) for k,v in out.items()})

if __name__ == '__main__':
    main()
