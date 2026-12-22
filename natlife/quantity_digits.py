"""Positional conversion for already selected numerical arguments. No utterance parsing."""

from .quantity_net import CN


def spell(number):
    if not 0 <= number <= 9999:
        raise ValueError("only 0..9999")
    if not number:
        return CN[0]
    chars = []
    gap = False
    for power, unit in ((1000, "千"), (100, "百"), (10, "十"), (1, "")):
        x, number = divmod(number, power)
        if x:
            if gap:
                chars.append(CN[0])
            if not (x == 1 and not chars and power == 10):
                chars.append(CN[x])
            chars.append(unit)
            gap = False
        elif chars:
            gap = True
    return "".join(chars)


def parse_number(value):
    if not 1 <= len(value) <= 8:
        return None
    if value.isdecimal():
        return int(value)
    value = value.replace("两", "二").replace("〇", "零")
    num = 0
    digit = None
    if all(c in CN for c in value):
        for c in value:
            num = num * 10 + CN.index(c)
        return num
    for c in value:
        if c in CN:
            digit = CN.index(c)
        elif c in "十百千":
            num += (digit if digit is not None else 1) * {"十": 10, "百": 100, "千": 1000}[c]
            digit = None
        else:
            return None
    num += digit or 0
    return num if num < 10000 and spell(num) == value else None
