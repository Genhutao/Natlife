"""Exact-offset checks. The reader receives text only, including for paired interventions."""

from collections import Counter


def address(v):
    return (v.start, v.end) if v else None


def predicted(claim):
    return (
        claim.status, address(claim.holder), address(claim.subject), address(claim.place),
        tuple(map(address, claim.chain)), address(claim.agent),
    )


def expected(claim):
    return (claim.status, claim.holder, claim.subject, claim.place, claim.chain, claim.agent)


def measure(reader, samples, *, examples=0):
    c, misses = Counter(), []
    for offset in range(0, len(samples), 24):
        group = samples[offset:offset+24]
        out = reader.parse_many([row.text for row in group])
        for row, result in zip(group, out, strict=True):
            for claim in result.claims:
                for span in (*claim.chain, claim.holder, claim.agent, claim.subject, claim.place):
                    if span is not None:
                        assert span.text == row.text[span.start:span.end] and span.end > span.start
            gold = [expected(v) for v in row.claims]
            selected = [predicted(v) for v in result.claims]
            c["events"] += 1
            c["characters"] += len(row.text)
            c["longest"] = max(c["longest"], len(row.text))
            c["exact"] += int(gold == selected)
            c["positive"] += int(bool(gold))
            c["known_empty"] += int(not gold)
            c["hallucinated"] += int(not gold and bool(selected))
            c["missing_all"] += int(bool(gold) and not selected)
            c["predicted"] += len(selected)
            c["claims"] += len(gold)
            c["claim_exact"] += sum((Counter(gold) & Counter(selected)).values())
            actual = {v[3]: v for v in selected}
            for frame in gold:
                actual_frame = actual.get(frame[3])
                c["place"] += int(actual_frame is not None)
                c["status"] += int(bool(actual_frame and actual_frame[0] == frame[0]))
                c["subject"] += int(bool(actual_frame and actual_frame[2] == frame[2]))
                if frame[1]:
                    c["has_holder"] += 1
                    c["holder"] += int(bool(actual_frame and actual_frame[1] == frame[1]))
                if frame[4]:
                    c["has_chain"] += 1
                    c["chain"] += int(bool(actual_frame and actual_frame[4] == frame[4]))
                    c["chain_and_holder"] += int(bool(
                        actual_frame and actual_frame[4] == frame[4] and actual_frame[1] == frame[1]
                    ))
                if frame[5]:
                    c["has_agent"] += 1
                    c["agent"] += int(bool(actual_frame and actual_frame[5] == frame[5]))
            factual = {"fact", "verified", "correction"}
            for guess, claim in zip(selected, result.claims, strict=True):
                if guess[0] in factual:
                    c["factual_predictions"] += 1
                    if not any(t[0] in factual and t[2:4] == guess[2:4] for t in gold):
                        c["wrong_factual_pair"] += 1
                if claim.confidence >= 0.9:
                    c["high_confidence"] += 1
                    c["wrong_high_confidence"] += int(guess not in gold)
            if gold != selected and len(misses) < examples:
                misses.append((row, result))
    return dict(c), misses

