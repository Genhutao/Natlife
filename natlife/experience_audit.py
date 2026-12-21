"""Counterfactual learning tests. The held-out member is introduced only after cold restart."""

import json
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import replace
from pathlib import Path

import torch

from .concept_train import ROOT
from .continual import digest
from .experience_state import dump_experience, load_experience
from .growth_language import Reading
from .growth_memory import Experience, Growth, codes

CASES = (
    "once",
    "same_member",
    "same_day",
    "spaced",
    "opposite",
    "no_updates",
    "corrected",
    "reverse_order",
)
SUBJECTS = "稻苇 萼鹿 榛琴 雁榆 果菱 夕芒 鱼檐 扇冬 晚潮 羽榕 焰鹊 丹汀".split()
OUTCOMES = (
    ("怕冷", "耐寒"),
    ("发出青光", "发出红光"),
    ("叶片狭长", "叶片宽圆"),
    ("生长迅速", "生长缓慢"),
)
GROUPS = "雾莲 渊桐 晓萼 羚岑".split()


def observe(m, i, case, lexical):
    group = GROUPS[i]
    a, b = OUTCOMES[i]
    schedule = []
    for t, name in enumerate(SUBJECTS[: 1 if case == "once" else 10]):
        if case == "same_member":
            name = SUBJECTS[0]
        if case == "corrected" and t >= 5:
            name = SUBJECTS[t - 5]
        value = b if case == "opposite" or case == "corrected" and t >= 5 else a
        for kind, word in (("type", group), ("trait", value))[:: (-1 if case == "reverse_order" else 1)]:
            text = name + ("是一种" if kind == "type" else "的特点是") + word
            schedule.append((0 if case == "same_day" else t, text, Reading(kind, name, word, 1.0, 0.0)))
    parsed = m.encoder.parse([x[1] for x in schedule]) if lexical else [s[-1] for s in schedule]
    errors = 0
    state = Experience()
    for t, (row, p) in enumerate(zip(schedule, parsed, strict=True)):
        gold = row[2]
        errors += int((p.act, p.subject, p.value) != (gold.act, gold.subject, gold.value))
        state = m.record(
            state, p, 100 + row[0], 1 + t, without="experience" if case == "no_updates" else ""
        )
    return replace(state, episodic=None), errors


def read_in_new_process(folder):
    m = Growth.load()
    rows = torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
    trials = []
    # Only numerical per-profile learning state survives, not the original utterances or episode reader.
    for key, data in rows.items():
        state = load_experience(data)
        name, i, case = key.split("/")
        i = int(i)
        group = GROUPS[i]
        fresh = "苇墨"
        tell, ask = m.encoder.parse([fresh + "属于" + group, fresh + "有什么特点"])
        state = m.record(state, tell, 110, 100)
        result = {}
        for ablation in ("", "experience", "weight"):
            path = m.query(state, codes(ask.subject), ask.act, 110, ablation)
            result[ablation or "forecast"] = path.value
            if not ablation:
                result["support"] = (path.trend or {}).get("examples", 0)
                result["confidence"] = (path.trend or {}).get("confidence", 0)
        explicit = m.record(state, Reading("trait", fresh, "斑纹很淡", 1.0, 0.0), 110, 101)
        result["specific"] = m.query(explicit, codes(fresh), "property", 110).value
        expected = (
            OUTCOMES[i][int(case in ("opposite", "corrected"))]
            if case in ("spaced", "opposite", "corrected", "reverse_order")
            else ""
        )
        trials.append(dict(key=key, expected=expected, passed=expected == result["forecast"], **result))
    (folder / "cold.json").write_text(json.dumps(trials, ensure_ascii=False), encoding="utf8")


def switching(m):
    state = Experience()
    curve = []
    for i, subject in enumerate(SUBJECTS):
        day = i + 100
        for j, (kind, item) in enumerate((("type", "霜絮"), ("trait", "银白" if i < 6 else "浅紫"))):
            state = m.record(state, Reading(kind, subject, item, 1.0, 0.0), day, 2 * i + j + 1)
        row = state.trends[0]
        path = m.query(state, codes("霜絮"), "property", day)
        curve.append(
            dict(
                day=day,
                value=path.value,
                confidence=path.trend["confidence"],
                weights=[round(x, 6) for x in row.learned.weight[0].tolist()],
            )
        )
    return curve


def run():
    m = Growth.load()
    results = dict(
        training={
            t: digest(ROOT / "adapters" / ("n1_" + t + ".pt"))
            for t in ("growth", "conflicts", "plastic")
        }
    )
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        rows = {}
        total = 0
        for lexical in (False, True):
            for i in range(len(GROUPS)):
                for case in CASES:
                    state, errors = observe(m, i, case, lexical)
                    total += errors
                    rows[("language" if lexical else "controlled") + f"/{i}/{case}"] = dump_experience(
                        state
                    )
        torch.save(rows, folder / "weights.pt")
        subprocess.run(
            [sys.executable, "-B", "-m", "natlife.experience_audit", "--cold", tmp],
            check=True,
            timeout=240,
        )
        trials = json.loads((folder / "cold.json").read_text(encoding="utf8"))
        results.update(trials=trials, encoding_errors=total, switch=switching(m))
        for group in ("language", "controlled"):
            c = Counter()
            for r in trials:
                if r["key"].startswith(group + "/"):
                    c["cases"] += 1
                    c["correct"] += int(r["passed"])
                    c["specific"] += int(r["specific"] == "斑纹很淡")
                    c["without_updates_answered"] += bool(r["experience"])
                    c["weight_erased_answered"] += bool(r["weight"])
            results[group] = dict(c)
            print(group, c)
        print("errors", total, "failed", [r["key"] for r in trials if not r["passed"]])
    (ROOT / "results/experience_n1_plastic.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    if sys.argv[1:2] == ["--cold"]:
        read_in_new_process(Path(sys.argv[2]))
    else:
        run()
