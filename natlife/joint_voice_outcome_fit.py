"""Speech training for original request, actor choice and observed execution."""

from .joint_voice import OUTCOME_ACTS
from .joint_voice_choice_fit import EXTRA
from .joint_voice_fit import run

NAME = "n1_joint_voice_outcome"
REPORTS = {
    "request_meaning": "没有，你当时只想确认我听懂了什么。|当时问的是题意，没要求我报出结果。|你只让我理解题目，没叫我算出答案。|没有。你当时只让我说说题目的意思。",
    "request_hold": "没有，你当时让我先不算。|你说先不出结果。|没有。你提了题目，但让我先不报答案。|你当时说不需要给结果。",
    "request_optional": "你把选择留给我了，算不算都行。|你说我可以不算，交给我自己选。|你没要求我非做不可，给了我选择的余地。|你让我自己拿主意，没强求我报答案。",
    "request_offer": "你先问我愿不愿意算，还没让我动手。|你当时问的是我想不想算。|你是在问我的意愿，还没要求我给答案。|你先问我想不想做，没要求我马上算。",
    "request_positive": "你刚才是让我给出结果。|对，你问的是计算结果。|你提了要我算的要求。|你当时是希望我算出答案的。",
    "choice_done": "我选了算，已经给出了核对过的结果。|我动手算过了，结果也核对过。|算了，刚才的结果已经给你了。|我选择了回答，确实做了计算。",
    "choice_hold": "我听懂了题目，先没算。|我只确认了题意，还没动手计算。|我把题记下了，没接着算。|我还没算，只是先听懂你的要求。",
    "choice_play": "我刚刚是想逗你一下，所以先没算。|我故意把答案留了个悬念，还没动手算。|我听懂了，就是想调皮一下，还没算。|我选了先开个玩笑，那道题我没算。",
    "choice_declined": "我明白题目，不过那会儿选了不算。|那次我决定跳过，所以没算。|我拒绝了那次请求，没动手。|我当时选了不做，没去算。",
    "choice_offer": "我说愿意试试，还没动手算。|我只是在回答愿不愿意的问题，还没计算。|当时我只表示愿意，还没算。|我先说了我的意愿，没计算。",
    "choice_failed": "我试过了，没得到能确认的结果。|我有动手算，但没有可靠的答案。|我尝试过计算，没有能核实的结果。|我试着算了，结果还不能确认。",
}
if __name__ == "__main__":
    run(
        seed=738459,
        steps=4380,
        name=NAME,
        acts=OUTCOME_ACTS,
        extra={**EXTRA, **REPORTS},
        sources=("joint_voice_choice_fit.py", "joint_voice_outcome_fit.py"),
    )
