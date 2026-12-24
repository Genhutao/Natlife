"""Learn to report which participant issued a request."""

from .joint_voice import DIRECTION_ACTS
from .joint_voice_fit import run
from .joint_voice_outcome_fit import EXTRA, REPORTS

NAME = "n1_joint_voice_direction"
if __name__ == "__main__":
    run(
        seed=318463,
        steps=4510,
        name=NAME,
        acts=DIRECTION_ACTS,
        extra={
            **EXTRA,
            **REPORTS,
            "request_inverse": "没有。刚才是你给我出的题。|没有，我没让你算。那道题是你提的。|那道题是你问我的，我没反过来要求你算。|没有呀，是你把题目给了我。",
        },
        sources=(
            "joint_voice_choice_fit.py",
            "joint_voice_outcome_fit.py",
            "joint_voice_direction_fit.py",
        ),
    )
