"""Use spatial observations trained jointly with the survey contrasts."""

from .claims_dynamics import Dynamics
from .place_dialogue import DialogueSurvey, verified
from .place_evidence import Attach
from .place_survey import SurveyLens
from .place_voice import PlaceVoice
from .statement_source import StatementReader


class AlignedSurvey(DialogueSurvey):
    @classmethod
    def load(cls, source, lens):
        if source != "statement_source_observedc":
            return super().load(source, lens)
        verified(lens, source=False)
        return cls(
            SurveyLens.load(lens), StatementReader.load(verified(source, source=True)),
            Dynamics.load(), Attach.load(), PlaceVoice.load("n1_claims_voice_place"),
        )
