"""Named checkpoint set for a personal event reader with two retrieval paths.

The main stream handles recording, corrections and literal recall. The clause
reader handles topicalized and category questions only. A family is never an
answer or an accepted substitute for a more specific modifier.
"""

from .neural_dialogue import restore
from .occasion_aspect import ASPECT, AspectReader
from .occasion_bank import OccasionBank
from .occasion_model import OccasionReader
from .occasion_pivot import ACTIONS, Pivot

NAMES = dict(
    occasions="n1_occasion_binding",
    occasion_clause="n1_occasion_clauses",
    occasion_hint="n1_occasion_hint_clauses",
    pivot="n1_occasion_subject",
)


def pivot():
    data = restore(NAMES["pivot"])
    if data["actions"] != ACTIONS:
        raise ValueError("incompatible target schema")
    net = Pivot(OccasionReader.load(ASPECT))
    net.load_state_dict(data["model"])
    return net.eval()


def load(capacity=192, *, verify=False):
    bank = OccasionBank.load(NAMES["occasions"], capacity=capacity, hint_name=NAMES["occasion_hint"])
    bank.clause = AspectReader.load(NAMES["occasion_clause"])
    bank.pivot = pivot()
    if verify:
        from .occasion_verify import attach

        attach(bank)
    return bank.eval()
