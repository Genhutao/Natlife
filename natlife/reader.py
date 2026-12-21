"""Load a reader by the trained architecture, without importing any data generators."""

from .fact_model import load_facts


def load_reader(name):
    if name=="n1_committee":
        from .committee_model import load_committee
        return load_committee(name)
    if name=="n1_everyday":
        from .everyday_model import load_everyday
        return load_everyday(name)
    if name=="n1_relay":
        from .exchange_model import load_exchange
        return load_exchange(name)
    if name == "n1_participant":
        from .participant_model import load_participant

        return load_participant(name)
    if name == "n1_anchor":
        from .anchor_model import load_anchor
        return load_anchor(name)
    if name == "n1_trails":
        from .trail_model import load_trails

        return load_trails(name)
    return load_facts(name)
