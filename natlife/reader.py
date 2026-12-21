"""Load a reader by the trained architecture, without importing any data generators."""

from .fact_model import load_facts


def load_reader(name):
    if name == "n1_trails":
        from .trail_model import load_trails

        return load_trails(name)
    return load_facts(name)
