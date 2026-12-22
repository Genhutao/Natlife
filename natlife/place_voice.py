"""Additional realization inventory, shared by the location and task projections."""

from .claims_voice import FIELDS, Voice

EXPRESS = {
    "belief": "TKV",
    "present": "TV",
    "confirmed": "TV",
    "moved": "TV",
    "past": "KV",
    "person": "K",
    "unknown": "T",
    "unreported": "T",
    "not_named": "T",
    "no_chain": "T",
    "no_other": "T",
    "relay": "SK",
    "chain": "S",
    "source": "K",
    "closest": "K",
    "verifier": "K",
    "conflict": "TVW",
    "difference": "TKVW",
    "same": "TKV",
    "possible": "TV",
    "rumour": "TV",
    "hearsay": "TKV",
    "negative": "TV",
    "many": "S",
    "compare_missing": "TKV",
    "no_person": "T",
    "task": "T",
    "obstacle": "V",
    "together": "TV",
    "cleared": "T",
}


class PlaceVoice(Voice):
    kinds = EXPRESS
    schema = (FIELDS, EXPRESS)
