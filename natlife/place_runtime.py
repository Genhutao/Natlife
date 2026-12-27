"""Compose a current observation, bounded focus and a neural evidence read.

The source tagger supplies identities only. It cannot mutate a conversation.
All event admission is branch-local. A nested report (even one containing
words of certainty) is not a separately observed verification.
"""

from dataclasses import dataclass, replace

from .claims import FACT
from .claims_dynamics import Dynamics, Evidence, judge
from .claims_runtime import FOCUS, LIMIT, Ledger, Reading, unique
from .place_evidence import Attach
from .place_view import Lens, View
from .place_voice import PlaceVoice
from .statement_source import CHECKPOINT, StatementReader

MODE = dict(
    belief="belief",
    hearsay="report",
    verified="verified",
    correction="corrected",
    fact="statement",
    rejected="deny",
    hypothetical="conditional",
)
CONTEXTUAL = ("belief", "report", "conditional")
MINIMUM = 0.68


def _name(span):
    return span.text if span else ""


def _pronoun(s):
    return {"我": "你", "你": "我"}.get(s, s)


def records(statement, turn, day):
    rows = []
    for c in statement.claims:
        if not c.subject or not c.place or c.confidence < MINIMUM:
            continue
        mode = MODE[c.status]
        speaker = _name(c.holder)
        if mode == "belief" and not speaker:
            continue
        if c.chain and mode not in CONTEXTUAL:
            mode = "report"
        turns = tuple(link.text for link in c.chain)
        key = ("thing", c.subject.text, "position")
        if not key[1] or len(key[1]) > 24 or len(c.place.text) > 24:
            continue
        rows.append(
            Evidence(key, c.place.text, mode, turn, day, speaker, turns, observer=_name(c.agent))
        )
    return tuple(rows)


def resolve(trace, view, turn):
    if view.entity:
        explicit = ("thing", view.entity, "position")
        return explicit if any(r.key == explicit for r in trace.rows) else ()
    if view.location:
        observed = tuple(
            dict.fromkeys(
                row.key
                for row in trace.rows
                if row.value == view.location and (not view.person or row.speaker == view.person)
            )
        )
        if len(observed) == 1:
            return observed[0]
        if len(observed) > 1 and trace.focus not in observed:
            return ()
    keys = tuple(dict.fromkeys(r.key for r in trace.rows if view.person and r.speaker == view.person))
    if len(keys) == 1:
        return keys[0]
    if trace.focus and (not keys or trace.focus in keys) and turn - trace.pointed <= FOCUS:
        return trace.focus
    return ()


def narrow(rows):
    """Choose only redundant supports for the last observation of the same role."""
    if not rows:
        return ()
    r = rows[-1]
    return tuple(s for s in rows if (s.value, s.speaker, s.chain) == (r.value, r.speaker, r.chain))


def project(view, slots):
    """Bind selected roles to renderer slots. Only direct evidence has a truth slot."""
    facts = [r for r in slots["direct"] if r.mode in FACT and not r.chain]
    mental = [r for r in slots["mind"] if r.mode == "belief" and r.speaker]
    reported = slots["unconfirmed"]
    people = list(dict.fromkeys(r.speaker for r in mental))
    locations = list(dict.fromkeys(r.value for r in facts))
    conflict = len(locations) > 1
    known = len(locations) == 1
    act = view.act

    def say(kind, support=(), v="", k="", w="", s=""):
        return kind, support, dict(V=v, W=w, K=_pronoun(k), S=s), known, conflict

    if act in ("relayers", "outer", "nearest"):
        sources = [
            r for r in slots["via"] if r.chain and (not view.location or r.value == view.location)
        ]
        if not sources:
            return say("no_chain")
        order = getattr(view, "order", "ordinary")
        if order in ("first", "last"):
            # Compare report events after binding to the requested value.
            # Equal-turn reports are simultaneous, retain all their evidence.
            boundary = min if order == "first" else max
            turn = boundary(row.turn for row in sources)
            sources = [row for row in sources if row.turn == turn]
        if (view.location or order != "ordinary") and act in ("outer", "nearest"):
            # The source-role model selected testimony, not direct observations.
            # Keep every turn about the requested proposition, even if a speaker
            # repeated the claim. Only the spoken names are unique.
            index = 0 if act == "outer" else -1
            names = dict.fromkeys(_pronoun(row.chain[index]) for row in sources)
            return say(
                "source" if act == "outer" else "closest",
                tuple(sources),
                k="、".join(names) if len(names) > 1 else sources[0].chain[index],
            )
        via = sources[-1]
        links = [_pronoun(p) for p in via.chain]
        if act == "outer":
            return say("source", narrow(sources), k=links[0])
        if act == "nearest":
            return say("closest", narrow(sources), k=links[-1])
        return say(
            "relay" if via.speaker and via.mode == "belief" else "chain",
            narrow(sources),
            k=via.speaker,
            s="、".join(links),
        )
    if act == "agent":
        witnesses = [
            r
            for r in slots["witness"]
            if r.observer
            and not r.chain
            and r.mode in ("verified", "corrected")
            and (not view.location or r.value == view.location)
        ]
        if witnesses and view.location:
            names = dict.fromkeys(_pronoun(row.observer) for row in witnesses)
            return say(
                "verifier",
                tuple(witnesses),
                k="、".join(names) if len(names) > 1 else witnesses[0].observer,
            )
        return (
            say("verifier", narrow(witnesses), k=witnesses[-1].observer)
            if witnesses
            else say("not_named")
        )
    if act in ("belief", "holder", "contrast") and len(people) > 1:
        return say("many", mental, s="、".join(map(_pronoun, people)))
    if act in ("belief", "holder"):
        if not mental:
            return say("no_person")
        record = mental[-1]
        return say(
            "person" if act == "holder" else "past", narrow(mental), v=record.value, k=record.speaker
        )
    if conflict:
        return say(
            "conflict", [r for r in facts if r.value in locations[-2:]], v=locations[-2], w=locations[-1]
        )
    if known:
        r = facts[-1]
        if mental and act in ("assert", "contrast"):
            related = mental[-1]
            return say(
                "same" if related.value == r.value else "difference",
                (*narrow(mental), *facts),
                v=r.value,
                k=related.speaker,
                w=related.value,
            )
        return say(
            {"verified": "confirmed", "corrected": "moved"}.get(r.mode, "present"), facts, v=r.value
        )
    if mental:
        if len(people) > 1 and act == "truth":
            return say("unknown", mental)
        belief = mental[-1]
        return say(
            "belief" if act == "assert" else "compare_missing",
            narrow(mental),
            v=belief.value,
            k=belief.speaker,
        )
    if slots["negative"]:
        record = slots["negative"][-1]
        return say("negative", narrow(slots["negative"]), v=record.value)
    if slots["possible"] and (not reported or slots["possible"][-1].turn > reported[-1].turn):
        return say("possible", narrow(slots["possible"]), v=slots["possible"][-1].value)
    if reported:
        record = reported[-1]
        return say(
            "hearsay" if record.speaker else "rumour", narrow(reported), v=record.value, k=record.speaker
        )
    if act == "rumour":
        return say("unreported")
    return say("unknown" if act == "truth" else "no_other")


@dataclass(frozen=True)
class PlaceLedger(Ledger):
    # Snapshot for the asynchronous verifier only. Ledger.live() intentionally
    # drops it so it can never become a fresh claim in the next turn.
    inspected: tuple = ()


@dataclass(frozen=True)
class PlaceReading(Reading):
    route: tuple = ()

    def report(self):
        raw = super().report()
        if self.route:
            raw["concept_route"] = list(self.route)
        return raw


@dataclass
class Places:
    view: object
    source: object
    temporal: object
    attach: object
    voice: object

    @classmethod
    def load(cls, source="statement_source_refined", lens="n1_place_view"):
        if source not in (
            "statement_source_refined",
            "statement_source_composed",
            "statement_source_spans",
            "statement_source_motion",
        ):
            raise ValueError("unsupported statement source")
        from .place_order import NAME, OrderedLens

        return cls(
            OrderedLens.load(lens) if lens == NAME else Lens.load(lens),
            StatementReader.load(CHECKPOINT.with_name(source + ".pt")),
            Dynamics.load(),
            Attach.load(),
            PlaceVoice.load("n1_claims_voice_place"),
        )

    def anchored(self, state, text, turn, day, *, variant=0, link=None):
        """Propose a read of the same live ledger before unrelated experts.

        An implicit anchor needs a value or an immediately preceding focus.
        Writes cannot open a new topic here. They can clarify an existing
        reported object. The caller owns the actual commit.
        """
        if not text or len(text) > 94 or not state.rows:
            return state, None
        trace = state.live(turn, day)
        if not trace.rows:
            return state, None
        view = self.view.read([text])[0]
        if view is None:
            return state, None
        if view.act != "assert":
            if not (view.entity or view.person or view.location or trace.pointed == turn - 1):
                return state, None
            key = resolve(trace, view, turn)
            if not any(row.key == key and row.mode in CONTEXTUAL for row in trace.rows):
                return state, None
        proposed, reading = self.step(state, text, turn, day, variant=variant, link=link, view=view)
        if reading is None or not any(
            row.key == proposed.focus and row.mode in CONTEXTUAL for row in trace.rows
        ):
            return state, None
        return proposed, reading

    def step(self, state, text, turn, day, *, variant=0, without="", link=None, view=None):
        if not text or len(text) > 384:
            return state, None
        trace = Ledger(day=day) if state is None or without == "memory" else state.live(turn, day)
        statement = None
        if len(text) <= 94:
            view = view or self.view.read([text])[0]
            if view is None:
                return state, None
        else:
            # Beyond the question encoder's training length only complete nested observations are eligible.
            statement = self.source.parse(text)
            if not any(c.chain and len(c.chain) >= 3 and c.status == "belief" for c in statement.claims):
                return state, None
            view = View("assert", confidence=statement.confidence)
        writes = ()
        if view.act == "assert":
            statement = statement or self.source.parse(text)
            writes = records(statement, turn, day)
            if not writes or len({r.key for r in writes}) != 1:
                return state, None
            key = writes[0].key
            # Ordinary location updates still belong to the general concept graph.
            if not any(r.mode in CONTEXTUAL for r in (*trace.rows, *writes) if r.key == key):
                return state, None
            trace = replace(trace, rows=(*trace.rows, *writes)[-LIMIT:])
        else:
            key = resolve(trace, view, turn)
            if not key:
                return state, None
        selected = tuple(r for r in trace.rows if r.key == key)
        # A route is queried on demand. Never retain a derived location in
        # the ledger. Movement of the container may change the next read.
        linked = (
            link.recall(key, turn, day)
            if link is not None and without not in ("graph", "memory")
            else None
        )
        if linked is not None:
            if any(x.turn == linked.record.turn and x.mode in FACT for x in selected):
                linked = None
            else:
                selected = tuple(sorted((*selected, linked.record), key=lambda x: x.turn))
        seen = judge(self.temporal, selected)
        if not seen:
            return state, None
        score = min(
            [
                view.confidence,
                *(q.strength for q in seen),
                *([statement.confidence] if statement else []),
            ]
        )
        if score < MINIMUM:
            return state, None
        slots = self.attach.select(seen, view, key, without=without)
        kind, proof, values, known, conflict = project(view, slots)
        if writes and not any(x.turn == turn for x in proof):
            # A new hypothetical or report must be acknowledged in its own
            # modality, even if an earlier fact would win a truth query.
            latest = [x for x in seen if x.record.turn == turn and x.status != "inactive"]
            slots = self.attach.select(latest, view, key, without=without)
            kind, proof, values, known, conflict = project(view, slots)
            if not proof:
                return state, None
        shared = linked is not None and linked.record in proof
        if shared:
            score = min(score, linked.confidence)
        refs = unique(proof)
        reply = self.voice.utter(kind, variant, T=key[1], **values)
        out = PlaceReading(
            reply,
            refs,
            score,
            view.act,
            kind,
            tuple(j.status for j in seen),
            known,
            bool(writes),
            conflict,
            linked.route if shared else (),
        )
        anchor = turn if writes or view.entity else trace.anchor
        return PlaceLedger(trace.rows, key, turn, anchor, day, selected), out
