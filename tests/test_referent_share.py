from types import SimpleNamespace

from natlife.referent_share import CAP, Decision, Event, Row, features, write
from natlife.referent_share_session import observe


class Point:
    def __init__(self, pos):
        self.pos = pos

    def point(self, q, rows):
        return Decision(rows[self.pos] if self.pos is not None else None, 1.0, ())


def test_unresolved_transfer_is_not_a_fact():
    rows = (Row(Event("stock", "枇杷", owner="阿越", count=3), (1,), 6.0),)
    q = Event("transfer", item="枇杷", recipient="小望")
    assert write(Point(None), rows, q, 2, 7.0) is rows
    transferred = write(Point(0), rows, q, 2, 7.0)
    assert transferred[0].fact.owner == "小望" and transferred[0].sources == (1, 2)
    assert rows[0].fact.owner == "阿越"
    updated = write(Point(0), transferred, Event("revise", count=2), 4, 9.0)
    assert updated[0].fact.count == 2 and updated[0].sources == (1, 2, 4)
    removed = write(Point(0), updated, Event("withdraw"), 5, 10.0)
    assert not removed[0].active and removed[0].sources == (1, 2, 4, 5)


def test_source_and_owner_can_address_more_than_one_row():
    rows = ()
    for i, (kind, who, reporter) in enumerate(
        (("stock", "天青", ""), ("reported", "天青", "阿怀"), ("stock", "青竹", "")), 1
    ):
        rows = write(None, rows, Event(kind, "芋泥包", owner=who, reporter=reporter), i, 0.0)
    assert len(rows) == 3
    f = features(Event("ask", "芋泥包", owner="天青", reporter="阿怀"), rows)
    assert f[1] != f[0] and f[1] != f[2]
    assert rows[0].live(9, 209.0) and not rows[0].live(10, 209.0) and not rows[0].live(9, 210.0)
    for i in range(4, 4 + CAP):
        rows = write(None, rows, Event("stock", item=str(i)), i, 0.0)
    assert len(rows) == CAP and rows[0].sources == (4,)


def test_ticks_and_corrections_do_not_commit_speculative_rows():
    c = SimpleNamespace(share_trace=object())
    assert observe(c, None, 1, {"tick": True}, 0.0) is c.share_trace
    assert observe(c, "话", 1, {"corrected": True}, 0.0) is None
