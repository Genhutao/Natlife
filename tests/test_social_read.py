import torch

from natlife.dialogue_state import Deliberation, SIGNALS, TRACKS, MOODS, attribution
from natlife.social_read import SocialRead
from natlife.stance import INTENTS, OWNERS


def hot(names, name):
    return (torch.arange(len(names))==names.index(name)).float()[None,:]


def belief(feeling="neutral", request="plain", owner="unknown"):
    return SocialRead(hot(MOODS,feeling),hot(INTENTS,request),hot(OWNERS,owner))


def test_mood_and_request_write_once_with_their_own_keys():
    read=belief("lonely","listen","self")
    prior=hot(SIGNALS,"angry")*20
    p=read.observe(prior).softmax(-1)
    torch.testing.assert_close(p,hot(SIGNALS,"listen"))
    mood=read.parallel_write(p)
    torch.testing.assert_close(mood,hot(SIGNALS,"lonely"))
    policy=Deliberation()
    before=policy(hot(SIGNALS,"knight"),policy.start())
    new=policy(p,before.mind,affect=mood)
    old=policy(p,before.mind)
    emotional=policy(mood,before.mind)
    for i,name in enumerate(TRACKS):
        expected=emotional if name=="affect" else old
        for field in ["gate","update"]:
            torch.testing.assert_close(getattr(new,field)[:,i],getattr(expected,field)[:,i])
        torch.testing.assert_close(new.mind.traces[:,i],expected.mind.traces[:,i])
    assert attribution(attribution(None,before),new).shape==(1,len(TRACKS),2)
    assert read.parallel_write(hot(SIGNALS,"sad")) is None
    muted=policy(p,before.mind,affect=mood,ablate="affect")
    assert not muted.mind.traces[:,TRACKS.index("affect")].any()


def test_reported_state_cannot_write_a_self_emotion():
    for owner in ("other","fiction"):
        out=belief("sad","plain",owner).observe(hot(SIGNALS,"sad")*32)
        assert SIGNALS[int(out.argmax())]=="other"
        reason=belief("sad","advice",owner)
        p=reason.observe(hot(SIGNALS,"lonely")*32).softmax(-1)
        torch.testing.assert_close(reason.parallel_write(p),hot(SIGNALS,"advice"))
    logits=torch.randn(1,len(SIGNALS))
    torch.testing.assert_close(belief().observe(logits).softmax(-1),logits.softmax(-1))


def test_fractional_evidence_preserves_total_mass():
    torch.manual_seed(10888)
    read=SocialRead(*(torch.randn(36,len(v)).softmax(-1) for v in (MOODS,INTENTS,OWNERS)))
    values=read.observe(torch.randn(36,len(SIGNALS))).exp()
    torch.testing.assert_close(values.sum(-1),torch.ones(36))
    assert torch.isfinite(values).all() and (values>0).all()
