"""Project simultaneous, learned speech and affect posteriors into the dialogue state."""

from dataclasses import dataclass

import torch

from .dialogue_state import MOODS, SIGNALS
from .stance import INTENTS, OWNERS
from .timeline import batch_text

EMOTION_IDS = [SIGNALS.index(x) for x in MOODS[1:]]
INTENT_IDS = [SIGNALS.index(x) for x in INTENTS[1:]]


@dataclass(frozen=True)
class SocialRead:
    feeling: torch.Tensor
    request: torch.Tensor
    owner: torch.Tensor

    @classmethod
    def infer(cls, sensor, text):
        scores=sensor(*batch_text([text]))[:3]
        return cls(*(v.softmax(-1) for v in scores))

    @property
    def affect(self):
        return self.feeling[:,1:] * self.owner[:,OWNERS.index("self"):OWNERS.index("self")+1]

    def observe(self, logits):
        # A report can be about somebody else. Don't transfer that affect to the user.
        prior=logits.softmax(-1)
        external=self.owner[:, [OWNERS.index("other"),OWNERS.index("fiction")]].sum(-1,keepdim=True)
        quoted=prior[:,EMOTION_IDS]*external
        prior[:,EMOTION_IDS]-=quoted
        prior[:,SIGNALS.index("other")]+=quoted.sum(-1)
        # When the utterance has both an action and a mood, preserve both. The
        # explicit act drives the response; the parallel write is handled below.
        mood=self.affect
        plain=self.request[:,:1]
        out=prior*plain*(1-mood.sum(-1,keepdim=True))
        out[:,EMOTION_IDS]+=mood*plain
        out[:,INTENT_IDS]+=self.request[:,1:]
        return out.clamp_min(1e-10).log()

    def parallel_write(self, signal):
        # Defer to corrections or decisions outside the social vocabulary.
        # Only a simultaneous affect and request needs this extra path.
        request=int(self.request.argmax(1))
        if request==0 or int(signal.argmax(1))!=INTENT_IDS[request-1]:
            return None
        weights=self.affect
        mix=weights.sum(-1,keepdim=True)
        value=signal*(1-mix)
        value[:,EMOTION_IDS]+=weights
        return value

    def metrics(self):
        labels = (MOODS,INTENTS,OWNERS)
        dist = (self.feeling,self.request,self.owner)
        return dict(zip(("feeling","request","owner"),(lab[int(p.argmax())] for lab,p in zip(labels,dist,strict=True)),strict=True),
                    confidence=[round(float(x.max()),4) for x in dist])
