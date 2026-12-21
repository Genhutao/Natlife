"""Recurrent impressions shared by the live conversational decoder and the offline tests."""

from dataclasses import dataclass
import torch

from .dialogue_state import MOODS,ROLES
from .dialogue_voice import DialogueVoice
from .impression_model import REGISTERS, SELF, Imprint
from .narrative import Narrative
from .neural_dialogue import entity_tensor, restore
from .recall_sensor import ReportSensor

ROLE_NAMES={"cat":"小猫","knight":"骑士","villain":"反派"}


@dataclass(frozen=True)
class Impression:
    query:str
    probability:float
    style:str
    entity:torch.Tensor
    reference:int|None
    strength:float


@dataclass(frozen=True)
class Reflection:
    sensor:ReportSensor
    transfer:Imprint
    decoder:Narrative

    @classmethod
    def load(cls,chronology=False,scope=False):
        from .chronology import Chronology
        d=restore("n1_echo_voice")
        if d["roles"]!=ROLES or not set(SELF+MOODS[1:]+("role","lost_role","forgot")).issubset(d["scenes"]):
            raise ValueError("incompatible state decoder")
        voice=DialogueVoice(d["alphabet"],d["width"],styles=d["scenes"])
        voice.load_state_dict(d["model"])
        sensor=Chronology.load("n1_scope" if scope else "n1_chronology") if chronology or scope else ReportSensor.load()
        return cls(sensor,Imprint.load(),Narrative(None,voice.eval(),d["scenes"]))

    @torch.inference_mode()
    def inspect(self,text):
        if text is None:
            return "plain",1.
        event,p=self.sensor.predict(text)
        return (event if p>=.76 else "plain"),p

    @torch.inference_mode()
    def update(self,previous,day,turn,act,role,person,social,event,probability,ablate=""):
        if not turn:
            return previous,None
        mood="neutral"
        if act in MOODS[1:]:
            mood=act
        elif social is not None:
            weight,index=social.affect[0].max(-1)
            if float(weight)>=.60:
                mood=MOODS[int(index)+1]
        entity=None
        if act==role and role!="none":
            entity=person if role=="named" else entity_tensor(ROLE_NAMES[role])
            if not entity.any():
                entity=None
        if event in REGISTERS or event in ("hypothetical","retract","lookup","address"):
            mood="neutral"
        action=act
        if act=="deny" and event!="retract":
            action="correct"
        if event=="retract":
            action="deny"
        state=self.transfer.advance(previous,day,turn,mood=mood,action=action,role=entity,
                                    back=event=="past_report",ablate=ablate)
        if event not in REGISTERS:
            return state,None
        trace=state.access(event) if state is not None else None
        if trace is None:
            style={"agent":SELF[0],"last_role":"lost_role"}.get(event,"forgot")
            trace=(style,entity_tensor(None),None,0.)
        return state,Impression(event,probability,*trace)


def describe(state,pick):
    meta=dict(disposition=state.attitude() if state is not None else SELF[0])
    if pick is not None:
        meta.update(query=pick.query,probability=round(pick.probability,4),origin=pick.reference,strength=round(pick.strength,4))
    return meta
