"""Promotion must preserve generalization and uncertainty while allowing gains."""
import copy
import pytest
from natlife.model_improvement_gate import Policy, decide

def base():
    return {
        'story': {'all': {'explicit':50,'written':10,'written_both':1,'after_neutral':10,'aligned_change':55,'wrong_direction':5}},
        'joint': {'chat':{'consecutive_repeats':1},'events':{'all':{'erased_unknown':120,'right_and_changed':155}},
                  'loss':{'all':{'per_answer':2.5}},'recall':{'worlds':{'written':15,'written_both':1},
                  'new':{'explicit':18,'wrong_direction':1}}},
        'visit': {'all':{'explicit':80,'written':45,'written_both':14},'groups':{
                  'familiar':{'written':40,'written_both':15},'novel':{'explicit':20,'wrong_direction':1}}},
    }

def blocked():
    return copy.deepcopy(base())

def improved(p):
    p['story']['all']['written'] += 3
    p['visit']['all']['written_both'] += 2
    p['joint']['chat']['consecutive_repeats'] = 0
    return p

def test_promotion_requires_multiple_core_gains_and_no_guard_drop():
    parent=base(); candidate=improved(copy.deepcopy(parent))
    result=decide(parent,candidate)
    assert result['decision']=='accept'
    assert not result['guardrail_violations']

def test_generalization_regression_rejects_even_many_familiar_gains():
    parent=base(); candidate=improved(copy.deepcopy(parent))
    candidate['visit']['groups']['novel']['explicit'] -= 2
    result=decide(parent,candidate)
    assert result['decision']=='reject'
    assert any(x['metric']=='visit.novel_explicit' for x in result['guardrail_violations'])

def test_tiny_core_change_does_not_override_fixed_guardrails():
    parent=base(); candidate=copy.deepcopy(parent)
    candidate['story']['all']['written'] += 1
    candidate['joint']['loss']['all']['per_answer'] += .01
    result=decide(parent,candidate,Policy(min_core_gains=2))
    assert result['decision']=='reject'
    assert any(x['metric']=='joint.loss_per_answer' for x in result['guardrail_violations'])
