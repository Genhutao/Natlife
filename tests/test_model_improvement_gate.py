"""Promotion must preserve generalization and uncertainty while allowing gains."""
import copy
import pytest
import json
from natlife.model_improvement_gate import Policy, decide, promote, require_selected_parent, selected_tag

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

def test_rejected_parent_cannot_be_used_as_next_baseline(tmp_path):
    registry=tmp_path/'selected.json'
    registry.write_text(json.dumps({'schema':'natlife-selected-models-1','adhara':{'tag':'studio304'},'history':[]}),encoding='utf8')
    assert selected_tag(registry)=='studio304'
    assert require_selected_parent('studio304',registry)=='studio304'
    assert require_selected_parent('304',registry)=='studio304'
    with pytest.raises(ValueError,match='selected baseline studio304'):
        require_selected_parent('studio320',registry)

def test_only_accepted_candidate_can_update_registry_atomically(tmp_path):
    registry=tmp_path/'selected.json'
    registry.write_text(json.dumps({'schema':'natlife-selected-models-1','adhara':{'tag':'studio304'},'history':[]}),encoding='utf8')
    rejected={'decision':'reject','parent':'studio304'}
    with pytest.raises(ValueError,match='only an accepted'):
        promote('studio320','gate320',rejected,registry)
    assert selected_tag(registry)=='studio304'
    accepted={'decision':'accept','parent':'studio304'}
    promote('studio384','gate384',accepted,registry)
    assert selected_tag(registry)=='studio384'
    data=json.loads(registry.read_text(encoding='utf8'))
    assert data['history'][-1]['candidate']=='studio384' and data['history'][-1]['decision']=='accept'
