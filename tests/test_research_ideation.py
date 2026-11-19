"""Offline ideation contracts; no claims of semantic detection or LOCO improvement."""
import copy
import json
from pathlib import Path
from difflib import SequenceMatcher

import pytest
from jsonschema import ValidationError, validate

from orchestrator import controller
from orchestrator.codex_runner import provider_output_schema
from orchestrator.planning_contract import constrain_output_schema
from orchestrator.state_store import StateStore
from orchestrator.research_ideation import (
    augment_review_schema, validate_assessment, mechanism_comparisons, validate_alignment,
)

REPO = Path(__file__).resolve().parents[1]


def assessment():
    return {
        'schema_version': 'local-ideation-v1',
        'mechanism': {
            'representation': 'image patches',
            'learning_objective': 'masked reconstruction',
            'context': 'surrounding patches',
            'anomaly_scoring': 'prediction residual',
            'localization': 'per-pixel residual map',
        },
        'scientific_plausibility': 'Normal context predicts normal pixels; residuals might expose inconsistencies.',
        'exploration_value': 'Tests how context affects localization relative to our recorded reconstruction work.',
        'nearest_prior_work': [],
    }


def alignment(status='aligned'):
    return {
        'status': status,
        'intended_mechanism': 'Predict masked pixels using surrounding patches.',
        'implemented_mechanism': 'Predict masked pixels using surrounding patches.',
        'evidence_references': ['run:fixture/source/model.py:Objective', 'plan:fixture/arms/control'],
        'deviations': 'No observed mechanism change in the available evidence.',
        'impact_on_research_question': 'The comparison addresses the proposed question; success remains unproven.',
    }


def test_new_personal_schema_requires_separate_reasoning_and_mechanism_without_mutating_legacy():
    original=json.loads((REPO/'schemas/proposals.schema.json').read_text())
    before=copy.deepcopy(original)
    generated=constrain_output_schema(original,research_request=True)
    proposal=generated['$defs']['proposal']
    assert 'idea_assessment' in proposal['required']
    item=proposal['properties']['idea_assessment']
    validate(assessment(),item)
    for key in ('mechanism','scientific_plausibility','exploration_value','nearest_prior_work'):
        bad=assessment();del bad[key]
        with pytest.raises(ValidationError):validate(bad,item)
    assert original==before
    assert 'idea_assessment' not in original['$defs']['proposal']['properties']
    provider_output_schema(generated)


def test_shared_descriptors_find_paraphrased_claims_but_are_advisory():
    old={'hypothesis_id':'old','claim':'Reconstruct concealed patches from nearby pixels.',
         'idea_assessment':assessment()}
    new={'hypothesis_id':'new','claim':'Learn contextual completion and measure disagreement.',
         'idea_assessment':assessment(),'followup_kind':'ablate','followup_of':'old'}
    assert SequenceMatcher(None,old['claim'],new['claim']).ratio()<.92
    before=copy.deepcopy([old,new])
    comparison=mechanism_comparisons(new,[old])
    assert comparison['descriptor_matches'][0]['hypothesis_id']=='old'
    assert comparison['descriptor_matches'][0]['all_dimensions_match'] is True
    assert comparison['advisory'] is True
    assert comparison['scope']=='recorded_local_history'
    validate_assessment(new,{'old','new'})  # An explicit ablation stays valid.
    assert [old,new]==before


def test_comparisons_report_unknown_history_and_do_not_claim_paraphrase_detection():
    old={'hypothesis_id':'legacy','claim':'Historical mechanism unavailable'}
    new={'hypothesis_id':'new','idea_assessment':assessment()}
    result=mechanism_comparisons(new,[old])
    assert result['unavailable_hypothesis_ids']==['legacy']
    assert result['descriptor_matches']==[]
    changed=copy.deepcopy(new);changed['hypothesis_id']='paraphrased'
    changed['idea_assessment']['mechanism']={k:'different wording '+v for k,v in assessment()['mechanism'].items()}
    result=mechanism_comparisons(new,[changed])
    assert result['descriptor_matches']==[]
    assert 'semantic' in result['limitation']


@pytest.mark.parametrize('bad_id',['missing','new'])
def test_prior_references_must_exist_and_cannot_reference_self(bad_id):
    item={'hypothesis_id':'new','idea_assessment':assessment()}
    item['idea_assessment']['nearest_prior_work']=[{
        'hypothesis_id':bad_id,'relationship':'same_mechanism',
        'distinction':'A distinct normal-only context ablation, not a new architecture.',
    }]
    with pytest.raises(ValueError,match='prior'):
        validate_assessment(item,{'old','new'})


def test_missing_or_blank_fields_cannot_masquerade_as_new_assessment():
    item={'hypothesis_id':'new','idea_assessment':assessment()}
    item['idea_assessment']['scientific_plausibility']='   '
    with pytest.raises(ValueError):validate_assessment(item,{'new'})
    # Historical entries are not retroactively annotated or rejected.
    validate_assessment({'hypothesis_id':'legacy'},{'legacy'})


def test_alignment_requires_evidence_for_positive_or_drift_judgments():
    base=json.loads((REPO/'schemas/plan_review.schema.json').read_text())
    original=copy.deepcopy(base)
    generated=augment_review_schema(base)
    assert base==original
    assert 'execution_alignment' in generated['required']
    provider_output_schema(generated)
    for status in ('aligned','justified_change','drifted','insufficient_evidence'):
        review={'execution_alignment':alignment(status)}
        validate_alignment(review)
        review['execution_alignment']['evidence_references']=[]
        if status=='insufficient_evidence':validate_alignment(review)
        else:
            with pytest.raises(ValueError,match='evidence'):validate_alignment(review)
    with pytest.raises(ValueError):validate_alignment({})


def test_personal_proposals_retain_assessment_and_comparisons_in_ranking_event(tmp_path,monkeypatch):
    from test_proposal_repair import fresh
    store=StateStore(tmp_path/'ledger.sqlite')
    proposals=fresh()
    for item in proposals:item['idea_assessment']=assessment()
    prompts=[]
    def invoke(*args,**kwargs):
        prompts.append(args[4])
        return {'response':{'literature_request':'','proposals':proposals}}
    monkeypatch.setattr(controller,'budgeted_invoke',invoke)
    accepted=controller.add_research_proposals(store,'Choose useful research',personal_mode=True)
    assert [x['priority_rank'] for x in accepted]==[1,2,3]
    assert 'scientific_plausibility' in prompts[0] and 'exploration_value' in prompts[0]
    events=[json.loads(e['payload_json']) for e in store.events() if e['kind']=='HYPOTHESIS_RANKING']
    assert len(events)==3
    assert events[0]['idea_assessment']==assessment()
    assert events[0]['mechanism_comparison']['advisory'] is True
    # Same descriptors alone cannot reject distinct scientific questions.
    assert len(controller.list_proposals(store))==3


def test_whole_history_memory_retains_new_contract_and_alignment_without_rewriting(tmp_path):
    from orchestrator.model_registry import scientific_memory
    store=StateStore(tmp_path/'ledger.sqlite')
    store.add_proposal({'hypothesis_id':'new','idea_assessment':assessment()})
    store.add_proposal({'hypothesis_id':'legacy'})
    with store.connect() as con:
        con.execute('INSERT INTO events(run_id,time,kind,payload_json) VALUES(NULL,1,?,?)',
            ('CRITIC_REVIEW',json.dumps({'execution_alignment':alignment(),'plan_id':'fixture'})))
        before=[tuple(r) for r in con.execute('SELECT * FROM hypotheses')]
    memory=scientific_memory(store)
    index={x['hypothesis_id']:x for x in memory['hypothesis_index']}
    assert index['new']['idea_assessment']==assessment()
    assert index['legacy']['idea_assessment'] is None
    assert memory['evidence_history'][0]['summary']['execution_alignment']==alignment()
    with store.connect() as con:assert [tuple(r) for r in con.execute('SELECT * FROM hypotheses')]==before


@pytest.mark.parametrize('new_contract',[False,True])
def test_review_receives_original_proposal_and_requires_new_audit_with_bounded_repair(tmp_path,monkeypatch,new_contract):
    from orchestrator.autonomy import load_campaign_config
    from orchestrator.campaign_state import CampaignState
    from orchestrator.experiment_plan import review_plan
    from plan_fixtures import experiment_plan
    store=StateStore(tmp_path/'ledger.sqlite');campaigns=CampaignState(store)
    cfg=load_campaign_config(REPO/'configs/autonomy.yaml');cfg['campaign']['start_from']='new'
    cid=campaigns.create(cfg)
    plan=experiment_plan()
    proposal={'hypothesis_id':plan['hypothesis_id'],'research_question':'Does surrounding context improve localization?'}
    if new_contract:proposal['idea_assessment']=assessment()
    store.add_proposal(proposal)
    result={'status':'INCOMPLETE','problems':['no completed cells'],'cells':[]}
    calls=[]
    def invoke(*args,**kwargs):
        schema=json.loads(Path(args[3]).read_text());prompt=args[4]
        calls.append((schema,prompt))
        assert 'original_proposal' in prompt and proposal['research_question'] in prompt
        assert ('execution_alignment' in schema['required']) is new_contract
        review=dict(schema_version='1.0',run_id='',objective_measured_results='No execution evidence.',
            critic_concerns=['Incomplete'],suggested_falsification='Run the declared comparison.',
            confidence='low',recommended_next_action='investigate',plan_id=plan['plan_id'],
            comparison_status='INCOMPLETE',hypothesis_outcome='unassessed',causal_claim=False)
        # First new-contract response deliberately lacks its audit.
        if new_contract and len(calls)>1:review['execution_alignment']=alignment('insufficient_evidence')
        return {'response':review}
    monkeypatch.setattr(controller,'_budgeted_invoke_once',invoke)
    review=review_plan(store,campaigns,cid,plan,result)
    assert len(calls)==(2 if new_contract else 1)
    if new_contract:
        assert 'execution_alignment' in calls[-1][1]
        assert review['execution_alignment']['status']=='insufficient_evidence'
    events=[json.loads(e['payload_json']) for e in campaigns.events(cid) if e['kind']=='CRITIQUE']
    assert events[-1]['review']==review
    if new_contract:
        from orchestrator.model_registry import scientific_memory
        questions=scientific_memory(store)['research_decisions']['investigated_questions']
        assert questions[-1]['execution_alignment']==review['execution_alignment']


def test_incomplete_historical_descriptors_are_unavailable_not_post_insertion_failures():
    new={'hypothesis_id':'new','idea_assessment':assessment()}
    partial={'hypothesis_id':'partial','idea_assessment':{'mechanism':{'representation':'image patches'}}}
    malformed={'hypothesis_id':'malformed','idea_assessment':{'mechanism':'unknown'}}
    result=mechanism_comparisons(new,[partial,malformed])
    assert result['unavailable_hypothesis_ids']==['partial','malformed']
    assert result['descriptor_matches']==[]


def test_punctuation_only_descriptors_do_not_count_as_matching_mechanisms():
    one={'hypothesis_id':'one','idea_assessment':assessment()}
    two={'hypothesis_id':'two','idea_assessment':assessment()}
    for item in (one,two):item['idea_assessment']['mechanism']={k:'---' for k in assessment()['mechanism']}
    result=mechanism_comparisons(one,[two])
    assert result['descriptor_matches']==[]


def test_invalid_assessment_is_repaired_before_any_proposal_is_inserted(tmp_path,monkeypatch):
    from test_proposal_repair import fresh
    store=StateStore(tmp_path/'ledger.sqlite');calls=[]
    def invoke(*args,**kwargs):
        calls.append(args[4]);items=fresh()
        for item in items:item['idea_assessment']=assessment()
        if len(calls)==1:
            items[0]['idea_assessment']['nearest_prior_work']=[{
                'hypothesis_id':'invented','relationship':'same_mechanism','distinction':'Cannot reference unknown work.'}]
        else:
            assert 'nearest prior work' in calls[-1]
            assert controller.list_proposals(store)==[]
        return {'response':{'literature_request':'','proposals':items}}
    monkeypatch.setattr(controller,'budgeted_invoke',invoke)
    assert len(controller.add_research_proposals(store,'Choose',personal_mode=True))==3
    assert len(calls)==2
    assert not any(e['kind']=='TRUSTED_INFRASTRUCTURE_ERROR' for e in store.events())


def test_actual_personal_invocation_compiles_new_proposal_schema_before_single_call(tmp_path,monkeypatch):
    store=StateStore(tmp_path/'ledger.sqlite');seen=[]
    def invoke(*args,**kwargs):
        schema=json.loads(Path(args[2]).read_text())
        assert 'idea_assessment' in schema['$defs']['proposal']['required']
        provider_output_schema(schema)
        seen.append(args[3]);return {'response':{'literature_request':'','proposals':[]}}
    monkeypatch.setattr(controller,'invoke',invoke)
    controller._budgeted_invoke_once(store,'researcher',REPO,REPO/'schemas/proposals.schema.json',
        'Describe local mechanisms',personal_mode=True)
    assert len(seen)==1 and store.codex_call_count()==1


def test_alignment_review_requests_all_comparison_sources_not_only_recent_runs(tmp_path,monkeypatch):
    from orchestrator import experiment_plan as plans
    from orchestrator.autonomy import load_campaign_config
    from orchestrator.campaign_state import CampaignState
    from plan_fixtures import experiment_plan
    store=StateStore(tmp_path/'ledger.sqlite');campaigns=CampaignState(store)
    cfg=load_campaign_config(REPO/'configs/autonomy.yaml');cfg['campaign']['start_from']='new'
    cid=campaigns.create(cfg);plan=experiment_plan()
    store.add_proposal({'hypothesis_id':plan['hypothesis_id'],'idea_assessment':assessment()})
    rows=[{'run_id':f'old-comparison-{i}'} for i in range(6)]
    monkeypatch.setattr(plans,'reconstruct_review',lambda *args:(rows,[]))
    captured=[]
    def invoke(*args,**kwargs):
        captured.extend(kwargs.get('evidence_run_ids',[]))
        raise PermissionError('stop after capturing review evidence request')
    monkeypatch.setattr(controller,'_budgeted_invoke_once',invoke)
    with pytest.raises(PermissionError,match='capturing review evidence'):
        plans.review_plan(store,campaigns,cid,plan,{'status':'COMPLETE_CONTROLLED'})
    assert captured==[r['run_id'] for r in rows]
