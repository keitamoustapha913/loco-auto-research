"""Read only aggregate ledger evidence; never enumerate data or model artifacts.

Pass a checkpointed SQLite snapshot. Immutable mode deliberately ignores a WAL;
the output discloses this limit. No live controller or research agent is invoked.
"""
import argparse
import collections
import json
import sqlite3


def audit(path, campaign_ids):
    con = sqlite3.connect(f'file:{path}?mode=ro&immutable=1', uri=True)
    con.row_factory = sqlite3.Row
    output = {'source': 'read-only checkpointed SQLite; uncheckpointed WAL changes excluded', 'campaigns': []}
    previous = []
    for cid in campaign_ids:
        events = [dict(r) for r in con.execute('SELECT * FROM campaign_events WHERE campaign_id=? ORDER BY id', (cid,))]
        runs = [dict(r) for r in con.execute('SELECT r.* FROM runs r JOIN campaign_runs cr USING(run_id) WHERE cr.campaign_id=?', (cid,))]
        plans = [json.loads(e['payload_json'])['plan'] for e in events if e['kind'] == 'EXPERIMENT_PLAN_REGISTERED']
        report = {'campaign_id': cid, 'plans': [], 'training_runs': 0, 'completed_training_loops': 0,
                  'frozen_runs': 0, 'complete_multiseed_training_plans': 0, 'review_after_all_training': 0,
                  'optional_training_loops_upper_bound': 0, 'exact_prior_training_configuration_duplicates': 0}
        for plan in plans:
            selected = [r for r in runs if json.loads(r['config_json']).get('plan_id') == plan['plan_id']]
            configs = {r['run_id']: json.loads(r['config_json']) for r in selected}
            train = [r for r in selected if configs[r['run_id']].get('execution_kind') == 'train']
            complete = [r for r in train if json.loads(r['metrics_json']).get('training/target_reached') == 1]
            report['training_runs'] += len(train)
            report['completed_training_loops'] += len(complete)
            report['frozen_runs'] += sum(v.get('execution_kind') == 'frozen' for v in configs.values())
            feedback = {json.loads(e['payload_json'])['run_id']: json.loads(e['payload_json'])['summary'].get('metrics', {})
                        for e in events if e['kind'] == 'REAL_DEVELOPMENT_FEEDBACK'}
            critique = next((json.loads(e['payload_json'])['review'] for e in events if e['kind'] == 'CRITIQUE'
                             and json.loads(e['payload_json']).get('plan_id') == plan['plan_id']), {})
            measured = next((json.loads(e['payload_json'])['result'] for e in events if e['kind'] == 'EXPERIMENT_PLAN_RESULT'
                            and json.loads(e['payload_json'])['result'].get('plan_id') == plan['plan_id']), {})
            item = {'plan_id': plan['plan_id'], 'seeds': plan['seeds'], 'baseline_arm_id': plan['baseline_arm_id'],
                    'completion_criteria': plan['completion_criteria'],
                    'review': {k:v for k,v in critique.items() if k in ('hypothesis_outcome','objective_measured_results')},
                    'paired_controls':measured.get('comparison_controls',{}).get('paired_control_verification',{}).get('status'),
                    'cells': []}
            for r in selected:
                cfg = configs[r['run_id']]
                item['cells'].append({'run_id': r['run_id'], 'arm': cfg['plan_arm'],
                    'seed': cfg.get('plan_pair_seed', cfg['seed']), 'execution': cfg['execution_kind'],
                    'training_seconds': json.loads(r['metrics_json']).get('training/loop_elapsed_seconds', 0),
                    'real_metrics': {k:v for k,v in feedback.get(r['run_id'], {}).items() if k in (
                        'dev_real/logical_au_spro_0_05_compatible','dev_real/logical_pixel_ap_pooled',
                        'dev_real/normal_false_positives','dev_real/normal_images',
                        'dev_real/structural_au_spro_0_05_compatible','dev_real/inference_e2e_ms_p95')}})
            if len(plan['seeds']) > 1 and train and len(complete) == len(plan['seeds']) * sum(a['execution'] == 'train' for a in plan['arms']):
                report['complete_multiseed_training_plans'] += 1
                finish_ids = [e['id'] for e in events if e['kind'] == 'EXPERIMENT_FINISHED'
                              and json.loads(e['payload_json']).get('run_id') in {r['run_id'] for r in train}]
                review_ids = [e['id'] for e in events if e['kind'] == 'CRITIQUE'
                              and json.loads(e['payload_json']).get('plan_id') == plan['plan_id']]
                report['review_after_all_training'] += bool(finish_ids and review_ids and min(review_ids) > max(finish_ids))
                report['optional_training_loops_upper_bound'] += sum(configs[r['run_id']]['seed'] != plan['seeds'][0] for r in complete)
            # Conservative audit: full training source/config and same actual seed,
            # ignoring only plan/campaign execution metadata. Not reuse certification.
            from orchestrator.baseline_reuse import scientific_configuration
            for r in train:
                cfg = configs[r['run_id']]
                key = scientific_configuration(cfg)
                report['exact_prior_training_configuration_duplicates'] += key in previous
                previous.append(key)
            report['plans'].append(item)
        output['campaigns'].append(report)
    con.close()
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot')
    parser.add_argument('campaigns', nargs='+')
    args = parser.parse_args()
    print(json.dumps(audit(args.snapshot, args.campaigns), indent=2, sort_keys=True))
