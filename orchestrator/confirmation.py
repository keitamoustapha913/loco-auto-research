"""Sample-aware reporting and measured paired controls for future confirmations."""
import hashlib
import json
import math
from pathlib import Path


def normal_interval(false_positives, normal_images):
    """95% Wilson interval, separately from seed or paired-difference uncertainty."""
    if not 0 <= false_positives <= normal_images or normal_images < 1:
        raise ValueError('invalid normal false-positive counts')
    z=1.959963984540054;n=normal_images;p=false_positives/n;d=1+z*z/n
    center=(p+z*z/(2*n))/d;radius=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return {'false_positives':false_positives,'normal_images':n,'rate':p,
            'lower':max(0,center-radius),'upper':min(1,center+radius),'method':'Wilson 95% marginal binomial',
            'limitation':'Not a paired difference interval; repeated development selection and seed variability are separate.'}


class PairedControlMismatch(ValueError):
    """Observed bytes, provenance or an explicitly declared control disagree."""


def control_observations(row, requirements, _seen=()):
    """Authenticate original training state, optimizer and prepared-input receipts."""
    cfg=json.loads(row['config_json'])
    if row['artifact_dir'] in _seen or len(_seen)>=16:
        raise PairedControlMismatch('cyclic or excessive original training chain')
    _seen=(*_seen,row['artifact_dir'])
    if cfg.get('frozen_baseline'):
        from orchestrator.experiment_plan import digest
        reference=cfg['frozen_baseline']
        original=cfg['baseline_effective_configuration']
        root=Path(row['artifact_dir']).parent/reference['run_id']
        if root.name!=reference['run_id'] or root.parent!=Path(row['artifact_dir']).parent or root.is_symlink():
            raise PairedControlMismatch('unsafe original training reference')
        if digest(original)!=reference['configuration_sha256']:
            raise PairedControlMismatch('original training configuration hash differs')
        for name,key in [('model.pt','checkpoint_sha256'),('checkpoint_manifest.json','checkpoint_manifest_sha256')]:
            path=root/'checkpoint'/name
            if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest()!=reference[key]:
                raise PairedControlMismatch('original training checkpoint identity differs')
        return control_observations(dict(row,artifact_dir=str(root),config_json=json.dumps(original),
                                         metrics_json=json.dumps(cfg.get('reused_training_metrics',{}))),requirements,_seen)
    root=Path(row['artifact_dir']);timing=root/'training_timing.json'
    if root.is_symlink() or timing.is_symlink():raise PairedControlMismatch('unsafe paired-control evidence')
    audit=json.loads(timing.read_text());receipt=audit.get('paired_controls',{})
    provenance=root/'run_manifest.json'
    if provenance.is_symlink():raise PairedControlMismatch('unsafe paired-control provenance')
    hashes=json.loads(provenance.read_text()).get('artifact_hashes',{})
    if hashes.get('training_timing.json')!=hashlib.sha256(timing.read_bytes()).hexdigest():
        raise PairedControlMismatch('paired-control timing provenance mismatch')
    if not audit.get('verified') or audit.get('status')!='COMPLETED' or receipt.get('version')!='trusted-prepared-controls-v1':
        raise ValueError('missing completed trusted paired-control receipt')
    metrics=json.loads(row.get('metrics_json','{}'))
    for key,field in (('protocol/optimizer_updates','completed_steps'),('protocol/source_exposures','source_exposures')):
        if key in metrics and metrics[key]!=audit.get(field):
            raise PairedControlMismatch('recorded training counts differ from trusted audit: '+key)
    observations=receipt['observed'];checked={}
    for name in requirements:
        value=observations[name]
        if name.startswith('input:'):
            path=root/value['file']
            if path.is_symlink() or path.parent!=root or not path.name.startswith('paired_input_'):
                raise PairedControlMismatch('unsafe paired-input path')
            raw=path.read_bytes()
            if (hashes.get(path.name)!=value['sha256'] or hashlib.sha256(raw).hexdigest()!=value['sha256'] or len(raw)!=value['updates']*32 or
                value['updates']!=audit['completed_steps'] or not raw):
                raise PairedControlMismatch('paired-input integrity/count mismatch')
            checked[name]=raw
        else:
            if not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value):
                raise PairedControlMismatch('invalid observed state/optimizer hash')
            checked[name]=value
    return checked


def verify_pairs(plan, rows, *, seeds=None):
    """Compare actual recorded input/state bytes, never equal seed labels alone."""
    from orchestrator.experiment_plan import digest,training_seed
    requirements=(plan.get('confirmation_requirements') or {}).get('paired_controls',[])
    if not requirements:return {'status':'NOT_APPLICABLE' if all(a['execution']=='frozen' for a in plan['arms']) else 'NOT_MEASURED','pairs':[], 'reason':'No trusted training-control observations declared; equal seeds are insufficient.'}
    cells={}
    try:
        for row in rows:
            cfg=json.loads(row['config_json'])
            if cfg.get('plan_sha256')!=digest(plan):continue
            arm=next(a for a in plan['arms'] if a['arm_id']==cfg['plan_arm'])
            seed=cfg.get('plan_pair_seed',cfg['seed'])
            if seed not in plan['seeds'] or cfg['seed']!=training_seed(arm,seed):
                raise PairedControlMismatch('recorded training seed differs from declared pair')
            if (cfg['plan_arm'],seed) in cells:
                raise PairedControlMismatch('duplicate recorded training cell')
            checked=control_observations(row,requirements)
            cells[(cfg['plan_arm'],seed)]=checked
        pairs=[]
        for arm in plan['arms']:
            if arm['arm_id']==plan['baseline_arm_id']:continue
            for seed in (plan['seeds'] if seeds is None else seeds):
                a=cells[(plan['baseline_arm_id'],seed)];b=cells[(arm['arm_id'],seed)];coverage={}
                for name in requirements:
                    if isinstance(a[name],bytes):
                        n=min(len(a[name]),len(b[name]));same=a[name][:n]==b[name][:n]
                        coverage[name]={'shared_updates_verified':n//32,'baseline_updates':len(a[name])//32,'challenger_updates':len(b[name])//32}
                    else:same=a[name]==b[name]
                    if not same:raise PairedControlMismatch(f'paired control differs: {name}, seed {seed}, arm {arm["arm_id"]}')
                pairs.append({'arm':arm['arm_id'],'seed':seed,'coverage':coverage})
        return {'status':'VERIFIED','pairs':pairs,
            'scope':'Declared controls only; exact common update prefix. Extra updates/exposures remain visible confounds.'}
    except (KeyError,ValueError,OSError,TypeError,StopIteration) as exc:
        return {'status':'MISMATCHED' if isinstance(exc,PairedControlMismatch) else 'NOT_MEASURED','pairs':[],'reason':str(exc)}


def paired_seed_summary(plan, differences):
    """Describe seed variability separately from source bootstrap and normal FPR.

    Descriptive statistics are not significance tests or promotion permission.
    A repeated frozen baseline is explicitly conditional, never seed replication.
    """
    from collections import defaultdict
    import statistics
    grouped=defaultdict(list)
    for item in differences:
        grouped[(item['arm'],item['reference_arm'],item['measurement'])].append(item)
    fixed=any(a.get('fixed_checkpoint_seed') is not None for a in plan['arms'])
    result=[]
    for (arm,reference,metric),items in sorted(grouped.items()):
        seeds=[i['seed'] for i in items];values=[i['difference'] for i in items]
        if len(set(seeds))!=len(seeds) or not all(math.isfinite(v) for v in values):
            raise ValueError('invalid or duplicate paired seed differences')
        result.append({'arm':arm,'reference_arm':reference,'measurement':metric,'seeds':seeds,
            'seed_count':len(seeds),'complete_seed_coverage':set(seeds)==set(plan['seeds']),
            'mean_difference':statistics.mean(values),'sample_standard_deviation':statistics.stdev(values) if len(values)>1 else None,
            'minimum_difference':min(values),'maximum_difference':max(values),
            'positive_seeds':sum(v>0 for v in values),'negative_seeds':sum(v<0 for v in values),
            'scope':'challenger seeds conditional on frozen baseline' if fixed else 'paired training-seed differences',
            'limitation':'Descriptive only; source-image variability, normal false-positive uncertainty and repeated development selection are separate. No confirmed superiority inferred.'})
    return result
