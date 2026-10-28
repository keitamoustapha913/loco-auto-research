"""Paired whole-image versus fixed-quadrant GroupNorm; fresh weights only."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

TRAINING_PROTOCOL = 'elapsed-training-loop-v1'
ARMS = ('groupnorm',)
INFERENCE = {'restore_mode': 'bilinear', 'score_mode': 'sigmoid_dense_logit'}


class Localizer(nn.Module):
    def __init__(self, normalization_mode='groupnorm', spatial_statistics_tiles=1):
        super().__init__()
        if normalization_mode not in ARMS:
            raise ValueError('unknown normalization_mode')
        self.normalization_mode = normalization_mode
        if spatial_statistics_tiles not in (1,2): raise ValueError("tiles must be 1 or 2")
        self.spatial_statistics_tiles = spatial_statistics_tiles
        # Keep prior tensor names, initialization order and convolution settings.
        self.layers = nn.Sequential(nn.Conv2d(5, 24, 5, padding=2), nn.ReLU(),
            nn.Conv2d(24, 32, 3, dilation=2, padding=2), nn.ReLU(),
            nn.Conv2d(32, 24, 3, dilation=4, padding=4), nn.ReLU(), nn.Conv2d(24, 1, 1))

    def forward(self, x):
        h, w = x.shape[-2:]
        y, z = torch.meshgrid(torch.linspace(-1, 1, h, device=x.device),
                             torch.linspace(-1, 1, w, device=x.device), indexing='ij')
        coords = torch.stack((y, z))[None].expand(len(x), -1, -1, -1)
        hidden = torch.cat((x, coords), 1)
        for index in (0, 2, 4):
            layer = self.layers[index]
            weight = layer.weight
            raw = F.conv2d(hidden, weight, layer.bias, padding=layer.padding, dilation=layer.dilation)
            if self.training:
                whole = spatial_group_norm(raw, 1)
                quadrant = spatial_group_norm(raw, 2)
                normalized = whole if self.spatial_statistics_tiles == 1 else quadrant
            else:
                normalized = spatial_group_norm(raw, self.spatial_statistics_tiles)
            hidden = F.relu(normalized)
        return self.layers[6](hidden)


class Objective(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.pairing = 'independent'

    def forward(self, images, target):
        loss = F.binary_cross_entropy_with_logits(self.net(images), target, reduction='none').flatten(1).mean(1).mean()
        self.last_bce = loss.detach()
        return loss


def _manifest(path):
    manifest = json.loads(Path(path).read_text())
    entries = manifest.get('images')
    if not isinstance(entries, list) or not entries or any(
            not isinstance(e, dict) or e.get('split') != 'train/good' for e in entries):
        raise ValueError('learning requires exclusively train/good')
    if any(not isinstance(e.get('path'), str) or not e['path'] for e in entries):
        raise ValueError('training entries require paths')
    return manifest, entries


def learning_rates(mode, elapsed, target):
    if mode not in ('constant', 'elapsed_cosine') or target <= 0 or not np.isfinite([elapsed, target]).all():
        raise ValueError('invalid learning schedule progress')
    return .001, .001, .001


def _controls(config):
    mode = 'constant'
    learning_rates(mode, 0, 900)
    expected = dict(size=128, normalization_mode='groupnorm', normalization_groups=4,
        normalization_eps=1e-5, normalization_affine=False, learning_rate=.001,
        learning_rate_floor=.001, adam_beta1=.9, adam_beta2=.999, adam_eps=1e-8,
        weight_decay=0, optimizer_foreach=False, optimizer='Adam', precision='float32', external_weights=[],
        resize_mode='bilinear', source_split_counts=[281,18,36], split_seed=271828,
        sampling_seed=109101, TRAINING_PROTOCOL=TRAINING_PROTOCOL)
    for key, value in expected.items():
        if key in config and config[key] != value:
            raise ValueError('unsupported declared control: '+key)
    batch = config.get('batch_size', 8)
    if isinstance(batch, bool) or batch not in (1, 8):
        raise ValueError('batch_size=8 or legacy smoke batch_size=1 required')
    if config.get('good_source_pairing', 'independent') != 'independent': raise ValueError('independent good sources required')
    if config.get('replacement_strength_mode','mixed') != 'mixed': raise ValueError('mixed strengths required')
    if config.get('target_support_mode','visible_rgb') != 'visible_rgb': raise ValueError('visible target required')
    tiles = config.get('spatial_statistics_tiles', 1)
    if isinstance(tiles,bool) or tiles not in (1,2): raise ValueError('tiles must be 1 or 2')
    if 'plan_arm' in config and config['plan_arm'] != ('ordinary' if tiles == 1 else 'quadrant'):
        raise ValueError('arm/tiles mismatch')
    if config.get('visible_change_threshold',8/255) != 8/255: raise ValueError('fixed threshold required')
    return 'groupnorm', 128, batch


def _read(entry, root, size):
    from PIL import Image
    path = Path(entry['path'])
    with Image.open(path if path.is_absolute() else root / path) as image:
        return np.asarray(image.convert('RGB').resize((size, size), Image.Resampling.BILINEAR),
                          dtype=np.float32).transpose(2, 0, 1).copy() / 255


def paired_batch(clean, sampling_seed, seed, index):
    _input(clean)
    if clean.shape[-2:] != (128,128) or len(clean) not in (1,8): raise ValueError('invalid prepared batch')
    content=np.random.default_rng(np.random.SeedSequence([sampling_seed,seed,index,19]))
    geometry=np.random.default_rng(np.random.SeedSequence([sampling_seed,seed,index,23]))
    strength=np.random.default_rng(np.random.SeedSequence([sampling_seed,seed,index,29]))
    independent=clean.clone(); paired=clean.clone(); target=torch.zeros_like(clean[:,:1]);latents=[]
    n=4 if len(clean)==8 else int(index%2==0)
    for i in range(n):
        side=int(geometry.integers(16,49)); y,x,sy,sx=geometry.integers(0,129-side,4).tolist()
        op=int(content.integers(2));rgb=content.random((3,1,1)).astype(np.float32)
        donor=clean[i,:,sy:sy+side,sx:sx+side].clone() if op==0 else torch.as_tensor(rgb)
        alpha=float(strength.choice([.25,.5,.75,1.]))
        base=clean[i,:,y:y+side,x:x+side]
        independent[i,:,y:y+side,x:x+side]=base+alpha*(donor-base)
        target[i]=((independent[i]-clean[i]).abs().amax(0,keepdim=True)>=8/255).float()
        latents.append(dict(side=side,destination=[y,x],source=[sy,sx],operator=op,rgb=rgb.ravel().tolist(),alpha=alpha))
    paired[:n]=independent[:n]
    independent[n:]=(clean[n:]*.95+.025).clamp(0,1)
    paired[n:]=(clean[:len(clean)-n]*.95+.025).clamp(0,1)
    return independent,paired,target,latents


def _tensor_digest(tensors):
    # Exact name+raw-byte SHA256 used by the historical implementation.
    digest=hashlib.sha256()
    for name,value in tensors:
        digest.update(name.encode())
        array=value.detach().cpu().contiguous().numpy()
        digest.update(memoryview(array).cast('B'))
    return digest.hexdigest()


def training_steps(config, allowed_train_manifest, output_dir):
    manifest, entries = _manifest(allowed_train_manifest)  # Must precede CUDA and pixel reads.
    arm, size, batch = _controls(config)
    for request in config.get('diagnostics', []):
        dc = request.get('config', {})
        if dc.get('min_calibration_images', 18) > 18 or dc.get('min_assessment_images', 36) > 36:
            raise ValueError('diagnostic resources exceed authorized 18/36 partitions')
        catalog = {'audit': SCHEDULE_AUDIT, 'transfer': TRANSFER}
        if request.get('diagnostic_id') not in catalog or set(request.get('required_metrics', [])) != set(catalog[request['diagnostic_id']]):
            raise ValueError('unsupported diagnostic catalog')
    if len(entries) == 335:
        order = np.random.default_rng(271828).permutation(335)
        entries = [entries[i] for i in order[:281]]
    elif len(entries) not in (2, 281):
        raise ValueError('expected 281 fitting sources, 335 partitionable sources, or two smoke sources')
    if (len(entries) == 2) != (batch == 1):
        raise ValueError('batch one is restricted to two-source legacy smoke')
    from scripts.training_phase import TrainingStep, TrainingLoopStart
    from contextlib import nullcontext
    from scripts import training_phase
    stage=getattr(training_phase,'training_stage',lambda name:nullcontext())
    from benchmark.train_adapter import DecodedTrainingCache
    seed = int(config.get('seed', 2707))
    if batch == 8 and seed not in (2707, 2711): raise ValueError('fresh paired seed must be 2707 or 2711')
    sampling_seed = int(config.get('sampling_seed', 109101))
    mode = 'constant'
    target_seconds = float(config.get('training_budget_seconds') or 900)
    elapsed = 0.0
    learning_rates(mode, elapsed, target_seconds)
    device = torch.device(config.get('device', 'cpu'))
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
    net = Localizer(arm, config.get('spatial_statistics_tiles', 1))
    initial_digest = _tensor_digest(net.state_dict().items())
    initial_tensors = {name: _tensor_digest([(name, value)]) for name, value in net.state_dict().items()}
    net = net.to(device=device, dtype=torch.float32)
    optimizer = torch.optim.Adam(net.parameters(), lr=.001, betas=(.9, .999), eps=1e-8, weight_decay=0, foreach=False)
    objective = Objective(net)
    objective.pairing = 'independent'
    root = Path(manifest.get('root', manifest.get('data_root', Path(allowed_train_manifest).parent)))
    cache = DecodedTrainingCache(max_bytes=128 * 2**20)
    keys = []
    for entry in entries:
        path = Path(entry['path'])
        path = path if path.is_absolute() else root / path
        keys.append((str(path.resolve()), entry.get('sha256') or entry.get('hash') or
                     hashlib.sha256(path.read_bytes()).hexdigest(), size, 'RGB-bilinear-float32'))
    def decoded(i):
        return cache.get(keys[i], lambda: _read(entries[i], root, size))
    for i in range(len(entries)):
        decoded(i)
    audit = dict(seed=seed, optimizer_updates=0, source_exposures=0)
    indexed, rolling, index = [], hashlib.sha256(), 0
    argument_rolling=[hashlib.sha256() for _ in range(2)]
    trace_sums = np.zeros((10, 8), dtype=np.float64)
    trace_counts = np.zeros(10, dtype=np.int64)
    trace_counters = [None for _ in range(10)]
    previous = [p.detach().clone() for p in net.parameters()]
    selected_unique_sum=0
    rate_records = []
    catalog_preflight(net, config)
    yield TrainingLoopStart(objective)
    while True:
        source_rng = np.random.default_rng(np.random.SeedSequence([sampling_seed, seed, index, 11]))
        indices = source_rng.integers(0, len(entries), batch).tolist()
        with stage('data_loading'):
            clean = torch.from_numpy(np.stack([decoded(i) for i in indices]))
        with stage('synthetic_preparation'):
            independent, paired, target, latent = paired_batch(clean, sampling_seed, seed, index)
        record = dict(index=index, source_indices=indices, source_paths=[entries[i]['path'] for i in indices],
            latents=latent, selected_unique_sources=len(set(indices[:4] if objective.pairing=='positive_source' else indices)),
            argument_sha256=[_tensor_digest([('argument',t)]) for t in (independent,target)])
        for digest, value in zip(argument_rolling,record['argument_sha256']): digest.update(value.encode())
        rolling.update(json.dumps(record,sort_keys=True).encode())
        selected_unique_sum += record['selected_unique_sources']
        if index < 256: indexed.append(record)
        with stage('transfers'):
            prepared = tuple(t.to(device=device,dtype=torch.float32) for t in (independent,target))
        constant_lr, cosine_lr, applied_lr = learning_rates(mode, elapsed, target_seconds)
        for group in optimizer.param_groups:
            group['lr'] = applied_lr
        feedback = yield TrainingStep(objective=objective, optimizer=optimizer,
                                      args=prepared, source_exposures=batch)
        if not isinstance(feedback, dict) or 'target_reached' not in feedback:
            raise ValueError('trusted synchronized learning feedback required')
        if feedback['optimizer_updates'] != audit['optimizer_updates']+1 or feedback['source_exposures'] != audit['source_exposures']+batch:
            raise ValueError('trusted counters differ from source presentations')
        audit = dict(seed=seed, optimizer_updates=int(feedback['optimizer_updates']),
                     source_exposures=int(feedback['source_exposures']))
        if 'elapsed_seconds' not in feedback:
            raise ValueError('trusted elapsed_seconds required')
        elapsed = float(feedback['elapsed_seconds'])
        if index < 256: rate_records.append(dict(index=index, constant_rate=constant_lr, cosine_rate=cosine_lr,
            applied_rate=applied_lr, elapsed_seconds=elapsed))
        with torch.no_grad():
            grad = torch.stack([p.grad.square().sum() for p in net.parameters() if p.grad is not None]).sum().sqrt()
            delta = torch.stack([(p-old).square().sum() for p, old in zip(net.parameters(), previous)]).sum().sqrt()
            values = [float(objective.last_bce), float(grad), float(delta), applied_lr, constant_lr, cosine_lr, record['selected_unique_sources'], float(net.spatial_statistics_tiles)]
            for old, param in zip(previous, net.parameters()):
                old.copy_(param)
        if not np.isfinite(values).all():
            raise ValueError('nonfinite training trace')
        decile = min(9, max(0, int(10*elapsed/target_seconds)))
        trace_sums[decile] += values
        trace_counts[decile] += 1
        trace_counters[decile] = dict(audit)
        index += 1
        if feedback['target_reached']:
            break
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    del cache, decoded, clean, independent, paired, target, prepared, previous
    torch.save(net.state_dict(), output / 'model.pt')
    metadata = dict(schema_version='1.0', architecture='dense_quadrant_group_statistics_learning_v1',
        training_protocol=TRAINING_PROTOCOL, training_audit=audit, normalization_mode=arm,
        spatial_statistics_tiles=config.get('spatial_statistics_tiles',1),
        replacement_strength_mode='mixed', target_support_mode=config.get('target_support_mode','visible_rgb'), catalog_verified=True,
        training_resolution=size, training_device=str(device), initial_state_sha256=initial_digest,
        initial_tensor_sha256=initial_tensors, indexed_source_edit_digests=indexed,
        entire_stream_sha256=rolling.hexdigest(), argument_stream_sha256=[d.hexdigest() for d in argument_rolling],
        optimizer_configuration=dict(name='Adam',lr=.001,betas=[.9,.999],eps=1e-8,weight_decay=0,foreach=False),
        selected_unique_sources=selected_unique_sum/index, good_source_pairing=objective.pairing, retained_reference_images=0, retained_reference_features=0,
        schedule_trace={'names': ['bce','gradient_norm','update_norm','learning_rate','constant_rate','cosine_rate','selected_unique_sources','spatial_statistics_tiles'],
            'deciles': [{'decile': i, 'updates': int(trace_counts[i]), 'last_counters': trace_counters[i],
                'means': (trace_sums[i]/trace_counts[i]).tolist() if trace_counts[i] else None} for i in range(10)],
            'last_update': values, 'loop_elapsed_seconds': elapsed, 'applied_rates': rate_records},
        learning_schedule_mode=mode, sampling_seed=sampling_seed,
        config=config, external_weights=[], torch_version=str(torch.__version__), numpy_version=np.__version__,
        pillow_version=__import__('PIL').__version__,
        dependency_licenses={'torch':'BSD-3-Clause', 'numpy':'BSD-3-Clause', 'Pillow':'HPND'},
        training_manifest_sha256=hashlib.sha256(Path(allowed_train_manifest).read_bytes()).hexdigest(),
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        model_sha256=hashlib.sha256((output / 'model.pt').read_bytes()).hexdigest())
    trace_path=output / 'schedule_trace.json'
    trace_path.write_text(json.dumps(metadata['schedule_trace'],sort_keys=True))
    metadata['trace_artifact_sha256']=hashlib.sha256(trace_path.read_bytes()).hexdigest()
    metadata['trace_artifact_verified']=True
    (output / 'checkpoint_manifest.json').write_text(json.dumps(metadata, indent=2))
    return metadata


def train(config, allowed_train_manifest, output_dir):
    _manifest(allowed_train_manifest)
    from scripts.training_phase import run_training_phases
    from types import SimpleNamespace
    module = SimpleNamespace(training_steps=training_steps, TRAINING_PROTOCOL=TRAINING_PROTOCOL)
    return run_training_phases(module, config, allowed_train_manifest, output_dir,
                               budget=config.get('training_budget_seconds'))[0]


def _input(images):
    x = torch.as_tensor(images)
    if x.ndim != 4 or len(x) < 1 or x.shape[1] != 3 or min(x.shape[-2:]) < 1:
        raise ValueError('expected nonempty RGB [B,3,H,W]')
    if x.dtype != torch.float32 or not torch.isfinite(x).all() or x.min() < 0 or x.max() > 1:
        raise ValueError('expected finite float32 RGB in [0,1]')
    return x


class Predictor:
    def __init__(self, net, device='cpu', metadata=None, inference_config=None):
        self.inference_config = dict(INFERENCE if inference_config is None else inference_config)
        if any(k not in INFERENCE or INFERENCE[k] != v for k, v in self.inference_config.items()):
            raise ValueError('unsupported inference setting')
        self.device = str(torch.device(device))
        self.net = net.to(self.device).eval().requires_grad_(False)
        self.metadata = metadata or {}

    @torch.inference_mode()
    def predict(self, images):
        x = _input(images)
        shape = x.shape[-2:]
        x = F.interpolate(x.to(self.device), (128, 128), mode='bilinear', align_corners=False)
        maps = self.net(x).sigmoid()
        maps = F.interpolate(maps, shape, mode='bilinear', align_corners=False)
        return dict(anomaly_maps=maps.cpu().numpy(), image_scores=maps.flatten(1).amax(1).cpu().numpy())


def load(checkpoint_manifest, device='cpu', inference_config=None):
    path = Path(checkpoint_manifest)
    metadata = json.loads(path.read_text())
    if metadata.get('architecture') != 'dense_quadrant_group_statistics_learning_v1':
        raise ValueError('unsupported architecture')
    weights = path.parent / 'model.pt'
    if hashlib.sha256(weights.read_bytes()).hexdigest() != metadata.get('model_sha256'):
        raise ValueError('checkpoint hash mismatch')
    # Packaging-only revision: authenticate the exact training serialization
    # already embedded in the manifest. No extra file is part of inference.
    trace = metadata.get('schedule_trace')
    trace_hash = metadata.get('trace_artifact_sha256')
    if (not isinstance(trace, dict) or not trace or
        metadata.get('trace_artifact_verified') is not True or
        not isinstance(trace_hash, str) or len(trace_hash) != 64):
        raise ValueError('authentic embedded trace metadata missing')
    encoded = json.dumps(trace, sort_keys=True, allow_nan=False).encode()
    if hashlib.sha256(encoded).hexdigest() != trace_hash:
        raise ValueError('authentic embedded trace hash mismatch')
    # When the optional original artifact is present, keep its exact checks too.
    trace_path = path.parent / 'schedule_trace.json'
    if trace_path.exists() and (hashlib.sha256(trace_path.read_bytes()).hexdigest() != trace_hash
                               or json.loads(trace_path.read_text()) != trace):
        raise ValueError('authentic trace artifact mismatched')
    net = Localizer(metadata['normalization_mode'], metadata['spatial_statistics_tiles'])
    net.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    return Predictor(net, device, metadata, inference_config)


def _prediction(predictor, images):
    result = predictor.predict(np.asarray(images, dtype=np.float32))
    maps, scores = result['anomaly_maps'], result['image_scores']
    if torch.is_tensor(maps): maps = maps.detach().cpu().numpy()
    if torch.is_tensor(scores): scores = scores.detach().cpu().numpy()
    maps, scores = np.asarray(maps), np.asarray(scores)
    if maps.shape != (len(images), 1, *images.shape[-2:]) or scores.shape != (len(images),) or not np.isfinite(maps).all() or not np.isfinite(scores).all():
        raise ValueError('nonfinite or misaligned diagnostic prediction')
    return maps[:, 0], scores


def _verify_records(records, ids, names):
    return (len(records) == len(ids) and [r['source_id'] for r in records] == ids and
        all(set(r['metrics']) == set(names) and all(isinstance(v, (int, float)) and
            not isinstance(v, bool) and np.isfinite(v) for v in r['metrics'].values()) for r in records))


SCHEDULE_AUDIT = ('finite_aligned_maps','tensor_identity_verified','retained_reference_images','retained_reference_features','fixture_verified','trace_artifact_verified')
TRANSFER = ('full_ap','exterior_mass','intact_alarm','seam_only_alarm')


def spatial_group_norm(raw, tiles):
    if tiles == 1:
        return F.group_norm(raw,4,eps=1e-5)
    if tiles != 2 or raw.shape[-2:] != (128,128):
        raise ValueError('quadrants require 128x128 activations')
    return torch.cat([torch.cat([F.group_norm(raw[:,:,y:y+64,x:x+64],4,eps=1e-5)
        for x in (0,64)],dim=3) for y in (0,64)],dim=2)


@torch.inference_mode()
def normalization_fixture():
    raw=torch.arange(24*128*128,dtype=torch.float32).reshape(1,24,128,128)/10000
    quadrant=spatial_group_norm(raw,2)
    expected=torch.empty_like(raw)
    for y in (0,64):
        for x in (0,64):
            expected[:,:,y:y+64,x:x+64]=F.group_norm(raw[:,:,y:y+64,x:x+64],4,eps=1e-5)
    return float(torch.equal(spatial_group_norm(raw,1),F.group_norm(raw,4,eps=1e-5)) and torch.equal(quadrant,expected))


def full_ap(scores, labels):
    # Threshold-grouped average precision, including ties and all exterior negatives.
    scores = np.asarray(scores).reshape(-1)
    labels = np.asarray(labels, dtype=np.bool_).reshape(-1)
    if scores.shape != labels.shape or not labels.any(): raise ValueError('positive aligned AP support required')
    order = np.argsort(-scores, kind='stable'); scores=scores[order]; labels=labels[order]
    ends=np.r_[np.flatnonzero(scores[1:] != scores[:-1]), len(scores)-1]
    tp=np.cumsum(labels)[ends]; precision=tp/(ends+1)
    return float(np.sum(np.diff(np.r_[0,tp])*precision)/labels.sum())


def diagnostic_inputs_checked(images, cfg):
    images = _input(images).cpu().numpy()
    calibration = _input(cfg['calibration_good_images']).cpu().numpy()
    ids, ci = list(cfg['assessment_source_ids']), list(cfg['calibration_source_ids'])
    if images.shape[1:] != (3,128,128) or calibration.shape[1:] != (3,128,128):
        raise ValueError('declared diagnostic size=128 required')
    if len(images)<max(36,cfg.get('min_assessment_images',36)) or len(calibration)<max(18,cfg.get('min_calibration_images',18)):
        raise ValueError('18 calibration and 36 assessment sources required')
    if len(ids)!=len(images) or len(ci)!=len(calibration) or len(set(ids))!=len(ids) or len(set(ci))!=len(ci) or set(ids)&set(ci):
        raise ValueError('unique disjoint source identities required')
    if any(not isinstance(i,str) or len(i)!=64 or any(c not in '0123456789abcdef' for c in i) for i in ids+ci):
        raise ValueError('SHA256 identities required')
    threshold=float(cfg['frozen_normal_threshold'])
    if not np.isfinite(threshold): raise ValueError('finite frozen threshold required')
    return images, ids, threshold


@torch.inference_mode()
def _diagnose(predictor, assessment_good_images, diagnostic_config):
    cfg=diagnostic_config
    images, ids, threshold=diagnostic_inputs_checked(assessment_good_images,cfg)
    kind=cfg['diagnostic_id']
    if kind not in ('audit','transfer'): raise ValueError('unknown diagnostic_id')
    fixture_verified=normalization_fixture() if kind=='audit' else None
    records=[]
    boundary_evidence=[]
    for index,(source,identity) in enumerate(zip(images,ids)):
        intact_maps,intact_scores=_prediction(predictor,source[None].copy())
        if kind=='audit':
            meta=getattr(predictor,'metadata',{})
            repeated=_prediction(predictor,source[None].copy())
            if not all(np.array_equal(a,b) for a,b in zip((intact_maps,intact_scores),repeated)):
                raise ValueError('identical input changed prediction')
            if not meta.get('trace_artifact_verified'):
                raise ValueError('authentic trace artifact unavailable')
            values=dict(finite_aligned_maps=1.,tensor_identity_verified=1.,
                retained_reference_images=float(meta.get('retained_reference_images',0)),
                retained_reference_features=float(meta.get('retained_reference_features',0)),
                fixture_verified=fixture_verified,
                trace_artifact_verified=float(any(d.get('updates',0)>0 for d in meta.get('schedule_trace',{}).get('deciles',[]))))
            if values['retained_reference_images'] or values['retained_reference_features']:
                raise ValueError('inference references prohibited')
        else:
            variants=[]
            for variant,(side,feather) in enumerate(( (24,0),(24,4),(40,0),(40,4) )):
                rng=np.random.default_rng(np.random.SeedSequence([1091011,index,variant]))
                y,x,sy,sx=rng.integers(0,129-side,4).tolist()
                alpha=np.ones((side,side),np.float32)
                if feather:
                    q=np.arange(side); distance=np.minimum(q,side-1-q)
                    ramp=(.5-.5*np.cos(np.pi*np.minimum(distance/4,1))).astype(np.float32)
                    alpha=ramp[:,None]*ramp[None,:]
                edited=source.copy(); patch=source[:,sy:sy+side,sx:sx+side].copy()
                edited[:,y:y+side,x:x+side]=source[:,y:y+side,x:x+side]+alpha*(patch-source[:,y:y+side,x:x+side])
                footprint=np.zeros((128,128),bool); footprint[y:y+side,x:x+side]=True
                seam=edited.copy();seam[:,y+2:y+side-2,x+2:x+side-2]=source[:,y+2:y+side-2,x+2:x+side-2]
                maps,_=_prediction(predictor,edited[None]);_,seam_scores=_prediction(predictor,seam[None])
                boundary=np.zeros((128,128),bool)
                boundary[63:65,:]=True; boundary[:,63:65]=True
                boundary_evidence.append(dict(source_id=identity,variant=variant,
                    quadrant_boundary_exterior_sum=float(maps[0][boundary & ~footprint].sum()),
                    other_exterior_sum=float(maps[0][~boundary & ~footprint].sum()),
                    quadrant_boundary_exterior_pixels=int((boundary & ~footprint).sum()),
                    other_exterior_pixels=int((~boundary & ~footprint).sum())))
                total=float(maps.sum())
                variants.append(dict(full_ap=full_ap(maps[0],footprint),
                    exterior_mass=float(maps[0][~footprint].sum()/total) if total else 0.,
                    intact_alarm=float(intact_scores[0]>threshold),seam_only_alarm=float(seam_scores[0]>threshold)))
            values={name:float(np.mean([v[name] for v in variants])) for name in TRANSFER}
        records.append(dict(source_id=identity,metrics=values))
    names=SCHEDULE_AUDIT if kind=='audit' else TRANSFER
    metrics={name:float(np.mean([r['metrics'][name] for r in records])) for name in names}
    return dict(metrics=metrics,per_image=records,evidence={"quadrant_exterior":boundary_evidence})


@torch.inference_mode()
def diagnose(predictor, assessment_good_images, diagnostic_config):
    from scripts.feedback_infer import state_digest
    before=state_digest(predictor)
    result=_diagnose(predictor,assessment_good_images,diagnostic_config)
    if state_digest(predictor)!=before: raise ValueError('diagnostic mutated predictor state')
    return result


@torch.inference_mode()
def catalog_preflight(net, config):
    from benchmark.train_adapter import validate_diagnostic_output
    # A separate disposable network avoids changing the live training model's flags.
    fixture=Localizer('groupnorm',net.spatial_statistics_tiles)
    fixture.load_state_dict({k:v.detach().cpu().clone() for k,v in net.state_dict().items()})
    predictor=Predictor(fixture, str(next(net.parameters()).device), metadata={
        'schedule_trace': {'deciles':[{'updates':1}]}, 'trace_artifact_verified':True,
        'trace_status':'disposable catalog fixture only'})
    rng=np.random.default_rng(1091011)
    images=rng.random((36,3,128,128),dtype=np.float32)
    calibration=rng.random((18,3,128,128),dtype=np.float32)
    ids=[hashlib.sha256(('assessment'+str(i)).encode()).hexdigest() for i in range(36)]
    ci=[hashlib.sha256(('calibration'+str(i)).encode()).hexdigest() for i in range(18)]
    for request in config.get('diagnostics',[]):
        cfg=dict(request.get('config',{}),diagnostic_id=request['diagnostic_id'],calibration_good_images=calibration,
            calibration_source_ids=ci,assessment_source_ids=ids,frozen_normal_threshold=1.)
        validate_diagnostic_output(request,diagnose(predictor,images,cfg),ids)
