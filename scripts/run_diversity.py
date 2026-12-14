"""Fixed, exploratory device-diversity experiment; default runs all stages.

Only --smoke reduces the protocol; it writes isolated smoke artifacts and never
opens test audio. Re-running the same command resumes completed chunks, epochs
and evaluation domains. Official data/results are read-only inputs.
"""

import sys
from pathlib import Path
_PUBLICATION_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PUBLICATION_ROOT))
sys.path.insert(0, str(_PUBLICATION_ROOT / "scripts"))
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from scipy.signal import sosfreqz
from scipy.special import expit

from src.augmentations import apply_device_effects, build_device_sos
from src.data import _development_waveform, load_waveform, resample_waveform
from src.features import extract_log_mel, standardize_features, GlobalStandardization
from src.train import (PROTOCOL, atomic_csv, atomic_json, binary_metrics, check_marker,
    digest, epoch_order, initialize_model, mark, predict_cached, predictions_rows,
    train_epoch, verified_cache)

ROOT = Path(__file__).resolve().parents[1]
KS = (1, 10, 100, 1000, 4000)
DOMAINS = ('clean_validation', 'matched_device_validation', 'rerecorded_test')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def save_npy(path, array):
    path = Path(path)
    with path.with_suffix('.tmp').open('wb') as stream:
        np.save(stream, array, allow_pickle=False)
    os.replace(path.with_suffix('.tmp'), path)


def save_torch(path, value):
    path = Path(path)
    torch.save(value, path.with_suffix('.tmp'))
    os.replace(path.with_suffix('.tmp'), path)


def extended_metrics(y, z):
    m = binary_metrics(y, z)
    precision = m['tp']/(m['tp']+m['fp']) if m['tp']+m['fp'] else 0.0
    recall = m['tp']/(m['tp']+m['fn'])
    specificity = m['tn']/(m['tn']+m['fp'])
    return dict(**m, balanced_accuracy=(recall+specificity)/2,
        precision=precision, recall=recall,
        f1=2*precision*recall/(precision+recall) if precision+recall else 0.0,
        specificity=specificity)


def curve_coordinates(y, z):
    """All distinct logit thresholds, ties grouped; predict positive at z>=t.

    First point is no positive predictions (+inf threshold, PR precision=1).
    ROC and PR are both saved in descending-threshold order, without pruning.
    Logit thresholds remain authoritative when sigmoid rounds to zero/one.
    """
    y, z = np.asarray(y, dtype=np.int64), np.asarray(z, dtype=np.float64)
    binary_metrics(y, z)  # Shared input and two-class validation.
    order = np.argsort(-z, kind='stable')
    sy, sz = y[order], z[order]
    ends = np.r_[np.flatnonzero(np.diff(sz)), len(sz)-1]
    tp = np.r_[0, np.cumsum(sy)[ends]]
    fp = np.r_[0, ends+1-np.cumsum(sy)[ends]]
    thresholds = np.r_[np.inf, sz[ends]]
    precision = np.divide(tp, tp+fp, out=np.ones(len(tp), dtype=float), where=(tp+fp)>0)
    return [dict(threshold_logit=float(t), threshold_probability=float(expit(t)) if i else float('inf'),
        threshold_kind='no_predictions' if i==0 else 'observed_logit',
        tp=int(tp[i]), fp=int(fp[i]), tn=int((1-y).sum()-fp[i]), fn=int(y.sum()-tp[i]),
        fpr=float(fp[i]/(1-y).sum()), tpr=float(tp[i]/y.sum()),
        precision=float(precision[i]), recall=float(tp[i]/y.sum())) for i,t in enumerate(thresholds)]


def inventory_and_assignments(records, parameters):
    permutation = np.random.default_rng(4301).permutation(4000)
    inventory = [dict(rank=rank, original_training_row=int(index),
        original_recording_id=parameters[int(index)]['id'],
        speaker=parameters[int(index)]['parameters']['speaker'],
        microphone=parameters[int(index)]['parameters']['microphone'])
        for rank,index in enumerate(permutation)]
    assignments = {}
    for k in KS[:-1]:
        a = np.empty(4000, dtype=np.int64)
        for label in (0,1):
            indices = np.array([i for i,r in enumerate(records) if PROTOCOL['labels'][r['label']]==label])
            order = np.random.default_rng(np.random.SeedSequence([4302,label])).permutation(indices)
            a[order] = np.arange(2000)%k
            if np.bincount(a[indices], minlength=k).tolist() != [2000//k]*k:
                raise ValueError('Assignment class balance failed.')
        assignments[k] = a
    inverse = np.empty(4000, dtype=np.int64)
    inverse[permutation] = np.arange(4000)
    assignments[4000] = inverse  # Preserve the original one-pair-per-recording assignment.
    return inventory, assignments


def preflight(smoke):
    cache, official, augmented = (ROOT/'data/processed/stage10_seed42',
        ROOT/'results/augmentation_comparison', ROOT/'results/stage14a_matched_validation')
    manifest, norm, arrays, labels, hashes = verified_cache(ROOT,cache)
    original = read_json(official/'experiment.json')
    vmanifest = read_json(augmented/'manifest.json')
    if original['protocol'] != PROTOCOL or original['cache_sha256'] != hashes:
        raise ValueError('Official protocol/cache differs.')
    if original['normalization'] != norm or vmanifest['normalization'] != norm:
        raise ValueError('Frozen normalization differs.')
    if vmanifest['records'] != manifest['validation'] or vmanifest['smoke']:
        raise ValueError('Matched validation is not the original 1000-recording set.')
    for directory in [official/c for c in ('baseline','devices')] + [augmented]:
        if not check_marker(directory,'complete.json'):
            raise ValueError(f'Incomplete original artifacts: {directory}')
    for relative, expected in original['source_sha256'].items():
        if digest(ROOT/relative) != expected:
            raise ValueError(f'Original source changed: {relative}')
    if torch.__version__ != original['torch'] or np.__version__ != original['numpy']:
        raise ValueError('Training software changed.')
    parameters = read_json(cache/'augmentation_parameters.json')
    for i,(r,p) in enumerate(zip(manifest['training'],parameters)):
        if p['row'] != i or p['id'] != r['id'] or p['label'] != r['label']:
            raise ValueError('Parameter assignment mismatch.')
    if len(parameters) != 4000:
        raise ValueError('Expected 4000 parameter pairs.')
    protected = {}
    for directory in (cache,official,augmented):
        for path in directory.rglob('*'):
            if path.is_file():
                protected[path.relative_to(ROOT).as_posix()] = digest(path)
    for directory in (ROOT/'src',):
        for path in directory.glob('*.py'):
            protected[path.relative_to(ROOT).as_posix()] = digest(path)
    for path in (ROOT/'notebooks').glob('*.ipynb'):
        if path.name != 'diversity_analysis.ipynb':
            protected[path.relative_to(ROOT).as_posix()] = digest(path)
    if smoke:
        train_indices = sorted([i for label in ('real','fake') for i in
            [j for j,r in enumerate(manifest['training']) if r['label']==label][:10]])
        valid_indices = sorted([next(i for i,r in enumerate(manifest['validation']) if r['label']==label)
                                for label in ('real','fake')])
    else:
        train_indices,valid_indices = list(range(4000)),list(range(1000))
    selected_training = [manifest['training'][i] for i in train_indices]
    selected_validation = [manifest['validation'][i] for i in valid_indices]
    test_records = selected_validation if smoke else original['evaluation_records']
    if not smoke:
        if len(test_records)!=816 or [sum(r['label']==c for r in test_records) for c in ('real','fake')] != [408,408]:
            raise ValueError('Original test manifest is not the expected 816 balanced recordings.')
        if any('/for-rerec/' not in r['id'] or '/testing/' not in r['id'] for r in test_records):
            raise ValueError('Unexpected original test path.')
    matched = np.load(augmented/'devices.npy',mmap_mode='r',allow_pickle=False)
    if matched.shape != (1000,64,201) or matched.dtype != np.float32:
        raise ValueError('Invalid matched validation feature cache.')
    return dict(cache=cache,official=official,augmented=augmented,manifest=manifest,
        norm=norm,arrays=arrays,parameters=parameters,protected=protected,smoke=smoke,
        train_indices=train_indices,valid_indices=valid_indices,training=selected_training,
        validation=selected_validation,test=test_records,matched=matched,
        ks=(1,10,4000) if smoke else KS,epochs=2 if smoke else 15)


def stage_inventory(ctx, data, results):
    inventory, assignments = inventory_and_assignments(ctx['manifest']['training'],ctx['parameters'])
    config = dict(smoke=ctx['smoke'],ks=list(ctx['ks']),epochs=ctx['epochs'],protocol=PROTOCOL,
        inventory_seed=4301,assignment_seed_sequence='[4302, class_label]',normalization=ctx['norm'],
        training=ctx['training'],validation=ctx['validation'],test=ctx['test'],
        protected_sha256=ctx['protected'],
        source_sha256={p:digest(ROOT/p) for p in ('run_diversity.py','src/diversity_analysis.py')},
        limitations=['One shuffled original inventory and one training run per K; no variance/significance claim.',
          'Parameter diversity is not measured physical-device diversity.',
          'Nested inventories change severity distributions; severity can confound K.',
          'K=4000 retains original assignments; smaller K uses balanced reassignment, a further design difference.',
          'Exploratory test-set analysis after earlier test inspection; no tuning/threshold optimization.',
          'Source-recording independence remains unverified; test voice/TTS differences confound acoustic attribution.'],
        metric_conventions={'positive_class':'fake','threshold_probability':0.5,'threshold_logit':0,
          'zero_division_precision_f1':0,'eer':'interpolated descriptive ROC crossing',
          'curves':'All distinct logit thresholds descending plus +inf no-predictions endpoint; PR precision=1 at empty selection.'})
    for path in (data,results):
        path.mkdir(parents=True,exist_ok=True)
    path = results/'experiment.json'
    if path.exists():
        if read_json(path) != config:
            raise ValueError('Source/configuration/input change: refusing to mix resumed results.')
    else:
        if any(results.iterdir()) or any(data.iterdir()):
            raise ValueError('Nonempty output without provenance.')
        atomic_json(path,config)
    if not check_marker(results,'inventory_complete.json'):
        atomic_json(results/'inventory.json',inventory)
        atomic_json(results/'normalization.json',ctx['norm'])
        atomic_json(results/'inventories.json',{str(k):list(range(k)) for k in KS})
        assignment_rows = []
        for k in KS:
            for row,r in enumerate(ctx['manifest']['training']):
                rank = int(assignments[k][row])
                assignment_rows.append(dict(k=k,row=row,recording_id=r['id'],label=PROTOCOL['labels'][r['label']],
                    configuration_rank=rank,original_configuration_row=inventory[rank]['original_training_row']))
        atomic_csv(results/'assignments.csv',assignment_rows)
        mark(results,'inventory_complete.json',['inventory.json','inventories.json','assignments.csv','normalization.json'])
    # Smoke uses exactly balanced 20-recording assignments, distinct from full assignment files.
    if ctx['smoke']:
        for k in (1,10):
            a = assignments[k].copy()
            for label in ('real','fake'):
                indices = [i for i in ctx['train_indices'] if ctx['manifest']['training'][i]['label']==label]
                a[indices] = np.arange(len(indices))%k
            assignments[k] = a
        atomic_json(results/'smoke_assignments.json',{str(k):[int(assignments[k][i]) for i in ctx['train_indices']] for k in ctx['ks']})
    return inventory, assignments


def prepare_features(ctx,data,results,inventory,assignments,k):
    directory=data/f'k_{k}'
    directory.mkdir(exist_ok=True)
    if check_marker(directory,'complete.json'):
        return np.load(directory/'training.npy',mmap_mode='r',allow_pickle=False)
    count=len(ctx['training'])
    path=directory/'training.npy'
    progress_path=directory/'progress.json'
    progress=read_json(progress_path) if progress_path.exists() else {'chunks':[]}
    if path.exists():
        array=np.load(path,mmap_mode='r+',allow_pickle=False)
        if array.shape!=(count,64,201) or array.dtype!=np.float32:
            raise ValueError('Partial feature shape mismatch.')
    else:
        array=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(count,64,201))
    for chunk in progress['chunks']:
        block=array[chunk['start']:chunk['end']]
        if hashlib.sha256(block.tobytes()).hexdigest()!=chunk['sha256']:
            raise ValueError('Corrupt completed feature chunk.')
    statistics=GlobalStandardization(ctx['norm']['mean'],ctx['norm']['std'])
    offset=progress['chunks'][-1]['end'] if progress['chunks'] else 0
    for start in range(offset,count,100):
        begun=time.perf_counter(); rows=[]
        end=min(count,start+100)
        for position in range(start,end):
            record=ctx['training'][position]; original_row=ctx['train_indices'][position]
            rank=int(assignments[k][original_row]); parameters=inventory[rank]
            tick=time.perf_counter(); waveform=_development_waveform(ROOT,record); loading=time.perf_counter()-tick
            before=waveform.copy(); tick=time.perf_counter()
            transformed=apply_device_effects(waveform,16000,parameters['speaker'],parameters['microphone'])
            augmentation=time.perf_counter()-tick
            if transformed.shape!=waveform.shape or transformed.dtype!=np.float32 or not np.isfinite(transformed).all():
                raise ValueError('Invalid device waveform.')
            np.testing.assert_array_equal(before,waveform)
            tick=time.perf_counter()
            array[position]=standardize_features(extract_log_mel(transformed),statistics)
            feature_seconds=time.perf_counter()-tick
            rows.append(dict(k=k,row=original_row,recording_id=record['id'],configuration_rank=rank,
                loading_seconds=loading,augmentation_seconds=augmentation,feature_seconds=feature_seconds))
        array.flush()
        filename=f'chunk_{start:04d}_timings.csv'; atomic_csv(directory/filename,rows)
        progress['chunks'].append(dict(start=start,end=end,sha256=hashlib.sha256(array[start:end].tobytes()).hexdigest(),
            timings_file=filename,wall_seconds=time.perf_counter()-begun))
        atomic_json(progress_path,progress)
        print(f'K={k}: features {end}/{count}',flush=True)
    timings=[r for chunk in progress['chunks'] for r in read_csv(directory/chunk['timings_file'])]
    atomic_csv(directory/'recording_timings.csv',timings)
    atomic_json(directory/'runtime.json',dict(feature_preparation_wall_seconds=sum(c['wall_seconds'] for c in progress['chunks']),
        augmentation_seconds=sum(float(r['augmentation_seconds']) for r in timings),
        feature_extraction_seconds=sum(float(r['feature_seconds']) for r in timings),
        source_loading_seconds=sum(float(r['loading_seconds']) for r in timings),origin='measured'))
    mark(directory,'complete.json',['training.npy','progress.json','runtime.json','recording_timings.csv'])
    return np.load(path,mmap_mode='r',allow_pickle=False)


def prepare_test(ctx,data):
    directory=data/'evaluation_features'; directory.mkdir(exist_ok=True)
    if check_marker(directory,'complete.json'):
        return directory
    progress_path=directory/'progress.json'
    progress=read_json(progress_path) if progress_path.exists() else []
    for row in progress:
        if digest(directory/row['file'])!=row['sha256']:
            raise ValueError('Corrupt completed native feature.')
    statistics=GlobalStandardization(ctx['norm']['mean'],ctx['norm']['std'])
    for i,record in enumerate(ctx['test'][len(progress):],start=len(progress)):
        begun=time.perf_counter()
        if ctx['smoke'] and '/validation/' not in record['id']:
            raise ValueError('Smoke may only load development validation audio.')
        samples,rate=load_waveform(ROOT/record['id'])
        samples=resample_waveform(samples,rate,16000)
        features=standardize_features(extract_log_mel(samples),statistics)
        filename=f'{i:04d}.npy'; save_npy(directory/filename,features)
        progress.append(dict(row=i,recording_id=record['id'],file=filename,sha256=digest(directory/filename),
            samples=len(samples),frames=features.shape[1],preparation_seconds=time.perf_counter()-begun))
        atomic_json(progress_path,progress)
    atomic_json(directory/'runtime.json',dict(feature_preparation_seconds=sum(r['preparation_seconds'] for r in progress),
        sample_policy='native duration, no cropping or padding',smoke_validation_proxy=ctx['smoke']))
    mark(directory,'complete.json',['progress.json','runtime.json']+[r['file'] for r in progress])
    return directory


def response_inventory(ctx,results,inventory):
    directory=results/'responses'; directory.mkdir(exist_ok=True)
    if check_marker(directory,'complete.json'):
        return
    frequencies=np.unique(np.r_[np.linspace(0,8000,4097),100.,300.,4000.,7500.])
    count=10 if ctx['smoke'] else 4000
    shape=(count,3,len(frequencies))
    progress_path=directory/'progress.json'
    progress=read_json(progress_path) if progress_path.exists() else {'completed':0,'seconds':0.0}
    arrays=[]
    for filename in ('magnitude_db.npy','phase_radians.npy'):
        path=directory/filename
        arrays.append(np.load(path,mmap_mode='r+',allow_pickle=False) if path.exists() else
                      np.lib.format.open_memmap(path,mode='w+',dtype=np.float64,shape=shape))
    magnitude,phase=arrays
    severity=read_csv(directory/'severity.csv') if (directory/'severity.csv').exists() else []
    # Progress is the commit point; discard uncommitted numerical rows on restart.
    severity=[r for r in severity if int(r['configuration_rank'])<progress['completed']]
    for i in range(progress['completed'],count):
        begun=time.perf_counter(); p=inventory[i]
        hs=sosfreqz(build_device_sos(16000,'speaker',p['speaker']),worN=frequencies,fs=16000)[1]
        hm=sosfreqz(build_device_sos(16000,'microphone',p['microphone']),worN=frequencies,fs=16000)[1]
        for j,(role,response) in enumerate(zip(('speaker','microphone','combined'),(hs,hm,hs*hm))):
            gain=20*np.log10(np.maximum(np.abs(response),1e-12))
            angle=np.unwrap(np.angle(response)); angle[np.abs(response)<1e-12]=np.nan
            magnitude[i,j]=gain; phase[i,j]=angle
            def band(low,high,squared=False):
                use=(frequencies>=low)&(frequencies<=high)
                values=gain[use]**2 if squared else gain[use]
                mean=float(np.trapezoid(values,frequencies[use])/(high-low))
                return float(np.sqrt(mean)) if squared else mean
            severity.append(dict(configuration_rank=i,original_training_row=p['original_training_row'],role=role,
                rms_gain_deviation_db=band(100,7500,True),low_band_mean_gain_db=band(100,300),
                high_band_mean_gain_db=band(4000,7500)))
        progress['seconds']+=time.perf_counter()-begun
        if (i+1)%100==0 or i+1==count:
            magnitude.flush(); phase.flush()
            atomic_csv(directory/'severity.csv',severity)
            progress['completed']=i+1; atomic_json(progress_path,progress)
    save_npy(directory/'frequency_hz.npy',frequencies)
    atomic_json(directory/'metadata.json',dict(roles=['speaker','microphone','combined'],configurations=count,
        rank_mapping='inventory.json; nested inventories are prefixes',grid_points=len(frequencies),
        phase='unwrapped radians; NaN where magnitude below 1e-12; undefined response phase is not imputed',
        magnitude='20 log10(abs(H)), numerical floor 1e-12 (-240 dB)',
        transfer_function='implemented float64 SOS coefficient responses; speaker x microphone product; excludes float32 waveform rounding',
        severity='Frequency-weighted trapezoidal RMS of gain_dB relative to 0 dB over 100-7500 Hz; mean gain_dB over 100-300 and 4000-7500 Hz, all band endpoints included.',
        computation_seconds=progress['seconds'],smoke=ctx['smoke']))
    mark(directory,'complete.json',['magnitude_db.npy','phase_radians.npy','frequency_hz.npy','severity.csv','metadata.json','progress.json'])


def train_model(ctx,results,k,features):
    directory=results/f'k_{k}'; directory.mkdir(exist_ok=True)
    if check_marker(directory,'trained.json'):
        return directory
    model=initialize_model()
    initialization=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
    official_history=read_csv(ctx['official']/'devices/training_history.csv')
    if initialization!=official_history[0]['initialization_sha256']:
        raise ValueError('Original initialization was not reproduced.')
    optimizer=torch.optim.Adam(model.parameters(),lr=PROTOCOL['learning_rate'],weight_decay=0)
    resume=directory/'resume.pt'
    history=[]
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=True)
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer'])
        history=state['history']; torch.set_rng_state(state['torch_rng'])
        if state['epoch']!=len(history) or state['epoch']>ctx['epochs']:
            raise ValueError('Invalid saved epoch checkpoint.')
    labels=np.array([PROTOCOL['labels'][r['label']] for r in ctx['training']],dtype=np.int64)
    validation=ctx['arrays']['validation'][ctx['valid_indices']]
    vy=np.array([PROTOCOL['labels'][r['label']] for r in ctx['validation']])
    for epoch in range(len(history)+1,ctx['epochs']+1):
        begun=time.perf_counter(); tick=time.perf_counter()
        tm,order_hash=train_epoch(model,features,labels,optimizer,epoch,batch_size=64)
        train_seconds=time.perf_counter()-tick; tick=time.perf_counter()
        vm=binary_metrics(vy,predict_cached(model,validation))
        validation_seconds=time.perf_counter()-tick
        if not ctx['smoke'] and order_hash!=official_history[epoch-1]['batch_order_sha256']:
            raise ValueError('Original batch ordering differs.')
        history.append(dict(condition=f'k_{k}',epoch=epoch,**{f'train_{key}':value for key,value in tm.items()},
            **{f'validation_{key}':value for key,value in vm.items()},training_seconds=train_seconds,
            validation_seconds=validation_seconds,epoch_wall_seconds=time.perf_counter()-begun,
            initialization_sha256=initialization,batch_order_sha256=order_hash))
        save_torch(resume,dict(epoch=epoch,model=model.state_dict(),optimizer=optimizer.state_dict(),
                              history=history,torch_rng=torch.get_rng_state()))
        atomic_csv(directory/'training_history.csv',history)
        print(f'K={k}: epoch {epoch}/{ctx["epochs"]}, train loss {tm["log_loss"]:.6f}, clean validation {vm["log_loss"]:.6f}',flush=True)
    atomic_csv(directory/'training_history.csv',history)
    save_torch(directory/'final.pt',model.state_dict())
    atomic_json(directory/'training_runtime.json',dict(training_and_validation_wall_seconds=sum(h['epoch_wall_seconds'] for h in history),
        training_seconds=sum(h['training_seconds'] for h in history),validation_seconds=sum(h['validation_seconds'] for h in history),
        timing='Sum of completed active epoch wall times; excludes checkpoint serialization, restart downtime and initial setup.',origin='measured'))
    mark(directory,'trained.json',['final.pt','training_history.csv','training_runtime.json'])
    return directory


def export_evaluation(directory,condition,domain,records,logits,runtime):
    y=[PROTOCOL['labels'][r['label']] for r in records]
    metrics=extended_metrics(y,logits)
    points=curve_coordinates(y,logits)
    np.testing.assert_allclose(np.trapezoid([r['tpr'] for r in points],[r['fpr'] for r in points]),metrics['roc_auc'],atol=1e-12)
    directory.mkdir(exist_ok=True)
    atomic_csv(directory/'predictions.csv',predictions_rows(condition,domain,records,logits))
    atomic_json(directory/'metrics.json',dict(condition=condition,domain=domain,n=len(records),**metrics))
    atomic_csv(directory/'roc.csv',[{key:r[key] for key in ('threshold_logit','threshold_probability','threshold_kind','fpr','tpr','tp','fp','tn','fn')} for r in points])
    atomic_csv(directory/'precision_recall.csv',[{key:r[key] for key in ('threshold_logit','threshold_probability','threshold_kind','recall','precision','tp','fp','tn','fn')} for r in points])
    atomic_json(directory/'confusion.json',dict(labels=['real','fake'],rows='true',columns='predicted',threshold=0.5,
        counts=[[metrics['tn'],metrics['fp']],[metrics['fn'],metrics['tp']]]))
    atomic_json(directory/'runtime.json',runtime)
    mark(directory,'complete.json',['predictions.csv','metrics.json','roc.csv','precision_recall.csv','confusion.json','runtime.json'])


def evaluate_model(ctx,directory,k,evaluation_cache):
    model=None
    for domain in DOMAINS:
        target=directory/domain; target.mkdir(exist_ok=True)
        if check_marker(target,'complete.json'):
            continue
        if model is None:
            model=initialize_model()
            model.load_state_dict(torch.load(directory/'final.pt',map_location='cpu',weights_only=True))
        records=ctx['test'] if domain==DOMAINS[2] else ctx['validation']
        progress_path=target/'inference_progress.json'
        progress=read_json(progress_path) if progress_path.exists() else {'logits':[],'seconds':0.0}
        z=progress['logits']; batch=1 if domain==DOMAINS[2] else 64
        for start in range(len(z),len(records),batch):
            begun=time.perf_counter()
            if domain==DOMAINS[2]:
                features=np.load(evaluation_cache/f'{start:04d}.npy',allow_pickle=False)[None]
            else:
                source=ctx['matched'] if domain==DOMAINS[1] else ctx['arrays']['validation']
                features=source[ctx['valid_indices'][start:start+batch]]
            z.extend(predict_cached(model,features,batch_size=batch).tolist())
            progress['seconds']+=time.perf_counter()-begun
            atomic_json(progress_path,progress)
        export_evaluation(target,f'k_{k}',domain,records,np.array(z),dict(inference_seconds=progress['seconds'],
            includes_feature_cache_read=True,excludes_feature_extraction=True,origin='measured',smoke_validation_proxy=ctx['smoke'] and domain==DOMAINS[2]))


def reuse_reference(ctx,results):
    directory=results/'k_4000'; directory.mkdir(exist_ok=True)
    original=ctx['official']/'devices'
    if not check_marker(directory,'trained.json'):
        for name in ('final.pt','training_history.csv','training_runtime.json'):
            shutil.copyfile(original/name,directory/name)
        atomic_json(directory/'reuse.json',dict(source=str(original.relative_to(ROOT)),current_run_training_seconds=0,
            checkpoint_sha256=digest(original/'final.pt'),original_inference_runtime=read_csv(original/'runtimes.csv'),
            original_feature_preparation_seconds=None,matched_validation_inference_seconds=None,
            unavailable_timing_reason='Original artifacts did not record these model/domain-specific timings.'))
        mark(directory,'trained.json',['final.pt','training_history.csv','training_runtime.json','reuse.json'])
    raw=read_csv(original/'predictions.csv')
    augmented=[r for r in read_csv(ctx['augmented']/'predictions.csv') if r['condition']=='devices']
    for domain in DOMAINS:
        target=directory/domain; target.mkdir(exist_ok=True)
        if check_marker(target,'complete.json'):
            continue
        records=ctx['test'] if domain==DOMAINS[2] else ctx['validation']
        if domain==DOMAINS[1]:
            candidates=augmented
        else:
            split='test' if domain==DOMAINS[2] and not ctx['smoke'] else 'validation'
            candidates=[r for r in raw if r['split']==split]
        by_id={r['recording_id']:r for r in candidates}
        if len(by_id)!=len(candidates):
            raise ValueError('Duplicate reference predictions.')
        for r in records:
            if int(by_id[r['id']]['label'])!=PROTOCOL['labels'][r['label']]:
                raise ValueError('Reference label mismatch.')
        z=np.array([float(by_id[r['id']]['logit']) for r in records])
        export_evaluation(target,'k_4000',domain,records,z,dict(inference_seconds=None,current_run_inference_seconds=0,
            origin='reused_saved_logits',smoke_validation_proxy=ctx['smoke'] and domain==DOMAINS[2]))
        if not ctx['smoke']:
            table=read_csv(ctx['augmented']/'metrics.csv') if domain==DOMAINS[1] else read_csv(original/'metrics.csv')
            expected=next(r for r in table if r['condition']=='devices' and r['split']==
                ('matched_augmented_validation' if domain==DOMAINS[1] else 'validation' if domain==DOMAINS[0] else 'test'))
            observed=read_json(target/'metrics.json')
            for key in ('roc_auc','eer','accuracy','log_loss','tn','fp','fn','tp'):
                np.testing.assert_allclose(observed[key],float(expected[key]),atol=1e-12,rtol=1e-12)
    # Baseline is an existing clean-trained reference; no unmatched augmentation inference.
    baseline=results/'baseline'; baseline.mkdir(exist_ok=True)
    original_predictions=read_csv(ctx['official']/'baseline/predictions.csv')
    for domain in (DOMAINS[0],DOMAINS[2]):
        target=baseline/domain; target.mkdir(exist_ok=True)
        if check_marker(target,'complete.json'):
            continue
        split='test' if domain==DOMAINS[2] and not ctx['smoke'] else 'validation'
        by_id={r['recording_id']:r for r in original_predictions if r['split']==split}
        records=ctx['test'] if domain==DOMAINS[2] else ctx['validation']
        export_evaluation(target,'baseline',domain,records,np.array([float(by_id[r['id']]['logit']) for r in records]),
            dict(inference_seconds=None,current_run_inference_seconds=0,origin='reused_saved_logits'))


def collect_results(ctx,data,results):
    metrics=[]; predictions=[]; histories=[]; runtimes=[]
    for k in ctx['ks']:
        directory=results/f'k_{k}'
        histories.extend(dict(k=k,**r) for r in read_csv(directory/'training_history.csv'))
        for domain in DOMAINS:
            if not check_marker(directory/domain,'complete.json'):
                raise ValueError('Missing evaluation stage.')
            metrics.append(dict(k=k,**read_json(directory/domain/'metrics.json')))
            predictions.extend(dict(k=k,**r) for r in read_csv(directory/domain/'predictions.csv'))
            runtime=read_json(directory/domain/'runtime.json')
            runtimes.append(dict(k=k,stage='inference',domain=domain,seconds=runtime['inference_seconds'],origin=runtime['origin']))
        train=read_json(directory/'training_runtime.json')
        runtimes.append(dict(k=k,stage='training_and_validation',domain='',seconds=train['training_and_validation_wall_seconds'],
            origin='historical_reused' if k==4000 else 'measured'))
        if k!=4000:
            preparation=read_json(data/f'k_{k}'/'runtime.json')
            for stage in ('feature_preparation_wall_seconds','augmentation_seconds','feature_extraction_seconds'):
                runtimes.append(dict(k=k,stage=stage,domain='',seconds=preparation[stage],origin='measured'))
    # Historical history lacks epoch_wall_seconds; normalize the union of keys explicitly.
    keys=list(dict.fromkeys(key for row in histories for key in row))
    histories=[{key:row.get(key,'') for key in keys} for row in histories]
    atomic_csv(results/'metrics.csv',metrics); atomic_csv(results/'predictions.csv',predictions)
    atomic_csv(results/'training_history.csv',histories); atomic_csv(results/'runtimes.csv',runtimes)


def run_pipeline(smoke=False,analysis_only=False):
    started=time.perf_counter()
    ctx=preflight(smoke)
    mode='smoke' if smoke else 'full'
    data=ROOT/'data/processed/diversity'/mode; results=(ROOT/'results/diversity'/mode if smoke else ROOT/'results/device_diversity')
    inventory,assignments=stage_inventory(ctx,data,results)
    if not analysis_only:
        response_inventory(ctx,results,inventory)
        reuse_reference(ctx,results)
        evaluation_cache=prepare_test(ctx,data)
        for k in ctx['ks']:
            if k==4000:
                continue
            features=prepare_features(ctx,data,results,inventory,assignments,k)
            directory=train_model(ctx,results,k,features)
            evaluate_model(ctx,directory,k,evaluation_cache)
        collect_results(ctx,data,results)
    from src.diversity_analysis import execute_analysis
    execute_analysis(ROOT,results)
    for relative,expected in ctx['protected'].items():
        if digest(ROOT/relative)!=expected:
            raise ValueError(f'Protected original artifact changed: {relative}')
    atomic_json(results/'run_report.json',dict(status='complete',smoke=smoke,
        current_invocation_seconds=time.perf_counter()-started,protected_artifacts_unchanged=len(ctx['protected']),
        note='Stage runtimes retain actual completed work across restarts; invocation time includes preflight/analysis.',
        full_experiment_launched=not smoke))
    print(f'Completed {mode} pipeline: {results}',flush=True)
    return results


def smoke_tests():
    """Actual tiny development run; interrupted-epoch recovery and completed-stage skip."""
    from unittest.mock import patch, Mock
    assert extended_metrics([0,1],[-2,-1])['precision']==0
    assert extended_metrics([0,1],[-2,-1])['balanced_accuracy']==0.5
    points=curve_coordinates([0,1,0,1],[0,0,-1,2])
    assert len(points)==4 and points[0]['threshold_kind']=='no_predictions'
    assert points[-1]['recall']==1 and points[-1]['precision']==0.5
    original=train_epoch; calls=[]; interrupted=False
    class SmokeInterruption(RuntimeError):
        pass
    def interrupt_once(*args,**kwargs):
        nonlocal interrupted
        epoch=args[4]
        if epoch==2 and not interrupted:
            interrupted=True
            raise SmokeInterruption('Intentional interruption before epoch 2; epoch 1 is committed.')
        calls.append(epoch)
        return original(*args,**kwargs)
    if not (ROOT/'results/diversity/smoke/k_1/trained.json').exists():
        with patch(__name__+'.train_epoch',side_effect=interrupt_once):
            try:
                run_pipeline(True)
            except SmokeInterruption:
                pass
            else:
                raise AssertionError('Expected deliberate epoch interruption.')
            results=run_pipeline(True)
        assert calls==[1,2,1,2], calls
    else:
        results=run_pipeline(True)
    before={str(p):digest(p) for p in results.glob('k_*/*') if p.is_file()}
    with patch.dict(globals(),{name:Mock(side_effect=AssertionError('Repeated '+name))
                              for name in ('train_epoch','apply_device_effects','predict_cached')}):
        run_pipeline(True)
    assert before=={str(p):digest(Path(p)) for p in before}
    atomic_json(results/'smoke_validation.json',dict(status='passed',development_training_recordings=20,
        validation_recordings=2,test_audio_loaded=False,new_models=[1,10],epochs_per_smoke_model=2,
        interrupted_epoch_recovery=True,completed_stage_reuse_without_training_augmentation_inference=True,
        full_design_assignments_checked=[1,10,100,1000,4000],metric_tie_and_zero_division_checks=True))


if __name__=='__main__':
    from atomic_write_retry import legacy_layout
    with legacy_layout(_PUBLICATION_ROOT):
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--smoke',action='store_true',help='Tiny development-only validation; never runs full experiment.')
        parser.add_argument('--analysis-only',action='store_true',help='Regenerate analysis from already completed saved results.')
        arguments=parser.parse_args()
        if arguments.smoke and not arguments.analysis_only:
            smoke_tests()
        else:
            run_pipeline(arguments.smoke,arguments.analysis_only)
