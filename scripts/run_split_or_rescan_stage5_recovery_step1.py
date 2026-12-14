"""Stage 5 recovery step 1: reproduce probes, then replay released rooms."""
import argparse, csv, json, math, shutil
from pathlib import Path
from statistics import mean
from time import perf_counter
import cv2
import numpy as np
import torch
import audit_split_or_rescan_stage5_recovery_step1 as audit
import qualify_split_or_rescan_stage5_beverage as intake
import run_split_or_rescan_stage5_observation_confirmation as confirmation
import run_split_or_rescan_stage5_observations as replay
from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_stage3 import RATES, SCHEDULE_END, fit_loss

BASE = Path('results/split_or_rescan/stage5_observation_confirmation_20261203')
OUT = Path('results/split_or_rescan/stage5_recovery_step1_joint_20261203')
RECIPE = Path(__file__)

def copy_verified(src, dst, expected=None):
    if expected and sha(src) != expected: raise ValueError(f'Changed source: {src}')
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists(): shutil.copy2(src, dst)
    if sha(src) != sha(dst): raise ValueError(f'Copy mismatch: {dst}')

def setup(name):
    old = BASE / name / 'confirmation'; out = OUT / name
    protocol = read(old / 'protocol.json')
    for f, digest in protocol['source_sha256'].items(): replay.matrix.check_file(Path(f), digest)
    out.mkdir(parents=True, exist_ok=True)
    scene = confirmation.ConfirmationScene(intake.SOURCES[name], out)
    # Scene's new protocol is generated from current source hashes; original protocol remains sealed separately.
    if read(out/'protocol.json')['roles'] != protocol['roles']: raise ValueError('Roles changed')
    manifest = {'development_only': True, 'recipe_sha256': sha(RECIPE), 'audit_sha256': sha(Path(audit.__file__)),
                'archived_protocol_sha256': sha(old/'protocol.json'), 'archived_decision_sha256': sha(old/'confirmation_decision.json'),
                'archived_matrix_audit_sha256': sha(old/'matrix_audit.json'), 'archived_score_release_sha256': sha(old/'score_release.json'),
                'archived_choices_sha256': sha(old/'choices.json'), 'archived_per_seed_sha256': sha(old/'per_seed.csv'),
                'photo_recipe': 'original fit loss plus masked photo loss, two backwards, one optimizer step', 'original_weight': 1.0, 'detail_weight': 1.0}
    from run_split_or_rescan_exposure import freeze
    freeze(out/'recovery_recipe.json', manifest)
    for filename in ('features.json','choices.json'):
        copy_verified(old/filename, out/filename)
    for seed in replay.matrix.SEEDS:
        source = old/f'seed{seed}'; dest = out/f'seed{seed}'
        for filename in ('warm.json','warm.pt','schedule.json','allocation.json'):
            copy_verified(source/filename, dest/filename)
        if sha(dest/'warm.pt') != read(dest/'warm.json')['checkpoint_sha256']: raise ValueError('Warm hash mismatch')
        for case in ('AA','BA','AB'):
            origin=source/case; branch=dest/case
            receipt=read(origin/'receipt.json')
            if receipt['start_sha256'] != sha(dest/'warm.pt'): raise ValueError('Old warm mismatch')
            for f,h in receipt['sha256'].items(): copy_verified(origin/f,branch/f,h)
            receipt.update(recipe_sha256=sha(RECIPE), optimizer_steps=1100, forward_renders=1100, backward_passes=1100,
                           supplemental_unique_images=0, reused_from=str(origin), archived_receipt_sha256=sha(origin/'receipt.json'),
                           schedule_sha256=sha(dest/'schedule.json'))
            if (branch/'receipt.json').exists() and read(branch/'receipt.json') != receipt: raise ValueError('Changed reused receipt')
            write(branch/'receipt.json',receipt)
    return scene

def joint(step, params, optimizers, original, photo, scene):
    optimizers['means'].param_groups[0]['lr'] = RATES['means'] * .01 ** (step / (SCHEDULE_END - 1))
    pose,k,rgb,_=scene.sample(original)
    original_loss=fit_loss(replay.render(params,pose,k,scene.size)[0],rgb)
    original_loss.backward()
    (pose,k,rgb,window),size=photo
    bounds,outer,inner=window
    pred=replay.render(params,pose,k,size)[0][:,bounds[0],bounds[1],:]
    detail=.8*(pred-rgb).abs()[:,outer].mean()+.2*(1-replay.ssim_map(pred,rgb,True)[:,:,inner].mean())
    detail.backward()
    for opt in optimizers.values(): opt.step(); opt.zero_grad(set_to_none=True)
    return float(original_loss.detach()),float(detail.detach())

def branch(scene,seed,case):
    root=scene.out/f'seed{seed}'; dst=root/case; dst.mkdir(exist_ok=True)
    if (dst/'receipt.json').exists():
        r=read(dst/'receipt.json')
        if r['recipe_sha256'] != sha(RECIPE): raise ValueError('Resume recipe mismatch')
        for f,h in r['sha256'].items(): replay.matrix.check_file(dst/f,h)
        return
    sched=read(root/'schedule.json'); state=root/'warm.pt'; choices=read(root/'allocation.json')
    idx=0 if case[1]=='A' else 1; word=scene.words[idx]; action=case[idx]
    frames=scene.roles[word]['wide' if action=='E' else 'targeted']
    photos={f:scene.photo(word,f) for f in frames}
    params,opts,_=replay.restore(state,np.random.default_rng(seed+500))
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); started=perf_counter()
    split=choices[word] if action=='D' else None
    if split and split['realized_splits']: replay.matrix.install_split(params,opts,np.array(split['parents']),np.array(split['donors']))
    originals=iter(sched['extra']); events=[]
    for i,(role,f) in enumerate(replay.schedule_events(sched,frames,replay.OPS)):
        step=replay.WARM_UPDATES+i
        if role=='extra_targeted':
            original=next(originals); original_loss,photo_loss=joint(step,params,opts,original,photos[f],scene)
            row={'step':step,'role':role,'frame':f,'loss':original_loss+photo_loss,'original_frame':original,'original_loss':original_loss,'photo_loss':photo_loss}
        else:
            loss=replay.update(step,params,opts,scene.sample(f),scene.size)
            row={'step':step,'role':role,'frame':f,'loss':loss,'original_frame':f,'original_loss':loss,'photo_loss':''}
        events.append(row)
    replay.matrix.verify_timeline(events,sched,frames,replay.WARM_UPDATES)
    if [int(r['original_frame']) for r in events if r['role']=='extra_targeted'] != sched['extra']: raise ValueError('Original extra sequence mismatch')
    if not all(math.isfinite(r['loss']) for r in events): raise ValueError('Nonfinite loss')
    if len(params['means'])!=replay.matrix.CAP or not all(torch.isfinite(p).all() for p in params.values()): raise ValueError('Invalid endpoint')
    torch.cuda.synchronize(); elapsed=perf_counter()-started
    allocated=torch.cuda.max_memory_allocated(); reserved=torch.cuda.max_memory_reserved()
    replay.csv_rows(dst/'updates.csv',events)
    torch.save({k:v.detach().cpu() for k,v in params.items()},dst/'model.pt')
    write(dst/'receipt.json',dict(seed=seed,case=case,target=word,action=action,photo_frames=frames,replay_seconds=elapsed,
         capture_seconds=None,start_sha256=sha(state),schedule_sha256=sha(root/'schedule.json'),recipe_sha256=sha(RECIPE),
         peak_allocated_bytes=allocated,peak_reserved_bytes=reserved,gaussians=replay.matrix.CAP,split=split,
         optimizer_steps=1100,forward_renders=1200,backward_passes=1200,supplemental_unique_images=len(set(frames)),
         sha256={p:sha(dst/p) for p in ('updates.csv','model.pt')}))
    del params,opts
    print(f'{scene.name} {seed}/{case} {elapsed:.1f}s',flush=True)

def probes(scene):
    name=scene.name; jobs=[(71,'AC'),(101,'AC')] if name=='beverage_aisle' else [(s,'EA') for s in replay.matrix.SEEDS]
    reference=read(BASE/name/('context_development_probe/decision.json' if name=='beverage_aisle' else 'joint_context_development/decision.json'))
    rows=reference['results'] if name=='beverage_aisle' else reference['rows']
    checks=[]
    for seed,case in jobs:
        branch(scene,seed,case); path=scene.out/f'seed{seed}'/case
        replay.score_endpoint(scene,path)
        native=replay.read_csv(BASE/name/'confirmation'/f'seed{seed}'/'AA/context.csv')
        base={r['frame']:float(r['off_target_psnr_db']) for r in native}
        delta=[float(r['off_target_psnr_db'])-base[r['frame']] for r in replay.read_csv(path/'context.csv')]
        text=replay.read_csv(path/'text.csv'); exact=sum(int(r['exact']) for r in text)
        old=next(r for r in rows if r['seed']==seed and (name!='beverage_aisle' or r['arm']=='joint_extra'))
        oldmean=old['mean_db'] if name=='beverage_aisle' else old['mean_delta_db']; oldworst=old['worst_db'] if name=='beverage_aisle' else old['worst_delta_db']
        ok=exact==old['room_exact'] and abs(mean(delta)-oldmean)<.005 and abs(min(delta)-oldworst)<.005 and mean(delta)>=-.1 and min(delta)>=-.5
        if name=='beverage_aisle': ok=ok and sum(int(r['exact']) for r in text if r['target']=='LOVE')==old['LOVE_exact']
        checks.append(dict(seed=seed,case=case,room_exact=exact,mean_db=mean(delta),worst_db=min(delta),pass_=ok,
                           probe_receipt_sha256=sha(BASE/name/('context_development_probe' if name=='beverage_aisle' else 'joint_context_development')/'decision.json')))
    write(scene.out/'probe_reproduction.json',{'checks':checks,'passed':all(r['pass_'] for r in checks),'tolerance_db':.005})
    if not all(r['pass_'] for r in checks): raise ValueError(f'{name}: probe reproduction failed; do not expand')
    print(name,'probe reproduction passed',flush=True)

def main():
    cv2.setNumThreads(2)
    scenes=[setup(n) for n in ('beverage_aisle','dinosaur_display')]
    for scene in scenes:
        scene.load_cuda(); probes(scene); del scene.images; torch.cuda.empty_cache()
    print('Both probe gates passed; starting full matrices',flush=True)
    for scene in scenes:
        scene.load_cuda()
        for seed in replay.matrix.SEEDS:
            for case in replay.matrix.CASES:
                if case not in ('AA','BA','AB'): branch(scene,seed,case)
        del scene.images; torch.cuda.empty_cache()
        replay.score(scene)
        result=audit.audit(scene.out); write(scene.out/'matrix_audit.json',result)
        confirmation.evaluate(scene,result)
        # Archived choices are a development control, never a fresh confirmation.
        result2=read(scene.out/'confirmation_decision.json'); result2['development_only']=True
        result2['formal_stage5_complete']=False; result2['stage6_ready']=False
        write(scene.out/'development_policy_decision.json',result2)
        print(scene.name,'matrix audited',flush=True)
if __name__=='__main__': main()
