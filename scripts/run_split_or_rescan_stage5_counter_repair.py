"""Replay the qualified Counter carton repair and its wide comparator."""

from shutil import copytree
from time import perf_counter

import cv2
import numpy as np
import torch

import probe_split_or_rescan_stage5_counter_composite as composite
import run_split_or_rescan_stage5_counter as counter
from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_booth_text_freeze import schedule_events
from run_split_or_rescan_exposure import freeze
from run_split_or_rescan_stage3 import csv_rows, render, restore, update


OUT = counter.OUT.with_name('stage5_counter_repaired_matrix_20261201')
CASES = ('CA','DA','EA')


class Appearance:
    def __init__(self, params, rows):
        self.rows = rows
        self.color = torch.nn.Parameter(params['sh0'][rows].detach())
        self.opacity = torch.nn.Parameter(params['opacities'][rows].detach())
        self.opt = torch.optim.Adam([{'params':[self.color],'lr':.002},
                                     {'params':[self.opacity],'lr':.004}])

    def step(self, params, sample, size):
        pose, k, target, (_, mask, _) = sample
        current = {key:value.detach() for key,value in params.items()}
        current['sh0'] = current['sh0'].index_copy(0,self.rows,self.color)
        current['opacities'] = current['opacities'].index_copy(0,self.rows,self.opacity)
        pixels, _, _ = render(current,pose,k,size)
        error = pixels-target
        loss = error[:,mask].abs().mean()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        with torch.no_grad():
            self.color.clamp_(-1.77,1.77)
            self.opacity.clamp_(-2.,4.)
            params['sh0'][self.rows] = self.color
            params['opacities'][self.rows] = self.opacity
        return float(loss.detach())


@torch.no_grad()
def install(params,opt,body,suppressed,fitted):
    for key,value in params.items():
        value[body] = fitted[key]
        altered = body
        if key=='opacities':
            value[suppressed] = (value[suppressed].sigmoid()*composite.MUL).clamp(1e-7,1-1e-7).logit()
            altered = torch.cat((body,suppressed))
        for moment in ('exp_avg','exp_avg_sq'):
            opt[key].state[value][moment][altered] = 0.


def train(room,folder,seed,case,state,schedule,report):
    if (folder/'receipt.json').exists():
        return
    folder.mkdir(exist_ok=True,parents=True)
    side = 'carton'
    key = 'wide' if case=='EA' else 'targeted'
    frames = counter.ROLES[side][key]
    dose = report['selection'][f'carton_{key}']['dose']
    rng = np.random.default_rng(seed)
    start = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    params,opt,_ = restore(state,rng)
    rng_state = counter.OUT/f'seed{seed}'/case/'receipt.json'
    prior = read(rng_state)
    split = prior['split']
    exclude = []
    if split:
        exclude = split['parent_ids']+split['donor_ids']
        counter.matrix.install_split(params,opt,np.asarray(split['parent_ids']),np.asarray(split['donor_ids']))
    donor_mass = (params['opacities'].sigmoid()*params['scales'].exp().amax(dim=1).square()).detach()
    donor_mass[exclude] = float('inf')
    body = donor_mass.argsort()[:composite.plane.ROWS]
    suppress = composite.choose_rows(room,side,{key:p.detach() for key,p in params.items()},
                                     body.cpu().tolist()+exclude)[:dose]
    suppress = torch.as_tensor(suppress,device='cuda')
    fitted = composite.layer(room,side,frames)
    install(params,opt,body,suppress,fitted)
    appearance = Appearance(params,body)
    photo_samples = {frame:room.photo_sample(side,frame) for frame in frames}
    locks = []
    with torch.no_grad():
        for name,value in params.items():
            keys = list(opt[name].state[value][m] for m in ('exp_avg','exp_avg_sq'))
            locks.extend((tensor,body,tensor[body].clone()) for tensor in keys)
            if name not in ('sh0','opacities'):
                locks.append((value,body,value[body].clone()))
        locks.extend((tensor,suppress,tensor[suppress].clone()) for tensor in
                     (params['opacities'],opt['opacities'].state[params['opacities']]['exp_avg'],
                      opt['opacities'].state[params['opacities']]['exp_avg_sq']))
    events = []
    for step,(role,frame) in enumerate(schedule_events(schedule,frames,counter.matrix.PROTOCOL),counter.WARM):
        if role=='extra_targeted':
            loss = appearance.step(params,*photo_samples[frame])
        else:
            with torch.no_grad():
                color,opacity = params['sh0'][body],params['opacities'][body]
            loss = update(step,params,opt,room.fit_sample(frame),room.size)
            with torch.no_grad():
                for tensor,ids,value in locks:
                    tensor[ids] = value
                params['sh0'][body],params['opacities'][body] = color,opacity
        events.append({'step':step,'role':role,'frame':frame,'loss':loss})
    counter.matrix.verify_timeline(events,schedule,frames,counter.WARM)
    counter.matrix.require(np.isfinite([e['loss'] for e in events]).all(),'Nonfinite repair replay')
    seconds = perf_counter()-start
    csv_rows(folder/'updates.csv',events)
    torch.save({key:value.detach().cpu() for key,value in params.items()},folder/'model.pt')
    counter.matrix.score_endpoint(folder,room,params)
    write(folder/'receipt.json',{'seed':seed,'case':case,'gaussians':counter.matrix.CAP,'start_sha256':sha(state),
          'frames':frames,'capture':{'archive_seconds':None},'charged_seconds':seconds,'replay_seconds':seconds,
          'split':split,'body_rows':body.cpu().tolist(),'suppressed_rows':suppress.cpu().tolist(),
          'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
          'sha256':{p.name:sha(p) for p in folder.iterdir() if p.is_file()}})
    print(f'Counter carton {seed}/{case}: {seconds:.1f}s',flush=True)


def run():
    OUT.mkdir(exist_ok=True)
    room = counter.CounterRoom(OUT)
    decision_path = composite.OUT/'decision.json'
    decision = read(decision_path)
    counter.matrix.require(decision['selection']['carton_targeted']['validation_exact'] >= 4,
                           'Counter targeted compositor failed its development gate')
    matrix_ver = read(counter.OUT/'verification.json')['sha256']
    freeze(OUT/'protocol.json',{'source_protocol_sha256':sha(counter.OUT/'protocol.json'),
          'original_matrix_sha256':sha(counter.OUT/'verification.json'),'dev_choice_sha256':sha(decision_path),
          'target':'carton','rerun_cases':list(CASES),'room_frames':room.room,'photo_fit_rows':composite.plane.ROWS,
          'photo_updates':'reserved sh0 and opacity only','total_replay_updates':1100})
    for seed in counter.matrix.SEEDS:
        src = counter.OUT/f'seed{seed}'
        state = counter.matrix.check_file(src/'state.pt',read(src/'warm.json')['checkpoint_sha256'])
        schedule = read(counter.matrix.check_file(src/'schedule.json',matrix_ver[f'seed{seed}/schedule.json']))
        for case in counter.matrix.CASES:
            folder = OUT/f'seed{seed}'/case
            if case in CASES:
                train(room,folder,seed,case,state,schedule,decision)
            elif not folder.exists():
                prior = counter.matrix.check_file(src/case/'receipt.json',matrix_ver[f'seed{seed}/{case}/receipt.json'])
                for name,digest in read(prior)['sha256'].items():
                    counter.matrix.check_file(prior.parent/name,digest)
                copytree(prior.parent,folder)
    counter.matrix.aggregate(OUT,counter.NAMES)


if __name__ == '__main__':
    cv2.setNumThreads(2)
    run()
