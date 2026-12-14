"""Test a registered color layer and local occlusion controls on Counter development views."""

import cv2
import numpy as np
import torch

import probe_split_or_rescan_stage5_counter_plane as plane
import run_split_or_rescan_stage5_counter as counter
from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_stage3 import csv_rows, f32
from run_split_or_rescan_stage4 import contribution
from score_split_or_rescan_stage2 import cer


OUT = counter.OUT.with_name('stage5_counter_composite_dev_20261201')
DOSES = (0, 8, 24, 64)
COLS = {'carton': 91, 'jar': 64}
MUL = .06


def layer(room, side, photos):
    cols = COLS[side]
    num = plane.ROWS
    fitted = plane.layer(room,side,photos,cols=cols)
    count = num//cols
    y,x = np.mgrid[:count,:cols].reshape(2,-1).astype('f')
    uv = np.stack(((x+.5)/cols,(y+.5)/count),axis=1)
    n = num-len(uv)
    uv = np.vstack((uv,np.stack(((np.arange(n)+.5)/max(n,1),np.zeros(n)),axis=1)))
    colors = []
    for photo in photos:
        rect = plane.sample_rectified(room,side,photo)
        xy = (uv*(np.asarray(rect.shape[1::-1])-1)).astype('f')
        colors.append(cv2.remap(rect,xy[:,:1],xy[:,1:],cv2.INTER_LINEAR)[:,0]/255.)
    rgb = np.mean(colors,axis=0)
    fitted['sh0'] = f32(((rgb-.5)/.28209479177387814)[:,None])
    return fitted


@torch.no_grad()
def choose_rows(room, side, model, excluded):
    quad = room.quads[side]
    center = quad.mean(0)
    normal = np.linalg.svd(quad-center)[2][-1]
    pose = room.poses[counter.ROLES[side]['targeted'][0]]
    if normal @ (-pose[:,:3].T @ pose[:,3]-center) < 0:
        normal *= -1
    depth = ((model['means']-f32(center))@f32(normal)).cpu().numpy()
    total,mass = contribution(model,room.support[side])
    ids = np.flatnonzero((mass>.05)&(mass/np.maximum(total,.05)>.045)&(depth>-.035)&
                         ~np.isin(np.arange(len(mass)),excluded))
    return ids[np.lexsort((ids,-mass[ids]))]


@torch.no_grad()
def run():
    OUT.mkdir(exist_ok=True)
    room = counter.CounterRoom(OUT)
    scores, receipt = [], {}
    for side,views in plane.DEV.items():
        fit,validation = views[:2], views[2:]
        counter.matrix.require((set(fit)|set(validation)) <= set(room.fit),'Counter probe uses fit-only views')
        ref = {frame:plane.sample_rectified(room,side,frame) for frame in views}
        answer = room.screen[side][fit[0]]['answer']
        for package in ('targeted','wide'):
            photos = counter.ROLES[side][package]
            fitted = layer(room,side,photos)
            jobs = []
            for seed in counter.matrix.SEEDS:
                root = counter.OUT/f'seed{seed}'
                path = counter.matrix.check_file(root/'state.pt',read(root/'warm.json')['checkpoint_sha256'])
                model = torch.load(path,map_location='cuda',weights_only=True)['params']
                donors = (model['opacities'].sigmoid()*model['scales'].exp().amax(dim=1).square()).argsort()[:plane.ROWS]
                ids = choose_rows(room,side,model,donors.cpu().numpy())
                jobs.append((seed,plane.replace(model,fitted,donors),ids))
            trials = []
            for frame in views:
                base = np.median(ref[frame],axis=(0,1))/255.
                patch = plane.raster(room,fitted,side,frame,base)
                raw = plane.read_text(patch,side)
                scores.append({'side':side,'package':package,'seed':0,'dose':0,'mode':'isolated',
                               'partition':'fit' if frame in fit else 'validation','frame':frame,
                               'ocr':raw,'exact':int(raw==answer),'cer':cer(raw,answer)})
            for dose in DOSES:
                rows = []
                for seed,current,ids in jobs:
                    candidate = dict(current)
                    changed = ids[:dose]
                    original = current['opacities']
                    revised = original.clone()
                    revised[changed] = (MUL*original[changed].sigmoid()).clamp(1e-7,1-1e-7).logit()
                    candidate['opacities'] = revised
                    for frame in views:
                        patch = plane.raster(room,candidate,side,frame)
                        raw = plane.read_text(patch,side)
                        path = OUT/f'{side}_{package}_{seed}_{dose}_{frame}.png'
                        cv2.imwrite(str(path),cv2.cvtColor(patch,cv2.COLOR_RGB2BGR))
                        rows.append({'side':side,'package':package,'seed':seed,'dose':dose,'mode':'full',
                                     'partition':'fit' if frame in fit else 'validation','frame':frame,
                                     'ocr':raw,'exact':int(raw==answer),'cer':cer(raw,answer)})
                by_part = {p:[r for r in rows if r['partition']==p] for p in ('fit','validation')}
                trials.append({'dose':dose,**{p+'_exact':sum(r['exact'] for r in rr) for p,rr in by_part.items()},
                               'fit_cer':float(np.mean([r['cer'] for r in by_part['fit']]))})
                scores.extend(rows)
            chosen = max(trials,key=lambda r:(r['fit_exact'],-r['fit_cer'],-r['dose']))
            receipt[side,package] = chosen
            print(side,package,trials,flush=True)
    csv_rows(OUT/'scores.csv',scores)
    write(OUT/'decision.json',{'selection':{f'{side}_{package}':row for (side,package),row in receipt.items()},
          'fit_and_validation_views':plane.DEV,'opacity_multiplier':MUL,'rows':plane.ROWS,
          'held_out_used':False,'updates':0,'counter_protocol_sha256':sha(counter.OUT/'protocol.json')})


if __name__ == '__main__':
    cv2.setNumThreads(2)
    run()
