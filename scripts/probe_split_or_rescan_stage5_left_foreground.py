"""Select a local left-panel opacity repair on development views at zero updates."""

import cv2
import numpy as np
import torch

import probe_split_or_rescan_stage5_left_suffix as suffix
import run_split_or_rescan_stage5_booth as booth
from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_booth_joint import project_mask
from run_split_or_rescan_stage3 import csv_rows
from run_split_or_rescan_stage4 import contribution
from score_split_or_rescan_stage2 import cer, ocr


OUT = suffix.OUT.with_name('stage5_booth_left_foreground_20261201')
DOSES = (0, 4, 12, 32, 96)
MULTIPLIER = .05


@torch.no_grad()
def run():
    OUT.mkdir(parents=True, exist_ok=True)
    frozen = read(booth.BOOTH / 'input_freeze.json')
    panel = frozen['panels']['left']
    receipt = read(booth.OUT/'left_C_refit/receipt.json')
    fit, val = receipt['fit_dev'], receipt['validation_dev']
    holdout = set(read(booth.OUT/'matrix_protocol.json')['heldout_room_frames'])
    booth.require(not (set(fit)|set(val)) & holdout and not set(fit)&set(val), 'Leaked held-out camera')
    views = booth.gpu_views(panel, fit+val)
    size = tuple(booth.SIZE)
    shape = booth.DIMENSIONS['line']
    quad = np.asarray(panel['quads_world']['line'])
    geom = booth.panel_geometry(panel)
    center, normal = (torch.as_tensor(geom[key], device='cuda', dtype=torch.float32) for key in ('center','normal'))
    support = []
    for frame in fit:
        view = views[frame]
        mask = project_mask(size, view['pose'], view['k'], [quad])
        support.append(((view['view_t'], view['k_t'],None,None),size,torch.from_numpy(mask>0).cuda()))
    traces, ranking, assets = [], {}, {}
    verification = read(suffix.OUT/'verification.json')
    for seed in suffix.SEEDS:
        model_path = booth.OUT/f'seed{seed}/CA/model.pt'
        booth.matrix.check_file(model_path, verification['inputs'][str(model_path)])
        assets[str(model_path)] = sha(model_path)
        model = torch.load(model_path,map_location='cuda',weights_only=True)
        _, mass = contribution(model,support)
        paths = booth.tight.source_paths(seed)
        allocation = booth.matrix.check_file(paths['allocation'], verification['inputs'][str(paths['allocation'])])
        with np.load(allocation) as rows:
            reserved = np.union1d(rows['left'], rows['right'])
        depth = ((model['means']-center)@normal).cpu().numpy()
        ids = np.flatnonzero((mass > .05)&(depth > .0005)&~np.isin(np.arange(len(mass)),reserved))
        ranking[seed] = ids[np.lexsort((ids,-mass[ids]))].tolist()
        original = model['opacities']
        for dose in DOSES:
            ids = ranking[seed][:dose]
            model['opacities'] = original.clone()
            model['opacities'][ids] = (original[ids].sigmoid()*MULTIPLIER).clamp(1e-7,1-1e-7).logit()
            for frame in fit+val:
                patch, _ = suffix.render_crop(model,views[frame],size,shape)
                line, tail = ocr(patch), ocr(patch[:,suffix.X_SUFFIX:])
                path = OUT/f'{seed}_{dose}_{frame}.png'
                cv2.imwrite(str(path),patch)
                traces.append({'seed':seed,'dose':dose,'rows':len(ids),'partition':'fit' if frame in fit else 'validation',
                              'frame':frame,'line':line,'exact':int(line==suffix.ANSWER),
                              'cer':cer(line,suffix.ANSWER),'suffix':tail,'suffix_exact':int(tail==suffix.SUFFIX)})
        print(f'Local foreground candidates {seed}: {len(ranking[seed])}',flush=True)
    csv_rows(OUT/'scores.csv',traces)
    summary = []
    for dose in DOSES:
        row = {'dose':dose}
        for partition in ('fit','validation'):
            selected = [r for r in traces if r['dose']==dose and r['partition']==partition]
            row.update({f'{partition}_{metric}':sum(x[metric] for x in selected) for metric in ('exact','suffix_exact')})
            row[f'{partition}_cer'] = float(np.mean([x['cer'] for x in selected]))
        summary.append(row)
    csv_rows(OUT/'summary.csv',summary)
    selected = max(summary,key=lambda r:(r['fit_exact'],r['fit_suffix_exact'],-r['fit_cer'],-r['dose']))
    write(OUT/'decision.json',{'updates':0,'fit_selection':selected,'opacity_multiplier':MULTIPLIER,
          'ordered_front_rows':ranking,'input_sha256':assets,'held_out_used':False})
    print(selected,flush=True)


if __name__ == '__main__':
    cv2.setNumThreads(2)
    run()
