"""Verify the frozen local booth repair against both panels and all room views."""

import cv2
import torch

import probe_split_or_rescan_stage5_left_foreground as local
import run_split_or_rescan_stage5_booth as booth
from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_booth_joint import BoothText
from run_split_or_rescan_stage3 import csv_rows
from score_split_or_rescan_booth_joint import compare_room
from score_split_or_rescan_stage3 import read_csv


OUT = local.OUT.with_name('stage5_booth_left_repair_verify_20261201')


@torch.no_grad()
def run():
    OUT.mkdir(exist_ok=True)
    decision_path = local.OUT/'decision.json'
    decision = read(decision_path)
    frozen = read(booth.BOOTH/'input_freeze.json')
    exhibit = BoothText(booth.BOOTH, frozen)
    stats, paired, text = [], [], []
    for seed in local.suffix.SEEDS:
        source = booth.OUT/f'seed{seed}/CA/model.pt'
        booth.matrix.check_file(source, decision['input_sha256'][str(source)])
        state = torch.load(source,map_location='cuda',weights_only=True)
        rows = decision['ordered_front_rows'][str(seed)][:decision['fit_selection']['dose']]
        state['opacities'][rows] = (state['opacities'][rows].sigmoid()*decision['opacity_multiplier']).clamp(1e-7,1-1e-7).logit()
        folder = OUT/f'seed{seed}'
        folder.mkdir(exist_ok=True)
        booth.matrix.score_endpoint(folder,exhibit,state)
        room = {int(row['frame']):row for row in read_csv(folder/'room.csv')}
        detail = read_csv(folder/'detail.csv')
        text.extend({'seed':seed,**r} for r in detail)
        record = {'seed':seed,'changed_opacities':len(rows)}
        for case in ('AA','CA'):
            base = booth.OUT/f'seed{seed}'/case
            receipt = read(base/'receipt.json')
            before = {int(row['frame']):row for row in read_csv(
                booth.matrix.check_file(base/'room.csv', receipt['sha256']['room.csv']))}
            crops = read_csv(booth.matrix.check_file(base/'detail.csv',receipt['sha256']['detail.csv']))
            booth.require(len(room)==76 and set(room)==set(before), 'Changed room view population')
            pairs, info = compare_room(seed,case, before,room,booth.matrix.ROOM_GUARD)
            paired.extend(pairs)
            record.update({f'vs_{case}_{key}':value for key,value in info.items()})
            for side in ('left','right'):
                new,old = [{r['frame']:int(r['ocr_exact']) for r in table if r['side']==side and r['text']=='line'}
                           for table in (detail,crops)]
                booth.require(new.keys()==old.keys() and len(new)==2, 'Changed body view population')
                record[f'{side}_exact'] = sum(new.values())
                record[f'{side}_gain_vs_{case}'] = sum(new.values())-sum(old.values())
        stats.append(record)
        print(record,flush=True)
    csv_rows(OUT/'per_seed.csv',stats)
    csv_rows(OUT/'room_pairs.csv',paired)
    csv_rows(OUT/'text_scores.csv',text)
    write(OUT/'verification.json',{'development_choice_sha256':sha(decision_path),'updates':0,'room_views':76,
          'gain_seeds':[r['seed'] for r in stats if r['left_gain_vs_AA']>0],
          'room_pass_seeds':[r['seed'] for r in stats if r['vs_AA_room_pass']],
          'sha256':{p.relative_to(OUT).as_posix():sha(p) for p in OUT.rglob('*')
                    if p.is_file() and p.name!='verification.json'}})


if __name__ == '__main__':
    cv2.setNumThreads(2)
    run()
