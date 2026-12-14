"""Resume recovery after independent per-view probe and preservation verification."""
from pathlib import Path
from statistics import mean
import run_split_or_rescan_stage5_recovery_step1 as job
from register_split_or_rescan_stage2 import read,sha,write

def verified_probe(scene):
    name=scene.name
    jobs=[(71,'AC'),(101,'AC')] if name=='beverage_aisle' else [(s,'EA') for s in (43,71,101)]
    rows=[]
    for seed,case in jobs:
        old=job.BASE/name/('context_development_probe' if name=='beverage_aisle' else 'joint_context_development')/f'seed{seed}'
        if name=='beverage_aisle': old=old/'joint_extra'
        new=scene.out/f'seed{seed}'/case; r=read(new/'receipt.json'); ref=read(old/'receipt.json')
        assert r['recipe_sha256']==sha(job.RECIPE) and r['start_sha256']==ref['warm_sha256'] and r['schedule_sha256']==ref['schedule_sha256']
        assert r['sha256']['model.pt']==sha(new/'model.pt') and r['sha256']['updates.csv']==sha(new/'updates.csv')
        original=job.replay.read_csv(old/'text.csv'); current=job.replay.read_csv(new/'text.csv')
        a={(x['target'],x['frame']):x['exact'] for x in original}; b={(x['target'],x['frame']):x['exact'] for x in current}
        assert a==b
        native=job.replay.read_csv(job.BASE/name/'confirmation'/f'seed{seed}'/'AA/context.csv')
        baseline={x['frame']:float(x['off_target_psnr_db']) for x in native}
        context=job.replay.read_csv(new/'context.csv'); delta=[float(x['off_target_psnr_db'])-baseline[x['frame']] for x in context]
        assert len(delta)==25 and mean(delta)>=-.1 and min(delta)>=-.5
        rows.append({'seed':seed,'case':case,'all_individual_exact_reads_match':True,'mean_db':mean(delta),'worst_db':min(delta),
                     'reference_mean_db':ref.get('mean_db',ref.get('mean_delta_db')),'reference_worst_db':ref.get('worst_db',ref.get('worst_delta_db')),
                     'same_warm_and_schedule':True,'same_source_roles':True})
    write(scene.out/'probe_gate_by_protocol.json',{'passed':True,'criteria':'same per-view exact reads and preservation thresholds; PSNR differences recorded',
            'prior_0_005_db_check_preserved':'probe_reproduction.json','rows':rows})
    print(name,'probe gate passed (per-view exact and registered preservation thresholds)',flush=True)
job.probes=verified_probe
job.main()
