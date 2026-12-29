"""Auditable secondary comparisons. Run after prepare_evidence.py."""
from pathlib import Path
import pandas as pd
import sys, zipfile, json
root=Path('evidence')
p=pd.read_csv(root/'benchmark_per_scene.csv')
cols=['psnr','ssim','lpips_vgg','lpips_alex']
g=p.groupby('scene').isolated.all()
assert set(g[g].index)=={'kitchen','bonsai','counter','flowers','garden'}
q=p[p.scene.isin(g[g].index)].groupby('method')[cols+['seconds','wall_s','fps']].mean()
q.to_csv(root/'quality_cost_five.csv')
with zipfile.ZipFile(sys.argv[1] if len(sys.argv)>1 else r'D:\gsplat\drgs_final_review.zip') as z:
    checks=[]
    for scene in g.index:
        folder=f'runs/official/{scene}/42/DRGS/fit/'
        rec=json.loads(z.read(folder+'shared/trained.json'))
        checks.extend(dict(scene=scene,**c) for c in rec['checks'])
    pd.DataFrame(checks).to_csv(root/'optimizer_checks.csv',index=False)
    assert len(checks)==54
    a,b=json.loads(z.read('runs/official/room/42/DRGS/score/scores.json'))
    assert (a['condition'],b['condition'])==('nominal','deployment')
    assert a['checkpoint']==b['checkpoint']
    base,trial=(pd.DataFrame(x['views']).set_index(['view','target'])[cols] for x in (a,b))
    assert base.index.equals(trial.index)
    diff=trial-base
    diff.to_csv(root/'room_clipping.csv')
    print(diff.describe().to_string(), (diff>0).sum(),(diff<0).sum())
    print(diff.nlargest(5,'psnr').reset_index()[['view','psnr']])
    print(diff.psnr.nlargest(1).sum()/diff.psnr.sum(),diff.psnr.nsmallest(38).mean())
    print(diff.psnr.nlargest(3).sum()/diff.psnr.sum())
    print((base.mean()).to_string())
    print(pd.DataFrame([json.loads(z.read('runs/official/'+i+'/42/DRGS/fit/fit.json'))['allocation'] for i in g.index])[['parents','donors','moved']])
