"""Audit released recovery matrices and compute preregistered room headroom."""
import csv, json, math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import audit_split_or_rescan_stage5_recovery_step1 as full_audit
import audit_split_or_rescan_stage5_recovery_step2_half as half_audit

CASES=('AA','BA','CA','DA','EA','AB','AC','AD','AE')
SEEDS=(43,71,101)
BASE=Path('results/split_or_rescan')

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def rows(p):
    with p.open(encoding='utf-8',newline='') as f: return list(csv.DictReader(f))
def run(root, auditor):
    results={}
    for room in ('beverage_aisle','dinosaur_display'):
        p=root/room; protocol=read(p/'protocol.json'); words=list(protocol['roles'])
        audit=auditor.audit(p)
        for src,sha in protocol['source_sha256'].items():
            if auditor.digest(Path(src))!=sha: raise ValueError(f'Changed sealed source: {src}')
        tab=rows(p/'per_seed.csv'); metrics={(int(r['seed']),r['case']):r for r in tab}
        if len(metrics)!=27 or set(metrics)!={(s,c) for s in SEEDS for c in CASES}: raise ValueError('Incomplete matrix')
        decision=read(p/'development_policy_decision.json'); policies=decision['policies']; selected=policies['frozen_predictor']; case=selected['case']
        overhead={r['seed']:r['compute_seconds']-float(metrics[r['seed'],case]['replay_seconds']) for r in selected['seeds']}
        if any(not math.isfinite(x) or x<0 for x in overhead.values()): raise ValueError('Invalid selector timing')
        native=sum(int(metrics[s,'AA'][w+'_exact']) for s in SEEDS for w in words)
        placements={}
        for c in CASES:
            ss=[]
            for seed in SEEDS:
                row=metrics[seed,c]; charge=float(row['replay_seconds'])+overhead[seed]
                ok=row['guard_pass']=='True' and row['split_failed']=='False' and math.isfinite(charge) and charge<=180
                ss.append({'seed':seed,'eligible':ok,'charged_seconds':charge,'mean_context_delta_db':float(row['mean_context_delta_db']),'worst_context_delta_db':float(row['worst_context_delta_db']),'split_failed':row['split_failed']=='True','per_word':{w:int(row[w+'_exact']) for w in words}})
            totals={w:sum(x['per_word'][w] for x in ss) for w in words}; raw=sum(totals.values())
            placements[c]={'raw_exact':raw,'per_word':totals,'all_seed_guards':all(x['eligible'] for x in ss),'failing_seeds':[x['seed'] for x in ss if not x['eligible']],'seeds':ss,'matching_fixed_rules':[n for n,v in policies.items() if n!='frozen_predictor' and v['case']==c]}
        fixed={n:{'case':v['case'],'raw_exact':v['raw_exact'],'guarded_exact':v['guarded_exact'],'all_selected_guards':v['all_selected_guards'],'failing_seeds':[r['seed'] for r in v['seeds'] if not r['eligible']],'per_word':placements[v['case']]['per_word']} for n,v in policies.items() if n!='frozen_predictor'}
        for n,v in fixed.items():
            expected=v['raw_exact'] if v['all_selected_guards'] else native
            if v['guarded_exact']!=expected or v['raw_exact']!=placements[v['case']]['raw_exact']: raise ValueError('Comparator mismatch '+n)
        strongest=max(v['guarded_exact'] for v in fixed.values())
        candidates=[(c,v['raw_exact']) for c,v in placements.items() if v['all_seed_guards'] and v['raw_exact']>=native]
        best=max((v for c,v in candidates),default=None)
        results[room]={'source_seal_valid':True,'source_files_checked':len(protocol['source_sha256']),'audit':audit,'overhead_policy':'archived frozen predictor feature plus decision time applied to every candidate','overhead_seconds':overhead,'native':native,'fixed_rules':fixed,'strongest_fixed':strongest,'placements':placements,'candidate_set_empty':not bool(candidates),'best_eligible':best,'winners':[c for c,v in candidates if v==best],'headroom':None if best is None else best-strongest,'development_only':True}
    return results
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument('root',type=Path); parser.add_argument('--half',action='store_true'); parser.add_argument('--output',type=Path,required=True); args=parser.parse_args()
    result=run(args.root,half_audit if args.half else full_audit); args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    for room,r in result.items(): print(room,'native',r['native'],'best',r['best_eligible'],'winners',r['winners'],'fixed',r['strongest_fixed'],'headroom',r['headroom'])
